#include "ops/launcher/dflash2.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/dflash2.cuh"
#include "ops/linear/nvfp4/nvfp4_head_topk.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace sinfer::ops::detail {
namespace {

// Temperature scale for stochastic top-K draft walk when LUMENFOLD_DFLASH_SAMPLED_DRAFTS=1.
// Honors explicit LUMENFOLD_DFLASH_DRAW_TEMP_SCALE; if unset, returns 1.0F when
// LUMENFOLD_DFLASH_SAMPLED_DRAFTS is explicitly enabled (!="0") and 0.0F otherwise so
// standalone ops::dflash_select_walk() callers keep deterministic greedy defaults.
float dflash_draw_temp_scale() noexcept {
    static const float scale = [] {
        const char* raw     = std::getenv("LUMENFOLD_DFLASH_DRAW_TEMP_SCALE");
        const char* sampled = std::getenv("LUMENFOLD_DFLASH_SAMPLED_DRAFTS");
        const float def =
            (sampled != nullptr && sampled[0] != '\0' && std::strcmp(sampled, "0") != 0) ? 1.0F
                                                                                         : 0.0F;
        if (raw == nullptr || raw[0] == '\0') { return def; }
        char* end          = nullptr;
        const float parsed = std::strtof(raw, &end);
        if (end == raw || !std::isfinite(parsed) || parsed < 0.0F) { return def; }
        return parsed;
    }();
    return scale;
}

bool dflash_aligned_walk_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_ALIGNED_WALK");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

bool dflash_parallel_walk_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_PARALLEL_WALK");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

int dflash_parallel_walk_split() noexcept {
    static const int split = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_WALK_SPLIT");
        if (raw == nullptr || raw[0] == '\0') { return 1; }
        const int v = std::atoi(raw);
        if (v == 1 || v == 2 || v == 4 || v == 8) { return v; }
        return 2;
    }();
    return split;
}

int nvfp4_head_topk_sched() noexcept {
    static const int s = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_HEAD_TOPK_SCHED");
        if (raw == nullptr || raw[0] == '\0') { return 0; }
        const int v = std::atoi(raw);
        return (v >= 0 && v <= 3) ? v : 0;
    }();
    return s;
}

int nvfp4_head_topk_target_ctas() noexcept {
    static const int c = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_HEAD_TOPK_CTAS");
        if (raw != nullptr && raw[0] != '\0') {
            const int v = std::atoi(raw);
            if (v >= 1 && v <= 1024) { return v; }
        }
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 0) {
            return std::min(1024, sms * 3);
        }
        return 510;
    }();
    return c;
}

bool nvfp4_head_topk_evict_first() noexcept {
    static const bool e = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_HEAD_TOPK_EVICT");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return e;
}

} // namespace

void dflash_conv_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                        std::int32_t stage, std::int32_t width, const Tensor* residual, Tensor& out,
                        std::int32_t groups, cudaStream_t stream) {
    const std::int32_t hidden  = input.ne[0];
    const std::int32_t columns = input.ne[1];
    const long long threads    = static_cast<long long>(hidden / 8) * columns;
    if (threads <= 0) { return; }
    constexpr int kBlock       = 256;
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>((threads + kBlock - 1) / kBlock)), dim3(kBlock), 0, stream},
        dflash_conv_kernel, static_cast<const __nv_bfloat16*>(input.data),
        static_cast<const __nv_bfloat16*>(dynamic.data),
        static_cast<const __nv_bfloat16*>(base.data),
        residual != nullptr ? static_cast<const __nv_bfloat16*>(residual->data) : nullptr,
        static_cast<__nv_bfloat16*>(out.data), hidden, columns, groups, stage, width));
    CUDA_CHECK(cudaGetLastError());
}

void dflash_conv_rmsnorm_launch(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                                const Tensor& norm_weight, float rms_eps, std::int32_t stage,
                                std::int32_t width, Tensor& residual, Tensor& norm_out,
                                std::int32_t groups, cudaStream_t stream) {
    const std::int32_t hidden  = input.ne[0];
    const std::int32_t columns = input.ne[1];
    if (columns <= 0 || hidden <= 0) { return; }
    if ((hidden & 7) != 0 || groups <= 0 || (hidden % groups) != 0 ||
        ((hidden / groups) & 7) != 0) {
        throw std::invalid_argument("dflash_conv_rmsnorm: invalid hidden/group alignment");
    }
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(columns)), dim3(256), 0, stream},
        dflash_conv_rmsnorm_kernel, static_cast<const __nv_bfloat16*>(input.data),
        static_cast<const __nv_bfloat16*>(dynamic.data),
        static_cast<const __nv_bfloat16*>(base.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data), rms_eps,
        static_cast<__nv_bfloat16*>(residual.data), static_cast<__nv_bfloat16*>(norm_out.data),
        hidden, columns, groups, stage, width));
    CUDA_CHECK(cudaGetLastError());
}

void dflash_select_top_k_launch(const Tensor& logits, std::int32_t domain, Tensor& ids,
                                Tensor& values, cudaStream_t stream) {
    const std::int32_t k       = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    const auto* source         = static_cast<const __nv_bfloat16*>(logits.data);
    auto* id_out               = static_cast<int*>(ids.data);
    auto* value_out            = static_cast<float*>(values.data);
    const bool use_split = domain >= 32768 && columns <= dflash2::kTopKMaxColumns;
    if (use_split) {
        const int chunks = columns <= 8 ? 64 : (columns <= 20 ? 32 : (columns <= 44 ? 16 : 8));
        const dim3 grid(static_cast<unsigned>(chunks), static_cast<unsigned>(columns));
        const auto run_split = [&]<int MaxK>() {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(256), 0, stream},
                                             dflash_top_k_split_kernel<MaxK>, source, logits.ne[0],
                                             domain, k, chunks, id_out, value_out));
        };
        if (k <= 8) {
            run_split.template operator()<8>();
        } else if (k <= 16) {
            run_split.template operator()<16>();
        } else {
            run_split.template operator()<32>();
        }
    } else {
        const auto run_single = [&]<int MaxK>() {
            CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>(columns)), dim3(256), 0,
                                              stream},
                                             dflash_top_k_kernel<MaxK>, source, logits.ne[0],
                                             domain, k, id_out, value_out));
        };
        if (k <= 8) {
            run_single.template operator()<8>();
        } else if (k <= 16) {
            run_single.template operator()<16>();
        } else {
            run_single.template operator()<32>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_select_walk_launch(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                               const Tensor& hidden, const Tensor& predecessor,
                               const Tensor& successor, std::int32_t positions, Tensor& drafts,
                               cudaStream_t stream, const Tensor* frontiers,
                               const SamplingConfig* sampling, Tensor* draft_dist_ids,
                               Tensor* draft_dist_probs, Tensor* draft_chosen_prob,
                               float draw_temp_scale, Tensor* draft_conf,
                               const DFlashTreeLaunchArgs* tree) {
    const std::int32_t k       = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    const std::int32_t lanes   = columns / positions;
    if (draft_conf != nullptr) {
        const bool valid_shape =
            draft_conf->data != nullptr && draft_conf->dtype == DType::FP32 &&
            draft_conf->is_contiguous() && draft_conf->ne[2] == 1 && draft_conf->ne[3] == 1 &&
            ((draft_conf->ne[0] == columns && draft_conf->ne[1] == 1) ||
             (draft_conf->ne[0] == positions && draft_conf->ne[1] == lanes));
        if (!valid_shape) {
            throw std::invalid_argument(
                "dflash_select_walk_launch: draft_conf must be contiguous FP32 [P, B] or [P*B]");
        }
    }
    DFlashTreeKernelArgs tree_args{};
    if (tree != nullptr && tree->verify_ids != nullptr) {
        if (tree->parents == nullptr || tree->depths == nullptr || tree->ancestor_masks == nullptr ||
            tree->max_nodes < 2 || tree->max_nodes > kDFlashTreeMaxNodes) {
            throw std::invalid_argument(
                "dflash_select_walk_launch: invalid DFlashTreeLaunchArgs buffers or max_nodes");
        }
        tree_args.verify_ids        = tree->verify_ids;
        tree_args.parents           = tree->parents;
        tree_args.depths            = tree->depths;
        tree_args.ancestor_masks    = tree->ancestor_masks;
        tree_args.active            = tree->active;
        tree_args.width_out         = tree->width_out;
        tree_args.policy_extents    = tree->policy_extents;
        tree_args.policy_valid_cols = tree->policy_valid_cols;
        tree_args.node_cap          = tree->node_cap;
        tree_args.q_ids             = tree->q_ids;
        tree_args.q_probs           = tree->q_probs;
        tree_args.q_top_k           = (tree->q_ids != nullptr && tree->q_probs != nullptr)
                                          ? (tree->q_top_k > 0 ? tree->q_top_k : k)
                                          : 0;
        tree_args.max_nodes         = tree->max_nodes;
        tree_args.conf_threshold    = tree->conf_threshold;
        tree_args.edge_scale        = tree->edge_scale;
        tree_args.force_tree        = tree->force_tree;
    }
    const float temp_scale   = draw_temp_scale >= 0.0F ? draw_temp_scale : dflash_draw_temp_scale();
    const bool aligned_walk  = dflash_aligned_walk_enabled();
    const int dims           = hidden.ne[0];
    if ((tree_args.verify_ids == nullptr || lanes == 1) && dflash_parallel_walk_enabled() && k >= 2 &&
        k <= dflash2::kWalkMaxK && positions >= 2 && positions <= dflash2::kWalkMaxPos &&
        lanes >= 1 && lanes <= dflash2::kWalkMaxLanes && (dims & 7) == 0 && dims > 0 &&
        dims <= 512) {
        int split = (lanes == 1) ? dflash_parallel_walk_split() : 1;
        while (split > 1 && split > k) { split >>= 1; }
        const dim3 grid(static_cast<unsigned>(positions * split), static_cast<unsigned>(lanes));
        if (dims <= 256) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(512), 0, stream},
                dflash_walk_parallel_kernel<dflash2::kWalkMaxK, 32>,
                static_cast<const std::int32_t*>(anchors.data),
                static_cast<const std::int32_t*>(ids.data),
                static_cast<const float*>(values.data),
                static_cast<const __nv_bfloat16*>(hidden.data),
                static_cast<const __nv_bfloat16*>(predecessor.data),
                static_cast<const __nv_bfloat16*>(successor.data), k, positions, dims,
                predecessor.ne[1], split, static_cast<std::int32_t*>(drafts.data),
                frontiers != nullptr ? static_cast<const std::int32_t*>(frontiers->data) : nullptr,
                sampling,
                draft_dist_ids != nullptr ? static_cast<std::int32_t*>(draft_dist_ids->data)
                                          : nullptr,
                draft_dist_probs != nullptr ? static_cast<float*>(draft_dist_probs->data) : nullptr,
                draft_chosen_prob != nullptr ? static_cast<float*>(draft_chosen_prob->data)
                                             : nullptr,
                temp_scale,
                draft_conf != nullptr ? static_cast<float*>(draft_conf->data) : nullptr,
                aligned_walk, tree_args));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(512), 0, stream},
                dflash_walk_parallel_kernel<dflash2::kWalkMaxK, 64>,
                static_cast<const std::int32_t*>(anchors.data),
                static_cast<const std::int32_t*>(ids.data),
                static_cast<const float*>(values.data),
                static_cast<const __nv_bfloat16*>(hidden.data),
                static_cast<const __nv_bfloat16*>(predecessor.data),
                static_cast<const __nv_bfloat16*>(successor.data), k, positions, dims,
                predecessor.ne[1], split, static_cast<std::int32_t*>(drafts.data),
                frontiers != nullptr ? static_cast<const std::int32_t*>(frontiers->data) : nullptr,
                sampling,
                draft_dist_ids != nullptr ? static_cast<std::int32_t*>(draft_dist_ids->data)
                                          : nullptr,
                draft_dist_probs != nullptr ? static_cast<float*>(draft_dist_probs->data) : nullptr,
                draft_chosen_prob != nullptr ? static_cast<float*>(draft_chosen_prob->data)
                                             : nullptr,
                temp_scale,
                draft_conf != nullptr ? static_cast<float*>(draft_conf->data) : nullptr,
                aligned_walk, tree_args));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(lanes)), dim3(static_cast<unsigned>(32 * k)), 0, stream},
        dflash_walk_kernel,
        static_cast<const std::int32_t*>(anchors.data), static_cast<const std::int32_t*>(ids.data),
        static_cast<const float*>(values.data), static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const __nv_bfloat16*>(predecessor.data),
        static_cast<const __nv_bfloat16*>(successor.data), k, positions, hidden.ne[0],
        predecessor.ne[1], static_cast<std::int32_t*>(drafts.data),
        frontiers != nullptr ? static_cast<const std::int32_t*>(frontiers->data) : nullptr,
        sampling,
        draft_dist_ids != nullptr ? static_cast<std::int32_t*>(draft_dist_ids->data) : nullptr,
        draft_dist_probs != nullptr ? static_cast<float*>(draft_dist_probs->data) : nullptr,
        draft_chosen_prob != nullptr ? static_cast<float*>(draft_chosen_prob->data) : nullptr,
        temp_scale,
        draft_conf != nullptr ? static_cast<float*>(draft_conf->data) : nullptr,
        aligned_walk,
        tree_args));
    CUDA_CHECK(cudaGetLastError());
}

void dflash_apply_suffix_overrides_launch(std::int32_t* drafts, float* draft_chosen_prob,
                                          const std::int32_t* override_tokens,
                                          const std::uint8_t* override_valid,
                                          std::int32_t draft_stride, std::int32_t k,
                                          std::int32_t batch_size, cudaStream_t stream) {
    if (drafts == nullptr || override_tokens == nullptr || override_valid == nullptr || k <= 0 ||
        batch_size <= 0) {
        return;
    }
    const std::int32_t total  = k * batch_size;
    const unsigned int blocks = static_cast<unsigned int>((total + 127) / 128);
    dflash_apply_suffix_overrides_kernel<<<blocks, 128, 0, stream>>>(
        drafts, draft_chosen_prob, override_tokens, override_valid, draft_stride, k, batch_size);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_hc_mean_streams_launch(const Tensor& residual, std::int32_t streams,
                                   Tensor& hidden, cudaStream_t stream) {
    const std::int32_t hidden_width = hidden.ne[0];
    const std::int32_t columns      = hidden.ne[1];
    const long long threads         = static_cast<long long>(hidden_width / 8) * columns;
    constexpr int kBlock            = 256;
    const unsigned grid             = static_cast<unsigned>((threads + kBlock - 1) / kBlock);
    if (streams == 4) {
        dflash_hc_mean_streams_kernel<4><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<__nv_bfloat16*>(hidden.data), hidden_width, streams, columns);
    } else {
        dflash_hc_mean_streams_kernel<0><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<__nv_bfloat16*>(hidden.data), hidden_width, streams, columns);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_prepare_commit_launch(const Tensor& source, const Tensor& lanes,
                                  const Tensor& frontiers, const Tensor& valid_columns,
                                  Tensor& destination, Tensor& positions, Tensor& counts,
                                  cudaStream_t stream) {
    const std::int32_t width               = destination.ne[1];
    const std::int32_t batch               = destination.ne[2];
    const std::int32_t vectors_per_column  = destination.ne[0] / 8;
    const std::int64_t source_col_stride   = source.nb[1] / static_cast<std::int64_t>(sizeof(uint4));
    const std::int64_t source_lane_stride  = source.nb[2] / static_cast<std::int64_t>(sizeof(uint4));
    const dim3 grid(static_cast<unsigned>(width), static_cast<unsigned>(batch));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(256), 0, stream}, dflash_prepare_commit_kernel,
        static_cast<const uint4*>(source.data), static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::int32_t*>(frontiers.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<uint4*>(destination.data), static_cast<std::int32_t*>(positions.data),
        static_cast<std::int32_t*>(counts.data), vectors_per_column, width, source_col_stride,
        source_lane_stride));
    CUDA_CHECK(cudaGetLastError());
}

void dflash_clamp_committed_counts_launch(const Tensor& raw_counts,
                                          const Tensor& accepted_drafts, Tensor& committed_counts,
                                          cudaStream_t stream) {
    const std::int32_t batch  = committed_counts.ne[0];
    const unsigned int blocks = static_cast<unsigned int>((batch + 63) / 64);
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(blocks), dim3(64), 0, stream}, dflash_clamp_committed_counts_kernel,
        static_cast<const std::int32_t*>(raw_counts.data),
        static_cast<const std::int32_t*>(accepted_drafts.data),
        static_cast<std::int32_t*>(committed_counts.data), batch));
    CUDA_CHECK(cudaGetLastError());
}

void dflash_shortlist_append_launch(const std::int32_t* tokens, const std::int32_t* counts,
                                    std::int32_t row_stride, std::int32_t batch_or_count,
                                    bool use_counts, const std::uint32_t* base_bits,
                                    std::int32_t token_domain, std::int32_t* ring,
                                    std::int32_t ring_cap, std::uint32_t* cursor,
                                    cudaStream_t stream) {
    if (tokens == nullptr || batch_or_count <= 0 || base_bits == nullptr || ring == nullptr ||
        cursor == nullptr || ring_cap <= 0 || ring_cap > 4096) {
        return;
    }
    dflash_shortlist_append_kernel<<<1, 256, 0, stream>>>(
        tokens, counts, row_stride, batch_or_count, use_counts, base_bits, token_domain, ring,
        ring_cap, cursor);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

struct TopKGroups {
    int producer  = 0;
    int merge     = 0;
    int secondary = 0;
};

template <int MaxK>
TopKGroups topk_groups_for(std::int64_t rows, std::int32_t cols, bool row_ids_present) {
    constexpr int FanIn = head_topk::kMergeFanIn<MaxK>;
    const bool use_sliced =
        cols <= head_topk::kSlicedMaxColumns && (rows % head_topk::kSlicedRows) == 0 &&
        (row_ids_present || (rows % head_topk::kSlicedRows) == 0);
    const int per = use_sliced ? head_topk::kSlicedRows : head_topk::kRowsPerProducer;
    TopKGroups g;
    g.producer  = static_cast<int>((rows + per - 1) / per);
    g.merge     = (g.producer + FanIn - 1) / FanIn;
    g.secondary = g.merge > FanIn ? (g.merge + FanIn - 1) / FanIn : 0;
    return g;
}

template <int TileColumns, int kBlockK, int MaxK>
void set_mma_smem_attr() {
    constexpr int smem = static_cast<int>(sizeof(head_topk::MmaShared<TileColumns, kBlockK>));
    (void)cudaFuncSetAttribute(head_topk::dflash_head_topk_mma_kernel<TileColumns, kBlockK, MaxK>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}

template <int MaxK>
void prepare_attrs_for_k() {
    set_mma_smem_attr<32, 128, MaxK>();
    set_mma_smem_attr<64, 128, MaxK>();
    set_mma_smem_attr<96, 64, MaxK>();
    set_mma_smem_attr<112, 64, MaxK>();
    set_mma_smem_attr<128, 64, MaxK>();
}

template <class Schedule>
void set_nvfp4_topk_smem_attr() {}

template <int StaticK, int MaxK, bool EvictFirst>
void prepare_nvfp4_attrs_for() {
    using S0 = Nvfp4HeadTopKSchedule<StaticK, 16, 4, 2, 2, 2, MaxK, EvictFirst>;
    using S1 = Nvfp4HeadTopKSchedule<StaticK, 16, 4, 2, 4, 2, MaxK, EvictFirst>;
    using S2 = Nvfp4HeadTopKSchedule<StaticK, 16, 4, 3, 2, 2, MaxK, EvictFirst>;
    set_nvfp4_topk_smem_attr<S0>();
    set_nvfp4_topk_smem_attr<S1>();
    set_nvfp4_topk_smem_attr<S2>();
}

void prepare_nvfp4_topk_attrs() {
    prepare_nvfp4_attrs_for<6656, 16, false>();
    prepare_nvfp4_attrs_for<6656, 16, true>();
    prepare_nvfp4_attrs_for<4096, 16, false>();
    prepare_nvfp4_attrs_for<4096, 16, true>();
    set_nvfp4_topk_smem_attr<Nvfp4HeadTopKSchedule<6656, 16, 4, 2, 2, 2, 32, true>>();
    set_nvfp4_topk_smem_attr<Nvfp4HeadTopKSchedule<4096, 16, 4, 2, 2, 2, 32, true>>();
}

template <class Schedule>
int launch_nvfp4_head_topk_sched(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                                 std::int32_t domain, Tensor& ids, Tensor& values,
                                 const Tensor& scratch, cudaStream_t stream,
                                 const std::int32_t* remap_ids = nullptr) {
    constexpr int MaxK     = Schedule::kMaxK;
    constexpr int FanIn    = head_topk::kMergeFanIn<MaxK>;
    const std::int32_t cols = ids.ne[1];
    const std::int32_t req_k = ids.ne[0];
    const int num_tiles     = (domain + Schedule::kBlockRows - 1) / Schedule::kBlockRows;
    const int max_allowed   = (MaxK <= 16) ? 1024 : 256;
    const int raw_target = nvfp4_head_topk_target_ctas();
    const int wave_cap =
        (Schedule::kTileTokens > 16 && std::getenv("LUMENFOLD_NVFP4_HEAD_TOPK_CTAS") == nullptr)
            ? std::min(raw_target, Schedule::kMinBlocksPerSm * current_device_sm_count(170))
            : raw_target;
    const int target        = std::min(wave_cap, max_allowed);
    const int producers     = std::max(1, std::min(num_tiles, target));
    const int merge_groups  = (producers > FanIn) ? ((producers + FanIn - 1) / FanIn) : 0;

    auto* partial = static_cast<std::uint64_t*>(scratch.data);
    auto* merged  = partial + static_cast<std::size_t>(producers) * cols * MaxK;
    const std::int32_t* rids =
        row_ids != nullptr ? static_cast<const std::int32_t*>(row_ids->data) : nullptr;
    const float alpha = 1.0F / head.weight_scale_divisor;
    if (rids != nullptr) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(producers)), dim3(Schedule::kThreads), 0, stream},
            nvfp4_head_topk_kernel<Schedule, true>,
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const std::uint8_t*>(head.scales), rids, head.n, domain, cols, req_k,
            alpha, partial));
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(producers)), dim3(Schedule::kThreads), 0, stream},
            nvfp4_head_topk_kernel<Schedule, false>,
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const std::uint8_t*>(head.scales), rids, head.n, domain, cols, req_k,
            alpha, partial));
    }

    const std::uint64_t* final_in = partial;
    int final_groups              = producers;
    if (merge_groups > 0) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(merge_groups), static_cast<unsigned>(cols)),
             dim3(head_topk::kMergeThreads), 0, stream},
            head_topk::dflash_head_topk_reduce_kernel<MaxK>,
            static_cast<const std::uint64_t*>(partial), merged, producers, merge_groups));
        final_in     = merged;
        final_groups = merge_groups;
    }
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(cols)), dim3(head_topk::kMergeThreads), 0, stream},
        head_topk::dflash_head_topk_final_kernel<MaxK>, final_in, final_groups, 0, req_k,
        static_cast<std::int32_t*>(ids.data), static_cast<float*>(values.data), remap_ids));
    CUDA_CHECK(cudaGetLastError());
    return producers;
}

template <int StaticK, bool EvictFirst>
void dispatch_nvfp4_topk_k16(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                             std::int32_t domain, Tensor& ids, Tensor& values,
                             const Tensor& scratch, cudaStream_t stream,
                             const std::int32_t* remap_ids = nullptr) {
    if (ids.ne[1] > 16) {
        // 32-column weight-sharing tile (45.75 KiB static SMEM, 2 CTAs/SM) halves weight HBM traffic
        // for B=2/4/8 multi-batch proposals (24..64 columns).
        launch_nvfp4_head_topk_sched<Nvfp4HeadTopKSchedule<StaticK, 32, 4, 2, 2, 2, 16, EvictFirst>>(
            hidden, head, row_ids, domain, ids, values, scratch, stream, remap_ids);
        return;
    }
    const int s = nvfp4_head_topk_sched();
    if (s == 1) {
        launch_nvfp4_head_topk_sched<Nvfp4HeadTopKSchedule<StaticK, 16, 4, 2, 4, 2, 16, EvictFirst>>(
            hidden, head, row_ids, domain, ids, values, scratch, stream, remap_ids);
    } else if (s == 2) {
        launch_nvfp4_head_topk_sched<Nvfp4HeadTopKSchedule<StaticK, 16, 4, 3, 2, 2, 16, EvictFirst>>(
            hidden, head, row_ids, domain, ids, values, scratch, stream, remap_ids);
    } else if (s == 3) {
        launch_nvfp4_head_topk_sched<Nvfp4HeadTopKSchedule<StaticK, 16, 4, 2, 2, 3, 16, EvictFirst>>(
            hidden, head, row_ids, domain, ids, values, scratch, stream, remap_ids);
    } else {
        launch_nvfp4_head_topk_sched<Nvfp4HeadTopKSchedule<StaticK, 16, 4, 2, 2, 2, 16, EvictFirst>>(
            hidden, head, row_ids, domain, ids, values, scratch, stream, remap_ids);
    }
}

void launch_nvfp4_fused_topk(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                             std::int32_t domain, Tensor& ids, Tensor& values,
                             const Tensor& scratch, cudaStream_t stream,
                             const std::int32_t* remap_ids = nullptr) {
    const std::int32_t req_k   = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    const bool evict           = nvfp4_head_topk_evict_first();
    const std::int32_t chunk   = (req_k <= 16) ? 32 : 16;
    for (std::int32_t first = 0; first < columns; first += chunk) {
        const std::int32_t n = std::min(chunk, columns - first);
        Tensor h_chunk       = (first == 0 && n == columns) ? hidden : hidden.slice(1, first, n);
        Tensor ids_chunk     = (first == 0 && n == columns) ? ids : ids.slice(1, first, n);
        Tensor vals_chunk    = (first == 0 && n == columns) ? values : values.slice(1, first, n);
        if (req_k <= 16) {
            if (head.k == 6656) {
                if (evict) {
                    dispatch_nvfp4_topk_k16<6656, true>(h_chunk, head, row_ids, domain, ids_chunk,
                                                        vals_chunk, scratch, stream, remap_ids);
                } else {
                    dispatch_nvfp4_topk_k16<6656, false>(h_chunk, head, row_ids, domain, ids_chunk,
                                                         vals_chunk, scratch, stream, remap_ids);
                }
            } else if (head.k == 4096) {
                if (evict) {
                    dispatch_nvfp4_topk_k16<4096, true>(h_chunk, head, row_ids, domain, ids_chunk,
                                                        vals_chunk, scratch, stream, remap_ids);
                } else {
                    dispatch_nvfp4_topk_k16<4096, false>(h_chunk, head, row_ids, domain, ids_chunk,
                                                         vals_chunk, scratch, stream, remap_ids);
                }
            } else {
                throw std::invalid_argument("dflash_fused_head_top_k: unsupported NVFP4 K");
            }
        } else {
            if (head.k == 6656) {
                launch_nvfp4_head_topk_sched<Nvfp4HeadTopKSchedule<6656, 16, 4, 2, 2, 2, 32, true>>(
                    h_chunk, head, row_ids, domain, ids_chunk, vals_chunk, scratch, stream,
                    remap_ids);
            } else if (head.k == 4096) {
                launch_nvfp4_head_topk_sched<Nvfp4HeadTopKSchedule<4096, 16, 4, 2, 2, 2, 32, true>>(
                    h_chunk, head, row_ids, domain, ids_chunk, vals_chunk, scratch, stream,
                    remap_ids);
            } else {
                throw std::invalid_argument("dflash_fused_head_top_k: unsupported NVFP4 K");
            }
        }
    }
}

template <int TileColumns, int kBlockK, int MaxK>
void launch_topk_mma(const __nv_bfloat16* x, int first_col, int hidden_dim,
                     const std::uint8_t* codes, const __half* scales, int padded_k,
                     const std::int32_t* row_ids, int valid_rows, int req_k, int cols,
                     std::uint64_t* partial, int producers, bool head_is_q4,
                     const std::uint8_t* q4_base_codes, const __half* q4_base_scales,
                     int q4_base_rows, int q4_base_padded_k, bool head_is_fp8, cudaStream_t s) {
    constexpr int smem = static_cast<int>(sizeof(head_topk::MmaShared<TileColumns, kBlockK>));
    const dim3 grid(static_cast<unsigned>(producers),
                    static_cast<unsigned>((cols + TileColumns - 1) / TileColumns));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(head_topk::Schedule<TileColumns, kBlockK>::kThreads), smem, s},
        head_topk::dflash_head_topk_mma_kernel<TileColumns, kBlockK, MaxK>, x, first_col,
        hidden_dim, codes, scales, padded_k, row_ids, valid_rows, req_k, partial, producers, cols,
        head_is_q4, q4_base_codes, q4_base_scales, q4_base_rows, q4_base_padded_k, head_is_fp8));
}

template <int Capacity, int MaxK>
void launch_topk_sliced(const __nv_bfloat16* x, int first_col, int hidden_dim,
                        const std::uint8_t* codes, const __half* scales, int padded_k,
                        const std::int32_t* row_ids, int valid_rows, int req_k, int cols,
                        std::uint64_t* partial, int producers, bool head_is_q4,
                        const std::uint8_t* q4_base_codes, const __half* q4_base_scales,
                        int q4_base_rows, int q4_base_padded_k, bool head_is_fp8, cudaStream_t s) {
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(producers)), dim3(head_topk::kSlicedWarps * 32), 0, s},
        head_topk::dflash_head_topk_sliced_kernel<Capacity, MaxK>, x, first_col, hidden_dim, codes,
        scales, padded_k, row_ids, valid_rows, req_k, partial, producers, cols, head_is_q4,
        q4_base_codes, q4_base_scales, q4_base_rows, q4_base_padded_k, head_is_fp8));
}

template <int MaxK>
void launch_fused_topk_impl(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                            std::int32_t domain, Tensor& ids, Tensor& values,
                            const Tensor& scratch, const void* q4_base_codes,
                            const void* q4_base_scales, std::int32_t q4_base_rows,
                            std::int32_t q4_base_padded_k, cudaStream_t stream) {
    const std::int32_t req_k      = ids.ne[0];
    const std::int32_t columns    = ids.ne[1];
    const std::int32_t hidden_dim = hidden.ne[0];
    const std::int32_t padded_k   = head.padded_shape[1];
    const bool head_is_q4         = (head.qtype == QType::Q4G64_F16S);
    const bool head_is_fp8        = (head.qtype == QType::FP8_E4M3FN_ROW_BF16S);
    const auto* x                 = static_cast<const __nv_bfloat16*>(hidden.data);
    const auto* codes             = static_cast<const std::uint8_t*>(head.qdata);
    const auto* scales            = static_cast<const __half*>(head.scales);
    const auto* q4_codes_ptr      = static_cast<const std::uint8_t*>(q4_base_codes);
    const auto* q4_scales_ptr     = static_cast<const __half*>(q4_base_scales);
    const std::int32_t* rids =
        row_ids != nullptr ? static_cast<const std::int32_t*>(row_ids->data) : nullptr;
    auto* id_out    = static_cast<std::int32_t*>(ids.data);
    auto* value_out = static_cast<float*>(values.data);

    for (std::int32_t first = 0; first < columns; first += head_topk::kMaxChunk) {
        const std::int32_t n = std::min(head_topk::kMaxChunk, columns - first);
        const TopKGroups g   = topk_groups_for<MaxK>(domain, n, rids != nullptr);
        auto* partial        = static_cast<std::uint64_t*>(scratch.data);
        auto* merged         = partial + static_cast<std::size_t>(g.producer) * n * MaxK;
        auto* secondary      = merged + static_cast<std::size_t>(g.merge) * n * MaxK;

        const bool use_sliced =
            n <= head_topk::kSlicedMaxColumns && (domain % head_topk::kSlicedRows) == 0;
        if (use_sliced) {
            if (n <= 8) {
                launch_topk_sliced<8, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                            domain, req_k, n, partial, g.producer, head_is_q4,
                                            q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                            q4_base_padded_k, head_is_fp8, stream);
            } else if (n <= 16) {
                launch_topk_sliced<16, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                             domain, req_k, n, partial, g.producer, head_is_q4,
                                             q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                             q4_base_padded_k, head_is_fp8, stream);
            } else {
                launch_topk_sliced<24, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                             domain, req_k, n, partial, g.producer, head_is_q4,
                                             q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                             q4_base_padded_k, head_is_fp8, stream);
            }
        } else if (n <= 32) {
            launch_topk_mma<32, 128, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                           domain, req_k, n, partial, g.producer, head_is_q4,
                                           q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                           q4_base_padded_k, head_is_fp8, stream);
        } else if (n <= 64) {
            launch_topk_mma<64, 128, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                           domain, req_k, n, partial, g.producer, head_is_q4,
                                           q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                           q4_base_padded_k, head_is_fp8, stream);
        } else if (n <= 96) {
            launch_topk_mma<96, 64, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                          domain, req_k, n, partial, g.producer, head_is_q4,
                                          q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                          q4_base_padded_k, head_is_fp8, stream);
        } else if (n <= 112) {
            launch_topk_mma<112, 64, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                           domain, req_k, n, partial, g.producer, head_is_q4,
                                           q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                           q4_base_padded_k, head_is_fp8, stream);
        } else {
            launch_topk_mma<128, 64, MaxK>(x, first, hidden_dim, codes, scales, padded_k, rids,
                                           domain, req_k, n, partial, g.producer, head_is_q4,
                                           q4_codes_ptr, q4_scales_ptr, q4_base_rows,
                                           q4_base_padded_k, head_is_fp8, stream);
        }

        const std::uint64_t* final_in = partial;
        int final_groups              = g.producer;
        if (g.producer > head_topk::kMergeFanIn<MaxK>) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(g.merge), static_cast<unsigned>(n)),
                 dim3(head_topk::kMergeThreads), 0, stream},
                head_topk::dflash_head_topk_reduce_kernel<MaxK>,
                static_cast<const std::uint64_t*>(partial), merged, g.producer, g.merge));
            final_in     = merged;
            final_groups = g.merge;
            if (g.secondary != 0) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(g.secondary), static_cast<unsigned>(n)),
                     dim3(head_topk::kMergeThreads), 0, stream},
                    head_topk::dflash_head_topk_reduce_kernel<MaxK>,
                    static_cast<const std::uint64_t*>(merged), secondary, g.merge, g.secondary));
                final_in     = secondary;
                final_groups = g.secondary;
            }
        }
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(n)), dim3(head_topk::kMergeThreads), 0, stream},
            head_topk::dflash_head_topk_final_kernel<MaxK>, final_in, final_groups, first, req_k,
            id_out, value_out, static_cast<const std::int32_t*>(nullptr)));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void dflash_fused_head_top_k_prepare_attrs() noexcept {
    static std::once_flag once;
    std::call_once(once, [] {
        prepare_attrs_for_k<16>();
        prepare_attrs_for_k<32>();
        prepare_nvfp4_topk_attrs();
    });
}

std::size_t dflash_fused_head_top_k_scratch_bytes(std::int64_t rows, std::int32_t max_columns,
                                                  std::int32_t k) noexcept {
    if (rows <= 0 || max_columns <= 0 || k <= 0 || k > 32) { return 0; }
    const std::int32_t c = std::min(max_columns, static_cast<std::int32_t>(head_topk::kMaxChunk));
    if (k <= 16) {
        const TopKGroups g = topk_groups_for<16>(rows, head_topk::kSlicedMaxColumns + 1, true);
        return (static_cast<std::size_t>(g.producer) + g.merge + g.secondary) *
               static_cast<std::size_t>(c) * 16U * sizeof(std::uint64_t);
    }
    const TopKGroups g = topk_groups_for<32>(rows, head_topk::kSlicedMaxColumns + 1, true);
    return (static_cast<std::size_t>(g.producer) + g.merge + g.secondary) *
           static_cast<std::size_t>(c) * 32U * sizeof(std::uint64_t);
}

void dflash_fused_head_top_k_launch(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                                    std::int32_t domain, Tensor& ids, Tensor& values,
                                    const Tensor& scratch, cudaStream_t stream,
                                    const void* q4_base_codes, const void* q4_base_scales,
                                    std::int32_t q4_base_rows, std::int32_t q4_base_padded_k,
                                    const Weight* packed_nvfp4_head,
                                    const std::int32_t* packed_nvfp4_remap) {
    dflash_fused_head_top_k_prepare_attrs();
    if (head.qtype == QType::NVFP4 || head.qtype == QType::NVFP4_A16) {
        if (ids.ne[1] <= 0 || ids.ne[1] > 256) {
            throw std::invalid_argument("dflash_fused_head_top_k: NVFP4 supports 1..256 columns");
        }
        const std::int32_t max_k  = ids.ne[0] <= 16 ? 16 : 32;
        const std::size_t max_p   = (max_k <= 16) ? 1024U : 256U;
        const std::size_t max_m   = (max_k <= 16) ? 32U : 16U;
        const std::size_t ch_cols = std::min<std::size_t>(
            static_cast<std::size_t>(ids.ne[1]), max_k <= 16 ? 32U : 16U);
        const std::size_t need    = (max_p + max_m) * ch_cols *
                                 static_cast<std::size_t>(max_k) * sizeof(std::uint64_t);
        if (scratch.data == nullptr || scratch.bytes() < need) {
            throw std::invalid_argument("dflash_fused_head_top_k: insufficient NVFP4 scratch");
        }
        if (packed_nvfp4_head != nullptr && packed_nvfp4_remap != nullptr &&
            packed_nvfp4_head->n >= domain) {
            launch_nvfp4_fused_topk(hidden, *packed_nvfp4_head, nullptr, domain, ids, values,
                                    scratch, stream, packed_nvfp4_remap);
            return;
        }
        launch_nvfp4_fused_topk(hidden, head, row_ids, domain, ids, values, scratch, stream);
        return;
    }
    const std::size_t need = dflash_fused_head_top_k_scratch_bytes(domain, ids.ne[1], ids.ne[0]);
    if (scratch.data == nullptr || scratch.bytes() < need) {
        throw std::invalid_argument("dflash_fused_head_top_k: insufficient scratch capacity");
    }
    if (ids.ne[0] <= 16) {
        launch_fused_topk_impl<16>(hidden, head, row_ids, domain, ids, values, scratch,
                                   q4_base_codes, q4_base_scales, q4_base_rows, q4_base_padded_k,
                                   stream);
    } else {
        launch_fused_topk_impl<32>(hidden, head, row_ids, domain, ids, values, scratch,
                                   q4_base_codes, q4_base_scales, q4_base_rows, q4_base_padded_k,
                                   stream);
    }
}

void dflash_quantize_shortlist_q4_launch(const Weight& w8_head, const std::int32_t* row_ids,
                                         std::int32_t n_rows, void* q4_codes, void* q4_scales,
                                         std::int32_t padded_k, cudaStream_t stream) {
    if (n_rows <= 0 || padded_k <= 0 || (padded_k % 64) != 0 || w8_head.qdata == nullptr ||
        w8_head.scales == nullptr || row_ids == nullptr || q4_codes == nullptr ||
        q4_scales == nullptr) {
        return;
    }
    const std::int64_t total_warps =
        static_cast<std::int64_t>(n_rows) * static_cast<std::int64_t>(padded_k >> 6);
    const unsigned blocks = static_cast<unsigned>((total_warps + 3) / 4);
    head_topk::quantize_w8_rows_to_q4g64_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const std::int8_t*>(w8_head.qdata),
        static_cast<const __half*>(w8_head.scales), row_ids, n_rows, padded_k,
        static_cast<std::uint8_t*>(q4_codes), static_cast<__half*>(q4_scales));
    CUDA_CHECK(cudaGetLastError());
}

void dflash_pack_nvfp4_shortlist_launch(const Weight& src_head, const std::int32_t* row_ids,
                                        std::int32_t packed_rows, void* dst_codes,
                                        void* dst_scales, cudaStream_t stream) {
    if (packed_rows <= 0 || (packed_rows % 128) != 0 || src_head.qdata == nullptr ||
        src_head.scales == nullptr || row_ids == nullptr || dst_codes == nullptr ||
        dst_scales == nullptr || src_head.k <= 0 || (src_head.k % 64) != 0) {
        return;
    }
    head_topk::dflash_pack_nvfp4_shortlist_kernel<<<static_cast<unsigned>(packed_rows), 256, 0,
                                                    stream>>>(
        static_cast<const std::uint8_t*>(src_head.qdata),
        static_cast<const std::uint8_t*>(src_head.scales), row_ids, src_head.n, packed_rows,
        src_head.k, static_cast<std::uint8_t*>(dst_codes),
        static_cast<std::uint8_t*>(dst_scales));
    CUDA_CHECK(cudaGetLastError());
}

bool dflash_conv_nvfp4_supported() noexcept {
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return major >= 10;
}

bool dflash_quantize_bf16_to_nvfp4_a16(Weight& weight, std::shared_ptr<void>& owner_out,
                                       cudaStream_t stream) {
    owner_out.reset();
    if (!dflash_conv_nvfp4_supported()) { return false; }
    if (weight.qtype != QType::BF16_CTRL || weight.qdata == nullptr || weight.n <= 0 ||
        (weight.n % 128) != 0 || weight.k <= 0 || (weight.k % 256) != 0 ||
        !nvfp4_generic_sliced_k(weight.k) || !is_nvfp4_generic_problem(weight.n, weight.k)) {
        return false;
    }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const std::size_t elements =
        static_cast<std::size_t>(weight.n) * static_cast<std::size_t>(weight.k);
    const std::size_t code_bytes   = elements / 2U;
    const std::size_t scale_offset = ((code_bytes + 255U) / 256U) * 256U;
    const std::size_t scale_bytes  = elements / 16U;
    const std::size_t total_bytes  = scale_offset + scale_bytes + sizeof(float);

    void* payload_dev = nullptr;
    if (cudaMalloc(&payload_dev, total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    std::shared_ptr<void> owner(payload_dev, [dev_id](void* p) {
        if (p == nullptr) { return; }
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            if (cur != dev_id) { (void)cudaSetDevice(dev_id); }
            (void)cudaFree(p);
            if (cur != dev_id) { (void)cudaSetDevice(cur); }
        }
    });

    std::uint32_t* d_amax = nullptr;
    if (cudaMalloc(&d_amax, sizeof(std::uint32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    CUDA_CHECK(cudaMemsetAsync(d_amax, 0, sizeof(std::uint32_t), stream));
    const unsigned amax_blocks = static_cast<unsigned>(
        std::min<std::int64_t>(512, (static_cast<std::int64_t>(elements) / 8 + 255) / 256));
    head_topk::dflash_bf16_amax_kernel<<<std::max(1U, amax_blocks), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(weight.qdata), static_cast<std::int64_t>(elements),
        d_amax);
    CUDA_CHECK(cudaGetLastError());
    std::uint32_t h_amax_bits = 0U;
    CUDA_CHECK(cudaMemcpyAsync(&h_amax_bits, d_amax, sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    (void)cudaFree(d_amax);

    float amax = 0.0F;
    std::memcpy(&amax, &h_amax_bits, sizeof(float));
    const float scale_divisor =
        (std::isfinite(amax) && amax > 0.0F) ? ((448.0F * 6.0F) / amax) : 1.0F;
    const float mult = 1.0F / scale_divisor;

    auto* dst_bytes  = static_cast<std::uint8_t*>(payload_dev);
    auto* dst_codes  = dst_bytes;
    auto* dst_scales = dst_bytes + scale_offset;
    const std::int64_t total_groups = static_cast<std::int64_t>(elements / 16U);
    const unsigned q_blocks = static_cast<unsigned>((total_groups + 255) / 256);
    head_topk::dflash_bf16_to_nvfp4_a16_kernel<<<q_blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(weight.qdata), weight.n, weight.k, scale_divisor,
        dst_codes, dst_scales);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(dst_scales + scale_bytes, &mult, sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    owner_out = std::move(owner);

    const auto* base            = static_cast<const std::byte*>(payload_dev);
    weight.payload              = base;
    weight.payload_bytes        = total_bytes;
    weight.qtype                = QType::NVFP4_A16;
    weight.layout               = QuantLayout::BlockScaleK16M128x4;
    weight.scale_dtype          = DType::FP8_E4M3FN;
    weight.group_size           = 16;
    weight.group                = 16;
    weight.ndim                 = 2;
    weight.qdata                = base;
    weight.scales               = base + scale_offset;
    weight.qhigh                = nullptr;
    weight.high_plane_bytes     = 0;
    weight.shape[0]             = weight.n;
    weight.shape[1]             = weight.k;
    weight.padded_shape[0]      = weight.n;
    weight.padded_shape[1]      = weight.k;
    weight.weight_scale_divisor = scale_divisor;
    weight.input_scale_divisor  = 1.0F;
    return true;
}

void dflash_solo_policy_select_launch(const DFlashSoloPolicyParams* d_policy, const float* d_conf,
                                      std::int32_t* d_proposal_extents,
                                      std::int32_t* d_target_valid_columns,
                                      std::int32_t* d_chosen_t, cudaStream_t stream) {
    if (d_policy == nullptr || d_proposal_extents == nullptr ||
        d_target_valid_columns == nullptr || d_chosen_t == nullptr) {
        return;
    }
    dflash_solo_policy_select_kernel<<<1, 1, 0, stream>>>(
        d_policy, d_conf, d_proposal_extents, d_target_valid_columns, d_chosen_t);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
