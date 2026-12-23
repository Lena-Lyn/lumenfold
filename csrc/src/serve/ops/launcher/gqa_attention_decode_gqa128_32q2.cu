// One head geometry's small-T decode instantiations (Gqa128_32q2: Muse-Glimmer-1.5).
#include "ops/kernel/gqa_attention_decode_d128_g16_wph.cuh"
#include "ops/kernel/gqa_attention_decode_d128_g16_w8.cuh"
#include "ops/kernel/gqa_attention_decode_d128_g16_w16.cuh"
#include "ops/kernel/gqa_attention_decode_d128_g16_w24.cuh"
#include "api/ops/batch_invariant.h"
#include "ops/launcher/gqa_attention_decode_launch.cuh"
#include "ops/launcher/gqa_attention_packed.h"

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace sinfer::ops::detail {
namespace {

bool gqa_wph_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_GQA_WPH");
        return raw == nullptr || std::string_view(raw) != "0";
    }();
    return enabled;
}

} // namespace

bool try_gqa_wph_d128_g16_launch(const Tensor& q, const Tensor* k_new, const Tensor* v_new,
                                 const Tensor& pos, const Tensor& table_rows, float scale,
                                 PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                                 Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                 Tensor& out, cudaStream_t stream) {
    if (!gqa_wph_enabled() || q.ne[0] != 128 || q.ne[1] != 32 || cache.num_kv_heads != 2 ||
        q.ne[2] != 1 || q.ne[3] != 1) {
        return false;
    }
    const bool fp8 = cache.dtype == DType::FP8_E4M3FN;
    const bool nv4 = cache.dtype == DType::NVFP4;
    if (!fp8 && !nv4) { return false; }
    const bool writes = k_new != nullptr && v_new != nullptr;
    if (writes && nv4) { return false; }
    const std::int32_t cap = static_cast<std::int32_t>(partial_m.ne[2]);
    if (cap <= 0) { return false; }
    const std::uint32_t span = envelope.sliding_window > 0
        ? std::min(envelope.max_visible_keys, static_cast<std::uint32_t>(envelope.sliding_window))
        : envelope.max_visible_keys;
    const std::int32_t want = std::min<std::int32_t>(32, std::max<std::int32_t>(1, div_up(static_cast<std::int32_t>(span), 32)));
    const std::int32_t nsplits = std::min(cap, want);
    const std::int32_t logical_capacity = cache.block_tables.ne[0] * kPagedKVPageSize;
    const dim3 grid(2, static_cast<unsigned>(nsplits), 1);
    const auto* kp = writes ? static_cast<const __nv_bfloat16*>(k_new->data) : nullptr;
    const auto* vp = writes ? static_cast<const __nv_bfloat16*>(v_new->data) : nullptr;
    const auto* tr = table_rows.data != nullptr ? static_cast<const std::int32_t*>(table_rows.data) : nullptr;
    const auto* sk = nv4 ? static_cast<const std::uint8_t*>(cache.k_scale_pages.data) : nullptr;
    const auto* sv = nv4 ? static_cast<const std::uint8_t*>(cache.v_scale_pages.data) : nullptr;
    if (nv4) {
        gqa_wph_d128_g16_partial_kernel<Gqa128_32q2, 16, true, false><<<grid, 512, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), nullptr, nullptr,
            static_cast<std::uint8_t*>(cache.k_pages.data),
            static_cast<std::uint8_t*>(cache.v_pages.data), sk, sv,
            static_cast<const std::int32_t*>(cache.block_tables.data), tr,
            static_cast<const std::int32_t*>(pos.data), cache.block_tables.ne[0],
            logical_capacity, envelope.sliding_window, scale,
            static_cast<float*>(partial_acc.data), static_cast<float*>(partial_m.data),
            static_cast<float*>(partial_l.data));
    } else if (writes) {
        gqa_wph_d128_g16_partial_kernel<Gqa128_32q2, 16, false, true><<<grid, 512, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), kp, vp,
            static_cast<std::uint8_t*>(cache.k_pages.data),
            static_cast<std::uint8_t*>(cache.v_pages.data), nullptr, nullptr,
            static_cast<const std::int32_t*>(cache.block_tables.data), tr,
            static_cast<const std::int32_t*>(pos.data), cache.block_tables.ne[0],
            logical_capacity, envelope.sliding_window, scale,
            static_cast<float*>(partial_acc.data), static_cast<float*>(partial_m.data),
            static_cast<float*>(partial_l.data));
    } else {
        gqa_wph_d128_g16_partial_kernel<Gqa128_32q2, 16, false, false><<<grid, 512, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), nullptr, nullptr,
            static_cast<std::uint8_t*>(cache.k_pages.data),
            static_cast<std::uint8_t*>(cache.v_pages.data), nullptr, nullptr,
            static_cast<const std::int32_t*>(cache.block_tables.data), tr,
            static_cast<const std::int32_t*>(pos.data), cache.block_tables.ne[0],
            logical_capacity, envelope.sliding_window, scale,
            static_cast<float*>(partial_acc.data), static_cast<float*>(partial_m.data),
            static_cast<float*>(partial_l.data));
    }
    CUDA_CHECK(cudaGetLastError());
    gqa_wph_d128_g16_reduce_kernel<Gqa128_32q2><<<32, 32, 0, stream>>>(
        static_cast<const float*>(partial_acc.data), static_cast<const float*>(partial_m.data),
        static_cast<const float*>(partial_l.data), nsplits, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool gqa_d128_g16_w8_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_GQA_D128_G16_W8");
        if (raw != nullptr && std::string_view(raw) == "0") { return false; }
        return gqa_nvfp4_uniform_splits_enabled();
    }();
    return enabled;
}

bool try_gqa_d128_g16_w8_launch(
    const Tensor& q, const Tensor* k_new, const Tensor* v_new, const Tensor& pos,
    const Tensor* valid_columns, const Tensor* table_rows, const Tensor* lane_columns,
    float scale, PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t width,
    std::int32_t batch_size, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream, GqaBlockMask selection,
    const Tensor* gate, bool* gate_fused) {
    if (!gqa_d128_g16_w8_enabled() || q.ne[0] != 128 || q.ne[1] != 32 || cache.num_kv_heads != 2 ||
        width < 5 || width > 8 || batch_size <= 0 || selection.words != nullptr) {
        return false;
    }
    const bool fp8 = cache.dtype == DType::FP8_E4M3FN;
    const bool nv4 = cache.dtype == DType::NVFP4;
    if (!fp8 && !nv4) { return false; }
    const bool writes = k_new != nullptr && v_new != nullptr;
    if (writes && nv4) { return false; }
    const bool has_lanes = lane_columns != nullptr && lane_columns->data != nullptr;
    const bool masked    = valid_columns != nullptr && valid_columns->data != nullptr;
    const bool tree_mode = selection.has_tree_mask();
    if (has_lanes && (writes || batch_size < 2 || column_begin != 0 || !masked || tree_mode)) {
        return false;
    }

    const auto logical_capacity = static_cast<std::int32_t>(envelope.max_visible_keys);
    std::int32_t splits = gqa_small_t_launch_capacity<Gqa128_32q2>(envelope, width, cache.dtype);
    if (batch_size > 1 && !batch_invariant()) {
        const std::int32_t target_waves =
            !tree_mode ? gqa_attn_batch_waves() : gqa_attn_target_waves();
        const std::int32_t target_ctas = target_waves * current_device_sm_count(170);
        const std::int32_t per_split   = Gqa128_32q2::KVHeads * batch_size;
        const std::int32_t wanted      = per_split > 0 ? div_up(target_ctas, per_split) : splits;
        const std::int32_t clamped     = wanted < 1 ? 1 : wanted;
        splits                         = splits < clamped ? splits : clamped;
    }
    if (splits <= 0) { return false; }

    constexpr int kSmem = GqaSmallTTcResidentSmem<Gqa128_32q2, 8>::kBytes;
    const dim3 grid(Gqa128_32q2::KVHeads, static_cast<unsigned>(splits),
                    static_cast<unsigned>(batch_size));
    const auto* q_ptr  = static_cast<const __nv_bfloat16*>(q.data);
    const auto* p_ptr  = static_cast<const std::int32_t*>(pos.data);
    auto* ck_ptr       = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* cv_ptr       = static_cast<std::uint8_t*>(cache.v_pages.data);
    const auto* bt_ptr = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto* vc_ptr = masked ? static_cast<const std::int32_t*>(valid_columns->data) : nullptr;
    const auto* tr_ptr =
        (table_rows != nullptr && table_rows->data != nullptr)
            ? static_cast<const std::int32_t*>(table_rows->data)
            : nullptr;
    const auto* lc_ptr =
        has_lanes ? static_cast<const std::int32_t*>(lane_columns->data) : nullptr;
    const auto* sk_ptr = nv4 ? static_cast<const std::uint8_t*>(cache.k_scale_pages.data) : nullptr;
    const auto* sv_ptr = nv4 ? static_cast<const std::uint8_t*>(cache.v_scale_pages.data) : nullptr;
    auto* pacc_ptr     = static_cast<float*>(partial_acc.data);
    auto* pm_ptr       = static_cast<float*>(partial_m.data);
    auto* pl_ptr       = static_cast<float*>(partial_l.data);
    const std::int32_t table_stride = cache.block_tables.ne[0];

    const auto launch_partial = [&]<typename CacheInput, bool Nvfp4Flag, bool TreeFlag>(CacheInput in) {
        const auto kernel =
            gqa_attention_d128_g16_w8_partial_kernel<CacheInput, Nvfp4Flag, TreeFlag>;
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(256), static_cast<std::size_t>(kSmem), stream},
            kernel, q_ptr, in, p_ptr, ck_ptr, cv_ptr, bt_ptr, vc_ptr, tr_ptr, table_stride,
            width, full_width, column_begin, logical_capacity, envelope.sliding_window, scale,
            pacc_ptr, pm_ptr, pl_ptr, selection, lc_ptr, sk_ptr, sv_ptr));
    };

    const auto dispatch_flags = [&]<typename CacheInput, bool Nvfp4Flag>(CacheInput in) {
        if (tree_mode && !has_lanes) {
            launch_partial.template operator()<CacheInput, Nvfp4Flag, true>(in);
        } else {
            launch_partial.template operator()<CacheInput, Nvfp4Flag, false>(in);
        }
    };

    if (nv4) {
        dispatch_flags.template operator()<GqaCachedInput, true>(GqaCachedInput{});
    } else if (writes) {
        dispatch_flags.template operator()<GqaAppendInput, false>(GqaAppendInput{
            static_cast<const __nv_bfloat16*>(k_new->data),
            static_cast<const __nv_bfloat16*>(v_new->data),
        });
    } else {
        dispatch_flags.template operator()<GqaCachedInput, false>(GqaCachedInput{});
    }
    CUDA_CHECK(cudaGetLastError());

    const auto* gate_ptr =
        gate == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(gate->data);
    auto* out_ptr = static_cast<__nv_bfloat16*>(out.data);

    const auto launch_reduce = [&]<bool MultiBatch, bool MaskedFlag, bool OffsetFlag,
                                   bool LaneFlag>() {
        if (splits <= 32) {
            const dim3 reduce_grid(Gqa128_32q2::QHeads, 1, width * batch_size);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {reduce_grid, dim3(32), 0, stream},
                gqa_attention_small_t_reduce_128_w32_kernel<Gqa128_32q2, MultiBatch, MaskedFlag,
                                                            OffsetFlag, LaneFlag, true>,
                pacc_ptr, pm_ptr, pl_ptr, p_ptr, vc_ptr, width, full_width, column_begin,
                batch_size, splits, envelope.sliding_window, out_ptr, lc_ptr, gate_ptr, tree_mode,
                selection.tree_shared_root));
            return;
        }
        const auto launch_chunk = [&]<int DChunk>() {
            const dim3 reduce_grid(Gqa128_32q2::QHeads, div_up(Gqa128_32q2::HeadDim, DChunk),
                                   width * batch_size);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {reduce_grid, dim3(256), 0, stream},
                gqa_attention_small_t_reduce_output_kernel<Gqa128_32q2, DChunk, false, MultiBatch,
                                                           MaskedFlag, OffsetFlag, LaneFlag, true>,
                pacc_ptr, pm_ptr, pl_ptr, p_ptr, vc_ptr, width, full_width, column_begin,
                batch_size, splits, envelope.sliding_window, out_ptr, lc_ptr, gate_ptr, tree_mode,
                selection.tree_shared_root));
        };
        if (!writes && width * batch_size >= 64) {
            launch_chunk.template operator()<128>();
        } else {
            launch_chunk.template operator()<64>();
        }
    };

    if (has_lanes) {
        launch_reduce.template operator()<true, true, false, true>();
    } else if (batch_size == 1) {
        if (masked) {
            if (column_begin == 0) {
                launch_reduce.template operator()<false, true, false, false>();
            } else {
                launch_reduce.template operator()<false, true, true, false>();
            }
        } else if (column_begin == 0) {
            launch_reduce.template operator()<false, false, false, false>();
        } else {
            launch_reduce.template operator()<false, false, true, false>();
        }
    } else if (masked) {
        if (column_begin == 0) {
            launch_reduce.template operator()<true, true, false, false>();
        } else {
            launch_reduce.template operator()<true, true, true, false>();
        }
    } else if (column_begin == 0) {
        launch_reduce.template operator()<true, false, false, false>();
    } else {
        launch_reduce.template operator()<true, false, true, false>();
    }
    CUDA_CHECK(cudaGetLastError());
    if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
    return true;
}

bool gqa_d128_g16_w16_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_GQA_D128_G16_W16");
        if (raw != nullptr && std::string_view(raw) == "0") { return false; }
        return gqa_nvfp4_uniform_splits_enabled();
    }();
    return enabled;
}

// Empirical RTX 5090 crossover: DirectWrite (splits=1, skips partial_acc/m/l + reduce kernel)
// wins at <=1-2 pages (covers the 112/128-key graph profile buckets), whereas larger buckets
// (512+ keys = up to 8 pages) benefit from split-KV parallelism across SMs instead of 2 serial CTAs.
// Override via LUMENFOLD_GQA_W16_DIRECT_MAX_KEYS for A/B sweeps (e.g. 64 / 128 / 512).
std::int32_t gqa_w16_direct_max_keys() noexcept {
    static const std::int32_t limit = [] {
        const char* raw = std::getenv("LUMENFOLD_GQA_W16_DIRECT_MAX_KEYS");
        if (raw == nullptr || *raw == '\0') { return std::int32_t{512}; }
        char* end        = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0' || value <= 0) { return std::int32_t{0}; }
        return static_cast<std::int32_t>(std::min<long>(value, 4096L));
    }();
    return limit;
}

bool try_gqa_d128_g16_w16_launch(
    const Tensor& q, const Tensor* k_new, const Tensor* v_new, const Tensor& pos,
    const Tensor* valid_columns, const Tensor* table_rows, const Tensor* lane_columns,
    float scale, PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t width,
    std::int32_t batch_size, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream, GqaBlockMask selection,
    const Tensor* gate, bool* gate_fused) {
    if (!gqa_d128_g16_w16_enabled() || q.ne[0] != 128 || q.ne[1] != 32 || cache.num_kv_heads != 2 ||
        width < 9 || width > 16 || batch_size <= 0 || selection.words != nullptr) {
        return false;
    }
    const bool fp8 = cache.dtype == DType::FP8_E4M3FN;
    const bool nv4 = cache.dtype == DType::NVFP4;
    if (!fp8 && !nv4) { return false; }
    const bool writes = k_new != nullptr && v_new != nullptr;
    if (writes && nv4) { return false; }
    const bool has_lanes = lane_columns != nullptr && lane_columns->data != nullptr;
    const bool masked    = valid_columns != nullptr && valid_columns->data != nullptr;
    const bool tree_mode = selection.has_tree_mask();
    if (has_lanes && (writes || batch_size < 2 || column_begin != 0 || !masked || tree_mode)) {
        return false;
    }

    const auto logical_capacity = static_cast<std::int32_t>(envelope.max_visible_keys);
    std::int32_t splits = gqa_small_t_launch_capacity<Gqa128_32q2>(envelope, width, cache.dtype);
    if (batch_size > 1 && !batch_invariant()) {
        // W16 runs 1 CTA/SM (512 threads, 80.25 KiB SMEM); 1 wave = current_device_sm_count CTAs.
        const std::int32_t target_waves = gqa_attn_batch_waves();
        const std::int32_t target_ctas  = target_waves * current_device_sm_count(170);
        const std::int32_t per_split    = Gqa128_32q2::KVHeads * batch_size;
        const std::int32_t wanted       = per_split > 0 ? div_up(target_ctas, per_split) : splits;
        const std::int32_t clamped      = wanted < 1 ? 1 : wanted;
        splits                          = splits < clamped ? splits : clamped;
    }
    if (splits <= 0) { return false; }

    const std::int32_t direct_max_keys = gqa_w16_direct_max_keys();
    const std::uint32_t eff_span       = envelope.sliding_window > 0
                                             ? std::min(envelope.max_visible_keys,
                                                        static_cast<std::uint32_t>(
                                                            envelope.sliding_window + width - 1 + 127))
                                             : envelope.max_visible_keys;
    const bool use_direct_write =
        (direct_max_keys > 0 && eff_span <= static_cast<std::uint32_t>(direct_max_keys)) ||
        (splits == 1 && direct_max_keys != 0);
    if (use_direct_write) { splits = 1; }

    constexpr int kSmem = GqaSmallTTcResidentSmem<Gqa128_32q2, 16>::kBytes;
    const dim3 grid(Gqa128_32q2::KVHeads, static_cast<unsigned>(splits),
                    static_cast<unsigned>(batch_size));
    const auto* q_ptr  = static_cast<const __nv_bfloat16*>(q.data);
    const auto* p_ptr  = static_cast<const std::int32_t*>(pos.data);
    auto* ck_ptr       = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* cv_ptr       = static_cast<std::uint8_t*>(cache.v_pages.data);
    const auto* bt_ptr = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto* vc_ptr = masked ? static_cast<const std::int32_t*>(valid_columns->data) : nullptr;
    const auto* tr_ptr =
        (table_rows != nullptr && table_rows->data != nullptr)
            ? static_cast<const std::int32_t*>(table_rows->data)
            : nullptr;
    const auto* lc_ptr =
        has_lanes ? static_cast<const std::int32_t*>(lane_columns->data) : nullptr;
    const auto* sk_ptr = nv4 ? static_cast<const std::uint8_t*>(cache.k_scale_pages.data) : nullptr;
    const auto* sv_ptr = nv4 ? static_cast<const std::uint8_t*>(cache.v_scale_pages.data) : nullptr;
    auto* pacc_ptr     = static_cast<float*>(partial_acc.data);
    auto* pm_ptr       = static_cast<float*>(partial_m.data);
    auto* pl_ptr       = static_cast<float*>(partial_l.data);
    const std::int32_t table_stride = cache.block_tables.ne[0];

    const auto* gate_ptr =
        gate == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(gate->data);
    auto* out_ptr = static_cast<__nv_bfloat16*>(out.data);

    const auto launch_partial = [&]<typename CacheInput, bool Nvfp4Flag, bool TreeFlag,
                                    bool DirectFlag>(CacheInput in) {
        const auto kernel =
            gqa_attention_d128_g16_w16_partial_kernel<CacheInput, Nvfp4Flag, TreeFlag, DirectFlag>;
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(512), static_cast<std::size_t>(kSmem), stream},
            kernel, q_ptr, in, p_ptr, ck_ptr, cv_ptr, bt_ptr, vc_ptr, tr_ptr, table_stride,
            width, full_width, column_begin, logical_capacity, envelope.sliding_window, scale,
            DirectFlag ? nullptr : pacc_ptr, DirectFlag ? nullptr : pm_ptr,
            DirectFlag ? nullptr : pl_ptr, selection, lc_ptr, sk_ptr, sv_ptr,
            DirectFlag ? out_ptr : nullptr, DirectFlag ? gate_ptr : nullptr));
    };

    const auto dispatch_flags = [&]<typename CacheInput, bool Nvfp4Flag>(CacheInput in) {
        if (use_direct_write) {
            if (tree_mode && !has_lanes) {
                launch_partial.template operator()<CacheInput, Nvfp4Flag, true, true>(in);
            } else {
                launch_partial.template operator()<CacheInput, Nvfp4Flag, false, true>(in);
            }
        } else if (tree_mode && !has_lanes) {
            launch_partial.template operator()<CacheInput, Nvfp4Flag, true, false>(in);
        } else {
            launch_partial.template operator()<CacheInput, Nvfp4Flag, false, false>(in);
        }
    };

    if (nv4) {
        dispatch_flags.template operator()<GqaCachedInput, true>(GqaCachedInput{});
    } else if (writes) {
        dispatch_flags.template operator()<GqaAppendInput, false>(GqaAppendInput{
            static_cast<const __nv_bfloat16*>(k_new->data),
            static_cast<const __nv_bfloat16*>(v_new->data),
        });
    } else {
        dispatch_flags.template operator()<GqaCachedInput, false>(GqaCachedInput{});
    }
    CUDA_CHECK(cudaGetLastError());
    if (use_direct_write) {
        if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
        return true;
    }

    const auto launch_reduce = [&]<bool MultiBatch, bool MaskedFlag, bool OffsetFlag,
                                   bool LaneFlag>() {
        if (splits <= 32) {
            const dim3 reduce_grid(Gqa128_32q2::QHeads, 1, width * batch_size);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {reduce_grid, dim3(32), 0, stream},
                gqa_attention_small_t_reduce_128_w32_kernel<Gqa128_32q2, MultiBatch, MaskedFlag,
                                                            OffsetFlag, LaneFlag, true>,
                pacc_ptr, pm_ptr, pl_ptr, p_ptr, vc_ptr, width, full_width, column_begin,
                batch_size, splits, envelope.sliding_window, out_ptr, lc_ptr, gate_ptr, tree_mode,
                selection.tree_shared_root));
            return;
        }
        const auto launch_chunk = [&]<int DChunk>() {
            const dim3 reduce_grid(Gqa128_32q2::QHeads, div_up(Gqa128_32q2::HeadDim, DChunk),
                                   width * batch_size);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {reduce_grid, dim3(256), 0, stream},
                gqa_attention_small_t_reduce_output_kernel<Gqa128_32q2, DChunk, false, MultiBatch,
                                                           MaskedFlag, OffsetFlag, LaneFlag, true>,
                pacc_ptr, pm_ptr, pl_ptr, p_ptr, vc_ptr, width, full_width, column_begin,
                batch_size, splits, envelope.sliding_window, out_ptr, lc_ptr, gate_ptr, tree_mode,
                selection.tree_shared_root));
        };
        if (!writes && width * batch_size >= 64) {
            launch_chunk.template operator()<128>();
        } else {
            launch_chunk.template operator()<64>();
        }
    };

    if (has_lanes) {
        launch_reduce.template operator()<true, true, false, true>();
    } else if (batch_size == 1) {
        if (masked) {
            if (column_begin == 0) {
                launch_reduce.template operator()<false, true, false, false>();
            } else {
                launch_reduce.template operator()<false, true, true, false>();
            }
        } else if (column_begin == 0) {
            launch_reduce.template operator()<false, false, false, false>();
        } else {
            launch_reduce.template operator()<false, false, true, false>();
        }
    } else if (masked) {
        if (column_begin == 0) {
            launch_reduce.template operator()<true, true, false, false>();
        } else {
            launch_reduce.template operator()<true, true, true, false>();
        }
    } else if (column_begin == 0) {
        launch_reduce.template operator()<true, false, false, false>();
    } else {
        launch_reduce.template operator()<true, false, true, false>();
    }
    CUDA_CHECK(cudaGetLastError());
    if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
    return true;
}

bool gqa_d128_g16_w24_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_GQA_D128_G16_W24");
        if (raw != nullptr && std::string_view(raw) == "0") { return false; }
        return gqa_nvfp4_uniform_splits_enabled();
    }();
    return enabled;
}

// Empirical RTX 5090 sweep for W24 (4 concurrent 12-warp CTAs/split): SplitKV + w32 warp reducer
// beats DirectWrite even at 64..512 keys (20.5-22.5 us vs 26.6-71.7 us). Default 0 keeps SplitKV
// active across all lengths; override via LUMENFOLD_GQA_W24_DIRECT_MAX_KEYS for A/B sweeps.
std::int32_t gqa_w24_direct_max_keys() noexcept {
    static const std::int32_t limit = [] {
        const char* raw = std::getenv("LUMENFOLD_GQA_W24_DIRECT_MAX_KEYS");
        if (raw == nullptr || *raw == '\0') { return std::int32_t{0}; }
        char* end        = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0' || value <= 0) { return std::int32_t{0}; }
        return static_cast<std::int32_t>(std::min<long>(value, 4096L));
    }();
    return limit;
}

std::int32_t gqa_d128_g16_w24_split_capacity(std::int32_t width, DType cache_dtype,
                                             GqaExecutionEnvelope envelope) noexcept {
    const auto span = envelope.sliding_window > 0
                          ? std::min(envelope.max_visible_keys,
                                     static_cast<std::uint32_t>(envelope.sliding_window + width -
                                                                1 + 127))
                          : envelope.max_visible_keys;
    const std::int32_t span_pages =
        std::max<std::int32_t>(1, div_up(static_cast<std::int32_t>(span), kPagedKVPageSize));
    if (cache_dtype == DType::FP8_E4M3FN && envelope.sliding_window > 0) {
        // SWA FP8: up to 32 splits -> <= 128 CTAs (1 wave on 5090) + zero-barrier w32 reducer.
        return std::min<std::int32_t>(span_pages, 32);
    }
    // Global NVFP4 / unbounded FP8: 4 CTAs/split -> floor(SMs / 4) fits cleanly in 1 single SM wave
    // (42 splits = 168 CTAs on 170-SM RTX 5090, avoiding a 2nd tail wave and halving partial_acc).
    const std::int32_t sm_cap =
        std::max<std::int32_t>(1, current_device_sm_count(170) / (Gqa128_32q2::KVHeads * 2));
    return std::min<std::int32_t>(span_pages, sm_cap);
}

bool try_gqa_d128_g16_w24_launch(
    const Tensor& q, const Tensor* k_new, const Tensor* v_new, const Tensor& pos,
    const Tensor* valid_columns, const Tensor* table_rows, const Tensor* lane_columns,
    float scale, PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t width,
    std::int32_t batch_size, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    Tensor& out, cudaStream_t stream, GqaBlockMask selection,
    const Tensor* gate, bool* gate_fused) {
    if (!gqa_d128_g16_w24_enabled() || q.ne[0] != 128 || q.ne[1] != 32 || cache.num_kv_heads != 2 ||
        width < 17 || width > 24 || batch_size <= 0 || selection.words != nullptr) {
        return false;
    }
    const bool fp8 = cache.dtype == DType::FP8_E4M3FN;
    const bool nv4 = cache.dtype == DType::NVFP4;
    if (!fp8 && !nv4) { return false; }
    const bool writes = k_new != nullptr && v_new != nullptr;
    if (writes && nv4) { return false; }
    const bool has_lanes = lane_columns != nullptr && lane_columns->data != nullptr;
    const bool masked    = valid_columns != nullptr && valid_columns->data != nullptr;
    const bool tree_mode = selection.has_tree_mask();
    if (has_lanes && (writes || batch_size < 2 || column_begin != 0 || !masked || tree_mode)) {
        return false;
    }

    const auto logical_capacity = static_cast<std::int32_t>(envelope.max_visible_keys);
    std::int32_t splits         = gqa_d128_g16_w24_split_capacity(width, cache.dtype, envelope);
    if (batch_size > 1 && !batch_invariant()) {
        // W24 launches 2 row-CTAs per KV head (4 CTAs per split-batch), 1 CTA/SM.
        const std::int32_t target_waves = gqa_attn_batch_waves();
        const std::int32_t target_ctas  = target_waves * current_device_sm_count(170);
        const std::int32_t per_split    = Gqa128_32q2::KVHeads * 2 * batch_size;
        const std::int32_t wanted       = per_split > 0 ? div_up(target_ctas, per_split) : splits;
        const std::int32_t clamped      = wanted < 1 ? 1 : wanted;
        splits                          = splits < clamped ? splits : clamped;
    }
    if (splits <= 0) { return false; }

    const std::int32_t direct_max_keys = gqa_w24_direct_max_keys();
    const std::uint32_t eff_span       = envelope.sliding_window > 0
                                             ? std::min(envelope.max_visible_keys,
                                                        static_cast<std::uint32_t>(
                                                            envelope.sliding_window + width - 1 + 127))
                                             : envelope.max_visible_keys;
    const bool use_direct_write =
        direct_max_keys > 0 &&
        (eff_span <= static_cast<std::uint32_t>(direct_max_keys) || splits == 1);
    if (use_direct_write) { splits = 1; }

    constexpr int kSmem = GqaSmallTTcResidentSmem<Gqa128_32q2, 12>::kBytes;
    const dim3 grid(Gqa128_32q2::KVHeads * 2, static_cast<unsigned>(splits),
                    static_cast<unsigned>(batch_size));
    const auto* q_ptr  = static_cast<const __nv_bfloat16*>(q.data);
    const auto* p_ptr  = static_cast<const std::int32_t*>(pos.data);
    auto* ck_ptr       = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* cv_ptr       = static_cast<std::uint8_t*>(cache.v_pages.data);
    const auto* bt_ptr = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto* vc_ptr = masked ? static_cast<const std::int32_t*>(valid_columns->data) : nullptr;
    const auto* tr_ptr =
        (table_rows != nullptr && table_rows->data != nullptr)
            ? static_cast<const std::int32_t*>(table_rows->data)
            : nullptr;
    const auto* lc_ptr =
        has_lanes ? static_cast<const std::int32_t*>(lane_columns->data) : nullptr;
    const auto* sk_ptr = nv4 ? static_cast<const std::uint8_t*>(cache.k_scale_pages.data) : nullptr;
    const auto* sv_ptr = nv4 ? static_cast<const std::uint8_t*>(cache.v_scale_pages.data) : nullptr;
    auto* pacc_ptr     = static_cast<float*>(partial_acc.data);
    auto* pm_ptr       = static_cast<float*>(partial_m.data);
    auto* pl_ptr       = static_cast<float*>(partial_l.data);
    const std::int32_t table_stride = cache.block_tables.ne[0];

    const auto* gate_ptr =
        gate == nullptr ? nullptr : static_cast<const __nv_bfloat16*>(gate->data);
    auto* out_ptr = static_cast<__nv_bfloat16*>(out.data);

    const auto launch_partial = [&]<typename CacheInput, bool Nvfp4Flag, bool TreeFlag,
                                    bool DirectFlag>(CacheInput in) {
        const auto kernel =
            gqa_attention_d128_g16_w24_partial_kernel<CacheInput, Nvfp4Flag, TreeFlag, DirectFlag>;
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
        CUDA_CHECK(::sinfer::ops::set_func_attribute_per_device(
            kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(384), static_cast<std::size_t>(kSmem), stream},
            kernel, q_ptr, in, p_ptr, ck_ptr, cv_ptr, bt_ptr, vc_ptr, tr_ptr, table_stride,
            width, full_width, column_begin, logical_capacity, envelope.sliding_window, scale,
            DirectFlag ? nullptr : pacc_ptr, DirectFlag ? nullptr : pm_ptr,
            DirectFlag ? nullptr : pl_ptr, selection, lc_ptr, sk_ptr, sv_ptr,
            DirectFlag ? out_ptr : nullptr, DirectFlag ? gate_ptr : nullptr));
    };

    const auto dispatch_flags = [&]<typename CacheInput, bool Nvfp4Flag>(CacheInput in) {
        if (use_direct_write) {
            if (tree_mode && !has_lanes) {
                launch_partial.template operator()<CacheInput, Nvfp4Flag, true, true>(in);
            } else {
                launch_partial.template operator()<CacheInput, Nvfp4Flag, false, true>(in);
            }
        } else if (tree_mode && !has_lanes) {
            launch_partial.template operator()<CacheInput, Nvfp4Flag, true, false>(in);
        } else {
            launch_partial.template operator()<CacheInput, Nvfp4Flag, false, false>(in);
        }
    };

    if (nv4) {
        dispatch_flags.template operator()<GqaCachedInput, true>(GqaCachedInput{});
    } else if (writes) {
        dispatch_flags.template operator()<GqaAppendInput, false>(GqaAppendInput{
            static_cast<const __nv_bfloat16*>(k_new->data),
            static_cast<const __nv_bfloat16*>(v_new->data),
        });
    } else {
        dispatch_flags.template operator()<GqaCachedInput, false>(GqaCachedInput{});
    }
    CUDA_CHECK(cudaGetLastError());
    if (use_direct_write) {
        if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
        return true;
    }

    const auto launch_reduce = [&]<bool MultiBatch, bool MaskedFlag, bool OffsetFlag,
                                   bool LaneFlag>() {
        if (splits <= 32) {
            const dim3 reduce_grid(Gqa128_32q2::QHeads, 1, width * batch_size);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {reduce_grid, dim3(32), 0, stream},
                gqa_attention_small_t_reduce_128_w32_kernel<Gqa128_32q2, MultiBatch, MaskedFlag,
                                                            OffsetFlag, LaneFlag, true>,
                pacc_ptr, pm_ptr, pl_ptr, p_ptr, vc_ptr, width, full_width, column_begin,
                batch_size, splits, envelope.sliding_window, out_ptr, lc_ptr, gate_ptr, tree_mode,
                selection.tree_shared_root));
            return;
        }
        const auto launch_chunk = [&]<int DChunk>() {
            const dim3 reduce_grid(Gqa128_32q2::QHeads, div_up(Gqa128_32q2::HeadDim, DChunk),
                                   width * batch_size);
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {reduce_grid, dim3(256), 0, stream},
                gqa_attention_small_t_reduce_output_kernel<Gqa128_32q2, DChunk, false, MultiBatch,
                                                           MaskedFlag, OffsetFlag, LaneFlag, true>,
                pacc_ptr, pm_ptr, pl_ptr, p_ptr, vc_ptr, width, full_width, column_begin,
                batch_size, splits, envelope.sliding_window, out_ptr, lc_ptr, gate_ptr, tree_mode,
                selection.tree_shared_root));
        };
        if (!writes && width * batch_size >= 64) {
            launch_chunk.template operator()<128>();
        } else {
            launch_chunk.template operator()<64>();
        }
    };

    if (has_lanes) {
        launch_reduce.template operator()<true, true, false, true>();
    } else if (batch_size == 1) {
        if (masked) {
            if (column_begin == 0) {
                launch_reduce.template operator()<false, true, false, false>();
            } else {
                launch_reduce.template operator()<false, true, true, false>();
            }
        } else if (column_begin == 0) {
            launch_reduce.template operator()<false, false, false, false>();
        } else {
            launch_reduce.template operator()<false, false, true, false>();
        }
    } else if (masked) {
        if (column_begin == 0) {
            launch_reduce.template operator()<true, true, false, false>();
        } else {
            launch_reduce.template operator()<true, true, true, false>();
        }
    } else if (column_begin == 0) {
        launch_reduce.template operator()<true, false, false, false>();
    } else {
        launch_reduce.template operator()<true, false, true, false>();
    }
    CUDA_CHECK(cudaGetLastError());
    if (gate_fused != nullptr && gate != nullptr) { *gate_fused = true; }
    return true;
}

template void gqa_attention_small_t_launch_for<Gqa128_32q2, GqaAppendInput>(
    const Tensor&, GqaAppendInput, const Tensor&, float, PagedKVBatchLayerView,
    const GqaSmallTInvocation&, GqaExecutionEnvelope, Tensor&, Tensor&, Tensor&, Tensor&,
    cudaStream_t);

template void gqa_attention_small_t_launch_for<Gqa128_32q2, GqaCachedInput>(
    const Tensor&, GqaCachedInput, const Tensor&, float, PagedKVBatchLayerView,
    const GqaSmallTInvocation&, GqaExecutionEnvelope, Tensor&, Tensor&, Tensor&, Tensor&,
    cudaStream_t);

} // namespace sinfer::ops::detail
