// One head geometry's small-T decode instantiations (Gqa128_32q2: Muse-Glimmer-1.5).
#include "ops/kernel/gqa_attention_decode_d128_g16_wph.cuh"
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

template void gqa_attention_small_t_launch_for<Gqa128_32q2, GqaAppendInput>(
    const Tensor&, GqaAppendInput, const Tensor&, float, PagedKVBatchLayerView,
    const GqaSmallTInvocation&, GqaExecutionEnvelope, Tensor&, Tensor&, Tensor&, Tensor&,
    cudaStream_t);

template void gqa_attention_small_t_launch_for<Gqa128_32q2, GqaCachedInput>(
    const Tensor&, GqaCachedInput, const Tensor&, float, PagedKVBatchLayerView,
    const GqaSmallTInvocation&, GqaExecutionEnvelope, Tensor&, Tensor&, Tensor&, Tensor&,
    cudaStream_t);

} // namespace sinfer::ops::detail
