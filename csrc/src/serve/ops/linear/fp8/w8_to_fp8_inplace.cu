#include "ops/linear/fp8/w8_to_fp8_inplace.h"

#include "core/device.h"
#include "ops/common/warp.cuh"
#include "ops/linear/w8/w8_rowsplit_storage.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

constexpr std::size_t align_up_256(std::size_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

__device__ __forceinline__ std::uint16_t bf16_to_u16(__nv_bfloat16 value) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

__global__ void __launch_bounds__(256) w8_to_fp8_quantize_rows_kernel(
    std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ w8_scales,
    std::uint16_t* __restrict__ fp8_scales_tmp, std::int32_t chunk_rows, std::int32_t k) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 8 + warp;
    if (row >= chunk_rows) { return; }

    const std::int32_t scale_groups = k >> 5;
    auto* codes_u32 = reinterpret_cast<std::uint32_t*>(
        codes + static_cast<std::int64_t>(row) * k);
    const std::uint16_t* scales_row =
        w8_scales + static_cast<std::int64_t>(row) * scale_groups;

    float local_max = 0.0F;
    for (std::int32_t k128 = 0; k128 < k; k128 += 128) {
        const std::uint32_t packed = codes_u32[(k128 >> 2) + lane];
        const float gscale =
            __half2float(__ushort_as_half(scales_row[(k128 >> 5) + (lane >> 3)]));
        const float w0 = w8_a16_weight(static_cast<std::int8_t>(packed & 0xffU), gscale);
        const float w1 = w8_a16_weight(static_cast<std::int8_t>((packed >> 8) & 0xffU), gscale);
        const float w2 = w8_a16_weight(static_cast<std::int8_t>((packed >> 16) & 0xffU), gscale);
        const float w3 = w8_a16_weight(static_cast<std::int8_t>((packed >> 24) & 0xffU), gscale);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(w0), fabsf(w1)),
                                           fmaxf(fabsf(w2), fabsf(w3))));
    }

    const float row_max = warp_max(local_max);
    const __nv_bfloat16 row_scale_bf16 =
        __float2bfloat16_rn(row_max > 0.0F ? row_max / 448.0F : 0.0F);
    const float row_scale = __bfloat162float(row_scale_bf16);
    const float inv_scale = row_scale > 0.0F ? 1.0F / row_scale : 0.0F;
    if (lane == 0) { fp8_scales_tmp[row] = bf16_to_u16(row_scale_bf16); }

    for (std::int32_t k128 = 0; k128 < k; k128 += 128) {
        const std::uint32_t packed = codes_u32[(k128 >> 2) + lane];
        const float gscale =
            __half2float(__ushort_as_half(scales_row[(k128 >> 5) + (lane >> 3)]));
        const float w0 = w8_a16_weight(static_cast<std::int8_t>(packed & 0xffU), gscale);
        const float w1 = w8_a16_weight(static_cast<std::int8_t>((packed >> 8) & 0xffU), gscale);
        const float w2 = w8_a16_weight(static_cast<std::int8_t>((packed >> 16) & 0xffU), gscale);
        const float w3 = w8_a16_weight(static_cast<std::int8_t>((packed >> 24) & 0xffU), gscale);
        const std::uint16_t fp0 = __nv_cvt_float2_to_fp8x2(
            make_float2(w0 * inv_scale, w1 * inv_scale), __NV_SATFINITE, __NV_E4M3);
        const std::uint16_t fp1 = __nv_cvt_float2_to_fp8x2(
            make_float2(w2 * inv_scale, w3 * inv_scale), __NV_SATFINITE, __NV_E4M3);
        codes_u32[(k128 >> 2) + lane] =
            static_cast<std::uint32_t>(fp0) | (static_cast<std::uint32_t>(fp1) << 16);
    }
}

__global__ void __launch_bounds__(256) w8_to_fp8_commit_scales_kernel(
    const std::uint16_t* __restrict__ src_scales, std::uint16_t* __restrict__ dst_scales,
    std::int32_t chunk_rows) {
    const std::int32_t idx =
        static_cast<std::int32_t>(blockIdx.x) * 256 + static_cast<std::int32_t>(threadIdx.x);
    if (idx < chunk_rows) { dst_scales[idx] = src_scales[idx]; }
}

bool valid_pointer_alignment(const void* ptr, std::size_t alignment) noexcept {
    return ptr != nullptr && (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1)) == 0;
}

} // namespace

bool inplace_fp8_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_QWEN4_INPLACE_FP8");
        return raw != nullptr && *raw != '\0' && std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

bool can_convert_w8_to_fp8_inplace(const Weight& weight) noexcept {
    if (weight.qtype != QType::W8G32_F16S || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 32 || weight.group != 32 ||
        weight.ndim != 2 || weight.n <= 0 || weight.k <= 0 || (weight.k % 128) != 0 ||
        weight.shape[0] != weight.n || weight.shape[1] != weight.k ||
        weight.padded_shape[0] != weight.n || weight.padded_shape[1] != weight.k ||
        weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        weight.segment_count != 0 || !valid_pointer_alignment(weight.qdata, 16) ||
        !valid_pointer_alignment(weight.scales, 16) || weight.payload == nullptr) {
        return false;
    }
    const auto* payload = static_cast<const std::byte*>(weight.payload);
    if (weight.qdata != payload) { return false; }
    const std::size_t code_bytes   = static_cast<std::size_t>(weight.n) * weight.k;
    const std::size_t scale_offset = align_up_256(code_bytes);
    const std::size_t scale_bytes =
        static_cast<std::size_t>(weight.n) * static_cast<std::size_t>(weight.k / 32) * 2ULL;
    return weight.scales == payload + scale_offset &&
           weight.payload_bytes >= scale_offset + scale_bytes;
}

W8ToFp8InplaceConverter::~W8ToFp8InplaceConverter() noexcept { release(); }

void W8ToFp8InplaceConverter::release() noexcept {
    if (row_scales_tmp_ != nullptr) {
        (void)cudaFree(row_scales_tmp_);
        row_scales_tmp_ = nullptr;
    }
    capacity_rows_ = 0;
}

void W8ToFp8InplaceConverter::reserve(std::int32_t max_rows, cudaStream_t stream) {
    const std::int32_t target_rows = std::min(max_rows, kMaxChunkRows);
    if (target_rows <= capacity_rows_) { return; }
    if (row_scales_tmp_ != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(row_scales_tmp_));
        row_scales_tmp_ = nullptr;
        capacity_rows_  = 0;
    }
    std::uint16_t* next = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&next),
                          static_cast<std::size_t>(target_rows) * sizeof(std::uint16_t)));
    row_scales_tmp_ = next;
    capacity_rows_  = target_rows;
}

void W8ToFp8InplaceConverter::convert(Weight& weight, cudaStream_t stream) {
    if (weight.qtype == QType::FP8_E4M3FN_ROW_BF16S) { return; }
    if (!can_convert_w8_to_fp8_inplace(weight)) {
        throw std::invalid_argument(
            "w8_to_fp8_inplace: weight is not a contiguous RowSplit K%128==0 W8G32_F16S matrix");
    }

    const std::int32_t need_rows = std::min(weight.n, kMaxChunkRows);
    if (need_rows > capacity_rows_) { reserve(need_rows, stream); }

    auto* codes_base = static_cast<std::uint8_t*>(const_cast<void*>(weight.qdata));
    auto* scales_u16 = static_cast<std::uint16_t*>(const_cast<void*>(weight.scales));
    const std::int32_t scale_groups = weight.k >> 5;

    // For multi-chunk weights (n > 262144), each chunk writes its FP8 scales into
    // scales_u16[row0 .. row0+chunk_rows). Because k >= 128 => scale_groups >= 4, chunk c's W8
    // scales start at index c * kMaxChunkRows * scale_groups >= c * 4 * kMaxChunkRows, strictly
    // above any FP8 scales written by earlier chunks.
    for (std::int32_t row0 = 0; row0 < weight.n; row0 += kMaxChunkRows) {
        const std::int32_t chunk_rows = std::min(kMaxChunkRows, weight.n - row0);
        const dim3 quant_grid(static_cast<unsigned>((chunk_rows + 7) / 8));
        w8_to_fp8_quantize_rows_kernel<<<quant_grid, 256, 0, stream>>>(
            codes_base + static_cast<std::int64_t>(row0) * weight.k,
            scales_u16 + static_cast<std::int64_t>(row0) * scale_groups, row_scales_tmp_,
            chunk_rows, weight.k);
        CUDA_CHECK(cudaGetLastError());

        const dim3 copy_grid(static_cast<unsigned>((chunk_rows + 255) / 256));
        w8_to_fp8_commit_scales_kernel<<<copy_grid, 256, 0, stream>>>(
            row_scales_tmp_, scales_u16 + row0, chunk_rows);
        CUDA_CHECK(cudaGetLastError());
    }

    weight.qtype                    = QType::FP8_E4M3FN_ROW_BF16S;
    weight.layout                   = QuantLayout::RowScale;
    weight.scale_dtype              = DType::BF16;
    weight.group_size               = static_cast<std::uint32_t>(weight.k);
    weight.group                    = weight.k;
    weight.scale_ne[0]              = weight.n;
    weight.scale_ne[1]              = 1;
    weight.scale_ne[2]              = 1;
    weight.scale_ne[3]              = 1;
    const std::int64_t scale_stride = static_cast<std::int64_t>(weight.n) * 2;
    weight.scale_nb[0]              = 2;
    weight.scale_nb[1]              = scale_stride;
    weight.scale_nb[2]              = scale_stride;
    weight.scale_nb[3]              = scale_stride;
    weight.qhigh                    = nullptr;
    weight.high_plane_bytes         = 0;
}

void W8ToFp8InplaceConverter::finish(cudaStream_t stream) {
    if (row_scales_tmp_ != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(row_scales_tmp_));
        row_scales_tmp_ = nullptr;
    }
    capacity_rows_ = 0;
}

void convert_w8_to_fp8_inplace(Weight& weight, cudaStream_t stream) {
    if (weight.qtype == QType::FP8_E4M3FN_ROW_BF16S) { return; }
    W8ToFp8InplaceConverter converter;
    converter.convert(weight, stream);
    converter.finish(stream);
}

} // namespace sinfer::ops::detail
