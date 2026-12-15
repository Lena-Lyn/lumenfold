#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace sinfer::ops::detail {

/// Master toggle for load-time in-place W8G32_F16S -> FP8_E4M3FN_ROW_BF16S conversion (default ON;
/// LUMENFOLD_QWEN4_INPLACE_FP8=0 disables and retains W8G32_F16S).
[[nodiscard]] bool inplace_fp8_enabled() noexcept;

/// Whether `weight` is a contiguous RowSplit W8G32_F16S weight eligible for race-free in-place
/// conversion to FP8_E4M3FN_ROW_BF16S (`k % 128 == 0`, matching payload/scale offsets).
[[nodiscard]] bool can_convert_w8_to_fp8_inplace(const Weight& weight) noexcept;

/// Reusable device scratch converter (`<= 512 KiB` bounded temp buffer) for converting weights
/// in-place without per-weight allocations or cross-thread data races.
class W8ToFp8InplaceConverter {
public:
    static constexpr std::int32_t kMaxChunkRows = 262144; // 262144 * 2 B = 512 KiB max

    W8ToFp8InplaceConverter() = default;
    ~W8ToFp8InplaceConverter() noexcept;

    W8ToFp8InplaceConverter(const W8ToFp8InplaceConverter&)            = delete;
    W8ToFp8InplaceConverter& operator=(const W8ToFp8InplaceConverter&) = delete;

    void reserve(std::int32_t max_rows, cudaStream_t stream = nullptr);
    void convert(Weight& weight, cudaStream_t stream = nullptr);
    void finish(cudaStream_t stream = nullptr);
    void release() noexcept;

private:
    std::uint16_t* row_scales_tmp_ = nullptr;
    std::int32_t capacity_rows_    = 0;
};

/// Single-weight helper for tests and one-off callers (allocates bounded `<= 512 KiB` scratch,
/// converts in-place, synchronizes stream, and frees scratch).
void convert_w8_to_fp8_inplace(Weight& weight, cudaStream_t stream = nullptr);

} // namespace sinfer::ops::detail
