// Implements: include/sinfer/ops/argmax.h
// Match: validated contiguous BF16 or FP32 logits and I32 output.
// Algorithm assumptions: one tile uses a direct reduction; larger domains use
// zero-initialized atomic winners across route-selected row tiles.
#include "ops/launcher/argmax.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/argmax.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cstdint>
#include <cstdlib>

namespace sinfer::ops::detail {
namespace {

bool argmax_ce_zero_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_ARGMAX_CE_ZERO");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

constexpr std::int32_t kFullPhysicalRows      = 248320;
constexpr std::int32_t kFullValidRows         = 248077;
constexpr std::int32_t kShortlistRows         = 131072;
constexpr std::int32_t kSmallAggregateColumns = 8;
constexpr int kFullAggregateBlock             = 128;
constexpr int kShortlistAggregateBlock        = 256;

int tiled_block_for(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t t_count) {
    if (t_count <= kSmallAggregateColumns) { return kArgmaxBlock; }
    if (physical_rows == kFullPhysicalRows && valid_rows == kFullValidRows) {
        return kFullAggregateBlock;
    }
    if (physical_rows == kShortlistRows && valid_rows == kShortlistRows) {
        return kShortlistAggregateBlock;
    }
    return kArgmaxBlock;
}

template <typename LogitT>
void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream);

// The element type is the only difference between the BF16 and FP32 routes: both
// take the same tiles, blocks and tie order.
template <typename LogitT>
void argmax_launch_typed(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                         cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    if (t_count == 0) { return; }

    constexpr int kTileElems = kArgmaxBlock * kArgmaxItemsPerThread;
    const int tiled_blocks   = div_up(valid_rows, kTileElems);
    if (tiled_blocks < 2) {
        argmax_kernel<LogitT><<<static_cast<unsigned int>(t_count), kArgmaxBlock, 0, stream>>>(
            static_cast<const LogitT*>(logits.data), static_cast<std::int32_t*>(out.data),
            valid_rows, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    argmax_tiled_atomic_launch<LogitT>(logits, out, valid_rows,
                                       tiled_block_for(physical_rows, valid_rows, t_count), stream);
}

} // namespace

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                   cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        argmax_launch_typed<float>(logits, out, valid_rows, stream);
    } else {
        argmax_launch_typed<__nv_bfloat16>(logits, out, valid_rows, stream);
    }
}

namespace {

template <typename LogitT>
void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    const int tiled_blocks           = div_up(valid_rows, block * kArgmaxItemsPerThread);
    for_each_token_slice(t_count, 1, [&](int token_offset, int token_count) {
        const Tensor logits_slice = logits.slice(1, token_offset, token_count);
        Tensor out_slice          = out.slice(0, token_offset, token_count);
        const dim3 grid(static_cast<unsigned int>(tiled_blocks),
                        static_cast<unsigned int>(token_count));
        if (argmax_ce_zero_enabled()) {
            const unsigned int zero_blocks =
                static_cast<unsigned int>(div_up(token_count, 256));
            const unsigned int zero_threads =
                token_count < 256 ? static_cast<unsigned int>(div_up(token_count, 32) * 32) : 256U;
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {dim3(zero_blocks), dim3(zero_threads), 0, stream}, argmax_zero_out_kernel,
                static_cast<std::int32_t*>(out_slice.data), token_count));
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(static_cast<unsigned int>(block)), 0, stream},
                argmax_tiled_atomic_kernel<LogitT>,
                static_cast<const LogitT*>(logits_slice.data),
                static_cast<std::int32_t*>(out_slice.data), valid_rows, physical_rows));
        } else {
            CUDA_CHECK(cudaMemsetAsync(out_slice.data, 0,
                                       static_cast<std::size_t>(token_count) * sizeof(std::int32_t),
                                       stream));
            argmax_tiled_atomic_kernel<LogitT><<<grid, block, 0, stream>>>(
                static_cast<const LogitT*>(logits_slice.data),
                static_cast<std::int32_t*>(out_slice.data), valid_rows, physical_rows);
        }
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace
} // namespace sinfer::ops::detail
