#pragma once

#include <cstddef>
#include <cstdint>

namespace sinfer {

enum class DType : std::uint8_t {
    BF16       = 0,
    FP32       = 1,
    I32        = 2,
    U8         = 3,
    I64        = 4,
    I8         = 5,
    FP16       = 6,
    FP8_E4M3FN = 7,
    // Packed E2M1, two values per byte. An NVFP4 KV plane's leading extent is head_dim/2.
    NVFP4      = 8,
};

std::size_t dtype_size(DType dtype);

} // namespace sinfer
