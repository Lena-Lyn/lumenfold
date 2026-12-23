#pragma once

// NVFP4 KV cache for qwen4exp full-attention K and V.
//
// One group is 16 values along the head. Codes are E2M1, two per byte, low nibble first
// (the same order as ops/linear/nvfp4/nvfp4_codec.cuh). The group scale is E4M3, amax/6,
// with no second-level tensor scale. The QSA indexer is a separate plane and is not this
// format. Gated-delta-net layers have fixed state, not a growing cache, and are not this
// format either.
//
// Host and device share this codec so a CPU test checks the bytes the kernel stores.

#include <cstdint>
#include <cstring>
#include <math.h>
#include <string_view>

#if defined(__CUDACC__)
#define SINFER_NVFP4_HD __host__ __device__
#else
#define SINFER_NVFP4_HD
#endif

namespace sinfer::ops {

inline constexpr int kNvfp4KvGroup = 16;

// qwen4exp TextConfig: 48 layers, a full-attention layer every 4. config.h static_asserts
// these two constants so the schedule cannot drift from the target.
inline constexpr int kQwen4ExpLayers                 = 48;
inline constexpr int kQwen4ExpFullAttentionInterval  = 4;

enum class KvCacheDTypeName : std::uint8_t { Invalid, Auto, Bf16, Fp8, Int8, Nvfp4 };

enum class Nvfp4KvPlane : std::uint8_t { FullAttention, Indexer, GatedDeltaNet };

[[nodiscard]] inline KvCacheDTypeName classify_kv_cache_dtype_name(std::string_view text) {
    if (text == "auto") { return KvCacheDTypeName::Auto; }
    if (text == "bf16") { return KvCacheDTypeName::Bf16; }
    if (text == "int8") { return KvCacheDTypeName::Int8; }
    if (text == "fp8" || text == "fp8_e4m3") { return KvCacheDTypeName::Fp8; }
    if (text == "nvfp4") { return KvCacheDTypeName::Nvfp4; }
    return KvCacheDTypeName::Invalid;
}

// Growing K/V exists only on full-attention layers. Indexer keys and GDN state do not.
[[nodiscard]] SINFER_NVFP4_HD constexpr bool nvfp4_kv_plane_is_nvfp4(Nvfp4KvPlane plane) noexcept {
    return plane == Nvfp4KvPlane::FullAttention;
}

[[nodiscard]] SINFER_NVFP4_HD constexpr bool qwen4exp_full_attention_layer(int layer) noexcept {
    return layer >= 0 && layer < kQwen4ExpLayers &&
           (layer + 1) % kQwen4ExpFullAttentionInterval == 0;
}

[[nodiscard]] SINFER_NVFP4_HD constexpr int qwen4exp_full_attention_layers() noexcept {
    return kQwen4ExpLayers / kQwen4ExpFullAttentionInterval;
}

[[nodiscard]] SINFER_NVFP4_HD constexpr int qwen4exp_gdn_layers() noexcept {
    return kQwen4ExpLayers - qwen4exp_full_attention_layers();
}

// Packed E2M1 bytes, and E4M3 scale bytes, for one token across `heads` KV heads.
[[nodiscard]] SINFER_NVFP4_HD constexpr std::size_t nvfp4_kv_token_code_bytes(int head_dim,
                                                                             int heads) noexcept {
    return static_cast<std::size_t>(head_dim / 2) * static_cast<std::size_t>(heads);
}

[[nodiscard]] SINFER_NVFP4_HD constexpr std::size_t nvfp4_kv_token_scale_bytes(int head_dim,
                                                                              int heads) noexcept {
    return static_cast<std::size_t>(head_dim / kNvfp4KvGroup) * static_cast<std::size_t>(heads);
}

SINFER_NVFP4_HD inline std::uint32_t nvfp4_float_bits(float value) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(value);
#else
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
#endif
}

// E4M3FN, round to nearest even, saturate to 448. NaN becomes the max finite code.
SINFER_NVFP4_HD inline std::uint8_t nvfp4_e4m3_from_float(float value) {
    const std::uint32_t bits = nvfp4_float_bits(value);
    const auto sign          = static_cast<std::uint8_t>((bits >> 24) & 0x80u);
    if ((bits & 0x7fffffffu) > 0x7f800000u) { return static_cast<std::uint8_t>(sign | 0x7eu); }
    const float magnitude = fabsf(value);
    if (magnitude == 0.0f || magnitude >= 448.0f) {
        return magnitude == 0.0f ? sign : static_cast<std::uint8_t>(sign | 0x7eu);
    }
    int exponent         = 0;
    const float fraction = frexpf(magnitude, &exponent);
    int unbiased         = exponent - 1;
    const float mant_f   = (fraction * 2.0f - 1.0f) * 8.0f;
    int mantissa         = static_cast<int>(floorf(mant_f));
    const float remainder = mant_f - static_cast<float>(mantissa);
    if (remainder > 0.5f || (remainder == 0.5f && (mantissa & 1) != 0)) { ++mantissa; }
    if (mantissa == 8) {
        mantissa = 0;
        ++unbiased;
    }
    const int exponent_field = unbiased + 7;
    if (exponent_field <= 0) {
        const float scaled = magnitude * 512.0f;
        int sub            = static_cast<int>(floorf(scaled));
        const float sub_remainder = scaled - static_cast<float>(sub);
        if (sub_remainder > 0.5f || (sub_remainder == 0.5f && (sub & 1) != 0)) { ++sub; }
        if (sub <= 0) { return sign; }
        if (sub >= 8) { return static_cast<std::uint8_t>(sign | 0x08u); }
        return static_cast<std::uint8_t>(sign | sub);
    }
    if (exponent_field > 15 || (exponent_field == 15 && mantissa >= 7)) {
        return static_cast<std::uint8_t>(sign | 0x7eu);
    }
    return static_cast<std::uint8_t>(sign | (exponent_field << 3) | mantissa);
}

SINFER_NVFP4_HD inline float nvfp4_e4m3_to_float(std::uint8_t code) {
    const int exponent_field = (code >> 3) & 0x0f;
    const int mantissa       = code & 0x07;
    float magnitude          = 0.0f;
    if ((code & 0x7fu) != 0x7fu) {
        magnitude = exponent_field == 0
                        ? static_cast<float>(mantissa) * 0x1p-9f
                        : ldexpf(1.0f + static_cast<float>(mantissa) * 0.125f, exponent_field - 7);
    }
    return (code & 0x80u) != 0 ? -magnitude : magnitude;
}

// E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}. RN-even at the midpoints, matching
// encode_nvfp4_e2m1 in nvfp4_codec.cuh. |x| > 6 saturates to 6.
SINFER_NVFP4_HD inline std::uint8_t nvfp4_e2m1_from_float(float value) {
    const std::uint8_t sign = (nvfp4_float_bits(value) >> 31) != 0 ? 0x8u : 0x0u;
    const float magnitude   = fabsf(value);
    std::uint8_t index;
    if (!(magnitude == magnitude)) {
        index = 7u;
    } else if (magnitude <= 0.25f) {
        index = 0u;
    } else if (magnitude <= 0.75f) {
        index = magnitude == 0.75f ? 2u : 1u;
    } else if (magnitude <= 1.25f) {
        index = 2u;
    } else if (magnitude <= 1.75f) {
        index = magnitude == 1.75f ? 4u : 3u;
    } else if (magnitude <= 2.5f) {
        index = 4u;
    } else if (magnitude <= 3.5f) {
        index = magnitude == 3.5f ? 6u : 5u;
    } else if (magnitude <= 5.0f) {
        index = 6u;
    } else {
        index = 7u;
    }
    return static_cast<std::uint8_t>(sign | index);
}

SINFER_NVFP4_HD inline float nvfp4_e2m1_to_float(std::uint8_t code) {
    constexpr float kMagnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float magnitude          = kMagnitudes[code & 7u];
    return (code & 8u) != 0 ? -magnitude : magnitude;
}

struct Nvfp4KvGroup {
    std::uint8_t codes[8];
    std::uint8_t scale;
};

// `values` is one group of 16 along the head. Sub-scale floor protection promotes non-zero
// groups with max_abs >= 0.25 * 2^-9 (~0.000488, covering [0.000488, 0.00586) where pure RN
// would underflow to 0x00) to min subnormal scale 0x01 (2^-9). Zero groups stay zero.
SINFER_NVFP4_HD inline Nvfp4KvGroup quantize_nvfp4_kv_group(const float values[16]) {
    float max_abs = 0.0f;
    for (int i = 0; i < 16; ++i) { max_abs = fmaxf(max_abs, fabsf(values[i])); }
    Nvfp4KvGroup result{};
    result.scale = nvfp4_e4m3_from_float(max_abs / 6.0f);
    if (result.scale == 0 && max_abs >= 0.25f * 0x1p-9f) { result.scale = 0x01u; }
    if (result.scale == 0) { return result; }
    const float decoded = nvfp4_e4m3_to_float(result.scale);
    for (int i = 0; i < 8; ++i) {
        const std::uint8_t low  = nvfp4_e2m1_from_float(values[2 * i] / decoded);
        const std::uint8_t high = nvfp4_e2m1_from_float(values[2 * i + 1] / decoded);
        result.codes[i]         = static_cast<std::uint8_t>(low | (high << 4));
    }
    return result;
}

SINFER_NVFP4_HD inline float dequantize_nvfp4_kv(std::uint8_t packed, int odd_nibble,
                                                 std::uint8_t scale) {
    const std::uint8_t nibble = odd_nibble ? static_cast<std::uint8_t>(packed >> 4)
                                           : static_cast<std::uint8_t>(packed & 0x0fu);
    return nvfp4_e2m1_to_float(nibble) * nvfp4_e4m3_to_float(scale);
}

} // namespace sinfer::ops

#undef SINFER_NVFP4_HD
