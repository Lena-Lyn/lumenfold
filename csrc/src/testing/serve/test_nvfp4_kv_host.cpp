#include "ops/kernel/nvfp4_kv.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << message << '\n';
    ++failures;
}

void expect_near(float got, float want, const std::string& message) {
    expect(std::fabs(got - want) <= 1.0e-6f, message + " got " + std::to_string(got) +
                                                 " want " + std::to_string(want));
}

} // namespace

int main() {
    using sinfer::ops::KvCacheDTypeName;
    using sinfer::ops::Nvfp4KvPlane;
    using sinfer::ops::classify_kv_cache_dtype_name;
    using sinfer::ops::dequantize_nvfp4_kv;
    using sinfer::ops::kNvfp4KvGroup;
    using sinfer::ops::kQwen4ExpFullAttentionInterval;
    using sinfer::ops::kQwen4ExpLayers;
    using sinfer::ops::nvfp4_e2m1_from_float;
    using sinfer::ops::nvfp4_e4m3_from_float;
    using sinfer::ops::nvfp4_e4m3_to_float;
    using sinfer::ops::nvfp4_kv_plane_is_nvfp4;
    using sinfer::ops::nvfp4_kv_token_code_bytes;
    using sinfer::ops::nvfp4_kv_token_scale_bytes;
    using sinfer::ops::quantize_nvfp4_kv_group;
    using sinfer::ops::qwen4exp_full_attention_layer;
    using sinfer::ops::qwen4exp_full_attention_layers;
    using sinfer::ops::qwen4exp_gdn_layers;

    expect(classify_kv_cache_dtype_name("fp8") == KvCacheDTypeName::Fp8, "fp8 spelling changed");
    expect(classify_kv_cache_dtype_name("fp8_e4m3") == KvCacheDTypeName::Fp8,
           "fp8_e4m3 spelling changed");
    expect(classify_kv_cache_dtype_name("auto") == KvCacheDTypeName::Auto, "auto spelling changed");
    expect(classify_kv_cache_dtype_name("bf16") == KvCacheDTypeName::Bf16, "bf16 spelling changed");
    expect(classify_kv_cache_dtype_name("int8") == KvCacheDTypeName::Int8, "int8 spelling changed");
    expect(classify_kv_cache_dtype_name("nvfp4") == KvCacheDTypeName::Nvfp4, "nvfp4 was not accepted");
    expect(classify_kv_cache_dtype_name("q8_0") == KvCacheDTypeName::Invalid, "q8_0 was accepted");
    expect(classify_kv_cache_dtype_name("fp8") != KvCacheDTypeName::Nvfp4,
           "fp8 and nvfp4 collapsed");

    expect(nvfp4_e4m3_from_float(0.0f) == 0x00, "e4m3 0");
    expect(nvfp4_e4m3_from_float(1.0f) == 0x38, "e4m3 1");
    expect(nvfp4_e4m3_from_float(-1.0f) == 0xB8, "e4m3 -1");
    expect(nvfp4_e4m3_from_float(0.5f) == 0x30, "e4m3 0.5");
    expect(nvfp4_e4m3_from_float(2.0f) == 0x40, "e4m3 2");
    expect(nvfp4_e4m3_from_float(6.0f) == 0x4C, "e4m3 6");
    expect(nvfp4_e4m3_from_float(448.0f) == 0x7E, "e4m3 448");
    expect(nvfp4_e4m3_from_float(1000.0f) == 0x7E, "e4m3 saturate");
    expect(nvfp4_e4m3_from_float(0x1p-9f) == 0x01, "e4m3 min subnormal");
    expect_near(nvfp4_e4m3_to_float(0x38), 1.0f, "decode e4m3 1");
    expect_near(nvfp4_e4m3_to_float(0x4C), 6.0f, "decode e4m3 6");
    expect_near(nvfp4_e4m3_to_float(0x7E), 448.0f, "decode e4m3 448");

    expect(nvfp4_e2m1_from_float(0.75f) == 0x2, "e2m1 tie 0.75 -> 1");
    expect(nvfp4_e2m1_from_float(-0.75f) == 0xA, "e2m1 negative tie");
    expect(nvfp4_e2m1_from_float(7.0f) == 0x7, "e2m1 saturates at 6");

    float on_grid[16] = {6.0f, -6.0f, 0.0f, 0.5f, -1.0f, 1.5f, 2.0f, -3.0f,
                         4.0f, 0.75f, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.0f};
    const auto packed = quantize_nvfp4_kv_group(on_grid);
    expect(packed.scale == 0x38, "amax 6 encodes scale 1");
    expect(packed.codes[0] == static_cast<std::uint8_t>(0x7 | (0xF << 4)),
           "low nibble is +6 and high nibble is -6");
    expect_near(dequantize_nvfp4_kv(packed.codes[4], 1, packed.scale), 1.0f,
                "0.75 rounds to 1 under scale 1");
    for (int i = 0; i < 8; ++i) {
        expect_near(dequantize_nvfp4_kv(packed.codes[i], 0, packed.scale),
                    sinfer::ops::nvfp4_e2m1_to_float(nvfp4_e2m1_from_float(on_grid[2 * i])),
                    "even lane " + std::to_string(i));
        expect_near(dequantize_nvfp4_kv(packed.codes[i], 1, packed.scale),
                    sinfer::ops::nvfp4_e2m1_to_float(nvfp4_e2m1_from_float(on_grid[2 * i + 1])),
                    "odd lane " + std::to_string(i));
    }

    float scaled[16] = {};
    scaled[0]        = 3.0f;
    scaled[1]        = -1.5f;
    const auto half  = quantize_nvfp4_kv_group(scaled);
    expect(half.scale == nvfp4_e4m3_from_float(0.5f), "amax 3 encodes scale 0.5");
    expect_near(dequantize_nvfp4_kv(half.codes[0], 0, half.scale), 3.0f, "3 roundtrips at scale 0.5");
    expect_near(dequantize_nvfp4_kv(half.codes[0], 1, half.scale), -1.5f,
                "-1.5 roundtrips at scale 0.5");

    float tiny[16] = {};
    const auto zero = quantize_nvfp4_kv_group(tiny);
    expect(zero.scale == 0 && zero.codes[0] == 0, "a zero group stores zeros");

    expect(kQwen4ExpLayers == 48 && kQwen4ExpFullAttentionInterval == 4, "qwen4exp schedule constants");
    expect(qwen4exp_full_attention_layers() == 12, "full-attention layer count");
    expect(qwen4exp_gdn_layers() == 36, "GDN layer count");
    int full = 0;
    int gdn  = 0;
    for (int layer = 0; layer < kQwen4ExpLayers; ++layer) {
        if (qwen4exp_full_attention_layer(layer)) {
            ++full;
        } else {
            ++gdn;
        }
    }
    expect(full == 12 && gdn == 36, "layer walk did not match 12 full-attention and 36 GDN");
    expect(qwen4exp_full_attention_layer(3) && qwen4exp_full_attention_layer(47) &&
               !qwen4exp_full_attention_layer(0) && !qwen4exp_full_attention_layer(2),
           "full-attention positions");
    expect(nvfp4_kv_plane_is_nvfp4(Nvfp4KvPlane::FullAttention), "full-attention K/V is NVFP4");
    expect(!nvfp4_kv_plane_is_nvfp4(Nvfp4KvPlane::Indexer), "indexer is not NVFP4");
    expect(!nvfp4_kv_plane_is_nvfp4(Nvfp4KvPlane::GatedDeltaNet), "GDN state is not NVFP4");
    expect(kNvfp4KvGroup == 16, "group");
    // One token, 2 KV heads, head 256: packed codes are half a byte each, scales are one E4M3
    // per 16 values. BF16 K of the same shape is 1024 bytes; this is 256 + 32.
    expect(nvfp4_kv_token_code_bytes(256, 2) == 256, "code bytes per token");
    expect(nvfp4_kv_token_scale_bytes(256, 2) == 32, "scale bytes per token");

    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return EXIT_FAILURE;
    }
    std::cout << "nvfp4 kv host test passed\n";
    return EXIT_SUCCESS;
}
