#pragma once

// lumenfold vendor patch (PATCHES.md #21): derived NVFP4 prefill plane
// (native 4-bit profile).
//
// Same architecture as the FP8 plane (w8fp8_plane.h) one tier down: at
// first large-T use of a W8G32 parent the engine derives
//   fp4_codes[row, k/2]   e2m1 nibbles (low nibble = even k)
//   sf[row, k/16]         ue4m3 per-16 block scales
//   row_scales[row]       f32, rowmax / (448 * 6)
// so that w ~= e2m1(w / (row_scale * sf)) * row_scale * sf. Activations
// quantize per token the same way (token_scale = tokmax / (448 * 6),
// per-16 ue4m3, e2m1 nibbles). The GEMM runs sm_120a's
// mma.kind::mxf4nvf4.block_scale (hardware scale application, f32 in-core
// accumulation): measured 274-309 TF/s vs the FP8 folded kernel's 213-241.
//
// Quality class: NVFP4 W4A4 PTQ (the vLLM-NVFP4 checkpoint class). This is
// a PROFILE, not a default: the engine selects it only when the prefill
// quant mode is Fp4; decode always stays int8-exact W8.

#include "core/tensor.h"
#include "ops/linear/w8a8/w4fp4_cutlass_gemm.h"

#include <cstddef>
#include <cstdint>

namespace sinfer::ops::detail {

enum class PrefillQuantMode : std::uint8_t {
    Fp8,  // derived e4m3 plane (PATCHES #20)
    Fp4,  // derived NVFP4 plane (this file; default on sm_12x when plane derivation is enabled)
};

void w8_prefill_quant_set_mode(PrefillQuantMode mode) noexcept;
PrefillQuantMode w8_prefill_quant_mode() noexcept;

/// Derived payload bytes before per-subbuffer 256-byte arena padding for an [n, k] W8G32 weight.
[[nodiscard]] inline std::size_t w4fp4_plane_payload_bytes(std::int32_t n,
                                                           std::int32_t k) noexcept {
    if (n <= 0 || k <= 0 || (k % 256) != 0) { return 0; }
    const std::size_t rows          = static_cast<std::size_t>(n);
    const std::size_t cols          = static_cast<std::size_t>(k);
    const std::size_t code_bytes    = rows * (cols / 2);
    const std::size_t sf_bytes      = rows * (cols / 16);
    const std::size_t sf_atom_bytes = w4fp4_sf_atom_bytes(n, k);
    const std::size_t scale_bytes   = (rows + 1) * sizeof(float);
    return code_bytes + sf_bytes + sf_atom_bytes + scale_bytes;
}

/// Total device bytes allocated by `w4fp4_plane_for` for an [n, k] W8G32 weight.
[[nodiscard]] inline std::size_t w4fp4_plane_footprint_bytes(std::int32_t n,
                                                             std::int32_t k) noexcept {
    const std::size_t payload = w4fp4_plane_payload_bytes(n, k);
    return payload > 0 ? payload + 3 * std::size_t{256} : 0;
}

struct W4Fp4Plane {
    const std::uint8_t* codes;       // [n, k/2] e2m1 pairs
    const std::uint8_t* sf;          // [n, k/16] ue4m3 row-major (decode/kt4 path)
    const float* row_scales;         // [n] uniform tensor_scale (decode/kt4/cutlass)
    // cutlass path (PATCHES.md #25): unfolded ue4m3 block scales in the Sm1xx
    // SF atom layout (matching `sf`), paired with `tensor_scale` via alpha_ptr.
    const std::uint8_t* sf_atom;
};

// Looks up device-resident tensor_scale pointer for any code slice belonging to
// a derived W4Fp4Plane (`w_codes` inside [entry.codes, entry.codes + code_bytes)).
[[nodiscard]] const float* w4fp4_tensor_scale_for_codes(const std::uint8_t* w_codes) noexcept;

// Derive-on-first-use registry, mirroring w8fp8_plane_for (enabled flag is
// shared via w8fp8_plane_set_enabled; the mode above picks the plane).
std::size_t w4fp4_plane_bytes() noexcept;

W4Fp4Plane w4fp4_plane_for(const Weight& weight, cudaStream_t stream);

struct W4Fp4QuantizedActivations {
    const std::uint8_t* codes;  // [tokens, hidden/2]
    const std::uint8_t* sf;     // [tokens, hidden/16]
    const float* scales;        // [tokens]
};

// Workspace: hidden/2 codes + hidden/16 sf + one f32 per token, 16B-aligned
// sections. Always <= w8a8_act_quant_bytes(hidden, tokens), so A8-sized
// workspaces are reused as-is.
W4Fp4QuantizedActivations w4fp4_act_quant(const Tensor& x, void* workspace, cudaStream_t stream);

// cutlass-path activation quantization: e2m1 codes plus ATOM-layout ue4m3
// scales with the per-token scale folded in. Workspace layout:
// align16(tokens * hidden/2) codes followed by the padded atom SF plane.
struct W4Fp4AtomActivations {
    const std::uint8_t* codes;    // [tokens, hidden/2]
    const std::uint8_t* sf_atom;  // padded Sm1xx atom layout
};

W4Fp4AtomActivations w4fp4_act_quant_atom(const Tensor& x, void* workspace, cudaStream_t stream);

// Device-resident 1.0f for the cutlass alpha pointer.
const float* w4fp4_alpha_one();

// Non-allocating lookup of the device-resident 1.0f for stream-capture paths;
// returns nullptr if not yet populated.
[[nodiscard]] const float* w4fp4_alpha_one_cached() noexcept;

// Workspace bytes for the cutlass prefill path of one call: activation codes
// + atom SF (+ the [tokens, parent_rows] BF16 staging buffer for families
// whose outputs are split/paired after the GEMM).
[[nodiscard]] std::size_t w4fp4_cutlass_workspace_bytes(std::int32_t parent_rows,
                                                        std::int32_t input_rows,
                                                        std::int32_t max_tokens,
                                                        bool with_stage_buffer) noexcept;

} // namespace sinfer::ops::detail
