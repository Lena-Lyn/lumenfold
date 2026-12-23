// sinfer::ops - qk_norm_rope launcher: picks the norm form and the rotation's coefficients the
// separate ops would dispatch for the same arguments (rmsnorm.cu, rope.cu), so the fused kernel
// writes their bits.
#include "ops/launcher/qk_norm_rope.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/fwht256.cuh"
#include "ops/kernel/qk_norm_rope.cuh"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace sinfer::ops::detail {
namespace {

bool aligned4(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 3) == 0; }

// Specialized HeadDim=256 fused QK RMSNorm + RoPE + query-only 256-pt FWHT in registers.
// Eliminates redundant Q FWHT recomputation across split-KV CTAs in NVFP4 decode (`W=1`).
bool qk_norm_rope_wide_grid_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_QK_NORM_ROPE_WIDE_GRID");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

template <RmsEpilogue Epilogue, QkRopeAngles Angles, int Warps = kQkNormRopeWarps>
static __global__ __launch_bounds__(Warps * 32) void qk_norm_rope_fwht256_q_kernel(
    const __nv_bfloat162* q, const __nv_bfloat162* k, const __nv_bfloat162* q_weight,
    const __nv_bfloat162* k_weight, __nv_bfloat162* q_out, __nv_bfloat162* k_out,
    const std::int32_t* positions, std::int32_t axes, std::int32_t head_dim,
    std::int32_t rotary_dim, std::int32_t active_pairs, float theta, std::int32_t height_pairs,
    std::int32_t width_pairs, std::int32_t q_heads, std::int32_t k_heads, std::int32_t tokens,
    float eps, const float2* table, RopeYarn yarn) {
    constexpr int kSlots = 4; // 256 / 2 / 32
    const int token      = static_cast<int>(blockIdx.x);
    if (token >= tokens) { return; }
    const int lane          = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int combined_head = static_cast<int>(blockIdx.y) * Warps +
                              (static_cast<int>(threadIdx.x) >> 5);
    const bool active       = combined_head < q_heads + k_heads;
    const bool is_q         = combined_head < q_heads;
    constexpr int kHalfMax  = kRopeMaxHalf;
    const int half          = rotary_dim / 2;

    __nv_bfloat162 values[kSlots];
    float2 gains[kSlots];
    __nv_bfloat162* row = nullptr;
    if (active) {
        const int head            = is_q ? combined_head : combined_head - q_heads;
        const std::int64_t offset = (static_cast<std::int64_t>(token) * (is_q ? q_heads : k_heads) + head) * 128;
        const __nv_bfloat162* in  = (is_q ? q : k) + offset;
        const __nv_bfloat162* gain = is_q ? q_weight : k_weight;
        row                        = (is_q ? q_out : k_out) + offset;
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            values[s]      = in[slot];
            gains[s]       = rmsnorm_gain2<Epilogue>(gain, slot);
        }
    }

    __shared__ float cos_cache[kHalfMax];
    __shared__ float sin_cache[kHalfMax];
    for (int pair = static_cast<int>(threadIdx.x); pair < half; pair += static_cast<int>(blockDim.x)) {
        if constexpr (Angles == QkRopeAngles::Generic) {
            generic_pair_sincos(positions, axes, tokens, token, pair, head_dim, rotary_dim,
                                active_pairs, theta, height_pairs, width_pairs, 1.0F,
                                &sin_cache[pair], &cos_cache[pair]);
        } else if constexpr (Angles == QkRopeAngles::GenericYarn) {
            generic_pair_sincos(positions, axes, tokens, token, pair, head_dim, rotary_dim,
                                active_pairs, theta, yarn.height_pairs, yarn.width_pairs, 1.0F,
                                &sin_cache[pair], &cos_cache[pair], &yarn);
        } else if constexpr (Angles == QkRopeAngles::Table) {
            const float2 cs = table[static_cast<std::int64_t>(positions[token]) * half + pair];
            cos_cache[pair] = cs.x;
            sin_cache[pair] = cs.y;
        } else if constexpr (Angles == QkRopeAngles::Text1DYarn || Angles == QkRopeAngles::TextMropeYarn) {
            fixed_sincos<Angles == QkRopeAngles::Text1DYarn ? RopeKernelMode::Text1D : RopeKernelMode::TextMrope,
                         true>(positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair], &yarn);
        } else {
            fixed_sincos<Angles == QkRopeAngles::Text1D ? RopeKernelMode::Text1D : RopeKernelMode::TextMrope>(
                positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair]);
        }
    }

    float2 normed[kSlots];
    if (active) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            const float2 xf = __bfloat1622float2(values[s]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
        sum       = warp_reduce_sum(sum);
        float inv = lane == 0 ? rsqrtf(sum * (1.0f / 256.0f) + eps) : 0.0f;
        inv       = __shfl_sync(kFullWarpMask, inv, 0);
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            const float2 xf = __bfloat1622float2(values[s]);
            normed[s]       = __bfloat1622float2(
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, gains[s].x, 0.0f),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, gains[s].y, 0.0f)));
        }
    }
    __syncthreads();
    if (!active) { return; }

    float2 rot[kSlots];
    const int quarter = rotary_dim / 4;
    if (quarter % kWarpSize == 0) {
        const int apart = quarter / kWarpSize;
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot >= 2 * quarter) {
                rot[s] = normed[s];
                continue;
            }
            const bool lower = slot < quarter;
            const int pair   = 2 * (lower ? slot : slot - quarter);
            float2 partner   = normed[0];
#pragma unroll
            for (int t = 0; t < kSlots; ++t) {
                if (t == (lower ? s + apart : s - apart)) { partner = normed[t]; }
            }
            const float2 first  = lower ? normed[s] : partner;
            const float2 second = lower ? partner : normed[s];
            const float c0 = cos_cache[pair], c1 = cos_cache[pair + 1];
            const float s0 = sin_cache[pair], s1 = sin_cache[pair + 1];
            rot[s] = lower ? make_float2(rope_rotated_first(first.x, second.x, c0, s0),
                                         rope_rotated_first(first.y, second.y, c1, s1))
                           : make_float2(rope_rotated_second(first.x, second.x, c0, s0),
                                         rope_rotated_second(first.y, second.y, c1, s1));
        }
    } else {
        float2 partner;
        partner.x = __shfl_xor_sync(kFullWarpMask, normed[0].x, quarter);
        partner.y = __shfl_xor_sync(kFullWarpMask, normed[0].y, quarter);
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            const int slot = lane + s * kWarpSize;
            if (slot >= 2 * quarter) {
                rot[s] = normed[s];
                continue;
            }
            const bool lower    = slot < quarter;
            const int pair      = 2 * (lower ? slot : slot - quarter);
            const float2 first  = lower ? normed[0] : partner;
            const float2 second = lower ? partner : normed[0];
            const float c0 = cos_cache[pair], c1 = cos_cache[pair + 1];
            const float s0 = sin_cache[pair], s1 = sin_cache[pair + 1];
            rot[s] = lower ? make_float2(rope_rotated_first(first.x, second.x, c0, s0),
                                         rope_rotated_first(first.y, second.y, c1, s1))
                           : make_float2(rope_rotated_second(first.x, second.x, c0, s0),
                                         rope_rotated_second(first.y, second.y, c1, s1));
        }
    }

    if (is_q) {
        float lo[kSlots], hi[kSlots];
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            const float2 bf = __bfloat1622float2(__floats2bfloat162_rn(rot[s].x, rot[s].y));
            const float sx  = bf.x * kFwht256NormScale;
            const float sy  = bf.y * kFwht256NormScale;
            lo[s]           = fwht256_lane_bits(sx + sy, lane, 1.0f);
            hi[s]           = fwht256_lane_bits(sx - sy, lane, 1.0f);
        }
        const auto h4 = [](float (&v)[4]) {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[1] = a1 + a3;
            v[2] = a0 - a2;
            v[3] = a1 - a3;
        };
        h4(lo);
        h4(hi);
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            row[lane + s * kWarpSize] = __floats2bfloat162_rn(lo[s], hi[s]);
        }
    } else {
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            row[lane + s * kWarpSize] = __floats2bfloat162_rn(rot[s].x, rot[s].y);
        }
    }
}

template <RmsEpilogue Epilogue, QkRopeAngles Angles>
void launch_fwht256(const QkNormRope& a, int k_heads, cudaStream_t stream) {
    const Tensor& q   = *a.q;
    const int tokens  = q.ne[2];
    const int heads   = q.ne[1] + k_heads;
    const auto bf2  = [](const Tensor* t) { return t == nullptr ? nullptr : static_cast<const __nv_bfloat162*>(t->data); };
    const auto out2 = [](Tensor* t) { return t == nullptr ? nullptr : static_cast<__nv_bfloat162*>(t->data); };
    const bool interleaved = a.sections[0] != 0;
    const int base_ctas = tokens * ((heads + kQkNormRopeWarps - 1) / kQkNormRopeWarps);
    if (qk_norm_rope_wide_grid_enabled() && base_ctas < 136) {
        const auto run_w = [&]<int W>() {
            const dim3 grid(static_cast<unsigned>(tokens),
                            static_cast<unsigned>((heads + W - 1) / W));
            qk_norm_rope_fwht256_q_kernel<Epilogue, Angles, W>
                <<<grid, W * 32, 0, stream>>>(
                    bf2(a.q), bf2(a.k), bf2(a.q_norm), bf2(a.k_norm), out2(a.q_out), out2(a.k_out),
                    static_cast<const std::int32_t*>(a.positions->data), a.positions->ne[1], q.ne[0],
                    a.rotary_dim, a.active_pairs, a.theta, interleaved ? a.sections[1] : -1,
                    interleaved ? a.sections[2] : -1, q.ne[1], k_heads, tokens, a.eps,
                    a.table == nullptr ? nullptr : static_cast<const float2*>(a.table->data),
                    a.yarn == nullptr ? RopeYarn{} : *a.yarn);
        };
        if (tokens * ((heads + 3) / 4) >= 85) {
            run_w.template operator()<4>();
        } else {
            run_w.template operator()<2>();
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>((heads + kQkNormRopeWarps - 1) / kQkNormRopeWarps));
    qk_norm_rope_fwht256_q_kernel<Epilogue, Angles, kQkNormRopeWarps>
        <<<grid, kQkNormRopeWarps * 32, 0, stream>>>(
            bf2(a.q), bf2(a.k), bf2(a.q_norm), bf2(a.k_norm), out2(a.q_out), out2(a.k_out),
            static_cast<const std::int32_t*>(a.positions->data), a.positions->ne[1], q.ne[0],
            a.rotary_dim, a.active_pairs, a.theta, interleaved ? a.sections[1] : -1,
            interleaved ? a.sections[2] : -1, q.ne[1], k_heads, tokens, a.eps,
            a.table == nullptr ? nullptr : static_cast<const float2*>(a.table->data),
            a.yarn == nullptr ? RopeYarn{} : *a.yarn);
}

template <RmsEpilogue Epilogue>
void launch_angles_fwht256(const QkNormRope& a, int k_heads, QkRopeAngles angles, cudaStream_t stream) {
    switch (angles) {
    case QkRopeAngles::Text1D: launch_fwht256<Epilogue, QkRopeAngles::Text1D>(a, k_heads, stream); break;
    case QkRopeAngles::TextMrope: launch_fwht256<Epilogue, QkRopeAngles::TextMrope>(a, k_heads, stream); break;
    case QkRopeAngles::Table: launch_fwht256<Epilogue, QkRopeAngles::Table>(a, k_heads, stream); break;
    case QkRopeAngles::Text1DYarn: launch_fwht256<Epilogue, QkRopeAngles::Text1DYarn>(a, k_heads, stream); break;
    case QkRopeAngles::TextMropeYarn: launch_fwht256<Epilogue, QkRopeAngles::TextMropeYarn>(a, k_heads, stream); break;
    case QkRopeAngles::GenericYarn: launch_fwht256<Epilogue, QkRopeAngles::GenericYarn>(a, k_heads, stream); break;
    default: launch_fwht256<Epilogue, QkRopeAngles::Generic>(a, k_heads, stream); break;
    }
}

template <RmsEpilogue Epilogue, QkNormForm Form, QkRopeAngles Angles>
void launch(const QkNormRope& a, int k_heads, cudaStream_t stream) {
    const Tensor& q   = *a.q;
    const int tokens  = q.ne[2];
    const int heads   = q.ne[1] + k_heads;
    const auto bf2  = [](const Tensor* t) { return t == nullptr ? nullptr : static_cast<const __nv_bfloat162*>(t->data); };
    const auto out2 = [](Tensor* t) { return t == nullptr ? nullptr : static_cast<__nv_bfloat162*>(t->data); };
    const bool interleaved = a.sections[0] != 0;
    const int base_ctas = tokens * ((heads + kQkNormRopeWarps - 1) / kQkNormRopeWarps);
    if (qk_norm_rope_wide_grid_enabled() && base_ctas < 136) {
        // Widen decode grid: Warps=4 (128 threads = 1-iter sincos for head_dim=256) hits 144 CTAs
        // (1 full wave on 170 SMs) at T=16, heads=34; Warps=2 widens tiny batches (T<=8).
        const auto run_w = [&]<int W>() {
            const dim3 grid(static_cast<unsigned>(tokens),
                            static_cast<unsigned>((heads + W - 1) / W));
            CUDA_CHECK(sinfer::pdl::launch_dependent(
                {grid, dim3(W * 32), 0, stream},
                qk_norm_rope_kernel<Epilogue, Form, Angles, W>,
                bf2(a.q), bf2(a.k), bf2(a.q_norm), bf2(a.k_norm), out2(a.q_out), out2(a.k_out),
                static_cast<const std::int32_t*>(a.positions->data), a.positions->ne[1], q.ne[0],
                a.rotary_dim, a.active_pairs, a.theta, interleaved ? a.sections[1] : -1,
                interleaved ? a.sections[2] : -1, q.ne[1], k_heads, tokens, a.eps,
                a.table == nullptr ? nullptr : static_cast<const float2*>(a.table->data),
                a.yarn == nullptr ? RopeYarn{} : *a.yarn));
        };
        if (tokens * ((heads + 3) / 4) >= 85) {
            run_w.template operator()<4>();
        } else {
            run_w.template operator()<2>();
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>((heads + kQkNormRopeWarps - 1) / kQkNormRopeWarps));
    CUDA_CHECK(sinfer::pdl::launch_dependent(
        {grid, dim3(kQkNormRopeWarps * 32), 0, stream},
        qk_norm_rope_kernel<Epilogue, Form, Angles, kQkNormRopeWarps>,
        bf2(a.q), bf2(a.k), bf2(a.q_norm), bf2(a.k_norm), out2(a.q_out), out2(a.k_out),
        static_cast<const std::int32_t*>(a.positions->data), a.positions->ne[1], q.ne[0],
        a.rotary_dim, a.active_pairs, a.theta, interleaved ? a.sections[1] : -1,
        interleaved ? a.sections[2] : -1, q.ne[1], k_heads, tokens, a.eps,
        a.table == nullptr ? nullptr : static_cast<const float2*>(a.table->data),
        a.yarn == nullptr ? RopeYarn{} : *a.yarn));
}

template <RmsEpilogue Epilogue, QkNormForm Form>
void launch_angles(const QkNormRope& a, int k_heads, QkRopeAngles angles, cudaStream_t stream) {
    switch (angles) {
    case QkRopeAngles::Text1D: launch<Epilogue, Form, QkRopeAngles::Text1D>(a, k_heads, stream); break;
    case QkRopeAngles::TextMrope: launch<Epilogue, Form, QkRopeAngles::TextMrope>(a, k_heads, stream); break;
    case QkRopeAngles::Table: launch<Epilogue, Form, QkRopeAngles::Table>(a, k_heads, stream); break;
    case QkRopeAngles::Text1DYarn: launch<Epilogue, Form, QkRopeAngles::Text1DYarn>(a, k_heads, stream); break;
    case QkRopeAngles::TextMropeYarn: launch<Epilogue, Form, QkRopeAngles::TextMropeYarn>(a, k_heads, stream); break;
    case QkRopeAngles::GenericYarn: launch<Epilogue, Form, QkRopeAngles::GenericYarn>(a, k_heads, stream); break;
    default: launch<Epilogue, Form, QkRopeAngles::Generic>(a, k_heads, stream); break;
    }
}

} // namespace

bool qk_norm_rope_launch(const QkNormRope& a, cudaStream_t stream) {
    const Tensor& q    = *a.q;
    const int head_dim = q.ne[0];
    const int axes     = a.positions->ne[1];
    const bool keys    = a.k != nullptr;

    // The norm: rmsnorm.cu's aligned warp-per-row kernels (D128 for a plain gain at 128, else the
    // warp kernel for 64..256 in steps of 64). Anything else runs its CTA or generic kernel.
    if (head_dim < 64 || head_dim > 256 || head_dim % 64 != 0) { return false; }
    if (!aligned4(q.data) || !aligned4(a.q_norm->data) || !aligned4(a.q_out->data)) { return false; }
    if (keys && (!aligned4(a.k->data) || !aligned4(a.k_norm->data) || !aligned4(a.k_out->data))) {
        return false;
    }

    // The rotation: a partner in the same lane or in the first register's warp.
    const int quarter = a.rotary_dim / 4;
    if (a.rotary_dim % 4 != 0 || a.rotary_dim > head_dim ||
        !(quarter % kWarpSize == 0 || (quarter < kWarpSize && (quarter & (quarter - 1)) == 0))) {
        return false;
    }
    if (axes != 1 && axes != 3) { return false; }

    // The coefficients rope.cu's dispatch would compute: its fixed Text1D / TextMrope kernels for
    // a whole rotation of the shapes they are compiled for, the generic kernel for everything else
    // (its DFlash shape included, which the generic kernel computes the fixed kernel's way).
    // rope_interleaved always runs the generic kernel. A table is what rope_from_table reads.
    QkRopeAngles angles = QkRopeAngles::Generic;
    const bool whole    = a.active_pairs == a.rotary_dim / 2;
    if (a.yarn != nullptr) {
        // rope_yarn_launch's choice: the fixed kernels for their geometries and the i % 3 sections
        // they hard-wire, the generic kernel with the same coefficients for any other.
        if (a.table != nullptr || a.sections[0] != 0 || !whole || a.rotary_dim != 64) { return false; }
        const bool fixed = head_dim == 256 && (axes == 1 || rope_yarn_cyclic(*a.yarn)) &&
                           ((q.ne[1] == 24 && a.k_heads == 4) || (q.ne[1] == 16 && a.k_heads == 2));
        angles = !fixed ? QkRopeAngles::GenericYarn
               : axes == 1 ? QkRopeAngles::Text1DYarn : QkRopeAngles::TextMropeYarn;
    } else if (a.table != nullptr) {
        angles = QkRopeAngles::Table;
    } else if (a.sections[0] == 0 && whole && a.rotary_dim == 64 && a.theta == 1.0e7F &&
               head_dim == 256 &&
               ((q.ne[1] == 24 && a.k_heads == 4) || (q.ne[1] == 16 && a.k_heads == 2))) {
        angles = axes == 1 ? QkRopeAngles::Text1D : QkRopeAngles::TextMrope;
    }

    const int k_heads = keys ? a.k_heads : 0;
    if (a.q_fwht256) {
        if (head_dim != 256) { return false; }
        if (q.ne[2] > 0) {
            if (a.unit_offset) {
                launch_angles_fwht256<RmsEpilogue::Offset>(a, k_heads, angles, stream);
            } else {
                launch_angles_fwht256<RmsEpilogue::Plain>(a, k_heads, angles, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }
    if (q.ne[2] > 0) {
        if (a.unit_offset) {
            launch_angles<RmsEpilogue::Offset, QkNormForm::Warp>(a, k_heads, angles, stream);
        } else if (head_dim == 128) {
            launch_angles<RmsEpilogue::Plain, QkNormForm::D128>(a, k_heads, angles, stream);
        } else {
            launch_angles<RmsEpilogue::Plain, QkNormForm::Warp>(a, k_heads, angles, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}


namespace {

bool aligned16_p(const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U; }

template <int KS, RmsEpilogue Epilogue, QkNormForm Form, QkRopeAngles Angles, bool HasRope>
void launch_from_partials(const QkNormRopeFromPartials& a, int k_heads, int v_rows, int gate_rows,
                          cudaStream_t stream) {
    const Tensor& q_out    = *a.q_out;
    const int head_dim     = q_out.ne[0];
    const int q_heads      = q_out.ne[1];
    const int tokens       = q_out.ne[2];
    const int total_warps  = q_heads + k_heads + ((v_rows + 127) >> 7) + ((gate_rows + 127) >> 7);
    const auto bf2         = [](const Tensor* t) {
        return t == nullptr ? nullptr : static_cast<const __nv_bfloat162*>(t->data);
    };
    const auto out2        = [](Tensor* t) {
        return t == nullptr ? nullptr : static_cast<__nv_bfloat162*>(t->data);
    };
    const auto out1        = [](Tensor* t) {
        return t == nullptr ? nullptr : static_cast<__nv_bfloat16*>(t->data);
    };
    const bool interleaved = HasRope && (a.sections[0] != 0);
    const std::int32_t* pos_ptr =
        (HasRope && a.positions != nullptr) ? static_cast<const std::int32_t*>(a.positions->data) : nullptr;
    const int axes = (HasRope && a.positions != nullptr) ? a.positions->ne[1] : 1;
    const float2* tbl_ptr =
        (HasRope && a.table != nullptr) ? static_cast<const float2*>(a.table->data) : nullptr;
    const RopeYarn yarn = (HasRope && a.yarn != nullptr) ? *a.yarn : RopeYarn{};

    const auto run_w = [&]<int W>() {
        const dim3 grid(static_cast<unsigned>(tokens),
                        static_cast<unsigned>((total_warps + W - 1) / W));
        CUDA_CHECK(sinfer::pdl::launch_dependent(
            {grid, dim3(W * 32), 0, stream},
            qk_norm_rope_from_partials_kernel<KS, Epilogue, Form, Angles, HasRope, W>,
            a.partials, a.alpha, a.total_rows, a.q_offset, a.k_offset, a.v_offset, a.gate_offset,
            bf2(a.q_norm), bf2(a.k_norm), out2(a.q_out), out2(a.k_out), out1(a.v_out),
            out1(a.gate_out), pos_ptr, axes, head_dim, a.rotary_dim, a.active_pairs, a.theta,
            interleaved ? a.sections[1] : -1, interleaved ? a.sections[2] : -1, q_heads, k_heads,
            v_rows, gate_rows, tokens, a.eps, tbl_ptr, yarn));
    };

    const int base_ctas = tokens * ((total_warps + kQkNormRopeWarps - 1) / kQkNormRopeWarps);
    if (qk_norm_rope_wide_grid_enabled() && base_ctas < 136) {
        run_w.template operator()<4>();
    } else {
        run_w.template operator()<kQkNormRopeWarps>();
    }
}

template <int KS, RmsEpilogue Epilogue, QkNormForm Form>
void launch_from_partials_angles(const QkNormRopeFromPartials& a, int k_heads, int v_rows,
                                 int gate_rows, bool has_rope, QkRopeAngles angles,
                                 cudaStream_t stream) {
    if (!has_rope) {
        launch_from_partials<KS, Epilogue, Form, QkRopeAngles::Generic, false>(
            a, k_heads, v_rows, gate_rows, stream);
        return;
    }
    if constexpr (Form == QkNormForm::D128) {
        // Text1D/TextMrope fixed tables only dispatch at head_dim == 256.
        switch (angles) {
        case QkRopeAngles::Table:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::Table, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        case QkRopeAngles::GenericYarn:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::GenericYarn, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        default:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::Generic, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        }
        return;
    } else {
        switch (angles) {
        case QkRopeAngles::Text1D:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::Text1D, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        case QkRopeAngles::TextMrope:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::TextMrope, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        case QkRopeAngles::Table:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::Table, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        case QkRopeAngles::Text1DYarn:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::Text1DYarn, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        case QkRopeAngles::TextMropeYarn:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::TextMropeYarn, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        case QkRopeAngles::GenericYarn:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::GenericYarn, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        default:
            launch_from_partials<KS, Epilogue, Form, QkRopeAngles::Generic, true>(
                a, k_heads, v_rows, gate_rows, stream);
            break;
        }
    }
}

template <int KS>
void launch_from_partials_ks(const QkNormRopeFromPartials& a, int head_dim, int k_heads, int v_rows,
                             int gate_rows, bool has_rope, QkRopeAngles angles,
                             cudaStream_t stream) {
    if (a.unit_offset) {
        launch_from_partials_angles<KS, RmsEpilogue::Offset, QkNormForm::Warp>(
            a, k_heads, v_rows, gate_rows, has_rope, angles, stream);
    } else if (head_dim == 128) {
        launch_from_partials_angles<KS, RmsEpilogue::Plain, QkNormForm::D128>(
            a, k_heads, v_rows, gate_rows, has_rope, angles, stream);
    } else {
        launch_from_partials_angles<KS, RmsEpilogue::Plain, QkNormForm::Warp>(
            a, k_heads, v_rows, gate_rows, has_rope, angles, stream);
    }
}

} // namespace

bool qk_norm_rope_from_partials_launch(const QkNormRopeFromPartials& a, cudaStream_t stream) {
    if (a.ks != 2 && a.ks != 3 && a.ks != 4 && a.ks != 6) { return false; }
    if (a.q_out == nullptr || a.q_norm == nullptr) { return false; }
    const Tensor& q_out = *a.q_out;
    const int head_dim  = q_out.ne[0];
    const int tokens    = q_out.ne[2];
    const bool keys     = a.k_out != nullptr;
    const bool has_v    = a.v_out != nullptr;
    const bool has_gate = a.gate_out != nullptr;

    if (head_dim < 64 || head_dim > 256 || head_dim % 64 != 0) { return false; }
    if ((a.total_rows & 3) != 0 || (a.q_offset & 3) != 0) { return false; }
    if (keys && (a.k_offset & 3) != 0) { return false; }
    if (has_v && (a.v_offset & 3) != 0) { return false; }
    if (has_gate && (a.gate_offset & 3) != 0) { return false; }
    if (tokens > 0 && !aligned16_p(a.partials)) { return false; }
    if (!aligned4(a.q_norm->data) || !aligned4(q_out.data)) { return false; }
    if (keys && (!aligned4(a.k_norm->data) || !aligned4(a.k_out->data))) { return false; }
    if (has_v && !aligned4(a.v_out->data)) { return false; }
    if (has_gate && !aligned4(a.gate_out->data)) { return false; }

    const int v_rows =
        (has_v && tokens > 0) ? static_cast<int>(a.v_out->numel() / tokens) : 0;
    const int gate_rows =
        (has_gate && tokens > 0) ? static_cast<int>(a.gate_out->numel() / tokens) : 0;
    if ((v_rows & 3) != 0 || (gate_rows & 3) != 0) { return false; }

    const bool has_rope = a.rotary_dim > 0;
    QkRopeAngles angles = QkRopeAngles::Generic;
    if (has_rope) {
        if (a.positions == nullptr) { return false; }
        const int axes    = a.positions->ne[1];
        const int quarter = a.rotary_dim / 4;
        if (a.rotary_dim % 4 != 0 || a.rotary_dim > head_dim ||
            !(quarter % kWarpSize == 0 || (quarter < kWarpSize && (quarter & (quarter - 1)) == 0))) {
            return false;
        }
        if (axes != 1 && axes != 3) { return false; }
        const bool whole = a.active_pairs == a.rotary_dim / 2;
        if (a.yarn != nullptr) {
            if (a.table != nullptr || a.sections[0] != 0 || !whole || a.rotary_dim != 64) {
                return false;
            }
            const bool fixed = head_dim == 256 && (axes == 1 || rope_yarn_cyclic(*a.yarn)) &&
                               ((q_out.ne[1] == 24 && a.k_heads == 4) ||
                                (q_out.ne[1] == 16 && a.k_heads == 2));
            angles = !fixed ? QkRopeAngles::GenericYarn
                   : axes == 1 ? QkRopeAngles::Text1DYarn
                               : QkRopeAngles::TextMropeYarn;
        } else if (a.table != nullptr) {
            angles = QkRopeAngles::Table;
        } else if (a.sections[0] == 0 && whole && a.rotary_dim == 64 && a.theta == 1.0e7F &&
                   head_dim == 256 &&
                   ((q_out.ne[1] == 24 && a.k_heads == 4) ||
                    (q_out.ne[1] == 16 && a.k_heads == 2))) {
            angles = axes == 1 ? QkRopeAngles::Text1D : QkRopeAngles::TextMrope;
        }
    }

    const int k_heads = keys ? a.k_heads : 0;
    if (tokens > 0) {
        switch (a.ks) {
        case 2:
            launch_from_partials_ks<2>(a, head_dim, k_heads, v_rows, gate_rows, has_rope, angles,
                                       stream);
            break;
        case 3:
            launch_from_partials_ks<3>(a, head_dim, k_heads, v_rows, gate_rows, has_rope, angles,
                                       stream);
            break;
        case 4:
            launch_from_partials_ks<4>(a, head_dim, k_heads, v_rows, gate_rows, has_rope, angles,
                                       stream);
            break;
        case 6:
            launch_from_partials_ks<6>(a, head_dim, k_heads, v_rows, gate_rows, has_rope, angles,
                                       stream);
            break;
        default: return false;
        }
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

} // namespace sinfer::ops::detail
