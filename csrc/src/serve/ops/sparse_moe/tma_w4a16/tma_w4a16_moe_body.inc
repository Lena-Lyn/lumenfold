// Included per geometry namespace in `tma_w4a16_moe.cu` with `SINFER_TMA_W4A16_GEOMETRY_CONSTANTS`.

namespace {

constexpr int kW4A16SliceMax = kSparseMoeTmaW4A16SliceMax;
constexpr int kMaxExperts    = 512;
static_assert(kExperts <= kMaxExperts);
static_assert(kExperts % 32 == 0);
static_assert(kHidden % 256 == 0);
static_assert(kIntermediate % 64 == 0);
static_assert(!kHasShared || (kSharedIntermediate % 64 == 0));

// --- Router GEMV (T = 1..16) -----------------------------------------------------------------

__device__ __forceinline__ void router_gemv_t1_cta(const __nv_bfloat16* __restrict__ x,
                                                     const __nv_bfloat16* __restrict__ router,
                                                     float* __restrict__ scores,
                                                     float* __restrict__ warp_sum, int row) {
    constexpr int kWarps   = 4;
    constexpr int kThreads = kWarps * 32; // 128
    constexpr int kCols    = (kHidden + kThreads * 8 - 1) / (kThreads * 8);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto* w_row = router + static_cast<std::int64_t>(row) * kHidden;
    uint4 wv[kCols];
#pragma unroll
    for (int i = 0; i < kCols; ++i) {
        const int col = (i * kThreads + tid) * 8;
        if ((kHidden % (kThreads * 8) == 0) || (col < kHidden)) {
            wv[i] = load_vec<uint4>(w_row + col);
        }
    }

    pdl::wait_for_dependencies();

    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kCols; ++i) {
        const int col = (i * kThreads + tid) * 8;
        if ((kHidden % (kThreads * 8) == 0) || (col < kHidden)) {
            const uint4 xv = load_ldg<uint4>(x + col);
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(wp[j]);
                const float2 xf = __bfloat1622float2(xp[j]);
                acc             = fmaf(wf.x, xf.x, acc);
                acc             = fmaf(wf.y, xf.y, acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) { warp_sum[warp] = acc; }
    __syncthreads();

    if (warp == 0) {
        float total = (lane < kWarps) ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(kFullWarpMask, total, offset);
        }
        if (lane == 0) { scores[row] = total; }
    }
}

__global__ void router_gemv_t1_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ router,
                                      float* __restrict__ scores) {
    __shared__ float warp_sum[4];
    router_gemv_t1_cta(x, router, scores, warp_sum, static_cast<int>(blockIdx.x));
    pdl::trigger_dependents();
}

__device__ __forceinline__ float w8g32_dot8(std::int32_t w0, std::int32_t w1, float scale,
                                               const uint4& xv, float acc) {
    const auto* xp            = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const std::int32_t words[2] = {w0, w1};
    float chunk_sum             = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const std::int32_t word = words[i];
        const float2 f0         = __bfloat1622float2(xp[i * 2 + 0]);
        const float2 f1         = __bfloat1622float2(xp[i * 2 + 1]);
        chunk_sum = fmaf(static_cast<float>(static_cast<std::int8_t>(word)), f0.x, chunk_sum);
        chunk_sum =
            fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 8)), f0.y, chunk_sum);
        chunk_sum =
            fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 16)), f1.x, chunk_sum);
        chunk_sum =
            fmaf(static_cast<float>(static_cast<std::int8_t>(word >> 24)), f1.y, chunk_sum);
    }
    return fmaf(scale, chunk_sum, acc);
}

__global__ void router_and_shared_gu_t1_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ router_x,
    const __nv_bfloat16* __restrict__ router, const std::int8_t* __restrict__ shared_gu_codes,
    const __half* __restrict__ shared_gu_scales, float* __restrict__ scores,
    __nv_bfloat16* __restrict__ shared_activation) {
    __shared__ float warp_sum[4];
    __shared__ float warp_sum_u[4];
    const int total_work = kRouterRows + (kHasShared ? ((kSharedIntermediate + 1) / 2) : 0);
    for (int bid = static_cast<int>(blockIdx.x); bid < total_work;
         bid += static_cast<int>(gridDim.x)) {
        if (bid < kRouterRows) {
            router_gemv_t1_cta(router_x, router, scores, warp_sum, bid);
        } else if constexpr (kHasShared) {
            const int tid     = static_cast<int>(threadIdx.x); // 0..127 (2 half-CTAs x 64)
            const int warp    = tid >> 5;
            const int lane    = tid & 31;
            const int sub     = tid >> 6;
            const int sub_tid = tid & 63;
            const int row     = (bid - kRouterRows) * 2 + sub;

            constexpr int kStoredHidden       = ((kHidden + 127) / 128) * 128;
            constexpr int kStoredHiddenGroups = kStoredHidden / 32;
            constexpr int kNumU2              = kHidden / 8;
            constexpr int kIters              = (kNumU2 + 63) / 64;

            const std::int64_t g_row = row;
            const std::int64_t u_row = row + kSharedIntermediate;
            int2 gw[kIters];
            int2 uw[kIters];
            __half gs[kIters];
            __half us[kIters];
            if (row < kSharedIntermediate) {
#pragma unroll
                for (int it = 0; it < kIters; ++it) {
                    const int c = it * 64 + sub_tid;
                    if ((kNumU2 % 64 == 0) || (c < kNumU2)) {
                        gw[it] = __ldg(
                            reinterpret_cast<const int2*>(shared_gu_codes + g_row * kStoredHidden) +
                            c);
                        uw[it] = __ldg(
                            reinterpret_cast<const int2*>(shared_gu_codes + u_row * kStoredHidden) +
                            c);
                        gs[it] = __ldg(shared_gu_scales + g_row * kStoredHiddenGroups + (c >> 2));
                        us[it] = __ldg(shared_gu_scales + u_row * kStoredHiddenGroups + (c >> 2));
                    }
                }
            }

            pdl::wait_for_dependencies();

            float acc_g = 0.0f;
            float acc_u = 0.0f;
            if (row < kSharedIntermediate) {
#pragma unroll
                for (int it = 0; it < kIters; ++it) {
                    const int c = it * 64 + sub_tid;
                    if ((kNumU2 % 64 == 0) || (c < kNumU2)) {
                        const uint4 xv = load_ldg<uint4>(x + c * 8);
                        acc_g          = w8g32_dot8(gw[it].x, gw[it].y, __half2float(gs[it]), xv, acc_g);
                        acc_u          = w8g32_dot8(uw[it].x, uw[it].y, __half2float(us[it]), xv, acc_u);
                    }
                }
            }

            acc_g = warp_reduce_sum(acc_g);
            acc_u = warp_reduce_sum(acc_u);
            if (lane == 0) {
                warp_sum[warp]   = acc_g;
                warp_sum_u[warp] = acc_u;
            }
            __syncthreads();

            if ((warp & 1) == 0 && lane == 0 && row < kSharedIntermediate) {
                const int w0      = sub * 2;
                const float g_tot = warp_sum[w0] + warp_sum[w0 + 1];
                const float u_tot = warp_sum_u[w0] + warp_sum_u[w0 + 1];
                shared_activation[row] =
                    __float2bfloat16_rn(gated_clamped(g_tot, u_tot, kSwigluLimit, kActivation));
            }
        }
        __syncthreads();
    }
    if constexpr (!kHasShared) {
        (void)x;
        (void)shared_gu_codes;
        (void)shared_gu_scales;
        (void)shared_activation;
    }
    pdl::trigger_dependents();
}

__device__ __forceinline__ void convert_bf16x8_to_f16x8(const __nv_bfloat16* __restrict__ src,
                                                          __half* __restrict__ dst, int idx) {
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(src) + idx);
    const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 hv;
    auto* hp = reinterpret_cast<__half2*>(&hv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(bp[i]);
        hp[i]          = __floats2half2_rn(f.x, f.y);
    }
    *reinterpret_cast<uint4*>(dst + static_cast<std::int64_t>(idx) * 8) = hv;
}

template <int MaxT>
__global__ void router_gemv_small_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ router,
                                         float* __restrict__ scores, int tokens,
                                         const __nv_bfloat16* x_conv, __half* __restrict__ x_f16) {
    static_assert(MaxT <= 16);
    constexpr int kWarps      = 8;
    constexpr int kCols       = (kHidden + 2047) / 2048;
    constexpr int kRowsPerCta = (kRouterRows > 170) ? 2 : 1;
    __shared__ float warp_sum[kRowsPerCta][MaxT][kWarps];

    const int bid     = static_cast<int>(blockIdx.x);
    const int row0    = bid * kRowsPerCta;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const bool has_r1 = (kRowsPerCta == 2) && ((row0 + 1) < kRouterRows);

    const auto* w_row0 = router + static_cast<std::int64_t>(row0) * kHidden;
    const auto* w_row1 = has_r1 ? (w_row0 + kHidden) : w_row0;
    uint4 wv0[kCols];
    uint4 wv1[kCols];
#pragma unroll
    for (int i = 0; i < kCols; ++i) {
        const int col = i * 2048 + tid * 8;
        if ((kHidden % 2048 == 0) || (col < kHidden)) {
            wv0[i] = load_vec<uint4>(w_row0 + col);
            if (has_r1) { wv1[i] = load_vec<uint4>(w_row1 + col); }
        }
    }

    pdl::wait_for_dependencies();

    float acc0[MaxT];
    float acc1[MaxT];
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

#pragma unroll
    for (int i = 0; i < kCols; ++i) {
        const int col = i * 2048 + tid * 8;
        if ((kHidden % 2048 == 0) || (col < kHidden)) {
            const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0[i]);
            const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1[i]);
            float2 wf0[4];
            float2 wf1[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wf0[k] = __bfloat1622float2(wp0[k]);
                if (has_r1) { wf1[k] = __bfloat1622float2(wp1[k]); }
            }
#pragma unroll
            for (int tb = 0; tb < MaxT; tb += 4) {
                uint4 xv[4];
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int t = tb + dt;
                    if (t < MaxT && t < tokens) {
                        xv[dt] = load_ldg<uint4>(x + static_cast<std::int64_t>(t) * kHidden + col);
                    }
                }
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int t = tb + dt;
                    if (t < MaxT && t < tokens) {
                        const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[dt]);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 xf = __bfloat1622float2(xp[k]);
                            acc0[t]         = fmaf(wf0[k].x, xf.x, acc0[t]);
                            acc0[t]         = fmaf(wf0[k].y, xf.y, acc0[t]);
                            if (has_r1) {
                                acc1[t] = fmaf(wf1[k].x, xf.x, acc1[t]);
                                acc1[t] = fmaf(wf1[k].y, xf.y, acc1[t]);
                            }
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        if (t < tokens) {
            const float s0 = warp_reduce_sum(acc0[t]);
            const float s1 = has_r1 ? warp_reduce_sum(acc1[t]) : 0.0f;
            if (lane == 0) {
                warp_sum[0][t][warp] = s0;
                if (has_r1) { warp_sum[1][t][warp] = s1; }
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int n_out = tokens * (has_r1 ? 2 : 1);
        for (int idx = lane; idx < n_out; idx += 32) {
            const int r = has_r1 ? (idx & 1) : 0;
            const int t = has_r1 ? (idx >> 1) : idx;
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { total += warp_sum[r][t][w]; }
            scores[static_cast<std::int64_t>(t) * kRouterRows + (row0 + r)] = total;
        }
    } else if (x_conv != nullptr && x_f16 != nullptr && warp == 1) {
        const int conv_ctas =
            (static_cast<int>(gridDim.x) < 64) ? static_cast<int>(gridDim.x) : 64;
        if (bid < conv_ctas) {
            const int total_u4 = (tokens * kHidden) / 8;
            for (int idx = bid * 32 + lane; idx < total_u4; idx += conv_ctas * 32) {
                convert_bf16x8_to_f16x8(x_conv, x_f16, idx);
            }
        }
    }
    pdl::trigger_dependents();
}

// Fused T = 2..8 Router GEMV (+ optional BF16->FP16 conversion) + Shared W8G32_F16S GateUp.
// Blocks [0, kRtrCtas) run router_gemv_small; remaining blocks compute 4 shared intermediate rows
// per CTA (2 warps per row), writing activation directly to [kSharedIntermediate, tokens].
template <int MaxT>
__global__ void router_and_shared_gu_small_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ rx,
    const __nv_bfloat16* __restrict__ router, const std::int8_t* __restrict__ shared_gu_codes,
    const __half* __restrict__ shared_gu_scales, float* __restrict__ scores,
    __nv_bfloat16* __restrict__ shared_act, int tokens, const __nv_bfloat16* __restrict__ x_conv,
    __half* __restrict__ x_f16) {
    static_assert(MaxT <= 8);
    constexpr int kWarps      = 8;
    constexpr int kRtrRowsPer = (kRouterRows > 170) ? 2 : 1;
    constexpr int kRtrCtas    = (kRouterRows + kRtrRowsPer - 1) / kRtrRowsPer;

    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (bid < kRtrCtas) {
        __shared__ float warp_sum[kRtrRowsPer][MaxT][kWarps];
        constexpr int kCols = (kHidden + 2047) / 2048;
        const int row0      = bid * kRtrRowsPer;
        const bool has_r1   = (kRtrRowsPer == 2) && ((row0 + 1) < kRouterRows);
        const auto* w_row0  = router + static_cast<std::int64_t>(row0) * kHidden;
        const auto* w_row1  = has_r1 ? (w_row0 + kHidden) : w_row0;
        uint4 wv0[kCols];
        uint4 wv1[kCols];
#pragma unroll
        for (int i = 0; i < kCols; ++i) {
            const int col = i * 2048 + tid * 8;
            if ((kHidden % 2048 == 0) || (col < kHidden)) {
                wv0[i] = load_vec<uint4>(w_row0 + col);
                if (has_r1) { wv1[i] = load_vec<uint4>(w_row1 + col); }
            }
        }
        pdl::wait_for_dependencies();

        float acc0[MaxT] = {};
        float acc1[MaxT] = {};
#pragma unroll
        for (int i = 0; i < kCols; ++i) {
            const int col = i * 2048 + tid * 8;
            if ((kHidden % 2048 == 0) || (col < kHidden)) {
                const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0[i]);
                const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1[i]);
                float2 wf0[4], wf1[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    wf0[k] = __bfloat1622float2(wp0[k]);
                    if (has_r1) { wf1[k] = __bfloat1622float2(wp1[k]); }
                }
#pragma unroll
                for (int tb = 0; tb < MaxT; tb += 4) {
                    uint4 xv[4];
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int t = tb + dt;
                        if (t < MaxT && t < tokens) {
                            xv[dt] = load_ldg<uint4>(rx + static_cast<std::int64_t>(t) * kHidden + col);
                        }
                    }
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int t = tb + dt;
                        if (t < MaxT && t < tokens) {
                            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[dt]);
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float2 xf = __bfloat1622float2(xp[k]);
                                acc0[t]         = fmaf(wf0[k].x, xf.x, acc0[t]);
                                acc0[t]         = fmaf(wf0[k].y, xf.y, acc0[t]);
                                if (has_r1) {
                                    acc1[t] = fmaf(wf1[k].x, xf.x, acc1[t]);
                                    acc1[t] = fmaf(wf1[k].y, xf.y, acc1[t]);
                                }
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (t < tokens) {
                const float s0 = warp_reduce_sum(acc0[t]);
                const float s1 = has_r1 ? warp_reduce_sum(acc1[t]) : 0.0f;
                if (lane == 0) {
                    warp_sum[0][t][warp] = s0;
                    if (has_r1) { warp_sum[1][t][warp] = s1; }
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int n_out = tokens * (has_r1 ? 2 : 1);
            for (int idx = lane; idx < n_out; idx += 32) {
                const int r = has_r1 ? (idx & 1) : 0;
                const int t = has_r1 ? (idx >> 1) : idx;
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) { total += warp_sum[r][t][w]; }
                scores[static_cast<std::int64_t>(t) * kRouterRows + (row0 + r)] = total;
            }
        } else if (x_conv != nullptr && x_f16 != nullptr && warp == 1) {
            constexpr int kConvCtas = kRtrCtas < 64 ? kRtrCtas : 64;
            if (bid < kConvCtas) {
                const int total_u4 = (tokens * kHidden) / 8;
                for (int idx = bid * 32 + lane; idx < total_u4; idx += kConvCtas * 32) {
                    convert_bf16x8_to_f16x8(x_conv, x_f16, idx);
                }
            }
        }
        pdl::trigger_dependents();
        return;
    }

    if constexpr (!kHasShared) {
        (void)x;
        (void)shared_gu_codes;
        (void)shared_gu_scales;
        (void)shared_act;
        pdl::trigger_dependents();
        return;
    } else {
        const int sh_bid  = bid - kRtrCtas;
        const int local_r = warp >> 1; // 0..3 rows per CTA
        const int sub_w   = warp & 1;  // 0..1 (2 warps = 64 lanes per row)
        const int lane64  = (sub_w << 5) + lane;
        const int row     = sh_bid * 4 + local_r;
        constexpr int kStoredHidden       = ((kHidden + 127) / 128) * 128;
        constexpr int kStoredHiddenGroups = kStoredHidden / 32;
        constexpr int kNumU4              = kHidden / 16;
        constexpr int kMaxPass            = (kNumU4 + 63) / 64;
        const std::int64_t g_row          = row;
        const std::int64_t u_row          = row + kSharedIntermediate;

        int4 gw[kMaxPass];
        int4 uw[kMaxPass];
        __half gs[kMaxPass];
        __half us[kMaxPass];
        if (row < kSharedIntermediate) {
#pragma unroll
            for (int it = 0; it < kMaxPass; ++it) {
                const int c = it * 64 + lane64;
                if (c < kNumU4) {
                    gw[it] = __ldg(reinterpret_cast<const int4*>(shared_gu_codes +
                                                                 g_row * kStoredHidden) +
                                   c);
                    uw[it] = __ldg(reinterpret_cast<const int4*>(shared_gu_codes +
                                                                 u_row * kStoredHidden) +
                                   c);
                    gs[it] = __ldg(shared_gu_scales + g_row * kStoredHiddenGroups + (c >> 1));
                    us[it] = __ldg(shared_gu_scales + u_row * kStoredHiddenGroups + (c >> 1));
                }
            }
        }
        pdl::wait_for_dependencies();

        float acc_g[MaxT] = {};
        float acc_u[MaxT] = {};
        if (row < kSharedIntermediate) {
#pragma unroll
            for (int it = 0; it < kMaxPass; ++it) {
                const int c = it * 64 + lane64;
                if (c < kNumU4) {
                    const float g_sc = __half2float(gs[it]);
                    const float u_sc = __half2float(us[it]);
#pragma unroll
                    for (int t = 0; t < MaxT; ++t) {
                        if (t < tokens) {
                            const std::int64_t xb = static_cast<std::int64_t>(t) * kHidden + c * 16;
                            const uint4 x0        = __ldg(reinterpret_cast<const uint4*>(x + xb));
                            const uint4 x1        = __ldg(reinterpret_cast<const uint4*>(x + xb + 8));
                            acc_g[t] = w8g32_dot8(gw[it].x, gw[it].y, g_sc, x0, acc_g[t]);
                            acc_g[t] = w8g32_dot8(gw[it].z, gw[it].w, g_sc, x1, acc_g[t]);
                            acc_u[t] = w8g32_dot8(uw[it].x, uw[it].y, u_sc, x0, acc_u[t]);
                            acc_u[t] = w8g32_dot8(uw[it].z, uw[it].w, u_sc, x1, acc_u[t]);
                        }
                    }
                }
            }
        }

        __shared__ float sg_sum[4][2][MaxT];
        __shared__ float su_sum[4][2][MaxT];
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (t < tokens) {
                const float gs_w = warp_reduce_sum(acc_g[t]);
                const float us_w = warp_reduce_sum(acc_u[t]);
                if (lane == 0) {
                    sg_sum[local_r][sub_w][t] = gs_w;
                    su_sum[local_r][sub_w][t] = us_w;
                }
            }
        }
        __syncthreads();

        const int total_out = tokens * 4;
        if (tid < total_out) {
            const int t     = tid >> 2;
            const int r     = tid & 3;
            const int r_out = sh_bid * 4 + r;
            if (r_out < kSharedIntermediate) {
                const float g_tot = sg_sum[r][0][t] + sg_sum[r][1][t];
                const float u_tot = su_sum[r][0][t] + su_sum[r][1][t];
                shared_act[static_cast<std::int64_t>(t) * kSharedIntermediate + r_out] =
                    __float2bfloat16_rn(gated_clamped(g_tot, u_tot, kSwigluLimit, kActivation));
            }
        }
    }
    pdl::trigger_dependents();
}

// --- Router MMA (T = 17..256): BM=16, BN=16, BK=64, 4 warps (2N x 2K) -------------------------

__global__ void router_mma_kernel(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ router,
                                  float* __restrict__ scores, int tokens) {
    constexpr int kBM      = 16;
    constexpr int kBN      = 16;
    constexpr int kBK      = 64;
    constexpr int kStr     = kBK + 8; // 72 bf16 = 144B -> 0 bank conflicts
    __shared__ __align__(16) __nv_bfloat16 A_s[2][kBM][kStr];
    __shared__ __align__(16) __nv_bfloat16 B_s[2][kBN][kStr];
    __shared__ float k_reduce[kBM][kBN];

    const int m0   = static_cast<int>(blockIdx.x) * kBM;
    const int n0   = static_cast<int>(blockIdx.y) * kBN;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw   = warp & 1;  // 0..1 (columns 0..7 or 8..15)
    const int kw   = warp >> 1; // 0..1 (k0..31 or k32..63)
    const int g    = lane >> 2; // 0..7
    const int c    = lane & 3;  // 0..3

    const int load_r = tid >> 3;      // 0..15
    const int load_k = (tid & 7) * 8; // 0, 8, ..., 56

    auto issue_a = [&](int stage, int k0) {
        const bool ok_m = (m0 + load_r) < kRouterRows;
        const auto* src_a =
            ok_m ? (router + static_cast<std::int64_t>(m0 + load_r) * kHidden + k0 + load_k)
                 : router;
        cp_async_zfill<16, Cache::ca>(&A_s[stage][load_r][load_k], src_a, ok_m ? 16 : 0);
    };
    auto issue_b = [&](int stage, int k0) {
        const bool ok_n = (n0 + load_r) < tokens;
        const auto* src_b =
            ok_n ? (x + static_cast<std::int64_t>(n0 + load_r) * kHidden + k0 + load_k) : x;
        cp_async_zfill<16, Cache::ca>(&B_s[stage][load_r][load_k], src_b, ok_n ? 16 : 0);
    };

    // Prefetch stage-0 router weights while upstream kernel finishes before wait_for_dependencies().
    issue_a(0, 0);
    pdl::wait_for_dependencies();

    issue_b(0, 0);
    cp_commit();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kSteps = kHidden / kBK;

    for (int step = 0; step < kSteps; ++step) {
        const int cur = step & 1;
        if (step + 1 < kSteps) {
            issue_a(cur ^ 1, (step + 1) * kBK);
            issue_b(cur ^ 1, (step + 1) * kBK);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int k_off = kw * 32 + m * 16;
            const auto* a_lo = reinterpret_cast<const std::uint32_t*>(&A_s[cur][g][k_off + 2 * c]);
            const auto* a_hi =
                reinterpret_cast<const std::uint32_t*>(&A_s[cur][g + 8][k_off + 2 * c]);
            const auto* b_ptr =
                reinterpret_cast<const std::uint32_t*>(&B_s[cur][nw * 8 + g][k_off + 2 * c]);
            mma_bf16(acc[0], acc[1], acc[2], acc[3], a_lo[0], a_hi[0], a_lo[4], a_hi[4], b_ptr[0],
                     b_ptr[4]);
        }
        __syncthreads();
    }

    if (kw == 1) {
        k_reduce[g][nw * 8 + 2 * c]         = acc[0];
        k_reduce[g][nw * 8 + 2 * c + 1]     = acc[1];
        k_reduce[g + 8][nw * 8 + 2 * c]     = acc[2];
        k_reduce[g + 8][nw * 8 + 2 * c + 1] = acc[3];
    }
    __syncthreads();

    if (kw == 0) {
        const int r0 = m0 + g;
        const int r1 = m0 + g + 8;
        const int t0 = n0 + nw * 8 + 2 * c;
        const int t1 = t0 + 1;
        const float v00 = acc[0] + k_reduce[g][nw * 8 + 2 * c];
        const float v01 = acc[1] + k_reduce[g][nw * 8 + 2 * c + 1];
        const float v10 = acc[2] + k_reduce[g + 8][nw * 8 + 2 * c];
        const float v11 = acc[3] + k_reduce[g + 8][nw * 8 + 2 * c + 1];
        if (r0 < kRouterRows) {
            if (t0 < tokens) { scores[static_cast<std::int64_t>(t0) * kRouterRows + r0] = v00; }
            if (t1 < tokens) { scores[static_cast<std::int64_t>(t1) * kRouterRows + r0] = v01; }
        }
        if (r1 < kRouterRows) {
            if (t0 < tokens) { scores[static_cast<std::int64_t>(t0) * kRouterRows + r1] = v10; }
            if (t1 < tokens) { scores[static_cast<std::int64_t>(t1) * kRouterRows + r1] = v11; }
        }
    }
    pdl::trigger_dependents();
}

// --- Top-K Select & Parallel Expert Plan -------------------------------------------------------

template <bool FastTopK, bool LoadL2 = false>
__device__ __forceinline__ void select_top_k_dispatch(
    const float* __restrict__ scores, int* __restrict__ ids, float* __restrict__ alpha,
    float* __restrict__ shared_scale, float* __restrict__ selected_logits,
    const float* __restrict__ router_bias, float routed_scale,
    const float* __restrict__ per_expert_scale) {
    if constexpr (FastTopK) {
        sparse_moe_select_top_k_warp_fast<kExperts, kTopK, kHasShared, kGating, kSharedGated,
                                          kPerExpertScaled, LoadL2>(
            scores, ids, alpha, shared_scale, selected_logits, router_bias, routed_scale,
            per_expert_scale);
    } else {
        sparse_moe_select_top_k_warp<kExperts, kTopK, kHasShared, kGating, kSharedGated,
                                     kPerExpertScaled>(
            scores, ids, alpha, shared_scale, selected_logits, router_bias, routed_scale,
            per_expert_scale);
    }
}

template <bool FastTopK = false>
__global__ void select_t1_kernel(const float* __restrict__ scores, int* __restrict__ ids,
                                 float* __restrict__ alpha, float* __restrict__ shared_scale,
                                 const float* __restrict__ router_bias,
                                 const float* __restrict__ per_expert_scale) {
    __shared__ float selected_logits[kTopK];
    pdl::wait_for_dependencies();
    select_top_k_dispatch<FastTopK>(scores, ids, alpha, shared_scale,
                                                   selected_logits, router_bias, kRoutedScale,
                                                   per_expert_scale);
    pdl::trigger_dependents();
}

template <bool FastTopK = false>
__global__ void select_multi_kernel(const float* __restrict__ scores, int* __restrict__ ids,
                                    float* __restrict__ alpha, float* __restrict__ shared_scale,
                                    const float* __restrict__ router_bias,
                                    const float* __restrict__ per_expert_scale, int tokens) {
    __shared__ float selected_logits[8][kTopK];
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int token = static_cast<int>(blockIdx.x) * 8 + warp;
    pdl::wait_for_dependencies();
    if (token < tokens) {
        select_top_k_dispatch<FastTopK>(
            scores + static_cast<std::int64_t>(token) * kRouterRows, ids + token * kTopK,
            alpha + token * kTopK, kHasShared ? (shared_scale + token) : nullptr,
            selected_logits[warp], router_bias, kRoutedScale, per_expert_scale);
    }
    pdl::trigger_dependents();
}

template <int TT>
__device__ __forceinline__ void moe_plan_device(const int* __restrict__ ids,
                                                const int* __restrict__ slot_of_expert,
                                                int tokens, int* __restrict__ n_groups,
                                                int* __restrict__ n_tiles,
                                                int* __restrict__ group_expert,
                                                int* __restrict__ group_start,
                                                int* __restrict__ dst_slot,
                                                int* __restrict__ tok_of,
                                                int2* __restrict__ tile_meta) {
    __shared__ int count[kMaxExperts];
    __shared__ int pos[kMaxExperts];
    __shared__ int warp_c[16];
    __shared__ int warp_a[16];
    __shared__ int warp_t[16];
    __shared__ int warp_c_excl[16];
    __shared__ int warp_a_excl[16];
    __shared__ int warp_t_excl[16];

    const int tid   = static_cast<int>(threadIdx.x); // 0..511
    const int warp  = tid >> 5;                       // 0..15
    const int lane  = tid & 31;
    const int paths = tokens * kTopK;

    count[tid] = 0;
    __syncthreads();

    for (int p = tid; p < paths; p += 512) {
        const int e = ids[p];
        if (e >= 0 && e < kExperts && (slot_of_expert == nullptr || slot_of_expert[e] >= 0)) {
            atomicAdd(&count[e], 1);
        }
    }
    __syncthreads();

    const int c      = (tid < kExperts) ? count[tid] : 0;
    const int active = (c > 0) ? 1 : 0;
    const int t_cnt  = (c > 0) ? ((c + TT - 1) / TT) : 0;

    int sc_c = c;
    int sc_a = active;
    int sc_t = t_cnt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int vc = __shfl_up_sync(kFullWarpMask, sc_c, d);
        const int va = __shfl_up_sync(kFullWarpMask, sc_a, d);
        const int vt = __shfl_up_sync(kFullWarpMask, sc_t, d);
        if (lane >= d) {
            sc_c += vc;
            sc_a += va;
            sc_t += vt;
        }
    }
    if (lane == 31) {
        warp_c[warp] = sc_c;
        warp_a[warp] = sc_a;
        warp_t[warp] = sc_t;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 16) ? warp_c[lane] : 0;
        int wa = (lane < 16) ? warp_a[lane] : 0;
        int wt = (lane < 16) ? warp_t[lane] : 0;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int vc = __shfl_up_sync(kFullWarpMask, wc, d);
            const int va = __shfl_up_sync(kFullWarpMask, wa, d);
            const int vt = __shfl_up_sync(kFullWarpMask, wt, d);
            if (lane >= d && lane < 16) {
                wc += vc;
                wa += va;
                wt += vt;
            }
        }
        if (lane < 16) {
            warp_c_excl[lane] = wc - warp_c[lane];
            warp_a_excl[lane] = wa - warp_a[lane];
            warp_t_excl[lane] = wt - warp_t[lane];
            if (lane == 15) {
                *n_groups       = wa;
                *n_tiles        = wt;
                group_start[wa] = wc;
            }
        }
    }
    __syncthreads();

    const int g_idx = (sc_a - active) + warp_a_excl[warp];
    const int p_off = (sc_c - c) + warp_c_excl[warp];
    const int t_off = (sc_t - t_cnt) + warp_t_excl[warp];
    if (tid < kExperts && c > 0) {
        group_expert[g_idx] = (slot_of_expert != nullptr) ? slot_of_expert[tid] : tid;
        group_start[g_idx]  = p_off;
        pos[tid]            = p_off;
        for (int k = 0; k < t_cnt; ++k) {
            tile_meta[t_off + k] = make_int2(g_idx, p_off + k * TT);
        }
    }
    __syncthreads();

    for (int base = 0; base < paths; base += 512) {
        const int p         = base + tid;
        const bool ok       = p < paths;
        const int e         = ok ? ids[p] : -1;
        const bool resident =
            ok && e >= 0 && e < kExperts && (slot_of_expert == nullptr || slot_of_expert[e] >= 0);
        const unsigned mask = __ballot_sync(kFullWarpMask, resident);
        if (resident) {
            const unsigned eq = __match_any_sync(mask, e);
            const int leader  = __ffs(eq) - 1;
            int start         = 0;
            if (lane == leader) { start = atomicAdd(&pos[e], __popc(eq)); }
            start             = __shfl_sync(eq, start, leader);
            const int rank    = __popc(eq & ((1u << lane) - 1u));
            const int idx     = start + rank;
            dst_slot[idx]     = p;
            tok_of[idx]       = p / kTopK;
        }
    }
}

template <int TT, bool FastTopK = false>
__global__ void select_and_plan_t8_kernel(
    const float* __restrict__ scores, int* __restrict__ ids, float* __restrict__ alpha,
    float* __restrict__ shared_scale, const float* __restrict__ router_bias,
    const float* __restrict__ per_expert_scale, const int* __restrict__ slot_of_expert,
    int tokens, int* __restrict__ n_groups, int* __restrict__ n_tiles,
    int* __restrict__ group_expert, int* __restrict__ group_start, int* __restrict__ dst_slot,
    int* __restrict__ tok_of, int2* __restrict__ tile_meta,
    float* __restrict__ routed_sum_clear = nullptr, int clear_floats = 0,
    int* __restrict__ rblk_done_clear = nullptr, int clear_rblks = 0) {
    static_assert(TT >= 8);
    __shared__ float selected_logits[8][kTopK];
    __shared__ int s_ids[8][kTopK];
    __shared__ int s_count[kExperts];
    __shared__ int s_pos[kExperts];
    __shared__ std::uint32_t warp_excl[8];
    __shared__ std::uint32_t chunk_tot;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;

    for (int e = tid; e < kExperts; e += 256) { s_count[e] = 0; }
    pdl::wait_for_dependencies();

    if (warp < tokens) {
        select_top_k_dispatch<FastTopK>(
            scores + static_cast<std::int64_t>(warp) * kRouterRows, s_ids[warp],
            alpha + warp * kTopK, kHasShared ? (shared_scale + warp) : nullptr,
            selected_logits[warp], router_bias, kRoutedScale, per_expert_scale);
        if (lane < kTopK) { ids[warp * kTopK + lane] = s_ids[warp][lane]; }
    }
    __syncthreads();

    const int paths = tokens * kTopK;
    for (int p = tid; p < paths; p += 256) {
        const int t_idx = p / kTopK;
        const int s_idx = p - t_idx * kTopK;
        const int e     = s_ids[t_idx][s_idx];
        if (e >= 0 && e < kExperts &&
            (slot_of_expert == nullptr || __ldg(slot_of_expert + e) >= 0)) {
            atomicAdd(&s_count[e], 1);
        }
    }
    __syncthreads();

    // Every token picks `kTopK` distinct experts, so `c <= tokens <= TT` -> each active expert
    // fits in 1 tile (`t_cnt == active`) and `n_tiles == n_groups`.
    int base_a = 0;
    int base_c = 0;
    for (int e_base = 0; e_base < kExperts; e_base += 256) {
        const int e              = e_base + tid;
        const int c              = (e < kExperts) ? s_count[e] : 0;
        const int active         = (c > 0) ? 1 : 0;
        const std::uint32_t pack = (static_cast<std::uint32_t>(c) << 16) |
                                   static_cast<std::uint32_t>(active);
        std::uint32_t sc = pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::uint32_t v = __shfl_up_sync(kFullWarpMask, sc, d);
            if (lane >= d) { sc += v; }
        }
        if (lane == 31) { warp_excl[warp] = sc; }
        __syncthreads();

        if (warp == 0) {
            std::uint32_t wv = (lane < 8) ? warp_excl[lane] : 0u;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const std::uint32_t v = __shfl_up_sync(kFullWarpMask, wv, d);
                if (lane >= d && lane < 8) { wv += v; }
            }
            if (lane == 7) {
                if (e_base + 256 >= kExperts) {
                    const int tot_a    = base_a + static_cast<int>(wv & 0xffffu);
                    const int tot_c    = base_c + static_cast<int>(wv >> 16);
                    *n_groups          = tot_a;
                    *n_tiles           = tot_a;
                    group_start[tot_a] = tot_c;
                } else {
                    chunk_tot = wv;
                }
            }
            if (lane < 8) { warp_excl[lane] = wv - warp_excl[lane]; }
        }
        __syncthreads();

        const std::uint32_t excl_all = (sc - pack) + warp_excl[warp];
        if (e < kExperts && c > 0) {
            const int g_idx     = base_a + static_cast<int>(excl_all & 0xffffu);
            const int p_off     = base_c + static_cast<int>(excl_all >> 16);
            group_expert[g_idx] = (slot_of_expert != nullptr) ? __ldg(slot_of_expert + e) : e;
            group_start[g_idx]  = p_off;
            tile_meta[g_idx]    = make_int2(g_idx, p_off);
            s_pos[e]            = p_off;
        }
        if (e_base + 256 < kExperts) {
            const std::uint32_t ct = chunk_tot;
            base_a += static_cast<int>(ct & 0xffffu);
            base_c += static_cast<int>(ct >> 16);
            __syncthreads();
        }
    }
    __syncthreads();

    for (int base = 0; base < paths; base += 256) {
        const int p         = base + tid;
        const bool ok       = p < paths;
        const int t_idx     = ok ? (p / kTopK) : 0;
        const int s_idx     = ok ? (p - t_idx * kTopK) : 0;
        const int e         = ok ? s_ids[t_idx][s_idx] : -1;
        const bool resident = ok && e >= 0 && e < kExperts &&
                              (slot_of_expert == nullptr || __ldg(slot_of_expert + e) >= 0);
        const unsigned mask = __ballot_sync(kFullWarpMask, resident);
        if (resident) {
            const unsigned eq = __match_any_sync(mask, e);
            const int leader  = __ffs(eq) - 1;
            int start         = 0;
            if (lane == leader) { start = atomicAdd(&s_pos[e], __popc(eq)); }
            start             = __shfl_sync(eq, start, leader);
            const int rank    = __popc(eq & ((1u << lane) - 1u));
            const int idx     = start + rank;
            dst_slot[idx]     = p;
            tok_of[idx]       = t_idx;
        }
    }
    if (routed_sum_clear != nullptr) {
        auto* clear_u4      = reinterpret_cast<uint4*>(routed_sum_clear);
        const int vec_count = clear_floats / 4;
        for (int i = tid; i < vec_count; i += 256) { clear_u4[i] = make_uint4(0u, 0u, 0u, 0u); }
    }
    if (rblk_done_clear != nullptr) {
        for (int i = tid; i < clear_rblks; i += 256) { rblk_done_clear[i] = 0; }
    }
    pdl::trigger_dependents();
}

template <int TT, bool FastTopK = false>
__global__ void select_and_plan_kernel(const float* __restrict__ scores, int* __restrict__ ids,
                                       float* __restrict__ alpha, float* __restrict__ shared_scale,
                                       const float* __restrict__ router_bias,
                                       const float* __restrict__ per_expert_scale,
                                       const int* __restrict__ slot_of_expert,
                                       const __nv_bfloat16* __restrict__ x,
                                       __half* __restrict__ x_f16, int tokens,
                                       int* __restrict__ n_groups, int* __restrict__ n_tiles,
                                       int* __restrict__ group_expert,
                                       int* __restrict__ group_start, int* __restrict__ dst_slot,
                                       int* __restrict__ tok_of, int2* __restrict__ tile_meta) {
    __shared__ float selected_logits[16][kTopK];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5; // 0..15

    pdl::wait_for_dependencies();

    if (tokens <= 8) {
        if (warp < tokens) {
            select_top_k_dispatch<FastTopK>(
                scores + static_cast<std::int64_t>(warp) * kRouterRows, ids + warp * kTopK,
                alpha + warp * kTopK, kHasShared ? (shared_scale + warp) : nullptr,
                selected_logits[warp], router_bias, kRoutedScale, per_expert_scale);
        } else if (x != nullptr && x_f16 != nullptr) {
            const int c_tid    = tid - tokens * 32;
            const int c_stride = (16 - tokens) * 32;
            const int total_u4 = (tokens * kHidden) / 8;
            for (int idx = c_tid; idx < total_u4; idx += c_stride) {
                convert_bf16x8_to_f16x8(x, x_f16, idx);
            }
        }
        __syncthreads();
    } else {
        for (int token = warp; token < tokens; token += 16) {
            select_top_k_dispatch<FastTopK>(
                scores + static_cast<std::int64_t>(token) * kRouterRows, ids + token * kTopK,
                alpha + token * kTopK, kHasShared ? (shared_scale + token) : nullptr,
                selected_logits[warp], router_bias, kRoutedScale, per_expert_scale);
        }
        __syncthreads();
        if (x != nullptr && x_f16 != nullptr) {
            const int total_u4 = (tokens * kHidden) / 8;
            for (int idx = tid; idx < total_u4; idx += 512) {
                convert_bf16x8_to_f16x8(x, x_f16, idx);
            }
        }
    }

    moe_plan_device<TT>(ids, slot_of_expert, tokens, n_groups, n_tiles, group_expert, group_start,
                        dst_slot, tok_of, tile_meta);
    pdl::trigger_dependents();
}

template <int TT>
__global__ void plan_only_kernel(const int* __restrict__ ids,
                                 const int* __restrict__ slot_of_expert, int tokens,
                                 int* __restrict__ n_groups, int* __restrict__ n_tiles,
                                 int* __restrict__ group_expert, int* __restrict__ group_start,
                                 int* __restrict__ dst_slot, int* __restrict__ tok_of,
                                 int2* __restrict__ tile_meta,
                                 float* __restrict__ routed_sum_clear = nullptr,
                                 int clear_floats = 0, int* __restrict__ rblk_done_clear = nullptr,
                                 int clear_rblks = 0) {
    pdl::wait_for_dependencies();
    const int tid = static_cast<int>(threadIdx.x);
    if (routed_sum_clear != nullptr) {
        auto* clear_u4      = reinterpret_cast<uint4*>(routed_sum_clear);
        const int vec_count = clear_floats / 4;
        for (int i = tid; i < vec_count; i += static_cast<int>(blockDim.x)) {
            clear_u4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (rblk_done_clear != nullptr) {
        for (int i = tid; i < clear_rblks; i += static_cast<int>(blockDim.x)) {
            rblk_done_clear[i] = 0;
        }
    }
    moe_plan_device<TT>(ids, slot_of_expert, tokens, n_groups, n_tiles, group_expert, group_start,
                        dst_slot, tok_of, tile_meta);
    pdl::trigger_dependents();
}

// --- Ultra-Fast T = 1 Routed NVFP4 GateUp & Fused Down+Combine ---------------------------------

__device__ __forceinline__ float dot16_h2_to_f32(const std::uint32_t (&a)[4],
                                                   const std::uint32_t (&b)[4],
                                                   const uint4& xv0, const uint4& xv1) {
    const auto* w0 = reinterpret_cast<const __half2*>(a);
    const auto* w1 = reinterpret_cast<const __half2*>(b);
    const auto* x0 = reinterpret_cast<const __half2*>(&xv0);
    const auto* x1 = reinterpret_cast<const __half2*>(&xv1);
    __half2 acc    = __hmul2(w0[0], x0[0]);
    acc            = __hfma2(w0[1], x0[1], acc);
    acc            = __hfma2(w0[2], x0[2], acc);
    acc            = __hfma2(w0[3], x0[3], acc);
    acc            = __hfma2(w1[0], x1[0], acc);
    acc            = __hfma2(w1[1], x1[1], acc);
    acc            = __hfma2(w1[2], x1[2], acc);
    acc            = __hfma2(w1[3], x1[3], acc);
    const float2 s = __half22float2(acc);
    return s.x + s.y;
}

__device__ __forceinline__ float dot8_f16x2_f32(std::uint32_t d0, std::uint32_t d1,
                                                std::uint32_t d2, std::uint32_t d3,
                                                const float4& v0, const float4& v1) {
    float s         = 0.0f;
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&d2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&d3));
    s               = fmaf(f0.x, v0.x, s);
    s               = fmaf(f0.y, v0.y, s);
    s               = fmaf(f1.x, v0.z, s);
    s               = fmaf(f1.y, v0.w, s);
    s               = fmaf(f2.x, v1.x, s);
    s               = fmaf(f2.y, v1.y, s);
    s               = fmaf(f3.x, v1.z, s);
    s               = fmaf(f3.y, v1.w, s);
    return s;
}

template <bool InlineSelect, int Rows, bool FastTopK = false>
__global__ void t1_gate_up_kernel(const __nv_bfloat16* __restrict__ x, int* __restrict__ ids,
                                  const int* __restrict__ slot_of_expert,
                                  const std::uint8_t* __restrict__ codes,
                                  const std::uint8_t* __restrict__ scales,
                                  const float* __restrict__ gate_up_scale,
                                  __half* __restrict__ h_act, const float* __restrict__ scores,
                                  float* __restrict__ alpha, float* __restrict__ shared_scale,
                                  const float* __restrict__ router_bias,
                                  const float* __restrict__ per_expert_scale) {
    static_assert(Rows == 4 || Rows == 8);
    constexpr int kLanesPerRow = 128 / Rows;
    // Overflow-proof xmax-normalized half2 SMEM (x_s scaled to max(|x_s|) == 128.0f -> max |k16|
    // sum <= 12,288 << 65,504), padded to 20 half2s (80B = 5 uint4) for 0 SMEM bank conflicts,
    // with exact 16- or 32-lane row groups -> 0 idle lanes across all geometries.
    constexpr int kChunkH2Stride = 20;
    constexpr int kNumU4         = kHidden / 32;
    constexpr int kLoadIters     = (kHidden / 8 + 127) / 128;
    __shared__ __align__(16) __half2 x_s[kNumU4 * kChunkH2Stride];
    __shared__ float s_wmax[4];
    __shared__ float s_inv;
    __shared__ float s_out;
    __shared__ int s_ids[InlineSelect ? kTopK : 1];
    __shared__ float s_alpha[InlineSelect ? kTopK : 1];
    __shared__ float s_sel_logits[InlineSelect ? kTopK : 1];
    __shared__ float s_shared_scale;

    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int h_id   = tid / kLanesPerRow;
    const int h_lane = tid & (kLanesPerRow - 1);

    pdl::wait_for_dependencies();

    uint4 r_xv[kLoadIters];
    float lmax = 0.0f;
#pragma unroll
    for (int u = 0; u < kLoadIters; ++u) {
        const int idx = u * 128 + tid;
        if (idx < kHidden / 8) {
            r_xv[u]        = load_ldg<uint4>(x + idx * 8);
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&r_xv[u]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(xp[k]);
                lmax           = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(kFullWarpMask, lmax, off));
    }
    if (lane == 0) { s_wmax[warp] = lmax; }
    __syncthreads();

    if (tid == 0) {
        const float mx = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const bool ok  = isfinite(mx) && mx > 1.0e-30f;
        s_inv          = ok ? (128.0f / mx) : 1.0f;
        s_out          = ok ? (mx / 128.0f) : 1.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv;
    const float out_scale = s_out;

#pragma unroll
    for (int u = 0; u < kLoadIters; ++u) {
        const int idx = u * 128 + tid;
        if (idx < kHidden / 8) {
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&r_xv[u]);
            uint4 hv;
            auto* hp = reinterpret_cast<__half2*>(&hv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(xp[k]);
                hp[k]          = __floats2half2_rn(f.x * inv_scale, f.y * inv_scale);
            }
            const int c32 = idx >> 2;
            const int sub = idx & 3;
            *reinterpret_cast<uint4*>(x_s + c32 * kChunkH2Stride + sub * 4) = hv;
        }
    }
    if constexpr (InlineSelect) {
        if (warp == 0) {
            select_top_k_dispatch<FastTopK>(
                scores, s_ids, s_alpha, &s_shared_scale, s_sel_logits, router_bias, kRoutedScale,
                per_expert_scale);
            __syncwarp();
            if (blockIdx.x == 0 && blockIdx.y == 0) {
                if (lane < kTopK) {
                    ids[lane]   = s_ids[lane];
                    alpha[lane] = s_alpha[lane];
                }
                if constexpr (kHasShared) {
                    if (lane == 0) { *shared_scale = s_shared_scale; }
                }
            }
        }
    } else {
        (void)scores;
        (void)alpha;
        (void)shared_scale;
        (void)router_bias;
        (void)per_expert_scale;
        (void)s_ids;
        (void)s_alpha;
        (void)s_sel_logits;
        (void)s_shared_scale;
    }
    __syncthreads();

    const int slot   = static_cast<int>(blockIdx.y);
    const int expert = InlineSelect ? s_ids[slot] : __ldg(ids + slot);
    const int block =
        (expert >= 0 && expert < kExperts)
            ? (slot_of_expert != nullptr ? __ldg(slot_of_expert + expert) : expert)
            : -1;
    const int j = static_cast<int>(blockIdx.x) * Rows + h_id;

    if (block < 0) {
        if (h_lane == 0 && j < kIntermediate) {
            h_act[slot * kIntermediate + j] = __float2half_rn(0.0f);
        }
        pdl::trigger_dependents();
        return;
    }

    const int j_safe            = (j < kIntermediate) ? j : 0;
    const std::int64_t up_row   = static_cast<std::int64_t>(block) * (2 * kIntermediate) + j_safe;
    const std::int64_t gate_row = up_row + kIntermediate;
    constexpr int kPer64        = kHidden / 64;

    const auto* up_ptr   = reinterpret_cast<const uint4*>(codes + up_row * (kHidden / 2));
    const auto* gate_ptr = reinterpret_cast<const uint4*>(codes + gate_row * (kHidden / 2));

    float acc_up   = 0.0f;
    float acc_gate = 0.0f;

    for (int chunk = h_lane; chunk < kNumU4; chunk += kLanesPerRow) {
        const uint4 cu = __ldg(up_ptr + chunk);
        const uint4 cg = __ldg(gate_ptr + chunk);

        const int k64  = chunk >> 1;
        const int off2 = (chunk & 1) * 2;
        const std::uint16_t su_pair = __ldg(reinterpret_cast<const std::uint16_t*>(
            scales + tma_w4a16::nvfp4_k64_scale_offset(static_cast<int>(up_row), k64, kPer64) +
            off2));
        const std::uint16_t sg_pair = __ldg(reinterpret_cast<const std::uint16_t*>(
            scales + tma_w4a16::nvfp4_k64_scale_offset(static_cast<int>(gate_row), k64, kPer64) +
            off2));
        std::uint32_t su_f16 = 0, sg_f16 = 0;
        tma_w4a16::e4m3x4_f16x2(static_cast<std::uint32_t>(su_pair) |
                                    (static_cast<std::uint32_t>(sg_pair) << 16),
                                su_f16, sg_f16);
        const float2 su_f2 = __half22float2(*reinterpret_cast<const __half2*>(&su_f16));
        const float2 sg_f2 = __half22float2(*reinterpret_cast<const __half2*>(&sg_f16));

        const auto* xs  = reinterpret_cast<const uint4*>(x_s + chunk * kChunkH2Stride);
        const uint4 xv0 = xs[0];
        const uint4 xv1 = xs[1];
        const uint4 xv2 = xs[2];
        const uint4 xv3 = xs[3];

        std::uint32_t du0[4], du1[4], du2[4], du3[4];
        std::uint32_t dg0[4], dg1[4], dg2[4], dg3[4];
        tma_w4a16::e2m1x8_f16x2(cu.x, du0);
        tma_w4a16::e2m1x8_f16x2(cu.y, du1);
        tma_w4a16::e2m1x8_f16x2(cu.z, du2);
        tma_w4a16::e2m1x8_f16x2(cu.w, du3);
        tma_w4a16::e2m1x8_f16x2(cg.x, dg0);
        tma_w4a16::e2m1x8_f16x2(cg.y, dg1);
        tma_w4a16::e2m1x8_f16x2(cg.z, dg2);
        tma_w4a16::e2m1x8_f16x2(cg.w, dg3);

        const float dot_u0 = dot16_h2_to_f32(du0, du1, xv0, xv1);
        const float dot_u1 = dot16_h2_to_f32(du2, du3, xv2, xv3);
        const float dot_g0 = dot16_h2_to_f32(dg0, dg1, xv0, xv1);
        const float dot_g1 = dot16_h2_to_f32(dg2, dg3, xv2, xv3);

        acc_up   = fmaf(su_f2.x, dot_u0, fmaf(su_f2.y, dot_u1, acc_up));
        acc_gate = fmaf(sg_f2.x, dot_g0, fmaf(sg_f2.y, dot_g1, acc_gate));
    }

#pragma unroll
    for (int off = kLanesPerRow / 2; off >= 1; off >>= 1) {
        acc_up += __shfl_down_sync(kFullWarpMask, acc_up, off);
        acc_gate += __shfl_down_sync(kFullWarpMask, acc_gate, off);
    }

    if (h_lane == 0 && j < kIntermediate) {
        const float g_sc = (gate_up_scale != nullptr) ? __ldg(gate_up_scale + block * 2) : 1.0f;
        const float u_sc = (gate_up_scale != nullptr) ? __ldg(gate_up_scale + block * 2 + 1) : 1.0f;
        acc_gate *= g_sc * out_scale;
        acc_up *= u_sc * out_scale;
        h_act[slot * kIntermediate + j] =
            __float2half_rn(gated_clamped(acc_gate, acc_up, kSwigluLimit, kActivation));
    }
    pdl::trigger_dependents();
}

constexpr int kT1DownHStride  = kIntermediate + 8;
constexpr bool kT1DownUseSmemH =
    (kTopK * kT1DownHStride * static_cast<int>(sizeof(__half)) <= 24576);
constexpr int kT1DownBaseThreads =
    kT1DownUseSmemH ? (((kTopK * 16 + 31) / 32) * 32) : (kTopK * 32);

template <bool FusedShared>
constexpr int t1_down_threads() noexcept {
    return kT1DownBaseThreads + ((kHasShared && FusedShared) ? 32 : 0);
}

template <int Rows>
__device__ __forceinline__ void t1_shared_down_warp(int s_lane, int row_base,
                                                    const std::int8_t* __restrict__ codes,
                                                    const __half* __restrict__ scales,
                                                    const __nv_bfloat16* __restrict__ activation,
                                                    float* __restrict__ shared_row_out) {
    if constexpr (!kHasShared) {
        (void)s_lane;
        (void)row_base;
        (void)codes;
        (void)scales;
        (void)activation;
        (void)shared_row_out;
    } else {
        constexpr int kSLanesPerRow       = 32 / Rows;
        const int s_row_id                = s_lane / kSLanesPerRow;
        const int s_sub                   = s_lane & (kSLanesPerRow - 1);
        const int row                     = row_base + s_row_id;
        constexpr int kSNumU4             = kSharedIntermediate / 16;
        constexpr int kStoredSharedInter  = ((kSharedIntermediate + 127) / 128) * 128;
        constexpr int kStoredSharedGroups = kStoredSharedInter / 32;

        float s_acc = 0.0f;
        if (row < kHidden) {
            const std::int64_t row64 = static_cast<std::int64_t>(row);
            for (int c = s_sub; c < kSNumU4; c += kSLanesPerRow) {
                const int4 dw =
                    __ldg(reinterpret_cast<const int4*>(codes + row64 * kStoredSharedInter) + c);
                const float ds =
                    __half2float(__ldg(scales + row64 * kStoredSharedGroups + (c >> 1)));
                const std::int64_t ab = static_cast<std::int64_t>(c) * 16;
                const uint4 a0        = __ldg(reinterpret_cast<const uint4*>(activation + ab));
                const uint4 a1        = __ldg(reinterpret_cast<const uint4*>(activation + ab + 8));
                s_acc                 = w8g32_dot8(dw.x, dw.y, ds, a0, s_acc);
                s_acc                 = w8g32_dot8(dw.z, dw.w, ds, a1, s_acc);
            }
        }
#pragma unroll
        for (int off = kSLanesPerRow / 2; off >= 1; off >>= 1) {
            s_acc += __shfl_down_sync(kFullWarpMask, s_acc, off);
        }
        if (s_sub == 0 && row < kHidden) { shared_row_out[s_row_id] = s_acc; }
    }
}

template <int Rows, bool Overwrite, bool FusedShared>
__global__ void t1_down_combine_kernel(const __half* __restrict__ h_act,
                                       const int* __restrict__ ids,
                                       const float* __restrict__ alpha,
                                       const float* __restrict__ shared_scale,
                                       const int* __restrict__ slot_of_expert,
                                       const std::uint8_t* __restrict__ codes,
                                       const std::uint8_t* __restrict__ scales,
                                       const float* __restrict__ down_scale,
                                       const std::int8_t* __restrict__ shared_down_codes,
                                       const __half* __restrict__ shared_down_scales,
                                       const __nv_bfloat16* __restrict__ shared_output,
                                       __nv_bfloat16* __restrict__ destination) {
    static_assert(Rows == 2 || Rows == 4);
    constexpr int kHSmemCount = kT1DownUseSmemH ? (kTopK * kT1DownHStride) : 1;
    __shared__ __align__(16) __half h_s[kHSmemCount];
    __shared__ float path_out[kTopK][Rows];
    __shared__ float shared_row_out[(kHasShared && FusedShared) ? Rows : 1];

    const int tid        = static_cast<int>(threadIdx.x);
    constexpr int kTotalRblks = kHidden / Rows;
    constexpr int kPer64 = kIntermediate / 64;
    constexpr int kNumU4 = kIntermediate / 32;

    pdl::wait_for_dependencies();

    if constexpr (kT1DownUseSmemH) {
        static_assert(kIntermediate % 8 == 0);
        const int sg      = tid >> 4;
        const int sg_lane = tid & 15;
        const int expert  = (sg < kTopK) ? __ldg(ids + sg) : -1;
        const int block =
            (expert >= 0 && expert < kExperts)
                ? (slot_of_expert != nullptr ? __ldg(slot_of_expert + expert) : expert)
                : -1;

        constexpr int kHVec = kIntermediate / 8;
        constexpr int kPass = (kHVec + 15) / 16;
        uint4 h_regs[kPass];
        float lmax = 0.0f;
        if (sg < kTopK && block >= 0) {
            const auto* act_w = reinterpret_cast<const uint4*>(
                h_act + static_cast<std::int64_t>(sg) * kIntermediate);
#pragma unroll
            for (int p = 0; p < kPass; ++p) {
                const int v = p * 16 + sg_lane;
                if (v < kHVec) {
                    h_regs[p]      = __ldg(act_w + v);
                    const auto* hp = reinterpret_cast<const __half2*>(&h_regs[p]);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f = __half22float2(hp[k]);
                        lmax           = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                }
            }
        }
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(kFullWarpMask, lmax, off));
        }
        const bool ok_max   = isfinite(lmax) && lmax > 1.0e-30f;
        const float inv_act = ok_max ? (128.0f / lmax) : 1.0f;
        const float out_act = ok_max ? (lmax / 128.0f) : 1.0f;
        if (sg < kTopK && block >= 0) {
#pragma unroll
            for (int p = 0; p < kPass; ++p) {
                const int v = p * 16 + sg_lane;
                if (v < kHVec) {
                    const auto* hp = reinterpret_cast<const __half2*>(&h_regs[p]);
                    uint4 scaled;
                    auto* sp = reinterpret_cast<__half2*>(&scaled);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f = __half22float2(hp[k]);
                        sp[k]          = __floats2half2_rn(f.x * inv_act, f.y * inv_act);
                    }
                    *reinterpret_cast<uint4*>(&h_s[sg * kT1DownHStride + v * 8]) = scaled;
                }
            }
        }
        __syncthreads();

        constexpr int kSubLanes = 16 / Rows;
        const int r_id          = sg_lane / kSubLanes;
        const int c             = sg_lane & (kSubLanes - 1);

        for (int rb = static_cast<int>(blockIdx.x); rb < kTotalRblks;
             rb += static_cast<int>(gridDim.x)) {
            const int row_base = rb * Rows;
            if constexpr (kHasShared && FusedShared) {
                if (tid >= kT1DownBaseThreads && tid < kT1DownBaseThreads + 32) {
                    t1_shared_down_warp<Rows>(tid - kT1DownBaseThreads, row_base,
                                              shared_down_codes, shared_down_scales, shared_output,
                                              shared_row_out);
                }
            } else {
                (void)shared_down_codes;
                (void)shared_down_scales;
                (void)shared_row_out;
            }

            float dot = 0.0f;
            if (sg < kTopK && block >= 0) {
                const std::int64_t row =
                    static_cast<std::int64_t>(block) * kHidden + row_base + r_id;
                const auto* row_codes =
                    reinterpret_cast<const uint4*>(codes + row * (kIntermediate / 2));
                for (int chunk = c; chunk < kNumU4; chunk += kSubLanes) {
                    const uint4 wc = __ldg(row_codes + chunk);
                    const std::uint16_t s0 = __ldg(reinterpret_cast<const std::uint16_t*>(
                        scales +
                        tma_w4a16::nvfp4_k64_scale_offset(static_cast<int>(row), chunk >> 1, kPer64) +
                        (chunk & 1) * 2));
                    std::uint32_t sf0_u = 0, sf1_u = 0;
                    tma_w4a16::e4m3x4_f16x2(static_cast<std::uint32_t>(s0), sf0_u, sf1_u);
                    const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&sf0_u));

                    const auto* hs_ptr =
                        reinterpret_cast<const uint4*>(&h_s[sg * kT1DownHStride + chunk * 32]);
                    const uint4 a0 = hs_ptr[0];
                    const uint4 a1 = hs_ptr[1];
                    const uint4 a2 = hs_ptr[2];
                    const uint4 a3 = hs_ptr[3];

                    std::uint32_t d0[4], d1[4], d2[4], d3[4];
                    tma_w4a16::e2m1x8_f16x2(wc.x, d0);
                    tma_w4a16::e2m1x8_f16x2(wc.y, d1);
                    tma_w4a16::e2m1x8_f16x2(wc.z, d2);
                    tma_w4a16::e2m1x8_f16x2(wc.w, d3);

                    const float g0 = dot16_h2_to_f32(d0, d1, a0, a1);
                    const float g1 = dot16_h2_to_f32(d2, d3, a2, a3);
                    dot            = fmaf(sf.x, g0, fmaf(sf.y, g1, dot));
                }
            }
#pragma unroll
            for (int off = kSubLanes / 2; off >= 1; off >>= 1) {
                dot += __shfl_down_sync(kFullWarpMask, dot, off);
            }
            if (sg < kTopK && c == 0) {
                const float weight =
                    (block >= 0) ? (__ldg(alpha + sg) *
                                    ((down_scale != nullptr) ? __ldg(down_scale + block) : 1.0f) *
                                    out_act)
                                 : 0.0f;
                path_out[sg][r_id] = weight * dot;
            }
            __syncthreads();

            if (tid < Rows) {
                const int out_row = row_base + tid;
                float val         = Overwrite ? 0.0f : __bfloat162float(destination[out_row]);
#pragma unroll
                for (int p = 0; p < kTopK; ++p) { val += path_out[p][tid]; }
                if constexpr (kHasShared) {
                    if constexpr (FusedShared) {
                        val = fmaf(__ldg(shared_scale),
                                   __bfloat162float(__float2bfloat16_rn(shared_row_out[tid])), val);
                    } else if (shared_output != nullptr) {
                        val = fmaf(__ldg(shared_scale), __bfloat162float(shared_output[out_row]), val);
                    }
                }
                destination[out_row] = __float2bfloat16_rn(val);
            }
            __syncthreads();
        }
    } else if constexpr (!kT1DownUseSmemH && Rows == 4) {
        (void)h_s;
        constexpr int kRowsPerHalf = Rows / 2;
        const int warp             = tid >> 5;
        const int lane             = tid & 31;

        for (int rb = static_cast<int>(blockIdx.x); rb < kTotalRblks;
             rb += static_cast<int>(gridDim.x)) {
            const int row_base = rb * Rows;
            if (warp < kTopK) {
                const int half     = lane >> 4;
                const int c        = lane & 15;
                const int r_base_h = row_base + half * kRowsPerHalf;
                const int expert   = __ldg(ids + warp);
                const int block =
                    (expert >= 0 && expert < kExperts)
                        ? (slot_of_expert != nullptr ? __ldg(slot_of_expert + expert) : expert)
                        : -1;
                constexpr int kRegsChunks = (kNumU4 + 15) / 16;

                float dot[kRowsPerHalf];
#pragma unroll
                for (int rr = 0; rr < kRowsPerHalf; ++rr) { dot[rr] = 0.0f; }

                if (block >= 0) {
                    const float weight =
                        __ldg(alpha + warp) *
                        ((down_scale != nullptr) ? __ldg(down_scale + block) : 1.0f);
                    const auto* act_w = h_act + static_cast<std::int64_t>(warp) * kIntermediate;
                    const std::int64_t row_off = static_cast<std::int64_t>(block) * kHidden + r_base_h;
                    const std::int64_t g0      = row_off;
                    const std::int64_t g1      = row_off + 1;

                    for (int p = 0; p < kRegsChunks; ++p) {
                        const int chunk = p * 16 + c;
                        if (chunk < kNumU4) {
                            const uint4 wc0 = __ldg(
                                reinterpret_cast<const uint4*>(codes + g0 * (kIntermediate / 2)) +
                                chunk);
                            const uint4 wc1 = __ldg(
                                reinterpret_cast<const uint4*>(codes + g1 * (kIntermediate / 2)) +
                                chunk);
                            const std::uint16_t s0 = __ldg(reinterpret_cast<const std::uint16_t*>(
                                scales +
                                tma_w4a16::nvfp4_k64_scale_offset(static_cast<int>(g0), chunk >> 1,
                                                                  kPer64) +
                                (chunk & 1) * 2));
                            const std::uint16_t s1 = __ldg(reinterpret_cast<const std::uint16_t*>(
                                scales +
                                tma_w4a16::nvfp4_k64_scale_offset(static_cast<int>(g1), chunk >> 1,
                                                                  kPer64) +
                                (chunk & 1) * 2));

                            const uint4 a0 =
                                __ldg(reinterpret_cast<const uint4*>(act_w + chunk * 32));
                            const uint4 a1 =
                                __ldg(reinterpret_cast<const uint4*>(act_w + chunk * 32 + 8));
                            const uint4 a2 =
                                __ldg(reinterpret_cast<const uint4*>(act_w + chunk * 32 + 16));
                            const uint4 a3 =
                                __ldg(reinterpret_cast<const uint4*>(act_w + chunk * 32 + 24));

                            auto unpack_half2x4 = [](const uint4& u, float4& lo, float4& hi) {
                                const auto* h2  = reinterpret_cast<const __half2*>(&u);
                                const float2 f0 = __half22float2(h2[0]);
                                const float2 f1 = __half22float2(h2[1]);
                                const float2 f2 = __half22float2(h2[2]);
                                const float2 f3 = __half22float2(h2[3]);
                                lo              = make_float4(f0.x, f0.y, f1.x, f1.y);
                                hi              = make_float4(f2.x, f2.y, f3.x, f3.y);
                            };
                            float4 av0, av1, av2, av3, av4, av5, av6, av7;
                            unpack_half2x4(a0, av0, av1);
                            unpack_half2x4(a1, av2, av3);
                            unpack_half2x4(a2, av4, av5);
                            unpack_half2x4(a3, av6, av7);

                            std::uint32_t sf0_u = 0, sf1_u = 0;
                            tma_w4a16::e4m3x4_f16x2(static_cast<std::uint32_t>(s0) |
                                                        (static_cast<std::uint32_t>(s1) << 16),
                                                    sf0_u, sf1_u);
                            const float2 sf0 =
                                __half22float2(*reinterpret_cast<const __half2*>(&sf0_u));
                            const float2 sf1 =
                                __half22float2(*reinterpret_cast<const __half2*>(&sf1_u));

                            std::uint32_t d0[4], d1[4], d2[4], d3[4];
                            tma_w4a16::e2m1x8_f16x2(wc0.x, d0);
                            tma_w4a16::e2m1x8_f16x2(wc0.y, d1);
                            tma_w4a16::e2m1x8_f16x2(wc0.z, d2);
                            tma_w4a16::e2m1x8_f16x2(wc0.w, d3);
                            const float g00 =
                                dot8_f16x2_f32(d0[0], d0[1], d0[2], d0[3], av0, av1) +
                                dot8_f16x2_f32(d1[0], d1[1], d1[2], d1[3], av2, av3);
                            const float g01 =
                                dot8_f16x2_f32(d2[0], d2[1], d2[2], d2[3], av4, av5) +
                                dot8_f16x2_f32(d3[0], d3[1], d3[2], d3[3], av6, av7);
                            dot[0] = fmaf(sf0.x, g00, fmaf(sf0.y, g01, dot[0]));

                            tma_w4a16::e2m1x8_f16x2(wc1.x, d0);
                            tma_w4a16::e2m1x8_f16x2(wc1.y, d1);
                            tma_w4a16::e2m1x8_f16x2(wc1.z, d2);
                            tma_w4a16::e2m1x8_f16x2(wc1.w, d3);
                            const float g10 =
                                dot8_f16x2_f32(d0[0], d0[1], d0[2], d0[3], av0, av1) +
                                dot8_f16x2_f32(d1[0], d1[1], d1[2], d1[3], av2, av3);
                            const float g11 =
                                dot8_f16x2_f32(d2[0], d2[1], d2[2], d2[3], av4, av5) +
                                dot8_f16x2_f32(d3[0], d3[1], d3[2], d3[3], av6, av7);
                            dot[1] = fmaf(sf1.x, g10, fmaf(sf1.y, g11, dot[1]));
                        }
                    }

#pragma unroll
                    for (int rr = 0; rr < kRowsPerHalf; ++rr) {
#pragma unroll
                        for (int off = 8; off >= 1; off >>= 1) {
                            dot[rr] += __shfl_down_sync(kFullWarpMask, dot[rr], off);
                        }
                        if (c == 0) { path_out[warp][half * kRowsPerHalf + rr] = weight * dot[rr]; }
                    }
                } else if (c == 0) {
#pragma unroll
                    for (int rr = 0; rr < kRowsPerHalf; ++rr) {
                        path_out[warp][half * kRowsPerHalf + rr] = 0.0f;
                    }
                }
            } else if constexpr (kHasShared && FusedShared) {
                if (warp == kTopK) {
                    t1_shared_down_warp<Rows>(lane, row_base, shared_down_codes, shared_down_scales,
                                              shared_output, shared_row_out);
                }
            } else {
                (void)shared_down_codes;
                (void)shared_down_scales;
                (void)shared_row_out;
            }

            __syncthreads();

            if (warp == 0 && lane < Rows) {
                const int out_row = row_base + lane;
                float val         = Overwrite ? 0.0f : __bfloat162float(destination[out_row]);
#pragma unroll
                for (int p = 0; p < kTopK; ++p) { val += path_out[p][lane]; }
                if constexpr (kHasShared) {
                    if constexpr (FusedShared) {
                        val = fmaf(__ldg(shared_scale),
                                   __bfloat162float(__float2bfloat16_rn(shared_row_out[lane])), val);
                    } else if (shared_output != nullptr) {
                        val = fmaf(__ldg(shared_scale), __bfloat162float(shared_output[out_row]), val);
                    }
                }
                destination[out_row] = __float2bfloat16_rn(val);
            }
            __syncthreads();
        }
    }
    pdl::trigger_dependents();
}

// --- Persistent Warp-Specialized W4A16 Tensor Core GateUp & Down (T = 2..256) ------------------

__global__ void bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst,
                                   int total_u4) {
    pdl::wait_for_dependencies();
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < total_u4) { convert_bf16x8_to_f16x8(src, dst, idx); }
    pdl::trigger_dependents();
}

template <int LogicalPerCta, int ConsumerThreads, bool Overwrite>
__device__ __forceinline__ void finalize_rblk_to_destination(
    int rblk, int cid, int tokens, const float* __restrict__ routed_sum,
    const int* __restrict__ ids, const int* __restrict__ slot_of_expert,
    const float* __restrict__ shared_scale, const __nv_bfloat16* __restrict__ shared_output,
    __nv_bfloat16* __restrict__ destination) {
    static_assert(LogicalPerCta % 8 == 0);
    constexpr int kVecsPerRow = LogicalPerCta / 8;
    const int total_vecs      = tokens * kVecsPerRow;
    for (int v = cid; v < total_vecs; v += ConsumerThreads) {
        const int t             = v / kVecsPerRow;
        const int ch8           = (v - t * kVecsPerRow) * 8;
        const int out_col       = rblk * LogicalPerCta + ch8;
        const std::int64_t toff = static_cast<std::int64_t>(t) * kHidden + out_col;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        if constexpr (!Overwrite) {
            const uint4 dv  = *reinterpret_cast<const uint4*>(destination + toff);
            const auto* dp  = reinterpret_cast<const __nv_bfloat162*>(&dv);
            const float2 f0 = __bfloat1622float2(dp[0]);
            const float2 f1 = __bfloat1622float2(dp[1]);
            const float2 f2 = __bfloat1622float2(dp[2]);
            const float2 f3 = __bfloat1622float2(dp[3]);
            s0              = f0.x;
            s1              = f0.y;
            s2              = f1.x;
            s3              = f1.y;
            s4              = f2.x;
            s5              = f2.y;
            s6              = f3.x;
            s7              = f3.y;
        }
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const int e     = (ids != nullptr) ? __ldg(ids + t * kTopK + k) : -1;
            const bool ok_k = (e >= 0 && e < kExperts) &&
                              ((slot_of_expert == nullptr) || (__ldg(slot_of_expert + e) >= 0));
            if (ok_k) {
                const std::int64_t poff =
                    (static_cast<std::int64_t>(t) * kTopK + k) * kHidden + out_col;
                const float4 p0 = __ldcg(reinterpret_cast<const float4*>(routed_sum + poff));
                const float4 p1 = __ldcg(reinterpret_cast<const float4*>(routed_sum + poff + 4));
                s0 += p0.x;
                s1 += p0.y;
                s2 += p0.z;
                s3 += p0.w;
                s4 += p1.x;
                s5 += p1.y;
                s6 += p1.z;
                s7 += p1.w;
            }
        }
        if constexpr (kHasShared) {
            if (shared_output != nullptr) {
                const float sh_sc = __ldg(shared_scale + t);
                const uint4 sv    = __ldg(reinterpret_cast<const uint4*>(shared_output + toff));
                const auto* sp    = reinterpret_cast<const __nv_bfloat162*>(&sv);
                const float2 f0   = __bfloat1622float2(sp[0]);
                const float2 f1   = __bfloat1622float2(sp[1]);
                const float2 f2   = __bfloat1622float2(sp[2]);
                const float2 f3   = __bfloat1622float2(sp[3]);
                s0                = fmaf(sh_sc, f0.x, s0);
                s1                = fmaf(sh_sc, f0.y, s1);
                s2                = fmaf(sh_sc, f1.x, s2);
                s3                = fmaf(sh_sc, f1.y, s3);
                s4                = fmaf(sh_sc, f2.x, s4);
                s5                = fmaf(sh_sc, f2.y, s5);
                s6                = fmaf(sh_sc, f3.x, s6);
                s7                = fmaf(sh_sc, f3.y, s7);
            }
        }
        uint4 out_u4;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        op[0]    = __floats2bfloat162_rn(s0, s1);
        op[1]    = __floats2bfloat162_rn(s2, s3);
        op[2]    = __floats2bfloat162_rn(s4, s5);
        op[3]    = __floats2bfloat162_rn(s6, s7);
        *reinterpret_cast<uint4*>(destination + toff) = out_u4;
    }
}

template <class Cfg, bool FusedCombine, bool Overwrite>
__device__ __forceinline__ void persistent_down_epilogue(
    int n_entries, int entry0, int rblk, int block, int warp, int lane, int cid,
    const int* __restrict__ dst_slot, const int* __restrict__ ids,
    const int* __restrict__ slot_of_expert, const float* __restrict__ alpha,
    const float* __restrict__ weight_scales, const float (&acc)[Cfg::kNC][4],
    float* __restrict__ partials, int* __restrict__ rblk_done, int total_tiles,
    const float* __restrict__ shared_scale, const __nv_bfloat16* __restrict__ shared_output,
    __nv_bfloat16* __restrict__ destination, int tokens, int* last_flag_smem) {
    constexpr int kLogicalPerCta = Cfg::kRows;
    const int g                  = lane >> 2;
    const int c                  = lane & 3;
    const float dscale           = weight_scales != nullptr ? __ldg(weight_scales + block) : 1.0f;
    const int ch0                = rblk * kLogicalPerCta + 16 * warp + g;
    const int ch1                = ch0 + 8;

    int my_dst = 0;
    float my_w = 0.0f;
    if (lane < n_entries) {
        my_dst = __ldg(dst_slot + entry0 + lane);
        my_w   = __ldg(alpha + my_dst) * dscale;
    }

#pragma unroll
    for (int nb = 0; nb < Cfg::kNC; ++nb) {
        const int col0 = nb * 8 + 2 * c;
        const int col1 = col0 + 1;
        const int dst0 = __shfl_sync(kFullWarpMask, my_dst, col0);
        const int dst1 = __shfl_sync(kFullWarpMask, my_dst, col1);
        const float w0 = __shfl_sync(kFullWarpMask, my_w, col0);
        const float w1 = __shfl_sync(kFullWarpMask, my_w, col1);
        if (col0 < n_entries) {
            const std::int64_t base0 = static_cast<std::int64_t>(dst0) * kHidden;
            partials[base0 + ch0]    = w0 * acc[nb][0];
            partials[base0 + ch1]    = w0 * acc[nb][2];
        }
        if (col1 < n_entries) {
            const std::int64_t base1 = static_cast<std::int64_t>(dst1) * kHidden;
            partials[base1 + ch0]    = w1 * acc[nb][1];
            partials[base1 + ch1]    = w1 * acc[nb][3];
        }
    }

    if constexpr (FusedCombine) {
        __threadfence();
        tma_w4a16::bar_sync(1, Cfg::kCW * 32);
        if (cid == 0) {
            const int prev  = atomicAdd(&rblk_done[rblk], 1);
            *last_flag_smem = (prev + 1 == total_tiles) ? 1 : 0;
        }
        tma_w4a16::bar_sync(1, Cfg::kCW * 32);
        if (*last_flag_smem != 0) {
            finalize_rblk_to_destination<kLogicalPerCta, Cfg::kCW * 32, Overwrite>(
                rblk, cid, tokens, partials, ids, slot_of_expert, shared_scale, shared_output,
                destination);
        }
    } else {
        (void)ids;
        (void)slot_of_expert;
        (void)rblk_done;
        (void)total_tiles;
        (void)shared_scale;
        (void)shared_output;
        (void)destination;
        (void)tokens;
        (void)last_flag_smem;
        (void)cid;
    }
}

template <class Cfg, bool FusedCombine = false, bool Overwrite = true>
__global__ __launch_bounds__(Cfg::kThreads) void persistent_w4a16_kernel(
    const int* __restrict__ n_tiles_ptr, const int2* __restrict__ tile_meta,
    const int* __restrict__ group_expert, const int* __restrict__ group_start,
    const int* __restrict__ dst_slot, const int* __restrict__ tok_of,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const float* __restrict__ weight_scales, const float* __restrict__ alpha,
    const __half* __restrict__ x_f16, __half* __restrict__ h_act, float* __restrict__ partials,
    int* __restrict__ rblk_done = nullptr, const int* __restrict__ ids = nullptr,
    const int* __restrict__ slot_of_expert = nullptr, const float* __restrict__ shared_scale = nullptr,
    const __nv_bfloat16* __restrict__ shared_output = nullptr,
    __nv_bfloat16* __restrict__ destination = nullptr, int tokens = 0) {
    extern __shared__ std::uint8_t smem_raw[];
    auto* full          = reinterpret_cast<std::uint64_t*>(smem_raw);
    auto* empty         = full + Cfg::kStages;
    auto* stage_base    = smem_raw + Cfg::kBarBytes;
    int* last_flag_smem = reinterpret_cast<int*>(smem_raw + Cfg::kSmemBytes);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        for (int s = 0; s < Cfg::kStages; ++s) {
            tma_w4a16::bar_init(&full[s], Cfg::kPW * 32);
            tma_w4a16::bar_init(&empty[s], Cfg::kCW);
        }
        tma_w4a16::fence_mbarrier_init();
    }
    __syncthreads();

    pdl::wait_for_dependencies();

    constexpr int kOutRows       = Cfg::kIsGateUp ? kIntermediate : kHidden;
    constexpr int kLogicalPerCta = Cfg::kIsGateUp ? (Cfg::kRows / 2) : Cfg::kRows;
    constexpr int kProdThreads   = Cfg::kPW * 32;
    constexpr int kRowBlocks     = kOutRows / kLogicalPerCta;
    constexpr int kKPer64        = Cfg::kK / 64;

    const int total_tiles = *n_tiles_ptr;
    const int total_work  = total_tiles * kRowBlocks;

    if (warp >= Cfg::kCW) {
        // Producer warp(s) (`kProdThreads == Cfg::kRows`)
        const int p_tid  = tid - Cfg::kCW * 32;
        const int p_lane = p_tid & 31;
        int fill_step    = 0;
        const std::uint64_t w_l2_policy = tma_w4a16::evict_first_l2_policy();

        for (int item = static_cast<int>(blockIdx.x); item < total_work;
             item += static_cast<int>(gridDim.x)) {
            const int tile_idx  = item / kRowBlocks;
            const int rblk      = item - tile_idx * kRowBlocks;
            const int2 meta     = __ldg(tile_meta + tile_idx);
            const int g_idx     = meta.x;
            const int entry0    = meta.y;
            const int block     = __ldg(group_expert + g_idx);
            const int g_end     = __ldg(group_start + g_idx + 1);
            const int n_entries = (g_end - entry0) < Cfg::kTT ? (g_end - entry0) : Cfg::kTT;

            int my_tok = 0;
            if constexpr (Cfg::kIsGateUp) {
                if (p_lane < n_entries) { my_tok = __ldg(tok_of + entry0 + p_lane); }
            }

            // Compute this producer thread's weight row for scale copy (1 row per thread)
            const int s_row = p_tid;
            int g_row_scale = 0;
            if constexpr (Cfg::kIsGateUp) {
                const int j0 = rblk * kLogicalPerCta;
                const int lr = (s_row < kLogicalPerCta) ? (j0 + s_row)
                                                        : (kIntermediate + j0 + (s_row - kLogicalPerCta));
                g_row_scale  = block * (2 * kIntermediate) + lr;
            } else {
                g_row_scale = block * kHidden + rblk * kLogicalPerCta + s_row;
            }

#pragma unroll 1
            for (int sk = 0; sk < Cfg::kStagesK; ++sk) {
                const int s            = fill_step % Cfg::kStages;
                const std::uint32_t ph = 1u ^ ((static_cast<unsigned>(fill_step) / Cfg::kStages) & 1u);
                tma_w4a16::bar_wait(&empty[s], ph);

                std::uint8_t* W_s = stage_base + s * Cfg::kSlotBytes;
                std::uint8_t* S_s = W_s + Cfg::kWSlotBytes;
                std::uint8_t* A_s = S_s + Cfg::kSSlotBytes;

                // 1. Stage Weight Codes (`Cfg::kRows` * 4 x 16B = 4 ops/thread)
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int idx     = u * kProdThreads + p_tid;
                    const int r       = idx >> 2;
                    const int chunk16 = idx & 3;
                    int gr            = 0;
                    if constexpr (Cfg::kIsGateUp) {
                        const int j0 = rblk * kLogicalPerCta;
                        const int lr = (r < kLogicalPerCta) ? (j0 + r)
                                                            : (kIntermediate + j0 + (r - kLogicalPerCta));
                        gr           = block * (2 * kIntermediate) + lr;
                    } else {
                        gr = block * kHidden + rblk * kLogicalPerCta + r;
                    }
                    const int k0 = sk * 128 + chunk16 * 32;
                    const bool ok_k = (Cfg::kK % 128 == 0) || (k0 < Cfg::kK);
                    const auto* src = codes + static_cast<std::int64_t>(gr) * (Cfg::kK / 2) +
                                      (ok_k ? (k0 / 2) : 0);
                    void* dst = W_s + r * Cfg::kWRowStride + chunk16 * 16;
                    if (ok_k) {
                        tma_w4a16::cp_async16_cg_ef(dst, src, w_l2_policy);
                    } else {
                        cp_async_zfill<16, Cache::cg>(dst, src, 0);
                    }
                }

                // 2. Stage Weight Scales (`Cfg::kRows` * 2 x 4B = 2 ops/thread)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int k64   = sk * 2 + u;
                    const bool ok_s = (Cfg::kK % 128 == 0) || (k64 < kKPer64);
                    const auto* src =
                        scales + (ok_s ? tma_w4a16::nvfp4_k64_scale_offset(g_row_scale, k64, kKPer64)
                                       : 0);
                    cp_async_zfill<4, Cache::ca>(S_s + s_row * Cfg::kSRowStride + u * 4, src,
                                                 ok_s ? 4 : 0);
                }

                // 3. Stage Activations (`TT * 16` x 16B)
                constexpr int kActIters = (Cfg::kTT * 16) / kProdThreads;
#pragma unroll
                for (int u = 0; u < kActIters; ++u) {
                    const int idx     = u * kProdThreads + p_tid;
                    const int e       = idx >> 4;
                    const int chunk16 = idx & 15;
                    const int k0      = sk * 128 + chunk16 * 8;
                    const bool ok     = (e < n_entries) && ((Cfg::kK % 128 == 0) || (k0 < Cfg::kK));
                    void* dst         = A_s + e * Cfg::kAStride + chunk16 * 16;
                    if constexpr (Cfg::kIsGateUp) {
                        const int tok = __shfl_sync(kFullWarpMask, my_tok, e);
                        const auto* src =
                            x_f16 + static_cast<std::int64_t>(ok ? tok : 0) * Cfg::kK +
                            (ok ? k0 : 0);
                        cp_async_zfill<16, Cache::ca>(dst, src, ok ? 16 : 0);
                    } else {
                        const int entry = ok ? (entry0 + e) : 0;
                        const auto* src =
                            h_act + static_cast<std::int64_t>(entry) * Cfg::kK + (ok ? k0 : 0);
                        cp_async_zfill<16, Cache::ca>(dst, src, ok ? 16 : 0);
                    }
                }

                tma_w4a16::cp_arrive(&full[s]);
                ++fill_step;
            }
        }
        return;
    }

    // Consumer warps (`kCW` warps)
    if constexpr (!Cfg::kIsGateUp && FusedCombine) {
        if (total_tiles == 0) {
            for (int rb = static_cast<int>(blockIdx.x); rb < kRowBlocks;
                 rb += static_cast<int>(gridDim.x)) {
                finalize_rblk_to_destination<kLogicalPerCta, Cfg::kCW * 32, Overwrite>(
                    rb, tid, tokens, partials, ids, slot_of_expert, shared_scale, shared_output,
                    destination);
            }
            tma_w4a16::bar_sync(1, Cfg::kCW * 32);
            pdl::trigger_dependents();
            return;
        }
    }

    const int g             = lane >> 2;
    const int c             = lane & 3;
    const int ra            = Cfg::kIsGateUp ? (8 * warp + g) : (16 * warp + g);
    const int rb            = Cfg::kIsGateUp ? (kLogicalPerCta + 8 * warp + g) : (16 * warp + 8 + g);
    const unsigned perm_sel = static_cast<unsigned>(c) | ((4u + static_cast<unsigned>(c)) << 4);
    int consume_step        = 0;

    for (int item = static_cast<int>(blockIdx.x); item < total_work;
         item += static_cast<int>(gridDim.x)) {
        const int tile_idx  = item / kRowBlocks;
        const int rblk      = item - tile_idx * kRowBlocks;
        const int2 meta     = __ldg(tile_meta + tile_idx);
        const int g_idx     = meta.x;
        const int entry0    = meta.y;
        const int block     = __ldg(group_expert + g_idx);
        const int g_end     = __ldg(group_start + g_idx + 1);
        const int n_entries = (g_end - entry0) < Cfg::kTT ? (g_end - entry0) : Cfg::kTT;

        float acc[Cfg::kNC][4];
#pragma unroll
        for (int nb = 0; nb < Cfg::kNC; ++nb) {
            acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
        }

#pragma unroll 1
        for (int sk = 0; sk < Cfg::kStagesK; ++sk) {
            const int s            = consume_step % Cfg::kStages;
            const std::uint32_t ph = (static_cast<unsigned>(consume_step) / Cfg::kStages) & 1u;
            tma_w4a16::bar_wait(&full[s], ph);

            const std::uint8_t* W_s = stage_base + s * Cfg::kSlotBytes;
            const std::uint8_t* S_s = W_s + Cfg::kWSlotBytes;
            const std::uint8_t* A_s = S_s + Cfg::kSSlotBytes;

            const uint2 sca_u2 = *reinterpret_cast<const uint2*>(S_s + ra * Cfg::kSRowStride);
            const uint2 scb_u2 = *reinterpret_cast<const uint2*>(S_s + rb * Cfg::kSRowStride);
            std::uint32_t sa_01, sa_23, sa_45, sa_67;
            std::uint32_t sb_01, sb_23, sb_45, sb_67;
            tma_w4a16::e4m3x4_f16x2(sca_u2.x, sa_01, sa_23);
            tma_w4a16::e4m3x4_f16x2(sca_u2.y, sa_45, sa_67);
            tma_w4a16::e4m3x4_f16x2(scb_u2.x, sb_01, sb_23);
            tma_w4a16::e4m3x4_f16x2(scb_u2.y, sb_45, sb_67);

            const std::uint32_t s_a[8] = {
                __byte_perm(sa_01, 0u, 0x1010u), __byte_perm(sa_01, 0u, 0x3232u),
                __byte_perm(sa_23, 0u, 0x1010u), __byte_perm(sa_23, 0u, 0x3232u),
                __byte_perm(sa_45, 0u, 0x1010u), __byte_perm(sa_45, 0u, 0x3232u),
                __byte_perm(sa_67, 0u, 0x1010u), __byte_perm(sa_67, 0u, 0x3232u)};
            const std::uint32_t s_b[8] = {
                __byte_perm(sb_01, 0u, 0x1010u), __byte_perm(sb_01, 0u, 0x3232u),
                __byte_perm(sb_23, 0u, 0x1010u), __byte_perm(sb_23, 0u, 0x3232u),
                __byte_perm(sb_45, 0u, 0x1010u), __byte_perm(sb_45, 0u, 0x3232u),
                __byte_perm(sb_67, 0u, 0x1010u), __byte_perm(sb_67, 0u, 0x3232u)};

#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint4 raw_a =
                    *reinterpret_cast<const uint4*>(W_s + ra * Cfg::kWRowStride + h * 16);
                const uint4 raw_b =
                    *reinterpret_cast<const uint4*>(W_s + rb * Cfg::kWRowStride + h * 16);
                const std::uint32_t pa =
                    __byte_perm(__byte_perm(raw_a.x, raw_a.y, perm_sel),
                                __byte_perm(raw_a.z, raw_a.w, perm_sel), 0x5410u);
                const std::uint32_t pb =
                    __byte_perm(__byte_perm(raw_b.x, raw_b.y, perm_sel),
                                __byte_perm(raw_b.z, raw_b.w, perm_sel), 0x5410u);
                std::uint32_t da[4], db[4];
                tma_w4a16::e2m1x8_f16x2(pa, da);
                tma_w4a16::e2m1x8_f16x2(pb, db);

                da[0] = tma_w4a16::hmul2_u32(da[0], s_a[2 * h]);
                da[1] = tma_w4a16::hmul2_u32(da[1], s_a[2 * h]);
                da[2] = tma_w4a16::hmul2_u32(da[2], s_a[2 * h + 1]);
                da[3] = tma_w4a16::hmul2_u32(da[3], s_a[2 * h + 1]);

                db[0] = tma_w4a16::hmul2_u32(db[0], s_b[2 * h]);
                db[1] = tma_w4a16::hmul2_u32(db[1], s_b[2 * h]);
                db[2] = tma_w4a16::hmul2_u32(db[2], s_b[2 * h + 1]);
                db[3] = tma_w4a16::hmul2_u32(db[3], s_b[2 * h + 1]);

#pragma unroll
                for (int nb = 0; nb < Cfg::kNC; ++nb) {
                    const int ag = (Cfg::kTT < 8 && g >= Cfg::kTT) ? 0 : g;
                    const std::uint8_t* ptr =
                        A_s + (nb * 8 + ag) * Cfg::kAStride + h * 64 + c * 4;
                    const std::uint32_t b0_m0 = *reinterpret_cast<const std::uint32_t*>(ptr);
                    const std::uint32_t b1_m0 = *reinterpret_cast<const std::uint32_t*>(ptr + 16);
                    const std::uint32_t b0_m1 = *reinterpret_cast<const std::uint32_t*>(ptr + 32);
                    const std::uint32_t b1_m1 = *reinterpret_cast<const std::uint32_t*>(ptr + 48);
                    mma_f16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], da[0], db[0], da[1],
                            db[1], b0_m0, b1_m0);
                    mma_f16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], da[2], db[2], da[3],
                            db[3], b0_m1, b1_m1);
                }
            }

            __syncwarp();
            tma_w4a16::fence_reads();
            if (lane == 0) { tma_w4a16::bar_arrive(&empty[s]); }
            ++consume_step;
        }

        if constexpr (Cfg::kIsGateUp) {
            const int ch         = rblk * kLogicalPerCta + 8 * warp + g;
            const float gate_sc  = weight_scales != nullptr ? __ldg(weight_scales + block * 2) : 1.0f;
            const float up_scale =
                weight_scales != nullptr ? __ldg(weight_scales + block * 2 + 1) : 1.0f;
#pragma unroll
            for (int nb = 0; nb < Cfg::kNC; ++nb) {
                const int col0 = nb * 8 + 2 * c;
                const int col1 = col0 + 1;
                if (col0 < n_entries) {
                    const float act0 = gated_clamped(acc[nb][2] * gate_sc, acc[nb][0] * up_scale,
                                                     kSwigluLimit, kActivation);
                    h_act[static_cast<std::int64_t>(entry0 + col0) * kIntermediate + ch] =
                        __float2half_rn(act0);
                }
                if (col1 < n_entries) {
                    const float act1 = gated_clamped(acc[nb][3] * gate_sc, acc[nb][1] * up_scale,
                                                     kSwigluLimit, kActivation);
                    h_act[static_cast<std::int64_t>(entry0 + col1) * kIntermediate + ch] =
                        __float2half_rn(act1);
                }
            }
        } else {
            persistent_down_epilogue<Cfg, FusedCombine, Overwrite>(
                n_entries, entry0, rblk, block, warp, lane, tid, dst_slot, ids, slot_of_expert,
                alpha, weight_scales, acc, partials, rblk_done, total_tiles, shared_scale,
                shared_output, destination, tokens, last_flag_smem);
        }
    }

    tma_w4a16::bar_sync(1, Cfg::kCW * 32);
    pdl::trigger_dependents();
}

template <class Cfg, bool FusedCombine = false, bool Overwrite = true>
__global__ __launch_bounds__(Cfg::kThreads) void persistent_nvfp4_mma_kernel(
    const __grid_constant__ CUtensorMap w_tma, const int* __restrict__ n_tiles_ptr,
    const int2* __restrict__ tile_meta, const int* __restrict__ group_expert,
    const int* __restrict__ group_start, const int* __restrict__ dst_slot,
    const int* __restrict__ tok_of, const std::uint8_t* __restrict__ scales,
    const float* __restrict__ weight_scales, const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ x_bf16, __half* __restrict__ h_act_f16,
    float* __restrict__ partials, int* __restrict__ rblk_done = nullptr,
    const int* __restrict__ ids = nullptr, const int* __restrict__ slot_of_expert = nullptr,
    const float* __restrict__ shared_scale = nullptr,
    const __nv_bfloat16* __restrict__ shared_output = nullptr,
    __nv_bfloat16* __restrict__ destination = nullptr, int tokens = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    (void)w_tma;
    (void)n_tiles_ptr;
    (void)tile_meta;
    (void)group_expert;
    (void)group_start;
    (void)dst_slot;
    (void)tok_of;
    (void)scales;
    (void)weight_scales;
    (void)alpha;
    (void)x_bf16;
    (void)h_act_f16;
    (void)partials;
    (void)rblk_done;
    (void)ids;
    (void)slot_of_expert;
    (void)shared_scale;
    (void)shared_output;
    (void)destination;
    (void)tokens;
    __trap();
    return;
#else
    extern __shared__ __align__(512) std::uint8_t smem_raw[];
    std::uint8_t* w_base    = smem_raw;
    std::uint8_t* s_base    = smem_raw + Cfg::kWAllBytes;
    std::uint8_t* a_base    = s_base + Cfg::kSAllBytes;
    auto* full              = reinterpret_cast<std::uint64_t*>(smem_raw + Cfg::kBarOffset);
    auto* empty             = full + Cfg::kStages;
    std::uint8_t* aq_base   = smem_raw + Cfg::kAQOffset;
    auto* asf_base          = reinterpret_cast<std::uint32_t*>(smem_raw + Cfg::kASFOffset);
    auto* a_inv_ps          = reinterpret_cast<float*>(smem_raw + Cfg::kInvPsOff);
    int* last_flag_smem     = reinterpret_cast<int*>(smem_raw + Cfg::kSmemBytes);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int kProdThreads = Cfg::kPW * 32;
    if (tid == 0) {
        for (int s = 0; s < Cfg::kStages; ++s) {
            tma_w4a16::bar_init(&full[s], kProdThreads + 1);
            tma_w4a16::bar_init(&empty[s], Cfg::kCW);
        }
        tma_w4a16::fence_mbarrier_init();
    }
    __syncthreads();

    pdl::wait_for_dependencies();

    constexpr int kOutRows       = Cfg::kIsGateUp ? kIntermediate : kHidden;
    constexpr int kLogicalPerCta = Cfg::kIsGateUp ? (Cfg::kRows / 2) : Cfg::kRows;
    constexpr int kRowBlocks     = kOutRows / kLogicalPerCta;
    constexpr int kKPer64        = Cfg::kK / 64;

    const int total_tiles = *n_tiles_ptr;
    const int total_work  = total_tiles * kRowBlocks;

    if (warp >= Cfg::kCW) {
        const int p_tid  = tid - Cfg::kCW * 32;
        const int p_lane = p_tid & 31;
        int fill_step    = 0;

        for (int item = static_cast<int>(blockIdx.x); item < total_work;
             item += static_cast<int>(gridDim.x)) {
            const int tile_idx  = item / kRowBlocks;
            const int rblk      = item - tile_idx * kRowBlocks;
            const int2 meta     = __ldg(tile_meta + tile_idx);
            const int g_idx     = meta.x;
            const int entry0    = meta.y;
            const int block     = __ldg(group_expert + g_idx);
            const int g_end     = __ldg(group_start + g_idx + 1);
            const int n_entries = (g_end - entry0) < Cfg::kTT ? (g_end - entry0) : Cfg::kTT;

            int my_tok = 0;
            if constexpr (Cfg::kIsGateUp) {
                if (p_lane < n_entries) { my_tok = __ldg(tok_of + entry0 + p_lane); }
            }

            constexpr int kScaleTasks = Cfg::kRows * 2;
            constexpr int kActTasks   = Cfg::kTT * 16;

#pragma unroll 1
            for (int sk = 0; sk < Cfg::kStagesK; ++sk) {
                const int s            = fill_step % Cfg::kStages;
                const std::uint32_t ph = 1u ^ ((static_cast<unsigned>(fill_step) / Cfg::kStages) & 1u);
                tma_w4a16::bar_wait(&empty[s], ph);

                std::uint8_t* W_s = w_base + s * Cfg::kWSlotBytes;
                std::uint8_t* S_s = s_base + s * Cfg::kSSlotBytes;
                std::uint8_t* A_s = a_base + s * Cfg::kASlotBytes;

                // 1. Async 2D TMA load of Weight Codes (64B swizzled)
                if (p_tid == 0) {
                    tma_w4a16::mbar_expect_tx(&full[s], static_cast<std::uint32_t>(Cfg::kWSlotBytes));
                    const std::int32_t c0 = sk * 64;
                    if constexpr (Cfg::kIsGateUp) {
                        const std::int32_t c1_up =
                            block * (2 * kIntermediate) + rblk * kLogicalPerCta;
                        tma_w4a16::tma_load_2d(W_s, &w_tma, c0, c1_up, &full[s]);
                        tma_w4a16::tma_load_2d(W_s + kLogicalPerCta * Cfg::kWRowStride, &w_tma, c0,
                                               c1_up + kIntermediate, &full[s]);
                    } else {
                        const std::int32_t c1 = block * kHidden + rblk * kLogicalPerCta;
                        tma_w4a16::tma_load_2d(W_s, &w_tma, c0, c1, &full[s]);
                    }
                }

                // 2. Async cp.async load of Weight Scales (`Cfg::kRows * 2` x 4B)
                for (int idx = p_tid; idx < kScaleTasks; idx += kProdThreads) {
                    const int sr    = idx >> 1;
                    const int u     = idx & 1;
                    const int k64   = sk * 2 + u;
                    const bool ok_s = (Cfg::kK % 128 == 0) || (k64 < kKPer64);
                    int g_row_scale = 0;
                    if constexpr (Cfg::kIsGateUp) {
                        const int j0 = rblk * kLogicalPerCta;
                        const int lr = (sr < kLogicalPerCta)
                                           ? (j0 + sr)
                                           : (kIntermediate + j0 + (sr - kLogicalPerCta));
                        g_row_scale  = block * (2 * kIntermediate) + lr;
                    } else {
                        g_row_scale = block * kHidden + rblk * kLogicalPerCta + sr;
                    }
                    const auto* src =
                        scales + (ok_s ? tma_w4a16::nvfp4_k64_scale_offset(g_row_scale, k64, kKPer64)
                                       : 0);
                    cp_async_zfill<4, Cache::ca>(S_s + sr * Cfg::kSRowStride + u * 4, src,
                                                 ok_s ? 4 : 0);
                }

                // 3. Async cp.async load of BF16 Activations (`Cfg::kTT * 16` x 16B)
                for (int idx = p_tid; idx < kActTasks; idx += kProdThreads) {
                    const int e       = idx >> 4;
                    const int chunk16 = idx & 15;
                    const int k0      = sk * 128 + chunk16 * 8;
                    const bool ok     = (e < n_entries) && ((Cfg::kK % 128 == 0) || (k0 < Cfg::kK));
                    void* dst         = A_s + e * Cfg::kAStride + chunk16 * 16;
                    if constexpr (Cfg::kIsGateUp) {
                        const int tok   = __shfl_sync(kFullWarpMask, my_tok, e);
                        const auto* src = x_bf16 + static_cast<std::int64_t>(ok ? tok : 0) * Cfg::kK +
                                          (ok ? k0 : 0);
                        cp_async_zfill<16, Cache::ca>(dst, src, ok ? 16 : 0);
                    } else {
                        const int entry = ok ? (entry0 + e) : 0;
                        const auto* src = h_act_f16 +
                                          static_cast<std::int64_t>(entry) * Cfg::kK +
                                          (ok ? k0 : 0);
                        cp_async_zfill<16, Cache::ca>(dst, src, ok ? 16 : 0);
                    }
                }

                tma_w4a16::cp_arrive(&full[s]);
                ++fill_step;
            }
        }
        return;
    }

    // Consumer warps (`kCW` warps)
    if constexpr (!Cfg::kIsGateUp && FusedCombine) {
        if (total_tiles == 0) {
            for (int rb = static_cast<int>(blockIdx.x); rb < kRowBlocks;
                 rb += static_cast<int>(gridDim.x)) {
                finalize_rblk_to_destination<kLogicalPerCta, Cfg::kCW * 32, Overwrite>(
                    rb, tid, tokens, partials, ids, slot_of_expert, shared_scale, shared_output,
                    destination);
            }
            tma_w4a16::bar_sync(1, Cfg::kCW * 32);
            pdl::trigger_dependents();
            return;
        }
    }

    const int g             = lane >> 2;
    const int c             = lane & 3;
    const int x2_col_in_k64 = ((lane >> 3) & 1) * 16;
    const int x4_col_in_k64 = (lane >> 4) * 16;
    const int x4_row_in_m16 = (lane & 7) + (((lane >> 3) & 1) << 3);
    int consume_step        = 0;

    for (int item = static_cast<int>(blockIdx.x); item < total_work;
         item += static_cast<int>(gridDim.x)) {
        const int tile_idx  = item / kRowBlocks;
        const int rblk      = item - tile_idx * kRowBlocks;
        const int2 meta     = __ldg(tile_meta + tile_idx);
        const int g_idx     = meta.x;
        const int entry0    = meta.y;
        const int block     = __ldg(group_expert + g_idx);
        const int g_end     = __ldg(group_start + g_idx + 1);
        const int n_entries = (g_end - entry0) < Cfg::kTT ? (g_end - entry0) : Cfg::kTT;

        float acc[Cfg::kNC][4];
#pragma unroll
        for (int nb = 0; nb < Cfg::kNC; ++nb) {
            acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
        }

#pragma unroll 1
        for (int sk = 0; sk < Cfg::kStagesK; ++sk) {
            const int s            = consume_step % Cfg::kStages;
            const std::uint32_t ph = (static_cast<unsigned>(consume_step) / Cfg::kStages) & 1u;
            tma_w4a16::bar_wait(&full[s], ph);

            const std::uint8_t* W_s = w_base + s * Cfg::kWSlotBytes;
            const std::uint8_t* S_s = s_base + s * Cfg::kSSlotBytes;
            const std::uint8_t* A_s = a_base + s * Cfg::kASlotBytes;
            auto* asf_bytes         = reinterpret_cast<std::uint8_t*>(asf_base);

            // Cooperative 3-term residual BF16 -> NVFP4 activation quantization across whole consumer
            // warps (100% full-warp execution, zero shfl divergence).
            if (tid < Cfg::kTT * 8) {
                const int r = tid >> 3;
                const int q = tid & 7;
                float vals[16];
                float block_max = 0.0f;
                if (r < n_entries) {
                    if constexpr (Cfg::kIsGateUp) {
                        const auto* src_row = reinterpret_cast<const __nv_bfloat16*>(
                                                  A_s + r * Cfg::kAStride) +
                                              q * 16;
                        const uint4 lo             = *reinterpret_cast<const uint4*>(src_row);
                        const uint4 hi             = *reinterpret_cast<const uint4*>(src_row + 8);
                        const std::uint32_t w[8]   = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 f = __bfloat1622float2(
                                *reinterpret_cast<const __nv_bfloat162*>(&w[i]));
                            vals[2 * i]     = f.x;
                            vals[2 * i + 1] = f.y;
                            block_max       = fmaxf(block_max, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                    } else {
                        const auto* src_row = reinterpret_cast<const __half*>(
                                                  A_s + r * Cfg::kAStride) +
                                              q * 16;
                        const uint4 lo             = *reinterpret_cast<const uint4*>(src_row);
                        const uint4 hi             = *reinterpret_cast<const uint4*>(src_row + 8);
                        const std::uint32_t w[8]   = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 f = __half22float2(
                                *reinterpret_cast<const __half2*>(&w[i]));
                            vals[2 * i]     = f.x;
                            vals[2 * i + 1] = f.y;
                            block_max       = fmaxf(block_max, fmaxf(fabsf(f.x), fabsf(f.y)));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { vals[i] = 0.0f; }
                }

                float stage_max = block_max;
                stage_max = fmaxf(stage_max, __shfl_xor_sync(kFullWarpMask, stage_max, 1));
                stage_max = fmaxf(stage_max, __shfl_xor_sync(kFullWarpMask, stage_max, 2));
                stage_max = fmaxf(stage_max, __shfl_xor_sync(kFullWarpMask, stage_max, 4));
                const bool nonzero = isfinite(stage_max) && (stage_max > 1.0e-20f);
                const float ps     = nonzero ? (2640.0f / stage_max) : 0.0f;
                const float inv_ps = nonzero ? (stage_max * (1.0f / 2640.0f)) : 0.0f;
                if (q == 0) { a_inv_ps[r] = inv_ps; }
                if (nonzero) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { vals[i] *= ps; }
                }

                const int phys_seg = (q >> 1) ^ ((r >> 1) & 3);
                const int aq_byte  = r * 64 + phys_seg * 16 + (q & 1) * 8;
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    std::uint32_t c_lo = 0u, c_hi = 0u;
                    std::uint8_t sb = 0u;
                    if (nonzero) {
                        if (m < 2) {
                            tma_w4a16::quant_k16_e2m1_residual<true>(vals, c_lo, c_hi, sb);
                        } else {
                            tma_w4a16::quant_k16_e2m1_residual<false>(vals, c_lo, c_hi, sb);
                        }
                    }
                    *reinterpret_cast<uint2*>(aq_base + m * Cfg::kActRows * 64 + aq_byte) =
                        make_uint2(c_lo, c_hi);
                    asf_bytes[(m * Cfg::kActRows + r) * 8 + q] = sb;
                }
            } else if constexpr (Cfg::kTT == 4) {
                // Zero-fill padded entries 4..7 so ldmatrix_x2/sfb in nc=0 never sees uninit SMEM.
                if (tid < 64) {
                    const int zr       = 4 + ((tid - 32) >> 3);
                    const int zq       = tid & 7;
                    const int phys_seg = (zq >> 1) ^ ((zr >> 1) & 3);
                    const int aq_byte  = zr * 64 + phys_seg * 16 + (zq & 1) * 8;
                    if (zq == 0) { a_inv_ps[zr] = 0.0f; }
#pragma unroll
                    for (int m = 0; m < 3; ++m) {
                        *reinterpret_cast<uint2*>(aq_base + m * Cfg::kActRows * 64 + aq_byte) =
                            make_uint2(0u, 0u);
                        asf_bytes[(m * Cfg::kActRows + zr) * 8 + zq] = 0u;
                    }
                }
            }
            tma_w4a16::bar_sync(1, Cfg::kCW * 32);

            float k_acc[Cfg::kNC][4];
#pragma unroll
            for (int nb = 0; nb < Cfg::kNC; ++nb) {
                k_acc[nb][0] = k_acc[nb][1] = k_acc[nb][2] = k_acc[nb][3] = 0.0f;
            }

#pragma unroll
            for (int k64 = 0; k64 < 2; ++k64) {
                if ((Cfg::kK % 128 == 0) || (sk * 2 + k64 < kKPer64)) {
                    unsigned a0, a1, a2, a3, sfa;
                    if constexpr (Cfg::kIsGateUp) {
                        const int col_b   = k64 * 32 + x2_col_in_k64;
                        const int r_up    = 8 * warp + (lane & 7);
                        const int r_gt    = kLogicalPerCta + r_up;
                        const int seg_up  = (col_b >> 4) ^ ((r_up >> 1) & 3);
                        const int seg_gt  = (col_b >> 4) ^ ((r_gt >> 1) & 3);
                        ldmatrix_x2(a0, a2, smem_addr(W_s + r_up * 64 + seg_up * 16));
                        ldmatrix_x2(a1, a3, smem_addr(W_s + r_gt * 64 + seg_gt * 16));
                        const int sfa_row = ((lane & 1) ? kLogicalPerCta : 0) + 8 * warp + g;
                        sfa               = tma_w4a16::sanitize_ue4m3x4(
                            *reinterpret_cast<const std::uint32_t*>(
                                S_s + sfa_row * Cfg::kSRowStride + k64 * 4));
                    } else {
                        const int w_row   = 16 * warp + x4_row_in_m16;
                        const int w_col   = k64 * 32 + x4_col_in_k64;
                        const int w_seg   = (w_col >> 4) ^ ((w_row >> 1) & 3);
                        ldmatrix_x4(a0, a1, a2, a3, smem_addr(W_s + w_row * 64 + w_seg * 16));
                        const int sfa_row = 16 * warp + (((lane & 1) << 3) | g);
                        sfa               = tma_w4a16::sanitize_ue4m3x4(
                            *reinterpret_cast<const std::uint32_t*>(
                                S_s + sfa_row * Cfg::kSRowStride + k64 * 4));
                    }

#pragma unroll
                    for (int m = 0; m < 3; ++m) {
#pragma unroll
                        for (int nb = 0; nb < Cfg::kNC; ++nb) {
                            const int b_row = nb * 8 + (lane & 7);
                            const int b_col = k64 * 32 + x2_col_in_k64;
                            const int b_seg = (b_col >> 4) ^ ((b_row >> 1) & 3);
                            unsigned b0, b1;
                            ldmatrix_x2(b0, b1,
                                        smem_addr(aq_base + m * Cfg::kActRows * 64 + b_row * 64 +
                                                  b_seg * 16));
                            const int sfb_row      = nb * 8 + g;
                            const unsigned sfb_raw = asf_base[(m * Cfg::kActRows + sfb_row) * 2 + k64];
                            const unsigned sfb     = tma_w4a16::sanitize_ue4m3x4(sfb_raw);
                            mma_nvfp4_e4m3(k_acc[nb][0], k_acc[nb][1], k_acc[nb][2], k_acc[nb][3],
                                           a0, a1, a2, a3, b0, b1, sfa, sfb);
                        }
                    }
                }
            }

#pragma unroll
            for (int nb = 0; nb < Cfg::kNC; ++nb) {
                const int col0     = nb * 8 + 2 * c;
                const float ips0   = a_inv_ps[col0];
                const float ips1   = a_inv_ps[col0 + 1];
                acc[nb][0]         = fmaf(k_acc[nb][0], ips0, acc[nb][0]);
                acc[nb][1]         = fmaf(k_acc[nb][1], ips1, acc[nb][1]);
                acc[nb][2]         = fmaf(k_acc[nb][2], ips0, acc[nb][2]);
                acc[nb][3]         = fmaf(k_acc[nb][3], ips1, acc[nb][3]);
            }

            tma_w4a16::fence_reads();
            tma_w4a16::bar_sync(1, Cfg::kCW * 32);
            if (lane == 0) { tma_w4a16::bar_arrive(&empty[s]); }
            ++consume_step;
        }

        if constexpr (Cfg::kIsGateUp) {
            const int ch         = rblk * kLogicalPerCta + 8 * warp + g;
            const float gate_sc  = weight_scales != nullptr ? __ldg(weight_scales + block * 2) : 1.0f;
            const float up_scale =
                weight_scales != nullptr ? __ldg(weight_scales + block * 2 + 1) : 1.0f;
#pragma unroll
            for (int nb = 0; nb < Cfg::kNC; ++nb) {
                const int col0 = nb * 8 + 2 * c;
                const int col1 = col0 + 1;
                if (col0 < n_entries) {
                    const float act0 = gated_clamped(acc[nb][2] * gate_sc, acc[nb][0] * up_scale,
                                                     kSwigluLimit, kActivation);
                    h_act_f16[static_cast<std::int64_t>(entry0 + col0) * kIntermediate + ch] =
                        __float2half_rn(act0);
                }
                if (col1 < n_entries) {
                    const float act1 = gated_clamped(acc[nb][3] * gate_sc, acc[nb][1] * up_scale,
                                                     kSwigluLimit, kActivation);
                    h_act_f16[static_cast<std::int64_t>(entry0 + col1) * kIntermediate + ch] =
                        __float2half_rn(act1);
                }
            }
        } else {
            persistent_down_epilogue<Cfg, FusedCombine, Overwrite>(
                n_entries, entry0, rblk, block, warp, lane, tid, dst_slot, ids, slot_of_expert,
                alpha, weight_scales, acc, partials, rblk_done, total_tiles, shared_scale,
                shared_output, destination, tokens, last_flag_smem);
        }
    }

    tma_w4a16::bar_sync(1, Cfg::kCW * 32);
    pdl::trigger_dependents();
#endif
}

template <bool Overwrite, int Threads = 32>
__global__ void combine_w4a16_kernel(const float* __restrict__ partials,
                                     const int* __restrict__ ids,
                                     const int* __restrict__ slot_of_expert,
                                     const float* __restrict__ shared_scale,
                                     const __nv_bfloat16* __restrict__ shared_output,
                                     __nv_bfloat16* __restrict__ destination, int tokens) {
    static_assert(kTopK <= 32);
    static_assert(Threads == 32 || Threads == 64);
    static_assert(kHidden % (Threads * 2) == 0);
    const int token = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x); // 0..Threads-1 (2*Threads cols/CTA)
    const int lane  = tid & 31;
    const int col   = (static_cast<int>(blockIdx.x) * Threads + tid) * 2;
    if (token >= tokens) {
        pdl::trigger_dependents();
        return;
    }

    pdl::wait_for_dependencies();

    bool ok_k = false;
    if (lane < kTopK) {
        const int e = __ldg(ids + token * kTopK + lane);
        ok_k        = (e >= 0 && e < kExperts) &&
                      ((slot_of_expert == nullptr) || (__ldg(slot_of_expert + e) >= 0));
    }
    const unsigned res_mask = __ballot_sync(kFullWarpMask, ok_k);
    const float shared_sc =
        (kHasShared && shared_output != nullptr) ? __ldg(shared_scale + token) : 0.0f;

    float sum0 = 0.0f, sum1 = 0.0f;
    const std::int64_t tok_off = static_cast<std::int64_t>(token) * kHidden + col;
    if constexpr (!Overwrite) {
        const __nv_bfloat162 dst_v =
            __ldg(reinterpret_cast<const __nv_bfloat162*>(destination + tok_off));
        const float2 f0 = __bfloat1622float2(dst_v);
        sum0            = f0.x;
        sum1            = f0.y;
    }

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        if ((res_mask & (1u << k)) != 0u) {
            const std::int64_t base =
                (static_cast<std::int64_t>(token) * kTopK + k) * kHidden + col;
            const float2 pv = load_vec<float2>(partials + base);
            sum0 += pv.x;
            sum1 += pv.y;
        }
    }

    if constexpr (kHasShared) {
        if (shared_output != nullptr) {
            const __nv_bfloat162 sv =
                __ldg(reinterpret_cast<const __nv_bfloat162*>(shared_output + tok_off));
            const float2 f0 = __bfloat1622float2(sv);
            sum0            = fmaf(shared_sc, f0.x, sum0);
            sum1            = fmaf(shared_sc, f0.y, sum1);
        }
    }

    *reinterpret_cast<__nv_bfloat162*>(destination + tok_off) = __floats2bfloat162_rn(sum0, sum1);
    pdl::trigger_dependents();
}

// Fused T = 2..8 Combine + Inline W8G32_F16S Shared Down (`32` hidden cols/CTA, 8 warps = 4 rows/warp).
// Eliminates the separate W8 shared_down launch, side-stream join barrier, and [hidden, T] HBM roundtrip.
template <bool Overwrite>
__global__ void combine_w4a16_fused_shared_kernel(
    const float* __restrict__ partials, const int* __restrict__ ids,
    const int* __restrict__ slot_of_expert, const float* __restrict__ shared_scale,
    const std::int8_t* __restrict__ shared_down_codes,
    const __half* __restrict__ shared_down_scales, const __nv_bfloat16* __restrict__ shared_act,
    __nv_bfloat16* __restrict__ destination, int tokens) {
    if constexpr (!kHasShared || (kHidden % 32) != 0 || (kSharedIntermediate % 16) != 0) {
        (void)partials;
        (void)ids;
        (void)slot_of_expert;
        (void)shared_scale;
        (void)shared_down_codes;
        (void)shared_down_scales;
        (void)shared_act;
        (void)destination;
        (void)tokens;
        pdl::trigger_dependents();
        return;
    } else {
        static_assert(kTopK <= 32);
        constexpr int kCombRows           = 32;
        constexpr int kSNumU4             = kSharedIntermediate / 16;
        constexpr int kStoredSharedInter  = ((kSharedIntermediate + 127) / 128) * 128;
        constexpr int kStoredSharedGroups = kStoredSharedInter / 32;

        const int token    = static_cast<int>(blockIdx.y);
        const int col_base = static_cast<int>(blockIdx.x) * kCombRows;
        if (token >= tokens) {
            pdl::trigger_dependents();
            return;
        }

        const int tid  = static_cast<int>(threadIdx.x); // 0..255
        const int warp = tid >> 5;                      // 0..7
        const int lane = tid & 31;

        __shared__ __align__(16) __nv_bfloat16 s_act[kSharedIntermediate];
        __shared__ float s_shared[kCombRows];

        pdl::wait_for_dependencies();

        const __nv_bfloat16* tok_act =
            shared_act + static_cast<std::int64_t>(token) * kSharedIntermediate;
        for (int i = tid; i < kSharedIntermediate / 8; i += 256) {
            *reinterpret_cast<uint4*>(&s_act[i * 8]) =
                __ldg(reinterpret_cast<const uint4*>(tok_act) + i);
        }
        __syncthreads();

        const int row_base = col_base + warp * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row     = row_base + r;
            float s_acc       = 0.0f;
            const std::int64_t row64 = static_cast<std::int64_t>(row);
            for (int c = lane; c < kSNumU4; c += 32) {
                const int4 dw = __ldg(
                    reinterpret_cast<const int4*>(shared_down_codes + row64 * kStoredSharedInter) +
                    c);
                const float ds =
                    __half2float(__ldg(shared_down_scales + row64 * kStoredSharedGroups + (c >> 1)));
                const std::int64_t ab = static_cast<std::int64_t>(c) * 16;
                const uint4 a0        = *reinterpret_cast<const uint4*>(&s_act[ab]);
                const uint4 a1        = *reinterpret_cast<const uint4*>(&s_act[ab + 8]);
                s_acc                 = w8g32_dot8(dw.x, dw.y, ds, a0, s_acc);
                s_acc                 = w8g32_dot8(dw.z, dw.w, ds, a1, s_acc);
            }
            s_acc = warp_reduce_sum(s_acc);
            if (lane == 0) { s_shared[warp * 4 + r] = s_acc; }
        }
        __syncthreads();

        if (warp == 0) {
            bool ok_k = false;
            if (lane < kTopK) {
                const int e = __ldg(ids + token * kTopK + lane);
                ok_k        = (e >= 0 && e < kExperts) &&
                              ((slot_of_expert == nullptr) || (__ldg(slot_of_expert + e) >= 0));
            }
            const unsigned res_mask    = __ballot_sync(kFullWarpMask, ok_k);
            const float shared_sc      = __ldg(shared_scale + token);
            const int out_col          = col_base + lane;
            const std::int64_t tok_off = static_cast<std::int64_t>(token) * kHidden + out_col;
            float val = Overwrite ? 0.0f : __bfloat162float(__ldg(destination + tok_off));
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                if ((res_mask & (1u << k)) != 0u) {
                    const std::int64_t base =
                        (static_cast<std::int64_t>(token) * kTopK + k) * kHidden + out_col;
                    val += __ldg(partials + base);
                }
            }
            val = fmaf(shared_sc, __bfloat162float(__float2bfloat16_rn(s_shared[lane])), val);
            destination[tok_off] = __float2bfloat16_rn(val);
        }
    }
    pdl::trigger_dependents();
}

// --- Concurrent Side-Stream W8G32_F16S Shared GateUp (Supports swiglu_limit & GeluTanh) --------

template <int MaxT>
__global__ void shared_w8_gate_up_small_kernel(const __nv_bfloat16* __restrict__ x,
                                               const std::int8_t* __restrict__ codes,
                                               const __half* __restrict__ scales,
                                               __nv_bfloat16* __restrict__ activation,
                                               int tokens) {
    if constexpr (!kHasShared) {
        (void)x;
        (void)codes;
        (void)scales;
        (void)activation;
        (void)tokens;
        pdl::trigger_dependents();
        return;
    } else {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int row  = static_cast<int>(blockIdx.x) * 2 + warp;
        if (row >= kSharedIntermediate) {
            pdl::trigger_dependents();
            return;
        }

        const std::int64_t g_row          = row;
        const std::int64_t u_row          = row + kSharedIntermediate;
        constexpr int kStoredHidden       = ((kHidden + 127) / 128) * 128;
        constexpr int kStoredHiddenGroups = kStoredHidden / 32;
        constexpr int kNumU4              = kHidden / 16; // 16 int8 per uint4

        float acc_g[MaxT] = {};
        float acc_u[MaxT] = {};

        for (int c = lane; c < kNumU4; c += 32) {
            const int4 gw =
                __ldg(reinterpret_cast<const int4*>(codes + g_row * kStoredHidden) + c);
            const int4 uw =
                __ldg(reinterpret_cast<const int4*>(codes + u_row * kStoredHidden) + c);
            const float gs =
                __half2float(__ldg(scales + g_row * kStoredHiddenGroups + (c >> 1)));
            const float us =
                __half2float(__ldg(scales + u_row * kStoredHiddenGroups + (c >> 1)));

            const std::int32_t g32[4] = {gw.x, gw.y, gw.z, gw.w};
            const std::int32_t u32[4] = {uw.x, uw.y, uw.z, uw.w};
            float gf[16];
            float uf[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::int32_t gword = g32[i];
                const std::int32_t uword = u32[i];
                gf[i * 4 + 0] = static_cast<float>(static_cast<std::int8_t>(gword)) * gs;
                gf[i * 4 + 1] = static_cast<float>(static_cast<std::int8_t>(gword >> 8)) * gs;
                gf[i * 4 + 2] = static_cast<float>(static_cast<std::int8_t>(gword >> 16)) * gs;
                gf[i * 4 + 3] = static_cast<float>(static_cast<std::int8_t>(gword >> 24)) * gs;
                uf[i * 4 + 0] = static_cast<float>(static_cast<std::int8_t>(uword)) * us;
                uf[i * 4 + 1] = static_cast<float>(static_cast<std::int8_t>(uword >> 8)) * us;
                uf[i * 4 + 2] = static_cast<float>(static_cast<std::int8_t>(uword >> 16)) * us;
                uf[i * 4 + 3] = static_cast<float>(static_cast<std::int8_t>(uword >> 24)) * us;
            }

#pragma unroll
            for (int bt = 0; bt < MaxT; ++bt) {
                if (MaxT == 1 || bt < tokens) {
                    const std::int64_t xb = static_cast<std::int64_t>(bt) * kHidden + c * 16;
                    const uint4 x0        = __ldg(reinterpret_cast<const uint4*>(x + xb));
                    const uint4 x1        = __ldg(reinterpret_cast<const uint4*>(x + xb + 8));
                    const auto* xp0       = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const auto* xp1       = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const auto* xp  = (i < 2) ? (xp0 + i * 2) : (xp1 + (i - 2) * 2);
                        const float2 f0 = __bfloat1622float2(xp[0]);
                        const float2 f1 = __bfloat1622float2(xp[1]);
                        acc_g[bt] = fmaf(gf[i * 4 + 0], f0.x, acc_g[bt]);
                        acc_g[bt] = fmaf(gf[i * 4 + 1], f0.y, acc_g[bt]);
                        acc_g[bt] = fmaf(gf[i * 4 + 2], f1.x, acc_g[bt]);
                        acc_g[bt] = fmaf(gf[i * 4 + 3], f1.y, acc_g[bt]);
                        acc_u[bt] = fmaf(uf[i * 4 + 0], f0.x, acc_u[bt]);
                        acc_u[bt] = fmaf(uf[i * 4 + 1], f0.y, acc_u[bt]);
                        acc_u[bt] = fmaf(uf[i * 4 + 2], f1.x, acc_u[bt]);
                        acc_u[bt] = fmaf(uf[i * 4 + 3], f1.y, acc_u[bt]);
                    }
                }
            }
        }

#pragma unroll
        for (int bt = 0; bt < MaxT; ++bt) {
            if (MaxT == 1 || bt < tokens) {
                const float gsum = warp_reduce_sum(acc_g[bt]);
                const float usum = warp_reduce_sum(acc_u[bt]);
                if (lane == 0) {
                    activation[static_cast<std::int64_t>(bt) * kSharedIntermediate + row] =
                        __float2bfloat16_rn(gated_clamped(gsum, usum, kSwigluLimit, kActivation));
                }
            }
        }
    }
    pdl::trigger_dependents();
}

template <int BN, int EpCols>
union SharedW8Storage {
    struct {
        std::int8_t W[2][64][80]; // 80B stride -> 0 bank conflicts
        std::uint16_t S[2][64][4];
        std::uint16_t X[2][BN][72]; // 144B stride -> 0 bank conflicts
    } pipe;
    std::uint16_t E[BN][EpCols];
};

__device__ __forceinline__ std::uint32_t load_w8_bf16x2(const std::int8_t* ptr, int offset,
                                                        float sc) {
    const auto pair = *reinterpret_cast<const std::int16_t*>(ptr + offset);
    const float v0  = static_cast<float>(static_cast<std::int8_t>(pair)) * sc;
    const float v1  = static_cast<float>(static_cast<std::int8_t>(pair >> 8)) * sc;
    return tma_w4a16::float2_to_bf16x2_u32(v0, v1);
}

template <int BN>
__device__ __forceinline__ void w8_mma_kstep(const std::int8_t (&W_s)[64][80],
                                             const std::uint16_t (&S_s)[64][4],
                                             const std::uint16_t (&X_s)[BN][72], int ra, int rb,
                                             int c, int g, float (&acc)[BN / 8][4]) {
    const float sa0 = __half2float(*reinterpret_cast<const __half*>(&S_s[ra][0]));
    const float sa1 = __half2float(*reinterpret_cast<const __half*>(&S_s[ra][1]));
    const float sb0 = __half2float(*reinterpret_cast<const __half*>(&S_s[rb][0]));
    const float sb1 = __half2float(*reinterpret_cast<const __half*>(&S_s[rb][1]));

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float sa         = (m < 2) ? sa0 : sa1;
        const float sb         = (m < 2) ? sb0 : sb1;
        const std::uint32_t a0 = load_w8_bf16x2(&W_s[ra][0], m * 16 + 2 * c, sa);
        const std::uint32_t a1 = load_w8_bf16x2(&W_s[rb][0], m * 16 + 2 * c, sb);
        const std::uint32_t a2 = load_w8_bf16x2(&W_s[ra][0], m * 16 + 8 + 2 * c, sa);
        const std::uint32_t a3 = load_w8_bf16x2(&W_s[rb][0], m * 16 + 8 + 2 * c, sb);
#pragma unroll
        for (int nb = 0; nb < BN / 8; ++nb) {
            const auto* b_ptr =
                reinterpret_cast<const std::uint32_t*>(&X_s[nb * 8 + g][m * 16 + 2 * c]);
            mma_bf16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0, a1, a2, a3, b_ptr[0],
                     b_ptr[4]);
        }
    }
}

template <int BN>
__global__ void shared_w8_gate_up_mma_kernel(const __nv_bfloat16* __restrict__ x,
                                             const std::int8_t* __restrict__ codes,
                                             const __half* __restrict__ scales,
                                             __nv_bfloat16* __restrict__ activation, int tokens) {
    if constexpr (!kHasShared) {
        (void)x;
        (void)codes;
        (void)scales;
        (void)activation;
        (void)tokens;
        pdl::trigger_dependents();
        return;
    } else {
        constexpr int kBK    = 64;
        constexpr int kNC    = BN / 8;
        constexpr int kEpStr = 40; // 32 cols + 8 pad -> 16B aligned rows
        __shared__ __align__(16) SharedW8Storage<BN, kEpStr> smem;

        const int j0   = static_cast<int>(blockIdx.x) * 32;
        const int t0   = static_cast<int>(blockIdx.y) * BN;
        const int tid  = static_cast<int>(threadIdx.x); // 0..127
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g    = lane >> 2;
        const int c    = lane & 3;
        constexpr int kStoredHidden = ((kHidden + 127) / 128) * 128;
        constexpr int kGroups       = kStoredHidden / 32;
        constexpr int kSteps        = kHidden / kBK;
        constexpr int kXTotal       = BN * 8;
        constexpr int kXIters       = (kXTotal + 127) / 128;

        auto issue_stage = [&](int stage, int step) {
            const int k0 = step * kBK;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int idx   = u * 128 + tid;
                const int r     = idx >> 2;
                const int ch16  = idx & 3;
                const int gr    = (r < 32) ? (j0 + r) : (kSharedIntermediate + j0 + (r - 32));
                const auto* src =
                    codes + static_cast<std::int64_t>(gr) * kStoredHidden + k0 + ch16 * 16;
                cp_async<16, Cache::cg>(&smem.pipe.W[stage][r][ch16 * 16], src);
            }
            if (tid < 64) {
                const int gr = (tid < 32) ? (j0 + tid) : (kSharedIntermediate + j0 + (tid - 32));
                const auto* src = scales + static_cast<std::int64_t>(gr) * kGroups + step * 2;
                cp_async<4, Cache::ca>(&smem.pipe.S[stage][tid][0], src);
            }
#pragma unroll
            for (int u = 0; u < kXIters; ++u) {
                const int idx = u * 128 + tid;
                if (kXTotal >= 128 || idx < kXTotal) {
                    const int tok_r = idx >> 3;
                    const int ch8   = idx & 7;
                    const bool ok   = (t0 + tok_r) < tokens;
                    const auto* src =
                        ok ? (x + static_cast<std::int64_t>(t0 + tok_r) * kHidden + k0 + ch8 * 8)
                           : x;
                    cp_async_zfill<16, Cache::ca>(&smem.pipe.X[stage][tok_r][ch8 * 8], src,
                                                  ok ? 16 : 0);
                }
            }
            cp_commit();
        };

        float acc[kNC][4];
#pragma unroll
        for (int nb = 0; nb < kNC; ++nb) {
            acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
        }

        const int ra = 8 * warp + g;
        const int rb = 32 + 8 * warp + g;

        issue_stage(0, 0);
        for (int step = 0; step < kSteps; ++step) {
            const int cur = step & 1;
            if (step + 1 < kSteps) {
                issue_stage(cur ^ 1, step + 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            w8_mma_kstep<BN>(smem.pipe.W[cur], smem.pipe.S[cur], smem.pipe.X[cur], ra, rb, c, g,
                             acc);
            __syncthreads();
        }

        const int ch_local = 8 * warp + g;
#pragma unroll
        for (int nb = 0; nb < kNC; ++nb) {
            const int lt0 = nb * 8 + 2 * c;
            *reinterpret_cast<__nv_bfloat16*>(&smem.E[lt0][ch_local]) = __float2bfloat16_rn(
                gated_clamped(acc[nb][0], acc[nb][2], kSwigluLimit, kActivation));
            *reinterpret_cast<__nv_bfloat16*>(&smem.E[lt0 + 1][ch_local]) = __float2bfloat16_rn(
                gated_clamped(acc[nb][1], acc[nb][3], kSwigluLimit, kActivation));
        }
        __syncthreads();

        constexpr int kEpStores = BN * 4;
        for (int idx = tid; idx < kEpStores; idx += 128) {
            const int lt  = idx >> 2;
            const int ch8 = (idx & 3) * 8;
            const int tok = t0 + lt;
            if (tok < tokens) {
                store_vec(activation + static_cast<std::int64_t>(tok) * kSharedIntermediate + j0 +
                              ch8,
                          *reinterpret_cast<const uint4*>(&smem.E[lt][ch8]));
            }
        }
    }
    pdl::trigger_dependents();
}

template <int MaxT>
__global__ void shared_w8_down_small_kernel(const __nv_bfloat16* __restrict__ activation,
                                            const std::int8_t* __restrict__ codes,
                                            const __half* __restrict__ scales,
                                            __nv_bfloat16* __restrict__ out, int tokens) {
    if constexpr (!kHasShared) {
        (void)activation;
        (void)codes;
        (void)scales;
        (void)out;
        (void)tokens;
        pdl::trigger_dependents();
        return;
    } else {
        // 8 lanes per row, 16 rows per 128-thread CTA -> kNumU4 = 40 / 8 = 5 exact passes (0 idle
        // lanes on qwen4exp) and 4x fewer blocks contending with routed experts on small T.
        const int tid      = static_cast<int>(threadIdx.x);
        const int row_id   = tid >> 3; // 0..15
        const int sub_lane = tid & 7;  // 0..7
        const int row      = static_cast<int>(blockIdx.x) * 16 + row_id;
        const bool row_ok  = (row < kHidden);

        constexpr int kNumU4              = kSharedIntermediate / 16;
        constexpr int kStoredSharedInter  = ((kSharedIntermediate + 127) / 128) * 128;
        constexpr int kStoredSharedGroups = kStoredSharedInter / 32;

        float acc[MaxT] = {};

        if (row_ok) {
            for (int c = sub_lane; c < kNumU4; c += 8) {
                const int4 dw = __ldg(
                    reinterpret_cast<const int4*>(
                        codes + static_cast<std::int64_t>(row) * kStoredSharedInter) +
                    c);
                const float ds = __half2float(
                    __ldg(scales + static_cast<std::int64_t>(row) * kStoredSharedGroups + (c >> 1)));
                const std::int32_t w32[4] = {dw.x, dw.y, dw.z, dw.w};
                float df[16];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const std::int32_t word = w32[i];
                    df[i * 4 + 0] = static_cast<float>(static_cast<std::int8_t>(word)) * ds;
                    df[i * 4 + 1] = static_cast<float>(static_cast<std::int8_t>(word >> 8)) * ds;
                    df[i * 4 + 2] = static_cast<float>(static_cast<std::int8_t>(word >> 16)) * ds;
                    df[i * 4 + 3] = static_cast<float>(static_cast<std::int8_t>(word >> 24)) * ds;
                }

#pragma unroll
                for (int bt = 0; bt < MaxT; ++bt) {
                    if (MaxT == 1 || bt < tokens) {
                        const std::int64_t ab =
                            static_cast<std::int64_t>(bt) * kSharedIntermediate + c * 16;
                        const uint4 a0  = __ldg(reinterpret_cast<const uint4*>(activation + ab));
                        const uint4 a1  = __ldg(reinterpret_cast<const uint4*>(activation + ab + 8));
                        const auto* ap0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                        const auto* ap1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const auto* ap  = (i < 2) ? (ap0 + i * 2) : (ap1 + (i - 2) * 2);
                            const float2 f0 = __bfloat1622float2(ap[0]);
                            const float2 f1 = __bfloat1622float2(ap[1]);
                            acc[bt]         = fmaf(df[i * 4 + 0], f0.x, acc[bt]);
                            acc[bt]         = fmaf(df[i * 4 + 1], f0.y, acc[bt]);
                            acc[bt]         = fmaf(df[i * 4 + 2], f1.x, acc[bt]);
                            acc[bt]         = fmaf(df[i * 4 + 3], f1.y, acc[bt]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int bt = 0; bt < MaxT; ++bt) {
            if (MaxT == 1 || bt < tokens) {
                float sum = acc[bt];
#pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    sum += __shfl_down_sync(kFullWarpMask, sum, off);
                }
                if (sub_lane == 0 && row_ok) {
                    out[static_cast<std::int64_t>(bt) * kHidden + row] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
    pdl::trigger_dependents();
}

template <int BN>
__global__ void shared_w8_down_mma_kernel(const __nv_bfloat16* __restrict__ activation,
                                          const std::int8_t* __restrict__ codes,
                                          const __half* __restrict__ scales,
                                          __nv_bfloat16* __restrict__ out, int tokens) {
    if constexpr (!kHasShared) {
        (void)activation;
        (void)codes;
        (void)scales;
        (void)out;
        (void)tokens;
        pdl::trigger_dependents();
        return;
    } else {
        constexpr int kBM    = 64;
        constexpr int kBK    = 64;
        constexpr int kNC    = BN / 8;
        constexpr int kEpStr = 72; // 64 cols + 8 pad -> 16B aligned rows
        __shared__ __align__(16) SharedW8Storage<BN, kEpStr> smem;

        const int r0   = static_cast<int>(blockIdx.x) * kBM;
        const int t0   = static_cast<int>(blockIdx.y) * BN;
        const int tid  = static_cast<int>(threadIdx.x); // 0..127
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g    = lane >> 2;
        const int c    = lane & 3;
        constexpr int kStoredSharedInter = ((kSharedIntermediate + 127) / 128) * 128;
        constexpr int kGroups            = kStoredSharedInter / 32;
        constexpr int kSteps             = kSharedIntermediate / kBK;
        constexpr int kATotal            = BN * 8;
        constexpr int kAIters            = (kATotal + 127) / 128;

        auto issue_stage = [&](int stage, int step) {
            const int k0 = step * kBK;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int idx  = u * 128 + tid;
                const int r    = idx >> 2;
                const int ch16 = idx & 3;
                const auto* src =
                    codes + static_cast<std::int64_t>(r0 + r) * kStoredSharedInter + k0 + ch16 * 16;
                cp_async<16, Cache::cg>(&smem.pipe.W[stage][r][ch16 * 16], src);
            }
            if (tid < 64) {
                const auto* src = scales + static_cast<std::int64_t>(r0 + tid) * kGroups + step * 2;
                cp_async<4, Cache::ca>(&smem.pipe.S[stage][tid][0], src);
            }
#pragma unroll
            for (int u = 0; u < kAIters; ++u) {
                const int idx = u * 128 + tid;
                if (kATotal >= 128 || idx < kATotal) {
                    const int tok_r = idx >> 3;
                    const int ch8   = idx & 7;
                    const bool ok   = (t0 + tok_r) < tokens;
                    const auto* src = ok ? (activation +
                                            static_cast<std::int64_t>(t0 + tok_r) *
                                                kSharedIntermediate +
                                            k0 + ch8 * 8)
                                         : activation;
                    cp_async_zfill<16, Cache::ca>(&smem.pipe.X[stage][tok_r][ch8 * 8], src,
                                                  ok ? 16 : 0);
                }
            }
            cp_commit();
        };

        float acc[kNC][4];
#pragma unroll
        for (int nb = 0; nb < kNC; ++nb) {
            acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
        }

        const int ra = 16 * warp + g;
        const int rb = 16 * warp + 8 + g;

        issue_stage(0, 0);
        for (int step = 0; step < kSteps; ++step) {
            const int cur = step & 1;
            if (step + 1 < kSteps) {
                issue_stage(cur ^ 1, step + 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            w8_mma_kstep<BN>(smem.pipe.W[cur], smem.pipe.S[cur], smem.pipe.X[cur], ra, rb, c, g,
                             acc);
            __syncthreads();
        }

#pragma unroll
        for (int nb = 0; nb < kNC; ++nb) {
            const int lt0 = nb * 8 + 2 * c;
            *reinterpret_cast<__nv_bfloat16*>(&smem.E[lt0][ra])     = __float2bfloat16_rn(acc[nb][0]);
            *reinterpret_cast<__nv_bfloat16*>(&smem.E[lt0][rb])     = __float2bfloat16_rn(acc[nb][2]);
            *reinterpret_cast<__nv_bfloat16*>(&smem.E[lt0 + 1][ra]) = __float2bfloat16_rn(acc[nb][1]);
            *reinterpret_cast<__nv_bfloat16*>(&smem.E[lt0 + 1][rb]) = __float2bfloat16_rn(acc[nb][3]);
        }
        __syncthreads();

        constexpr int kEpStores = BN * 8;
        for (int idx = tid; idx < kEpStores; idx += 128) {
            const int lt  = idx >> 3;
            const int ch8 = (idx & 7) * 8;
            const int tok = t0 + lt;
            if (tok < tokens) {
                store_vec(out + static_cast<std::int64_t>(tok) * kHidden + r0 + ch8,
                          *reinterpret_cast<const uint4*>(&smem.E[lt][ch8]));
            }
        }
    }
    pdl::trigger_dependents();
}

// --- Per-Geometry Entry Points -----------------------------------------------------------------

template <int TT, bool SmallT = (TT < 8)>
void launch_w4a16_persistent_slice(int tokens, const int* ids, const int* slot_of_expert,
                                   const PreparedSparseMoeWeights& weights,
                                   const __nv_bfloat16* x_ptr, __half* x_f16, const float* alpha,
                                   const float* shared_scale,
                                   const __nv_bfloat16* shared_output,
                                   __nv_bfloat16* destination, int* n_groups, int* n_tiles,
                                   int* group_expert, int* group_start, int* dst_slot, int* tok_of,
                                   int2* tile_meta, void* h_act_raw, float* partials,
                                   int* rblk_done, bool need_plan_only, bool convert_x,
                                   bool use_nvfp4_mma, bool use_fused_combine,
                                   SparseMoeEpilogue epilogue,
                                   const SparseMoeSharedJoin* shared_join, cudaStream_t stream,
                                   const std::int8_t* fused_shared_down_codes = nullptr,
                                   const __half* fused_shared_down_scales     = nullptr) {
    auto* h_act_f16  = static_cast<__half*>(h_act_raw);

    constexpr int kDownRows = SmallT ? 32 : 64;
    const int clear_rblks   = use_fused_combine ? (kHidden / kDownRows) : 0;

    if (need_plan_only) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(1), dim3(512), 0, stream}, plan_only_kernel<TT>, ids, slot_of_expert, tokens,
            n_groups, n_tiles, group_expert, group_start, dst_slot, tok_of, tile_meta,
            nullptr, 0, use_fused_combine ? rblk_done : nullptr, clear_rblks));
    }

    if (!use_nvfp4_mma && convert_x) {
        const int total_u4  = (tokens * kHidden) / 8;
        const int conv_grid = (total_u4 + 255) / 256;
        CUDA_CHECK(pdl::launch_dependent({dim3(conv_grid), dim3(256), 0, stream},
                                         bf16_to_f16_kernel, x_ptr, x_f16, total_u4));
    }

    auto resolve_blocks = [&]<class Kernel>(Kernel* kernel, int threads, int smem_bytes) -> int {
        CUDA_CHECK(set_func_attribute_per_device(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 smem_bytes));
        int blocks = cooperative_capacity_per_device(kernel, threads, smem_bytes);
        if (blocks <= 0) { blocks = current_device_sm_count(170); }
        return blocks;
    };

    const auto* gu_codes  = static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata);
    const auto* gu_scales = static_cast<const std::uint8_t*>(weights.routed_gate_up.scales);
    const auto* dn_codes  = static_cast<const std::uint8_t*>(weights.routed_down.qdata);
    const auto* dn_scales = static_cast<const std::uint8_t*>(weights.routed_down.scales);

    if (use_nvfp4_mma) {
        using GateMmaCfg =
            std::conditional_t<(SmallT || TT == 8),
                               tma_w4a16::Nvfp4MmaStageConfig<kHidden, TT, true, 32, 2, 1, 3>,
                               tma_w4a16::Nvfp4MmaStageConfig<kHidden, TT, true, 64, 4, 1, 3>>;
        using DownMmaCfg =
            std::conditional_t<SmallT,
                               tma_w4a16::Nvfp4MmaStageConfig<kIntermediate, TT, false, 32, 2, 1, 3>,
                               tma_w4a16::Nvfp4MmaStageConfig<kIntermediate, TT, false, 64, 4, 1, 3>>;

        auto* gu_kernel = persistent_nvfp4_mma_kernel<GateMmaCfg, false, true>;
        const int gu_blocks =
            resolve_blocks(gu_kernel, GateMmaCfg::kThreads, GateMmaCfg::kSmemBytes);
        const CUtensorMap gu_map = tma_w4a16::cached_w4a16_weight_tma_2d(
            gu_codes, static_cast<std::uint64_t>(kHidden / 2),
            static_cast<std::uint64_t>(weights.routed_gate_up.n), 64,
            static_cast<std::uint32_t>(GateMmaCfg::kRows / 2));

        CUDA_CHECK(pdl::launch_dependent(
            {dim3(gu_blocks), dim3(GateMmaCfg::kThreads), GateMmaCfg::kSmemBytes, stream},
            gu_kernel, gu_map, n_tiles, tile_meta, group_expert, group_start, dst_slot, tok_of,
            gu_scales, weights.routed_gate_up_scale, alpha, x_ptr, h_act_f16, partials,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, tokens));

        if (use_fused_combine && shared_join != nullptr) { shared_join->wait_on(stream); }

        const CUtensorMap dn_map = tma_w4a16::cached_w4a16_weight_tma_2d(
            dn_codes, static_cast<std::uint64_t>(kIntermediate / 2),
            static_cast<std::uint64_t>(weights.routed_down.n), 64,
            static_cast<std::uint32_t>(DownMmaCfg::kRows));
        auto launch_dn = [&]<bool FusedComb, bool Overwrite>() {
            auto* down_kernel  = persistent_nvfp4_mma_kernel<DownMmaCfg, FusedComb, Overwrite>;
            const int smem     = DownMmaCfg::kSmemBytes + (FusedComb ? 16 : 0);
            const int dn_blks  = resolve_blocks(down_kernel, DownMmaCfg::kThreads, smem);
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(dn_blks), dim3(DownMmaCfg::kThreads), smem, stream}, down_kernel, dn_map,
                n_tiles, tile_meta, group_expert, group_start, dst_slot, tok_of, dn_scales,
                weights.routed_down_scale, alpha, x_ptr, h_act_f16, partials, rblk_done, ids,
                weights.slot_of_expert, shared_scale, shared_output, destination, tokens));
        };
        if (use_fused_combine) {
            if (epilogue == SparseMoeEpilogue::Overwrite) {
                launch_dn.template operator()<true, true>();
            } else {
                launch_dn.template operator()<true, false>();
            }
            return;
        }
        launch_dn.template operator()<false, true>();
    } else {
        using GateCfg =
            std::conditional_t<(SmallT || TT == 8),
                               tma_w4a16::W4A16StageConfig<kHidden, TT, true, 32, 2, 1, 3>,
                               tma_w4a16::W4A16StageConfig<kHidden, TT, true, 64, 4, 2, 3>>;
        using DownCfg =
            std::conditional_t<SmallT,
                               tma_w4a16::W4A16StageConfig<kIntermediate, TT, false, 32, 2, 1, 3>,
                               tma_w4a16::W4A16StageConfig<kIntermediate, TT, false, 64, 4, 2, 3>>;

        auto* gu_kernel = persistent_w4a16_kernel<GateCfg, false, true>;
        const int gu_blocks =
            resolve_blocks(gu_kernel, GateCfg::kThreads, GateCfg::kSmemBytes);

        CUDA_CHECK(pdl::launch_dependent(
            {dim3(gu_blocks), dim3(GateCfg::kThreads), GateCfg::kSmemBytes, stream}, gu_kernel,
            n_tiles, tile_meta, group_expert, group_start, dst_slot, tok_of, gu_codes, gu_scales,
            weights.routed_gate_up_scale, alpha, x_f16, h_act_f16, partials,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, tokens));

        if (use_fused_combine && shared_join != nullptr) { shared_join->wait_on(stream); }

        auto launch_dn = [&]<bool FusedComb, bool Overwrite>() {
            auto* down_kernel = persistent_w4a16_kernel<DownCfg, FusedComb, Overwrite>;
            const int smem    = DownCfg::kSmemBytes + (FusedComb ? 16 : 0);
            const int dn_blks = resolve_blocks(down_kernel, DownCfg::kThreads, smem);
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(dn_blks), dim3(DownCfg::kThreads), smem, stream}, down_kernel, n_tiles,
                tile_meta, group_expert, group_start, dst_slot, tok_of, dn_codes, dn_scales,
                weights.routed_down_scale, alpha, x_f16, h_act_f16, partials, rblk_done, ids,
                weights.slot_of_expert, shared_scale, shared_output, destination, tokens));
        };
        if (use_fused_combine) {
            if (epilogue == SparseMoeEpilogue::Overwrite) {
                launch_dn.template operator()<true, true>();
            } else {
                launch_dn.template operator()<true, false>();
            }
            return;
        }
        launch_dn.template operator()<false, true>();
    }

    if (shared_join != nullptr) { shared_join->wait_on(stream); }

    if (kHasShared && fused_shared_down_codes != nullptr && fused_shared_down_scales != nullptr &&
        shared_output != nullptr && tokens <= 8 && (kHidden % 32) == 0 &&
        (kSharedIntermediate % 16) == 0) {
        const dim3 comb_grid(kHidden / 32, tokens);
        if (epilogue == SparseMoeEpilogue::Overwrite) {
            CUDA_CHECK(pdl::launch_dependent(
                {comb_grid, dim3(256), 0, stream}, combine_w4a16_fused_shared_kernel<true>,
                partials, ids, slot_of_expert, shared_scale, fused_shared_down_codes,
                fused_shared_down_scales, shared_output, destination, tokens));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {comb_grid, dim3(256), 0, stream}, combine_w4a16_fused_shared_kernel<false>,
                partials, ids, slot_of_expert, shared_scale, fused_shared_down_codes,
                fused_shared_down_scales, shared_output, destination, tokens));
        }
        return;
    }

    auto launch_combine = [&]<int CombThreads>() {
        const dim3 comb_grid(kHidden / (CombThreads * 2), tokens);
        if (epilogue == SparseMoeEpilogue::Overwrite) {
            CUDA_CHECK(pdl::launch_dependent(
                {comb_grid, dim3(CombThreads), 0, stream}, combine_w4a16_kernel<true, CombThreads>,
                partials, ids, slot_of_expert, shared_scale, shared_output, destination, tokens));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {comb_grid, dim3(CombThreads), 0, stream}, combine_w4a16_kernel<false, CombThreads>,
                partials, ids, slot_of_expert, shared_scale, shared_output, destination, tokens));
        }
    };
    if constexpr (SmallT && (kHidden % 128 == 0)) {
        if (tokens >= 6) {
            // 16 * T <= 128 <= 170 SMs keeps combine in 1 wave at T=6..8 instead of 2 waves.
            launch_combine.template operator()<64>();
        } else {
            launch_combine.template operator()<32>();
        }
    } else {
        launch_combine.template operator()<32>();
    }
}

void tma_w4a16_launch(const Tensor& x, const Tensor& router_x,
                      const PreparedSparseMoeWeights& weights, Tensor& destination,
                      WorkspaceArena& workspace, cudaStream_t stream,
                      const SparseMoeRoundHook* hook, SparseMoeEpilogue epilogue,
                      const SparseMoeSharedJoin* shared_join) {
    const std::int32_t total_tokens = x.ne[1];
    if (total_tokens <= 0) { return; }
    if constexpr (kHasShared) {
        if (weights.shared_output.data == nullptr) {
            throw std::logic_error("sparse_moe tma_w4a16: shared_output is required");
        }
    }

    const auto* router = static_cast<const __nv_bfloat16*>(weights.router_shared_gate.qdata);
    const bool hook_resolves = hook != nullptr && hook->resolve != nullptr;
    const bool fp4_supported = tma_w4a16::current_device_fp4_supported();

    for (std::int32_t offset = 0; offset < total_tokens; offset += kW4A16SliceMax) {
        const std::int32_t tokens = std::min(kW4A16SliceMax, total_tokens - offset);
        const bool use_nvfp4_mma =
            fp4_supported &&
            tma_w4a16::sm120_moe_nvfp4_mma_enabled_for(tokens, kExperts, kTopK);
        auto slice_scope = workspace.scope();

        const Tensor x_slice      = x.slice(1, offset, tokens);
        const Tensor r_slice      = router_x.slice(1, offset, tokens);
        Tensor dst_slice          = destination.slice(1, offset, tokens);
        const __nv_bfloat16* shared_out_slice =
            kHasShared ? (static_cast<const __nv_bfloat16*>(weights.shared_output.data) +
                          static_cast<std::int64_t>(offset) * weights.shared_output.ne[0])
                       : nullptr;

        Tensor scores_t = workspace.alloc(DType::FP32, {kRouterRows, tokens});
        Tensor ids_t    = workspace.alloc(DType::I32, {kTopK, tokens});
        Tensor alpha_t  = workspace.alloc(DType::FP32, {kTopK, tokens});
        Tensor sscale_t =
            kHasShared ? workspace.alloc(DType::FP32, {tokens}) : Tensor{};
        Tensor h_act_t = workspace.alloc(
            (tokens >= 2 && use_nvfp4_mma) ? DType::BF16 : DType::FP16,
            {kIntermediate, tokens * kTopK});
        Tensor x_f16_t = (tokens >= 2 && !use_nvfp4_mma)
                             ? workspace.alloc(DType::FP16, {kHidden, tokens})
                             : Tensor{};

        auto* scores       = static_cast<float*>(scores_t.data);
        auto* ids          = static_cast<int*>(ids_t.data);
        auto* alpha        = static_cast<float*>(alpha_t.data);
        auto* shared_scale = kHasShared ? static_cast<float*>(sscale_t.data) : nullptr;
        auto* h_act_f16    = static_cast<__half*>(h_act_t.data);
        auto* x_f16 = (tokens >= 2 && !use_nvfp4_mma) ? static_cast<__half*>(x_f16_t.data) : nullptr;
        const auto* x_ptr  = static_cast<const __nv_bfloat16*>(x_slice.data);
        const auto* rx_ptr = static_cast<const __nv_bfloat16*>(r_slice.data);
        auto* out_ptr      = static_cast<__nv_bfloat16*>(dst_slice.data);

        const bool t1_fused_env = tma_w4a16::t1_fused_enabled();
        const bool use_inline_select =
            (tokens == 1) && t1_fused_env && !hook_resolves &&
            (hook == nullptr || hook->capture == nullptr);
        const bool fused_shared_t1 =
            kHasShared && (kSharedIntermediate < kHidden) && (tokens == 1) &&
            (total_tokens == 1) && (weights.shared_output.data != nullptr) &&
            (weights.shared_output.ne[0] == kSharedIntermediate);
        const bool fused_shared_t8 =
            kHasShared && (kSharedIntermediate < kHidden) && (tokens >= 2 && tokens <= 8) &&
            (total_tokens <= 8) && !hook_resolves && (kHidden % 32) == 0 &&
            (kSharedIntermediate % 16) == 0 && (weights.shared_output.data != nullptr) &&
            (weights.shared_output.ne[0] == kSharedIntermediate);
        const bool rtr_conv_x  = !hook_resolves && (tokens >= 2) && (tokens <= 16) && !use_nvfp4_mma;
        const auto* rtr_x_conv = rtr_conv_x ? x_ptr : nullptr;
        __half* rtr_x_f16      = rtr_conv_x ? x_f16 : nullptr;
        const bool fast_topk   = tma_w4a16::fast_topk_enabled();

        // 1. Router logits (+ fused shared W8 GateUp on T == 1 and T == 2..8)
        if (tokens == 1) {
            if constexpr (kHasShared) {
                if (fused_shared_t1) {
                    auto* shared_act_t1 = static_cast<__nv_bfloat16*>(weights.shared_output.data);
                    const int grid_work = kRouterRows + (kSharedIntermediate + 1) / 2;
                    CUDA_CHECK(pdl::launch_dependent(
                        {dim3(grid_work), dim3(128), 0, stream},
                        router_and_shared_gu_t1_kernel, x_ptr, rx_ptr, router,
                        static_cast<const std::int8_t*>(weights.shared_gate_up.qdata),
                        static_cast<const __half*>(weights.shared_gate_up.scales), scores,
                        shared_act_t1));
                } else {
                    CUDA_CHECK(pdl::launch_dependent({dim3(kRouterRows), dim3(128), 0, stream},
                                                     router_gemv_t1_kernel, rx_ptr, router, scores));
                }
            } else {
                CUDA_CHECK(pdl::launch_dependent({dim3(kRouterRows), dim3(128), 0, stream},
                                                 router_gemv_t1_kernel, rx_ptr, router, scores));
            }
        } else if (tokens <= 16) {
            constexpr int kRtrRowsPerCta = (kRouterRows > 170) ? 2 : 1;
            constexpr int kRtrCtas       = (kRouterRows + kRtrRowsPerCta - 1) / kRtrRowsPerCta;
            const dim3 rtr_grid(kRtrCtas);
            if (fused_shared_t8) {
                auto* shared_act_t8 = static_cast<__nv_bfloat16*>(weights.shared_output.data);
                const dim3 fused_grid(kRtrCtas + (kSharedIntermediate + 3) / 4);
                const auto* gu_codes  = static_cast<const std::int8_t*>(weights.shared_gate_up.qdata);
                const auto* gu_scales = static_cast<const __half*>(weights.shared_gate_up.scales);
                if (tokens <= 4) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {fused_grid, dim3(256), 0, stream}, router_and_shared_gu_small_kernel<4>,
                        x_ptr, rx_ptr, router, gu_codes, gu_scales, scores, shared_act_t8, tokens,
                        rtr_x_conv, rtr_x_f16));
                } else {
                    CUDA_CHECK(pdl::launch_dependent(
                        {fused_grid, dim3(256), 0, stream}, router_and_shared_gu_small_kernel<8>,
                        x_ptr, rx_ptr, router, gu_codes, gu_scales, scores, shared_act_t8, tokens,
                        rtr_x_conv, rtr_x_f16));
                }
            } else if (tokens <= 4) {
                CUDA_CHECK(pdl::launch_dependent({rtr_grid, dim3(256), 0, stream},
                                                 router_gemv_small_kernel<4>, rx_ptr, router,
                                                 scores, tokens, rtr_x_conv, rtr_x_f16));
            } else if (tokens <= 8) {
                CUDA_CHECK(pdl::launch_dependent({rtr_grid, dim3(256), 0, stream},
                                                 router_gemv_small_kernel<8>, rx_ptr, router,
                                                 scores, tokens, rtr_x_conv, rtr_x_f16));
            } else {
                CUDA_CHECK(pdl::launch_dependent({rtr_grid, dim3(256), 0, stream},
                                                 router_gemv_small_kernel<16>, rx_ptr, router,
                                                 scores, tokens, rtr_x_conv, rtr_x_f16));
            }
        } else {
            const dim3 mma_grid((kRouterRows + 15) / 16, (tokens + 15) / 16);
            CUDA_CHECK(pdl::launch_dependent({mma_grid, dim3(128), 0, stream}, router_mma_kernel,
                                             rx_ptr, router, scores, tokens));
        }

        // 2. T == 1 ultra-fast routed path (no moe_plan / partials needed)
        if (tokens == 1) {
            constexpr int kT1GuRows = 8;
            const dim3 gu_grid((kIntermediate + kT1GuRows - 1) / kT1GuRows, kTopK);
            if (use_inline_select) {
                CUDA_CHECK(pdl::launch_dependent(
                    {gu_grid, dim3(128), 0, stream}, fast_topk ? t1_gate_up_kernel<true, kT1GuRows, true> : t1_gate_up_kernel<true, kT1GuRows, false>, x_ptr,
                    ids, weights.slot_of_expert,
                    static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata),
                    static_cast<const std::uint8_t*>(weights.routed_gate_up.scales),
                    weights.routed_gate_up_scale, h_act_f16, scores, alpha, shared_scale,
                    weights.router_bias, weights.per_expert_scale));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(1), dim3(32), 0, stream}, fast_topk ? select_t1_kernel<true> : select_t1_kernel<false>, scores, ids, alpha,
                    shared_scale, weights.router_bias, weights.per_expert_scale));

                if (hook_resolves) {
                    hook->resolve(hook->context, ids_t, alpha_t, x_slice, dst_slice, stream);
                }
                if (hook != nullptr && hook->capture != nullptr) {
                    hook->capture(hook->capture_context, ids_t, hook->capture_base + offset, tokens,
                                  stream);
                }

                CUDA_CHECK(pdl::launch_dependent(
                    {gu_grid, dim3(128), 0, stream}, t1_gate_up_kernel<false, kT1GuRows, false>, x_ptr,
                    ids, weights.slot_of_expert,
                    static_cast<const std::uint8_t*>(weights.routed_gate_up.qdata),
                    static_cast<const std::uint8_t*>(weights.routed_gate_up.scales),
                    weights.routed_gate_up_scale, h_act_f16, scores, alpha, shared_scale,
                    weights.router_bias, weights.per_expert_scale));
            }

            if (offset == 0 && shared_join != nullptr) { shared_join->wait_on(stream); }

            constexpr int kT1DownRows = 4;
            const dim3 d_grid(kHidden / kT1DownRows);
            const auto* shared_dn_codes =
                kHasShared ? static_cast<const std::int8_t*>(weights.shared_down.qdata) : nullptr;
            const auto* shared_dn_scales =
                kHasShared ? static_cast<const __half*>(weights.shared_down.scales) : nullptr;
            const __nv_bfloat16* shared_in_ptr =
                fused_shared_t1 ? static_cast<const __nv_bfloat16*>(weights.shared_output.data)
                                : shared_out_slice;

            auto launch_t1_down = [&]<bool Overwrite, bool FusedShared>() {
                CUDA_CHECK(pdl::launch_dependent(
                    {d_grid, dim3(t1_down_threads<FusedShared>()), 0, stream},
                    t1_down_combine_kernel<kT1DownRows, Overwrite, FusedShared>, h_act_f16, ids,
                    alpha, shared_scale, weights.slot_of_expert,
                    static_cast<const std::uint8_t*>(weights.routed_down.qdata),
                    static_cast<const std::uint8_t*>(weights.routed_down.scales),
                    weights.routed_down_scale, shared_dn_codes, shared_dn_scales, shared_in_ptr,
                    out_ptr));
            };
            if (epilogue == SparseMoeEpilogue::Overwrite) {
                if (fused_shared_t1) {
                    launch_t1_down.template operator()<true, true>();
                } else {
                    launch_t1_down.template operator()<true, false>();
                }
            } else {
                if (fused_shared_t1) {
                    launch_t1_down.template operator()<false, true>();
                } else {
                    launch_t1_down.template operator()<false, false>();
                }
            }
            continue;
        }

        // 3. T >= 2 persistent warp-specialized Tensor Core path (SM120 NVFP4 MMA default ON)
        const std::int32_t paths     = tokens * kTopK;
        const std::int32_t max_tiles = kExperts + paths / 8;
        const std::int32_t max_rblks = kHidden / 32;
        Tensor plan_ints = workspace.alloc(DType::I32, {2 + kExperts + (kExperts + 1) + 2 * paths +
                                                        2 * max_tiles + max_rblks});
        Tensor partials_t = workspace.alloc(DType::FP32, {kHidden, paths});

        // Place `tile_meta` (`int2`, 8-byte aligned) at offset 0 of the 256B-aligned buffer
        // because `(kExperts + 1)` makes trailing offsets odd regardless of token/top_k parity.
        auto* p_i32        = static_cast<int*>(plan_ints.data);
        auto* tile_meta    = reinterpret_cast<int2*>(p_i32);
        int* n_groups      = p_i32 + 2 * max_tiles;
        int* n_tiles       = n_groups + 1;
        int* group_expert  = n_tiles + 1;
        int* group_start   = group_expert + kExperts;
        int* dst_slot      = group_start + (kExperts + 1);
        int* tok_of        = dst_slot + paths;
        int* rblk_done     = tok_of + paths;
        auto* partials     = static_cast<float*>(partials_t.data);

        const bool use_tt4 = !hook_resolves && (tokens <= 4);
        const bool use_tt8 = (tokens <= 32);
        const bool small_t = (tokens <= 8);
        const bool use_fused_combine =
            !fused_shared_t8 && (tokens <= 8) && tma_w4a16::fused_combine_enabled();
        bool need_plan_only = false;
        bool convert_x      = !use_nvfp4_mma;

        if (!hook_resolves && tokens <= 8) {
            const int clear_rblks = use_fused_combine ? max_rblks : 0;
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(1), dim3(256), 0, stream}, fast_topk ? select_and_plan_t8_kernel<8, true> : select_and_plan_t8_kernel<8, false>, scores, ids, alpha,
                shared_scale, weights.router_bias, weights.per_expert_scale, weights.slot_of_expert,
                tokens, n_groups, n_tiles, group_expert, group_start, dst_slot, tok_of,
                tile_meta, nullptr, 0, use_fused_combine ? rblk_done : nullptr, clear_rblks));
            if (hook != nullptr && hook->capture != nullptr) {
                hook->capture(hook->capture_context, ids_t, hook->capture_base + offset, tokens,
                              stream);
            }
            convert_x = false;
        } else if (!hook_resolves && tokens <= 32) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(1), dim3(512), 0, stream}, fast_topk ? select_and_plan_kernel<8, true> : select_and_plan_kernel<8, false>, scores, ids, alpha,
                shared_scale, weights.router_bias, weights.per_expert_scale, weights.slot_of_expert,
                (use_nvfp4_mma || rtr_conv_x) ? nullptr : x_ptr,
                (use_nvfp4_mma || rtr_conv_x) ? nullptr : x_f16, tokens, n_groups, n_tiles,
                group_expert, group_start, dst_slot, tok_of, tile_meta));
            if (hook != nullptr && hook->capture != nullptr) {
                hook->capture(hook->capture_context, ids_t, hook->capture_base + offset, tokens,
                              stream);
            }
            convert_x = false;
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3((tokens + 7) / 8), dim3(256), 0, stream}, fast_topk ? select_multi_kernel<true> : select_multi_kernel<false>, scores, ids,
                alpha, shared_scale, weights.router_bias, weights.per_expert_scale, tokens));
            if (hook_resolves) {
                hook->resolve(hook->context, ids_t, alpha_t, x_slice, dst_slice, stream);
            }
            if (hook != nullptr && hook->capture != nullptr) {
                hook->capture(hook->capture_context, ids_t, hook->capture_base + offset, tokens,
                              stream);
            }
            need_plan_only = true;
        }

        const SparseMoeSharedJoin* slice_join = (offset == 0) ? shared_join : nullptr;
        const auto* t8_dn_codes =
            (kHasShared && fused_shared_t8)
                ? static_cast<const std::int8_t*>(weights.shared_down.qdata)
                : nullptr;
        const auto* t8_dn_scales =
            (kHasShared && fused_shared_t8)
                ? static_cast<const __half*>(weights.shared_down.scales)
                : nullptr;
        if (use_tt4) {
            launch_w4a16_persistent_slice<4, true>(
                tokens, ids, weights.slot_of_expert, weights, x_ptr, x_f16, alpha, shared_scale,
                shared_out_slice, out_ptr, n_groups, n_tiles, group_expert, group_start, dst_slot,
                tok_of, tile_meta, h_act_t.data, partials, rblk_done, need_plan_only, convert_x,
                use_nvfp4_mma, use_fused_combine, epilogue, slice_join, stream, t8_dn_codes,
                t8_dn_scales);
        } else if (small_t) {
            launch_w4a16_persistent_slice<8, true>(
                tokens, ids, weights.slot_of_expert, weights, x_ptr, x_f16, alpha, shared_scale,
                shared_out_slice, out_ptr, n_groups, n_tiles, group_expert, group_start, dst_slot,
                tok_of, tile_meta, h_act_t.data, partials, rblk_done, need_plan_only, convert_x,
                use_nvfp4_mma, use_fused_combine, epilogue, slice_join, stream, t8_dn_codes,
                t8_dn_scales);
        } else if (use_tt8) {
            launch_w4a16_persistent_slice<8, false>(
                tokens, ids, weights.slot_of_expert, weights, x_ptr, x_f16, alpha, shared_scale,
                shared_out_slice, out_ptr, n_groups, n_tiles, group_expert, group_start, dst_slot,
                tok_of, tile_meta, h_act_t.data, partials, rblk_done, need_plan_only, convert_x,
                use_nvfp4_mma, false, epilogue, slice_join, stream);
        } else {
            launch_w4a16_persistent_slice<16, false>(
                tokens, ids, weights.slot_of_expert, weights, x_ptr, x_f16, alpha, shared_scale,
                shared_out_slice, out_ptr, n_groups, n_tiles, group_expert, group_start, dst_slot,
                tok_of, tile_meta, h_act_t.data, partials, rblk_done, need_plan_only, convert_x,
                use_nvfp4_mma, false, epilogue, slice_join, stream);
        }
    }
}

void launch_w8_shared_expert(const Tensor& x, const Weight& shared_gate_up,
                             const Weight& shared_down, Tensor& activation, Tensor& output,
                             cudaStream_t stream) {
    if constexpr (!kHasShared) {
        (void)x;
        (void)shared_gate_up;
        (void)shared_down;
        (void)activation;
        (void)output;
        (void)stream;
        throw std::logic_error("sparse_moe: shared expert launched on geometry without shared");
    } else {
        const std::int32_t tokens = x.ne[1];
        if (tokens <= 0) { return; }
        const auto* x_ptr      = static_cast<const __nv_bfloat16*>(x.data);
        const auto* gu_codes   = static_cast<const std::int8_t*>(shared_gate_up.qdata);
        const auto* gu_scales  = static_cast<const __half*>(shared_gate_up.scales);
        auto* act_ptr          = static_cast<__nv_bfloat16*>(activation.data);
        const auto* dn_codes   = static_cast<const std::int8_t*>(shared_down.qdata);
        const auto* dn_scales  = static_cast<const __half*>(shared_down.scales);
        auto* out_ptr          = static_cast<__nv_bfloat16*>(output.data);
        if (tokens == 1) {
            shared_w8_gate_up_small_kernel<1><<<kSharedIntermediate / 2, 64, 0, stream>>>(
                x_ptr, gu_codes, gu_scales, act_ptr, tokens);
            shared_w8_down_small_kernel<1><<<(kHidden + 15) / 16, 128, 0, stream>>>(
                act_ptr, dn_codes, dn_scales, out_ptr, tokens);
        } else if (tokens <= 4) {
            shared_w8_gate_up_small_kernel<4><<<kSharedIntermediate / 2, 64, 0, stream>>>(
                x_ptr, gu_codes, gu_scales, act_ptr, tokens);
            shared_w8_down_small_kernel<4><<<(kHidden + 15) / 16, 128, 0, stream>>>(
                act_ptr, dn_codes, dn_scales, out_ptr, tokens);
        } else if (tokens <= 8) {
            shared_w8_gate_up_small_kernel<8><<<kSharedIntermediate / 2, 64, 0, stream>>>(
                x_ptr, gu_codes, gu_scales, act_ptr, tokens);
            shared_w8_down_small_kernel<8><<<(kHidden + 15) / 16, 128, 0, stream>>>(
                act_ptr, dn_codes, dn_scales, out_ptr, tokens);
        } else if (tokens <= 16) {
            shared_w8_gate_up_small_kernel<16><<<kSharedIntermediate / 2, 64, 0, stream>>>(
                x_ptr, gu_codes, gu_scales, act_ptr, tokens);
            shared_w8_down_small_kernel<16><<<(kHidden + 15) / 16, 128, 0, stream>>>(
                act_ptr, dn_codes, dn_scales, out_ptr, tokens);
        } else if (tokens <= 32) {
            shared_w8_gate_up_small_kernel<32><<<kSharedIntermediate / 2, 64, 0, stream>>>(
                x_ptr, gu_codes, gu_scales, act_ptr, tokens);
            shared_w8_down_small_kernel<32><<<(kHidden + 15) / 16, 128, 0, stream>>>(
                act_ptr, dn_codes, dn_scales, out_ptr, tokens);
        } else {
            auto launch_mma = [&]<int BN>() {
                const dim3 gu_grid(kSharedIntermediate / 32, (tokens + BN - 1) / BN);
                shared_w8_gate_up_mma_kernel<BN>
                    <<<gu_grid, 128, 0, stream>>>(x_ptr, gu_codes, gu_scales, act_ptr, tokens);
                const dim3 dn_grid(kHidden / 64, (tokens + BN - 1) / BN);
                shared_w8_down_mma_kernel<BN>
                    <<<dn_grid, 128, 0, stream>>>(act_ptr, dn_codes, dn_scales, out_ptr, tokens);
            };
            if (tokens <= 64) {
                launch_mma.template operator()<8>();
            } else if (tokens <= 128) {
                launch_mma.template operator()<16>();
            } else if (tokens <= 384) {
                launch_mma.template operator()<32>();
            } else {
                launch_mma.template operator()<64>();
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace
