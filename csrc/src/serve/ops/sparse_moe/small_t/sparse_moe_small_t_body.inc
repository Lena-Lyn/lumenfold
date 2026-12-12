// Sparse-MoE small-T kernels, instantiated per geometry by sparse_moe_small_t_kernels.cu; the
// including namespace defines kGeometry, kHidden, kExperts, kRouterRows, kTopK.

namespace {

constexpr int kRouterPartitions = sparse_moe_router_partitions(kHidden);
// S1 covers one router partition with one CTA: each thread owns four consecutive values.
constexpr int kRouterWarps = kHidden / (kRouterPartitions * 32 * 4);
static_assert(kHidden % (kRouterPartitions * 32 * 4) == 0,
              "this mixture's hidden width is not a whole number of 128-channel warps at any "
              "supported partition count; S1 cannot cover a router row with it");
// S2 keeps a token's router logits in shared memory; the single-batch kernel serves token
// counts that fit, larger counts run in batches of kS2BatchTokens.
constexpr int kS2SingleMaxTokens = (46 * 1024) / (kRouterRows * 4 + kTopK * 4);
constexpr int kS2BatchTokens     = kS2SingleMaxTokens < 32 ? kS2SingleMaxTokens : 32;

template <int Tokens>
__global__ void sparse_moe_small_t_s1_kernel(const __nv_bfloat16* __restrict__ x,
                                             const __nv_bfloat16* __restrict__ router,
                                             float* __restrict__ partial_scores) {
    static_assert(Tokens >= 1 && Tokens <= kSparseMoeSmallTMax);
    __shared__ float partial[kRouterWarps][Tokens];
    const int row       = static_cast<int>(blockIdx.x) / kRouterPartitions;
    const int partition = static_cast<int>(blockIdx.x) - row * kRouterPartitions;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int k = partition * (kHidden / kRouterPartitions) + static_cast<int>(threadIdx.x) * 4;

    const uint2 weight = load_vec<uint2>(router + static_cast<std::int64_t>(row) * kHidden + k);
    const float2 w0    = bf16x2_bits_to_float2(weight.x);
    const float2 w1    = bf16x2_bits_to_float2(weight.y);

    pdl::wait_for_dependencies();

    float accumulator[Tokens];
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const uint2 input  = load_vec<uint2>(x + static_cast<std::int64_t>(token) * kHidden + k);
        const float2 x0    = bf16x2_bits_to_float2(input.x);
        const float2 x1    = bf16x2_bits_to_float2(input.y);
        float sum          = 0.0f;
        sum                = fmaf(w0.x, x0.x, sum);
        sum                = fmaf(w0.y, x0.y, sum);
        sum                = fmaf(w1.x, x1.x, sum);
        accumulator[token] = fmaf(w1.y, x1.y, sum);
    }

#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const float sum = warp_reduce_sum(accumulator[token]);
        if (lane == 0) { partial[warp][token] = sum; }
    }
    __syncthreads();

    if (warp == 0) {
        for (int token = lane; token < Tokens; token += 32) {
            float sum = 0.0f;
#pragma unroll
            for (int source_warp = 0; source_warp < kRouterWarps; ++source_warp) {
                sum += partial[source_warp][token];
            }
            partial_scores[(static_cast<std::int64_t>(token) * kRouterRows + row) *
                               kRouterPartitions +
                           partition] = sum;
        }
    }
    __syncthreads();
    pdl::trigger_dependents();
}

__device__ unsigned g_fused_router_arrival = 0u;

// Single-launch router GEMV + top-k + (optional) expert grouping across all kRouterRows CTAs.
// Eliminates global partial_scores DRAM round-trips, S2's 1-CTA bottleneck, and serial
// expert-group construction. The last arriving CTA resets g_fused_router_arrival atomically, reads
// coherent L2 router logits via __ldcg, runs warp-parallel top-k, and builds expert groups via
// warp-ballot compaction + prefix scan.
template <int Tokens>
__global__ void sparse_moe_small_t_router_fused_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ router,
    float* __restrict__ global_scores, int* __restrict__ token_ids, float* __restrict__ token_alpha,
    float* __restrict__ shared_scale, int* __restrict__ groups, const float* __restrict__ router_bias,
    const float* __restrict__ per_expert_scale) {
    static_assert(Tokens >= 1 && Tokens <= kSparseMoeSmallTMax);
    constexpr int kFusedWarps = (kHidden % 256 == 0 && (kHidden / 8) <= 512)
                                    ? (kHidden / 256)
                                    : (kRouterWarps * kRouterPartitions);
    constexpr int kFusedThreads     = kFusedWarps * 32;
    constexpr int kSelectBudget     = 40 * 1024;
    constexpr int kPerTokenBytes    = (kRouterRows + kTopK) * 4;
    constexpr int kSingleMax        = kSelectBudget / kPerTokenBytes;
    constexpr int kStageMax         = kSingleMax < 32 ? kSingleMax : 32;
    constexpr int kStageTokens      = Tokens < kStageMax ? Tokens : kStageMax;
    constexpr int kNumExpertChunks  = kExperts / 32;
    static_assert(kExperts % 32 == 0 && kNumExpertChunks <= 32);

    union SharedStorage {
        float partial[kFusedWarps][Tokens];
        struct {
            float scores[kStageTokens][kRouterRows];
            float selected_logits[kStageTokens][kTopK];
        } select;
        struct {
            int count[kExperts];
            int cursor[kExperts];
            int chunk_active[kNumExpertChunks];
            int chunk_paths[kNumExpertChunks];
            int chunk_active_off[kNumExpertChunks];
            int chunk_path_off[kNumExpertChunks];
        } groups;
    };
    __shared__ SharedStorage shared;
    __shared__ int is_last;

    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float accumulator[Tokens];
#pragma unroll
    for (int token = 0; token < Tokens; ++token) { accumulator[token] = 0.0f; }

    if constexpr (kFusedThreads * 8 == kHidden) {
        const int k          = tid * 8;
        const uint4 w_packed = load_vec<uint4>(router + static_cast<std::int64_t>(row) * kHidden + k);
        const float2 w0      = bf16x2_bits_to_float2(w_packed.x);
        const float2 w1      = bf16x2_bits_to_float2(w_packed.y);
        const float2 w2      = bf16x2_bits_to_float2(w_packed.z);
        const float2 w3      = bf16x2_bits_to_float2(w_packed.w);

        pdl::wait_for_dependencies();

#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            const uint4 x_packed =
                load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + k);
            const float2 x0 = bf16x2_bits_to_float2(x_packed.x);
            const float2 x1 = bf16x2_bits_to_float2(x_packed.y);
            const float2 x2 = bf16x2_bits_to_float2(x_packed.z);
            const float2 x3 = bf16x2_bits_to_float2(x_packed.w);
            float sum       = 0.0f;
            sum             = fmaf(w0.x, x0.x, sum);
            sum             = fmaf(w0.y, x0.y, sum);
            sum             = fmaf(w1.x, x1.x, sum);
            sum             = fmaf(w1.y, x1.y, sum);
            sum             = fmaf(w2.x, x2.x, sum);
            sum             = fmaf(w2.y, x2.y, sum);
            sum             = fmaf(w3.x, x3.x, sum);
            accumulator[token] = fmaf(w3.y, x3.y, sum);
        }
    } else {
        pdl::wait_for_dependencies();
        for (int k = tid * 8; k < kHidden; k += kFusedThreads * 8) {
            const uint4 w_packed =
                load_vec<uint4>(router + static_cast<std::int64_t>(row) * kHidden + k);
            const float2 w0 = bf16x2_bits_to_float2(w_packed.x);
            const float2 w1 = bf16x2_bits_to_float2(w_packed.y);
            const float2 w2 = bf16x2_bits_to_float2(w_packed.z);
            const float2 w3 = bf16x2_bits_to_float2(w_packed.w);
#pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                const uint4 x_packed =
                    load_vec<uint4>(x + static_cast<std::int64_t>(token) * kHidden + k);
                const float2 x0 = bf16x2_bits_to_float2(x_packed.x);
                const float2 x1 = bf16x2_bits_to_float2(x_packed.y);
                const float2 x2 = bf16x2_bits_to_float2(x_packed.z);
                const float2 x3 = bf16x2_bits_to_float2(x_packed.w);
                float sum       = accumulator[token];
                sum             = fmaf(w0.x, x0.x, sum);
                sum             = fmaf(w0.y, x0.y, sum);
                sum             = fmaf(w1.x, x1.x, sum);
                sum             = fmaf(w1.y, x1.y, sum);
                sum             = fmaf(w2.x, x2.x, sum);
                sum             = fmaf(w2.y, x2.y, sum);
                sum             = fmaf(w3.x, x3.x, sum);
                accumulator[token] = fmaf(w3.y, x3.y, sum);
            }
        }
    }

#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        const float sum = warp_reduce_sum(accumulator[token]);
        if (lane == 0) { shared.partial[warp][token] = sum; }
    }
    __syncthreads();

    for (int token = tid; token < Tokens; token += kFusedThreads) {
        float sum = 0.0f;
#pragma unroll
        for (int source_warp = 0; source_warp < kFusedWarps; ++source_warp) {
            sum += shared.partial[source_warp][token];
        }
        global_scores[static_cast<std::int64_t>(token) * kRouterRows + row] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned arrival = atomicAdd(&g_fused_router_arrival, 1u);
        if (arrival == static_cast<unsigned>(kRouterRows - 1)) {
            atomicExch(&g_fused_router_arrival, 0u);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (!is_last) { return; }

    for (int token_begin = 0; token_begin < Tokens; token_begin += kStageTokens) {
        const int batch_tokens = min(kStageTokens, Tokens - token_begin);
        for (int index = tid; index < batch_tokens * kRouterRows; index += kFusedThreads) {
            const int local_t = index / kRouterRows;
            const int r       = index - local_t * kRouterRows;
            shared.select.scores[local_t][r] = __ldcg(
                &global_scores[static_cast<std::int64_t>(token_begin + local_t) * kRouterRows + r]);
        }
        __syncthreads();
        for (int local_t = warp; local_t < batch_tokens; local_t += kFusedWarps) {
            const int token = token_begin + local_t;
            sparse_moe_select_top_k_warp<kExperts, kTopK, kHasShared, kGating, kSharedGated,
                                         kPerExpertScaled>(
                shared.select.scores[local_t], token_ids + token * kTopK,
                token_alpha + token * kTopK, shared_scale + token,
                shared.select.selected_logits[local_t], router_bias, kRoutedScale,
                per_expert_scale);
        }
        __syncthreads();
    }

    if (groups != nullptr) {
        const int paths = Tokens * kTopK;
        for (int e = tid; e < kExperts; e += kFusedThreads) { shared.groups.count[e] = 0; }
        __syncthreads();
        for (int p = tid; p < paths; p += kFusedThreads) {
            atomicAdd(&shared.groups.count[token_ids[p]], 1);
        }
        __syncthreads();

        constexpr int kPasses = (kNumExpertChunks + kFusedWarps - 1) / kFusedWarps;
        bool pass_active[kPasses];
        int pass_active_before[kPasses];
        int pass_path_ex[kPasses];
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            pass_active[pass]        = false;
            pass_active_before[pass] = 0;
            pass_path_ex[pass]       = 0;
            const int chunk          = pass * kFusedWarps + warp;
            if (chunk < kNumExpertChunks) {
                const int e      = chunk * 32 + lane;
                const int c      = shared.groups.count[e];
                const bool act   = c > 0;
                const unsigned m = __ballot_sync(0xffffffffu, act);
                pass_active[pass] = act;
                pass_active_before[pass] =
                    lane == 0 ? 0 : __popc(m & ((1u << lane) - 1u));
                int scan = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, scan, off);
                    if (lane >= off) { scan += n; }
                }
                pass_path_ex[pass] = scan - c;
                if (lane == 31) {
                    shared.groups.chunk_active[chunk] = __popc(m);
                    shared.groups.chunk_paths[chunk]  = scan;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int ca = lane < kNumExpertChunks ? shared.groups.chunk_active[lane] : 0;
            const int cp = lane < kNumExpertChunks ? shared.groups.chunk_paths[lane] : 0;
            int sa = ca, sp = cp;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int na = __shfl_up_sync(0xffffffffu, sa, off);
                const int np = __shfl_up_sync(0xffffffffu, sp, off);
                if (lane >= off) { sa += na; sp += np; }
            }
            if (lane < kNumExpertChunks) {
                shared.groups.chunk_active_off[lane] = sa - ca;
                shared.groups.chunk_path_off[lane]   = sp - cp;
            }
            if (lane == kNumExpertChunks - 1) {
                groups[0]              = sa;
                groups[1 + paths + sa] = paths;
            }
        }
        __syncthreads();
        int* experts = groups + 1;
        int* offsets = groups + 1 + paths;
        int* entries = groups + 2 + 2 * paths;
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int chunk = pass * kFusedWarps + warp;
            if (chunk < kNumExpertChunks && pass_active[pass]) {
                const int e   = chunk * 32 + lane;
                const int idx = shared.groups.chunk_active_off[chunk] + pass_active_before[pass];
                const int off = shared.groups.chunk_path_off[chunk] + pass_path_ex[pass];
                experts[idx]            = e;
                offsets[idx]            = off;
                shared.groups.cursor[e] = off;
            }
        }
        __syncthreads();
        for (int p = tid; p < paths; p += kFusedThreads) {
            entries[atomicAdd(&shared.groups.cursor[token_ids[p]], 1)] = p;
        }
        __syncthreads();
    }
    pdl::trigger_dependents();
}

template <int Tokens>
__global__ void
sparse_moe_small_t_s2_kernel(const float* __restrict__ partial_scores, int* __restrict__ token_ids,
                             float* __restrict__ token_alpha, float* __restrict__ shared_scale,
                             const float* __restrict__ router_bias,
                             const float* __restrict__ per_expert_scale) {
    static_assert(Tokens >= 1 && Tokens <= kSparseMoeSmallTMax);
    __shared__ float scores[Tokens][kRouterRows];
    __shared__ float selected_logits[Tokens][kTopK];
    const int tid = static_cast<int>(threadIdx.x);
    pdl::wait_for_dependencies();
    for (int index = tid; index < Tokens * kRouterRows; index += static_cast<int>(blockDim.x)) {
        float sum = 0.0f;
#pragma unroll
        for (int partition = 0; partition < kRouterPartitions; ++partition) {
            sum += partial_scores[static_cast<std::int64_t>(index) * kRouterPartitions + partition];
        }
        reinterpret_cast<float*>(scores)[index] = sum;
    }
    __syncthreads();
    if (tid == 0) { pdl::trigger_dependents(); }

    const int resident_warps = static_cast<int>(blockDim.x) >> 5;
    for (int token = tid >> 5; token < Tokens; token += resident_warps) {
        sparse_moe_select_top_k_warp<kExperts, kTopK, kHasShared, kGating, kSharedGated,
                                     kPerExpertScaled>(scores[token], token_ids + token * kTopK,
                                                      token_alpha + token * kTopK,
                                                      shared_scale + token,
                                                      selected_logits[token], router_bias, kRoutedScale,
                                                      per_expert_scale);
    }
}

template <int Tokens>
__global__ void sparse_moe_small_t_s2_two_batch_kernel(const float* __restrict__ partial_scores,
                                                       int* __restrict__ token_ids,
                                                       float* __restrict__ token_alpha,
                                                       float* __restrict__ shared_scale,
                                                       const float* __restrict__ router_bias,
                                                       const float* __restrict__ per_expert_scale) {
    static_assert(Tokens > kS2SingleMaxTokens && Tokens <= kSparseMoeSmallTMax);
    constexpr int kBatchTokens = kS2BatchTokens;
    __shared__ float scores[kBatchTokens][kRouterRows];
    __shared__ float selected_logits[kBatchTokens][kTopK];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    pdl::wait_for_dependencies();

#pragma unroll
    for (int token_begin = 0; token_begin < Tokens; token_begin += kBatchTokens) {
        const int batch_tokens = min(kBatchTokens, Tokens - token_begin);
        for (int index = tid; index < batch_tokens * kRouterRows; index += kBatchTokens * 32) {
            const int token = index / kRouterRows;
            const int row   = index - token * kRouterRows;
            float sum       = 0.0f;
#pragma unroll
            for (int partition = 0; partition < kRouterPartitions; ++partition) {
                sum +=
                    partial_scores[((static_cast<std::int64_t>(token_begin + token) * kRouterRows +
                                     row) *
                                    kRouterPartitions) +
                                   partition];
            }
            scores[token][row] = sum;
        }
        __syncthreads();
        if (token_begin == 0 && tid == 0) { pdl::trigger_dependents(); }
        if (warp < batch_tokens) {
            const int token = token_begin + warp;
            sparse_moe_select_top_k_warp<kExperts, kTopK, kHasShared, kGating, kSharedGated,
                                         kPerExpertScaled>(scores[warp], token_ids + token * kTopK,
                                                          token_alpha + token * kTopK,
                                                          shared_scale + token,
                                                          selected_logits[warp], router_bias, kRoutedScale,
                                                          per_expert_scale);
        }
        __syncthreads();
    }
}

template <int Tokens>
void launch_s1(const __nv_bfloat16* x, const __nv_bfloat16* router, float* partial_scores,
               cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(kRouterRows * kRouterPartitions), dim3(kRouterWarps * 32), 0, stream},
        sparse_moe_small_t_s1_kernel<Tokens>, x, router, partial_scores));
}

template <int Tokens>
void launch_s2(const float* partial_scores, int* token_ids, float* token_alpha,
               float* shared_scale, const float* router_bias, const float* per_expert_scale,
               cudaStream_t stream) {
    constexpr int kThreads = (Tokens < 32 ? Tokens : 32) * 32;
    if constexpr (Tokens <= kS2SingleMaxTokens) {
        CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(kThreads), 0, stream},
                                         sparse_moe_small_t_s2_kernel<Tokens>, partial_scores,
                                         token_ids, token_alpha, shared_scale, router_bias,
                                         per_expert_scale));
    } else {
        CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(kThreads), 0, stream},
                                         sparse_moe_small_t_s2_two_batch_kernel<Tokens>,
                                         partial_scores, token_ids, token_alpha, shared_scale,
                                         router_bias, per_expert_scale));
    }
}

template <int Tokens>
void launch_fused_router(const __nv_bfloat16* x, const __nv_bfloat16* router, float* scores,
                         int* token_ids, float* token_alpha, float* shared_scale, int* groups,
                         const float* router_bias, const float* per_expert_scale,
                         cudaStream_t stream) {
    constexpr int kFusedWarps = (kHidden % 256 == 0 && (kHidden / 8) <= 512)
                                    ? (kHidden / 256)
                                    : (kRouterWarps * kRouterPartitions);
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(kRouterRows), dim3(kFusedWarps * 32), 0, stream},
        sparse_moe_small_t_router_fused_kernel<Tokens>, x, router, scores, token_ids, token_alpha,
        shared_scale, groups, router_bias, per_expert_scale));
}

void launch_s3_tiled(const Tensor& x, const PreparedSparseMoeWeights& weights,
                     const SparseMoeSmallTPlan& plan, const SparseMoeSmallTWorkspace& workspace,
                     cudaStream_t stream) {
    sparse_moe_decode_launch_d3_small_t(
        kGeometry, x, weights, static_cast<const int*>(workspace.token_ids.data),
        static_cast<float*>(workspace.scratch.data), plan.tokens, plan.d3_schedule, stream);
}

void launch_s4_tiled(const PreparedSparseMoeWeights& weights, Tensor& destination,
                     const SparseMoeSmallTPlan& plan, const SparseMoeSmallTWorkspace& workspace,
                     cudaStream_t stream, SparseMoeEpilogue epilogue) {
    sparse_moe_decode_launch_d4_small_t(
        kGeometry, weights, destination, static_cast<const int*>(workspace.token_ids.data),
        static_cast<const float*>(workspace.token_alpha.data),
        static_cast<const float*>(workspace.shared_scale.data),
        static_cast<const float*>(workspace.scratch.data), plan.tokens, plan.d4_schedule, stream,
        nullptr, epilogue);
}

template <class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
    case 1:
        launch.template operator()<1>();
        return;
    case 2:
        launch.template operator()<2>();
        return;
    case 3:
        launch.template operator()<3>();
        return;
    case 4:
        launch.template operator()<4>();
        return;
    case 5:
        launch.template operator()<5>();
        return;
    case 6:
        launch.template operator()<6>();
        return;
    case 7:
        launch.template operator()<7>();
        return;
    case 8:
        launch.template operator()<8>();
        return;
    case 9:
        launch.template operator()<9>();
        return;
    case 10:
        launch.template operator()<10>();
        return;
    case 11:
        launch.template operator()<11>();
        return;
    case 12:
        launch.template operator()<12>();
        return;
    case 13:
        launch.template operator()<13>();
        return;
    case 14:
        launch.template operator()<14>();
        return;
    case 15:
        launch.template operator()<15>();
        return;
    case 16:
        launch.template operator()<16>();
        return;
    case 17:
        launch.template operator()<17>();
        return;
    case 18:
        launch.template operator()<18>();
        return;
    case 19:
        launch.template operator()<19>();
        return;
    case 20:
        launch.template operator()<20>();
        return;
    case 21:
        launch.template operator()<21>();
        return;
    case 22:
        launch.template operator()<22>();
        return;
    case 23:
        launch.template operator()<23>();
        return;
    case 24:
        launch.template operator()<24>();
        return;
    case 25:
        launch.template operator()<25>();
        return;
    case 26:
        launch.template operator()<26>();
        return;
    case 27:
        launch.template operator()<27>();
        return;
    case 28:
        launch.template operator()<28>();
        return;
    case 29:
        launch.template operator()<29>();
        return;
    case 30:
        launch.template operator()<30>();
        return;
    case 31:
        launch.template operator()<31>();
        return;
    case 32:
        launch.template operator()<32>();
        return;
    case 33:
        launch.template operator()<33>();
        return;
    case 34:
        launch.template operator()<34>();
        return;
    case 35:
        launch.template operator()<35>();
        return;
    case 36:
        launch.template operator()<36>();
        return;
    case 37:
        launch.template operator()<37>();
        return;
    case 38:
        launch.template operator()<38>();
        return;
    case 39:
        launch.template operator()<39>();
        return;
    case 40:
        launch.template operator()<40>();
        return;
    case 41:
        launch.template operator()<41>();
        return;
    case 42:
        launch.template operator()<42>();
        return;
    case 43:
        launch.template operator()<43>();
        return;
    case 44:
        launch.template operator()<44>();
        return;
    case 45:
        launch.template operator()<45>();
        return;
    case 46:
        launch.template operator()<46>();
        return;
    default:
        throw std::invalid_argument("sparse_moe small-T: unsupported token count");
    }
}

} // namespace

// Every mixture here but Gemma 4 projects the router and the experts from the same tokens, and
// passes the same tensor twice. Gemma 4 does not: its router reads the post-attention residual
// normalised with no weight and scaled by a learned per-channel vector, its experts the same
// residual through `pre_feedforward_layernorm_2`. Two projections of one token.
void small_t_launch(const Tensor& x, const Tensor& router_x, const PreparedSparseMoeWeights& weights,
                    Tensor& destination, const SparseMoeSmallTPlan& plan,
                    const SparseMoeSmallTWorkspace& workspace, cudaStream_t stream,
                    const SparseMoeRoundHook* hook, SparseMoeEpilogue epilogue,
                    const SparseMoeSharedJoin* shared_join) {
    static const bool nvfp4_expert_major = [] {
        const char* raw = std::getenv("LUMENFOLD_MOE_NVFP4_EXPERT_MAJOR");
        return raw != nullptr && std::atoi(raw) == 1;
    }();
    const bool allow_expert_major =
        sparse_moe_expert_major_enabled() &&
        (weights.routed_gate_up.qtype != QType::NVFP4 || nvfp4_expert_major);
    const bool hook_resolves = hook != nullptr && hook->resolve != nullptr;
    int* const groups_arg =
        (plan.tokens >= 2 && weights.slot_of_expert == nullptr && !hook_resolves &&
         allow_expert_major)
            ? static_cast<int*>(workspace.groups.data)
            : nullptr;
    dispatch_tokens(plan.tokens, [&]<int Tokens>() {
        if (sparse_moe_fused_router_enabled()) {
            const bool build_groups =
                groups_arg != nullptr && weights.routed_gate_up.qtype != QType::Q4G64_F16S &&
                weights.routed_gate_up.qtype != QType::W8G32_F16S &&
                weights.routed_gate_up.qtype != QType::FP8_E4M3FN_BLK128_F32S;
            launch_fused_router<Tokens>(
                static_cast<const __nv_bfloat16*>(router_x.data),
                static_cast<const __nv_bfloat16*>(weights.router_shared_gate.qdata),
                static_cast<float*>(workspace.scratch.data),
                static_cast<int*>(workspace.token_ids.data),
                static_cast<float*>(workspace.token_alpha.data),
                static_cast<float*>(workspace.shared_scale.data),
                build_groups ? groups_arg : nullptr, weights.router_bias, weights.per_expert_scale,
                stream);
        } else {
            launch_s1<Tokens>(static_cast<const __nv_bfloat16*>(router_x.data),
                              static_cast<const __nv_bfloat16*>(weights.router_shared_gate.qdata),
                              static_cast<float*>(workspace.scratch.data), stream);
            launch_s2<Tokens>(static_cast<const float*>(workspace.scratch.data),
                              static_cast<int*>(workspace.token_ids.data),
                              static_cast<float*>(workspace.token_alpha.data),
                              static_cast<float*>(workspace.shared_scale.data), weights.router_bias,
                              weights.per_expert_scale, stream);
        }
    });
    if (hook_resolves) {
        hook->resolve(hook->context, workspace.token_ids, workspace.token_alpha, x, destination,
                      stream);
    }
    if (hook != nullptr && hook->capture != nullptr) {
        hook->capture(hook->capture_context, workspace.token_ids, hook->capture_base,
                      static_cast<std::int32_t>(x.ne[1]), stream);
    }
    if (allow_expert_major &&
        sparse_moe_decode_launch_expert_major(
            kGeometry, x, weights, destination, static_cast<const int*>(workspace.token_ids.data),
            static_cast<const float*>(workspace.token_alpha.data),
            static_cast<const float*>(workspace.shared_scale.data),
            static_cast<float*>(workspace.scratch.data), groups_arg, plan.tokens, plan.d4_schedule,
            stream, epilogue, shared_join)) {
        sparse_moe_count_expert_major_round();
        return;
    }
    launch_s3_tiled(x, weights, plan, workspace, stream);
    if (shared_join != nullptr) { shared_join->wait_on(stream); }
    launch_s4_tiled(weights, destination, plan, workspace, stream, epilogue);
}

