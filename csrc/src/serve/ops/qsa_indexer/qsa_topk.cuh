#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace sinfer::ops::qsa_detail {

inline constexpr int kTopkClusterN          = 8;
inline constexpr int kTopkClusterThreads    = 1024;
inline constexpr int kTopkClusterMaxRegWins = 16; // <= 524K in registers with 0 spill; > 524K streams L2 via <0>
inline constexpr int kTopkClusterMaxItems   = 36; // 8 * 1024 * 36 = 294,912 blocks (~1.18M tokens)
inline constexpr int kTopkClusterMaxBlocks  = kTopkClusterN * kTopkClusterThreads * kTopkClusterMaxItems;
inline constexpr int kTopkSingleMaxBlocks   = 8192; // up to 32K tokens via single-CTA register Top-K
inline constexpr int kTopkPartThreads       = 512;
inline constexpr int kTopkPartBlocks        = 4096;
inline constexpr int kTopkCandCap           = 8192;
inline constexpr int kTopkCandMaxBudget     = 2048;
inline constexpr int kTopkCandMaxTotal      = kTopkCandCap + kTopkCandMaxBudget;

/// Warp-parallel 256-bin descending suffix digit selector (warp 0, lanes 0..31 x 8 digits).
/// Adapted from Basalt MIT `tp_select` (`qsa_select.cu`).
__device__ __forceinline__ void topk_choose_digit_warp0(
    const std::uint32_t* s_hist, int rem, std::uint32_t prefix, int shift,
    std::uint32_t& next_prefix, std::uint32_t& next_rem) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int v[8];
    int local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = static_cast<int>(s_hist[lane * 8 + j]);
        local += v[j];
    }
    int suf = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xFFFFFFFFU, suf, o);
        if (lane + o < 32) { suf += y; }
    }
    const int above_lane = suf - local;
    int acc              = above_lane;
    int chosen           = -1;
    int before           = 0;
    if (above_lane < rem) {
#pragma unroll
        for (int j = 7; j >= 0; --j) {
            const int c = v[j];
            if (chosen < 0 && acc + c >= rem) {
                chosen = lane * 8 + j;
                before = acc;
            }
            acc += c;
        }
    }
    const unsigned hit_mask = __ballot_sync(0xFFFFFFFFU, chosen >= 0);
    const int win_lane      = hit_mask != 0U ? (__ffs(static_cast<int>(hit_mask)) - 1) : 0;
    const int picked_d      = __shfl_sync(0xFFFFFFFFU, chosen >= 0 ? chosen : 0, win_lane);
    const int picked_b      = __shfl_sync(0xFFFFFFFFU, chosen >= 0 ? before : 0, win_lane);
    next_prefix             = prefix | (static_cast<std::uint32_t>(picked_d) << shift);
    next_rem                = static_cast<std::uint32_t>(max(1, rem - picked_b));
}

/// Warp-parallel 256-bin ascending prefix digit selector (for ascending block_id tie-breaking).
__device__ __forceinline__ void topk_choose_digit_asc_warp0(
    const std::uint32_t* s_hist, int rem, std::uint32_t prefix, int shift,
    std::uint32_t& next_prefix, std::uint32_t& next_rem) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int v[8];
    int local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = static_cast<int>(s_hist[lane * 8 + j]);
        local += v[j];
    }
    int pref = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, pref, o);
        if (lane >= o) { pref += y; }
    }
    const int below_lane = pref - local;
    int acc              = below_lane;
    int chosen           = -1;
    int before           = 0;
    if (below_lane < rem) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = v[j];
            if (chosen < 0 && acc + c >= rem) {
                chosen = lane * 8 + j;
                before = acc;
            }
            acc += c;
        }
    }
    const unsigned hit_mask = __ballot_sync(0xFFFFFFFFU, chosen >= 0);
    const int win_lane      = hit_mask != 0U ? (__ffs(static_cast<int>(hit_mask)) - 1) : 0;
    const int picked_d      = __shfl_sync(0xFFFFFFFFU, chosen >= 0 ? chosen : 255, win_lane);
    const int picked_b      = __shfl_sync(0xFFFFFFFFU, chosen >= 0 ? before : 0, win_lane);
    next_prefix             = prefix | (static_cast<std::uint32_t>(picked_d) << shift);
    next_rem                = static_cast<std::uint32_t>(max(1, rem - picked_b));
}

/// Maps an IEEE float score to a strictly monotonic unsigned 32-bit key (NaN / -0 -> 0).
__device__ __forceinline__ std::uint32_t ordered_score_key(float value) {
    if (isnan(value)) { return 0U; }
    if (value == 0.0F) { value = 0.0F; }
    const std::uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000U) != 0U ? ~bits : (bits ^ 0x80000000U);
}

/// Exclusive scan across 512 threads (16 warps).
template <int Threads>
__device__ __forceinline__ int block_exclusive_sum(int val, int* warp_totals, int& block_sum) {
    static_assert(Threads <= 1024 && Threads % 32 == 0);
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;

    int inclusive = val;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xFFFFFFFFU, inclusive, offset);
        if (lane >= offset) { inclusive += other; }
    }
    const int warp_excl = inclusive - val;
    if (lane == 31) { warp_totals[warp] = inclusive; }
    __syncthreads();

    if (warp == 0) {
        int wv = lane < kWarps ? warp_totals[lane] : 0;
        int wi = wv;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xFFFFFFFFU, wi, offset);
            if (lane >= offset) { wi += other; }
        }
        if (lane < kWarps) { warp_totals[lane] = wi - wv; }
        if (lane == kWarps - 1) { warp_totals[kWarps] = wi; }
    }
    __syncthreads();
    block_sum    = warp_totals[kWarps];
    const int r  = warp_totals[warp] + warp_excl;
    __syncthreads();
    return r;
}

/// Fast warp-ballot exclusive scan over booleans (`2` barriers total vs `3` in general scan).
template <int Threads>
__device__ __forceinline__ int block_ballot_excl_sum(bool pred, int* warp_totals,
                                                     int& block_sum) {
    static_assert(Threads <= 1024 && Threads % 32 == 0);
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;

    const unsigned mask = __ballot_sync(0xFFFFFFFFU, pred);
    const int w_cnt     = __popc(mask);
    const int w_excl    = __popc(mask & ((1U << lane) - 1U));
    if (lane == 0) { warp_totals[warp] = w_cnt; }
    __syncthreads();

    if (warp == 0) {
        const int wv = lane < kWarps ? warp_totals[lane] : 0;
        int wi       = wv;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xFFFFFFFFU, wi, offset);
            if (lane >= offset) { wi += other; }
        }
        if (lane < kWarps) { warp_totals[lane] = wi - wv; }
        if (lane == kWarps - 1) { warp_totals[kWarps] = wi; }
    }
    __syncthreads();
    block_sum   = warp_totals[kWarps];
    const int r = warp_totals[warp] + w_excl;
    __syncthreads();
    return r;
}

/// Block-wide signed integer max reduction (`>= -1`), valid on thread 0.
template <int Threads>
__device__ __forceinline__ int block_reduce_max(int val, int* warp_scratch) {
    static_assert(Threads <= 1024 && Threads % 32 == 0);
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = max(val, __shfl_xor_sync(0xFFFFFFFFU, val, off));
    }
    if (lane == 0) { warp_scratch[warp] = val; }
    __syncthreads();
    int res = -1;
    if (warp == 0) {
        res = lane < kWarps ? warp_scratch[lane] : -1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            res = max(res, __shfl_xor_sync(0xFFFFFFFFU, res, off));
        }
    }
    __syncthreads();
    return res;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void cluster_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ unsigned cluster_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
__device__ __forceinline__ std::uint32_t cluster_map_smem(const void* ptr, unsigned rank) {
    const std::uint32_t local = static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
    std::uint32_t mapped;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(mapped) : "r"(local), "r"(rank));
    return mapped;
}
__device__ __forceinline__ void cluster_store_u32(std::uint32_t mapped_addr, std::uint32_t val) {
    asm volatile("st.shared::cluster.u32 [%0], %1;\n" ::"r"(mapped_addr), "r"(val) : "memory");
}
#endif

/// SM120 8-CTA Cluster DSMEM Top-K: handles `scored <= kTopkClusterMaxBlocks` (`~1.18M` tokens)
/// in a single graph-capturable `cudaLaunchKernelEx` cluster=8 launch across `4,096` threads/query.
/// `MaxWins > 0` pins keys in registers (`#pragma unroll`) without local-memory spills;
/// `MaxWins == 0` streams directly from L2-hot `scores` for ultra-deep (`>512K`) contexts.
/// Must only be launched when `device_sm >= 90`.
/// Adapted from the cluster DSMEM radix Top-K pattern in Basalt (MIT).
template <int MaxWins = 0>
__global__ void __launch_bounds__(kTopkClusterThreads)
    qsa_topk_cluster_kernel(const float* __restrict__ scores, std::int32_t score_stride,
                            const std::int32_t* __restrict__ positions, std::int32_t rows,
                            std::int32_t block_size, std::int32_t budget,
                            std::int32_t* __restrict__ out_blocks, std::int32_t out_stride,
                            std::int32_t* __restrict__ out_counts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int row  = static_cast<int>(blockIdx.x) / kTopkClusterN;
    const int rank = static_cast<int>(cluster_rank());
    const int tid  = static_cast<int>(threadIdx.x);
    if (row >= rows) { return; }

    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_remote_hist[kTopkClusterN][256];
    __shared__ std::uint32_t s_bcast[4]; // [0]=tau_prefix, [1]=rem, [2]=eq_budget
    __shared__ int s_counts[kTopkClusterN][2];
    __shared__ int s_warp_scan[33];

    const int pos = positions[row];
    if (pos < 0) {
        if (rank == 0 && tid == 0) { out_counts[row] = 0; }
        return;
    }
    const int visible = pos + 1;
    const int scored  = visible / block_size;
    const int touched = (visible + block_size - 1) / block_size;
    std::int32_t* dst = out_blocks + static_cast<std::int64_t>(row) * out_stride;

    // Short rows (`scored <= budget`): rank 0 emits all touched blocks directly.
    if (scored <= budget) {
        const int emit_n = min(touched, out_stride);
        if (rank == 0) {
            for (int b = tid; b < emit_n; b += kTopkClusterThreads) { dst[b] = b; }
            if (tid == 0) { out_counts[row] = emit_n; }
        }
        return;
    }

    // Partition [0, scored) cleanly across 8 CTAs in contiguous chunks (aligned to 32).
    const int raw_per   = (scored + kTopkClusterN - 1) / kTopkClusterN;
    const int cta_per   = ((raw_per + 31) / 32) * 32;
    const int cta_begin = min(rank * cta_per, scored);
    const int cta_end   = min((rank + 1) * cta_per, scored);
    const int cta_len   = max(0, cta_end - cta_begin);
    const int windows   = (cta_len + kTopkClusterThreads - 1) / kTopkClusterThreads;

    const float* row_scores = scores + static_cast<std::int64_t>(row) * score_stride;
    std::uint32_t keys[(MaxWins > 0) ? MaxWins : 1];
    if constexpr (MaxWins > 0) {
#pragma unroll
        for (int w = 0; w < MaxWins; ++w) {
            const int rel = w * kTopkClusterThreads + tid;
            keys[w] =
                (rel < cta_len) ? ordered_score_key(__ldg(row_scores + cta_begin + rel)) : 0U;
        }
    }

    // Ensure every CTA initialized DSMEM before remote writes.
    cluster_arrive();
    cluster_wait();

    std::uint32_t prefix = 0U;
    std::uint32_t mask   = 0U;
    int rem              = budget;

    // 4 radix passes over 8-bit digits (MSB -> LSB) via cluster DSMEM histogram reduce.
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) { s_hist[tid] = 0U; }
        __syncthreads();

        if constexpr (MaxWins > 0) {
#pragma unroll
            for (int w = 0; w < MaxWins; ++w) {
                const int rel = w * kTopkClusterThreads + tid;
                if (rel < cta_len && ((keys[w] & mask) == prefix)) {
                    atomicAdd(&s_hist[(keys[w] >> shift) & 0xFFU], 1U);
                }
            }
        } else {
            const int lane = tid & 31;
            float nx       = (tid < cta_len) ? __ldg(row_scores + cta_begin + tid) : 0.0F;
            for (int w = 0; w < windows; ++w) {
                const int rel      = w * kTopkClusterThreads + tid;
                const int next_rel = rel + kTopkClusterThreads;
                const float cur    = nx;
                if (next_rel < cta_len) { nx = __ldg(row_scores + cta_begin + next_rel); }
                int bin = -1;
                if (rel < cta_len) {
                    const std::uint32_t k = ordered_score_key(cur);
                    if ((k & mask) == prefix) { bin = static_cast<int>((k >> shift) & 0xFFU); }
                }
                const unsigned same = __match_any_sync(0xFFFFFFFFU, bin);
                if (bin >= 0 && lane == (__ffs(static_cast<int>(same)) - 1)) {
                    atomicAdd(&s_hist[bin], static_cast<std::uint32_t>(__popc(same)));
                }
            }
        }
        __syncthreads();

        if (tid < 256) {
            const std::uint32_t dst_addr = cluster_map_smem(&s_remote_hist[rank][tid], 0U);
            cluster_store_u32(dst_addr, s_hist[tid]);
        }
        cluster_arrive();
        cluster_wait();

        if (rank == 0) {
            if (tid < 256) {
                std::uint32_t sum = 0U;
#pragma unroll
                for (int r = 0; r < kTopkClusterN; ++r) { sum += s_remote_hist[r][tid]; }
                s_hist[tid] = sum;
            }
            __syncthreads();
            if (tid < 32) {
                std::uint32_t next_prefix = 0U;
                std::uint32_t next_rem    = 0U;
                topk_choose_digit_warp0(s_hist, rem, prefix, shift, next_prefix, next_rem);
                if (tid == 0) {
                    for (int r = 0; r < kTopkClusterN; ++r) {
                        cluster_store_u32(cluster_map_smem(&s_bcast[0], static_cast<unsigned>(r)),
                                          next_prefix);
                        cluster_store_u32(cluster_map_smem(&s_bcast[1], static_cast<unsigned>(r)),
                                          next_rem);
                    }
                }
            }
        }
        cluster_arrive();
        cluster_wait();
        __syncthreads();
        prefix = s_bcast[0];
        rem    = static_cast<int>(s_bcast[1]);
        mask |= (0xFFU << shift);
    }

    const std::uint32_t tau = prefix;

    // Count > tau and == tau per CTA.
    int local_gt = 0;
    int local_eq = 0;
    if constexpr (MaxWins > 0) {
#pragma unroll
        for (int w = 0; w < MaxWins; ++w) {
            const int rel = w * kTopkClusterThreads + tid;
            if (rel < cta_len) {
                local_gt += (keys[w] > tau) ? 1 : 0;
                local_eq += (keys[w] == tau) ? 1 : 0;
            }
        }
    } else {
        for (int w = 0; w < windows; ++w) {
            const int rel = w * kTopkClusterThreads + tid;
            if (rel < cta_len) {
                const std::uint32_t k = ordered_score_key(__ldg(row_scores + cta_begin + rel));
                local_gt += (k > tau) ? 1 : 0;
                local_eq += (k == tau) ? 1 : 0;
            }
        }
    }
    int gt_cta = 0;
    int eq_cta = 0;
    (void)block_exclusive_sum<kTopkClusterThreads>(local_gt, s_warp_scan, gt_cta);
    (void)block_exclusive_sum<kTopkClusterThreads>(local_eq, s_warp_scan, eq_cta);

    if (tid == 0) {
        for (int r = 0; r < kTopkClusterN; ++r) {
            cluster_store_u32(cluster_map_smem(&s_counts[rank][0], static_cast<unsigned>(r)),
                              static_cast<std::uint32_t>(gt_cta));
            cluster_store_u32(cluster_map_smem(&s_counts[rank][1], static_cast<unsigned>(r)),
                              static_cast<std::uint32_t>(eq_cta));
        }
    }
    cluster_arrive();
    cluster_wait();
    __syncthreads();

    // Every CTA computes identical prefix offsets across ranks 0..7!
    int total_gt     = 0;
    int gt_before    = 0;
    int eq_before    = 0;
#pragma unroll
    for (int r = 0; r < kTopkClusterN; ++r) {
        const int rg = s_counts[r][0];
        const int re = s_counts[r][1];
        if (r < rank) {
            gt_before += rg;
            eq_before += re;
        }
        total_gt += rg;
    }
    const int total_eq_budget = max(0, budget - total_gt);
    const int eq_taken_before = min(eq_before, total_eq_budget);
    const int eq_budget_cta   = max(0, min(eq_cta, total_eq_budget - eq_taken_before));
    int out_pos               = gt_before + eq_taken_before;
    int eq_emitted_cta        = 0;

    // Emit selected blocks strictly in ascending window & thread order, skipping empty windows!
    if constexpr (MaxWins > 0) {
#pragma unroll
        for (int w = 0; w < MaxWins; ++w) {
            if (w >= windows) { break; }
            const int rel       = w * kTopkClusterThreads + tid;
            const bool in_r     = rel < cta_len;
            const bool is_gt    = in_r && (keys[w] > tau);
            const bool want_eq  = eq_emitted_cta < eq_budget_cta;
            const bool is_eq    = want_eq && in_r && (keys[w] == tau);
            if (!__syncthreads_or(is_gt || is_eq)) { continue; }
            bool take_eq = false;
            if (want_eq && __syncthreads_or(is_eq)) {
                int win_eq_total     = 0;
                const int win_eq_idx = block_ballot_excl_sum<kTopkClusterThreads>(
                    is_eq, s_warp_scan, win_eq_total);
                take_eq = is_eq && (eq_emitted_cta + win_eq_idx < eq_budget_cta);
                eq_emitted_cta += min(win_eq_total, max(0, eq_budget_cta - eq_emitted_cta));
            }
            const bool take    = is_gt || take_eq;
            int win_take_total = 0;
            const int win_pos  = block_ballot_excl_sum<kTopkClusterThreads>(
                take, s_warp_scan, win_take_total);
            if (take && out_pos + win_pos < out_stride) {
                dst[out_pos + win_pos] = cta_begin + rel;
            }
            out_pos += win_take_total;
        }
    } else {
        for (int w = 0; w < windows; ++w) {
            const int rel         = w * kTopkClusterThreads + tid;
            const bool in_r       = rel < cta_len;
            const std::uint32_t k =
                in_r ? ordered_score_key(__ldg(row_scores + cta_begin + rel)) : 0U;
            const bool is_gt   = in_r && (k > tau);
            const bool want_eq = eq_emitted_cta < eq_budget_cta;
            const bool is_eq   = want_eq && in_r && (k == tau);
            if (!__syncthreads_or(is_gt || is_eq)) { continue; }
            bool take_eq = false;
            if (want_eq && __syncthreads_or(is_eq)) {
                int win_eq_total     = 0;
                const int win_eq_idx = block_ballot_excl_sum<kTopkClusterThreads>(
                    is_eq, s_warp_scan, win_eq_total);
                take_eq = is_eq && (eq_emitted_cta + win_eq_idx < eq_budget_cta);
                eq_emitted_cta += min(win_eq_total, max(0, eq_budget_cta - eq_emitted_cta));
            }
            const bool take    = is_gt || take_eq;
            int win_take_total = 0;
            const int win_pos  = block_ballot_excl_sum<kTopkClusterThreads>(
                take, s_warp_scan, win_take_total);
            if (take && out_pos + win_pos < out_stride) {
                dst[out_pos + win_pos] = cta_begin + rel;
            }
            out_pos += win_take_total;
        }
    }

    // Rank 0 appends any open tail blocks `[scored, touched)` cleanly.
    if (rank == 0) {
        const int tail_n = touched - scored;
        if (tid < tail_n && (budget + tid) < out_stride) {
            dst[budget + tid] = scored + tid;
        }
        if (tid == 0) { out_counts[row] = min(budget + tail_n, out_stride); }
    }
#else
    (void)scores;
    (void)score_stride;
    (void)positions;
    (void)rows;
    (void)block_size;
    (void)budget;
    (void)out_blocks;
    (void)out_stride;
    (void)out_counts;
#endif
}

inline int cluster_topk_cta_windows(std::int32_t max_blocks) {
    const int raw_per = (max_blocks + kTopkClusterN - 1) / kTopkClusterN;
    const int cta_per = ((raw_per + 31) / 32) * 32;
    return (cta_per + kTopkClusterThreads - 1) / kTopkClusterThreads;
}

inline bool cluster_topk_configure_all(cudaStream_t stream) {
    static bool attr_configured = false;
    static bool occ_checked     = false;
    static bool occ_ok          = false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) != cudaSuccess) {
        (void)cudaGetLastError();
        cap = cudaStreamCaptureStatusNone;
    }
    if (!attr_configured && cap == cudaStreamCaptureStatusNone) {
        const bool ok =
            cudaFuncSetAttribute(qsa_topk_cluster_kernel<1>,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess &&
            cudaFuncSetAttribute(qsa_topk_cluster_kernel<2>,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess &&
            cudaFuncSetAttribute(qsa_topk_cluster_kernel<4>,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess &&
            cudaFuncSetAttribute(qsa_topk_cluster_kernel<8>,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess &&
            cudaFuncSetAttribute(qsa_topk_cluster_kernel<16>,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess &&
            cudaFuncSetAttribute(qsa_topk_cluster_kernel<0>,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess;
        if (ok) { attr_configured = true; }
        (void)cudaGetLastError();
    }
    if (!occ_checked) {
        cudaLaunchConfig_t occ_cfg{};
        occ_cfg.gridDim  = dim3(kTopkClusterN, 1, 1);
        occ_cfg.blockDim = dim3(kTopkClusterThreads, 1, 1);
        int max_cluster  = 0;
        if (cudaOccupancyMaxPotentialClusterSize(&max_cluster, qsa_topk_cluster_kernel<0>,
                                                 &occ_cfg) == cudaSuccess) {
            occ_ok      = max_cluster >= kTopkClusterN;
            occ_checked = true;
        }
        (void)cudaGetLastError();
    }
    return occ_checked && occ_ok;
}

inline cudaError_t launch_qsa_topk_cluster(const cudaLaunchConfig_t& cfg,
                                           std::int32_t max_blocks, const float* scores,
                                           std::int32_t score_stride,
                                           const std::int32_t* positions, std::int32_t rows,
                                           std::int32_t block_size, std::int32_t budget,
                                           std::int32_t* out_blocks, std::int32_t out_stride,
                                           std::int32_t* out_counts) {
    const int wins = cluster_topk_cta_windows(max_blocks);
    if (wins <= 1) {
        return cudaLaunchKernelEx(&cfg, qsa_topk_cluster_kernel<1>, scores, score_stride, positions,
                                  rows, block_size, budget, out_blocks, out_stride, out_counts);
    }
    if (wins <= 2) {
        return cudaLaunchKernelEx(&cfg, qsa_topk_cluster_kernel<2>, scores, score_stride, positions,
                                  rows, block_size, budget, out_blocks, out_stride, out_counts);
    }
    if (wins <= 4) {
        return cudaLaunchKernelEx(&cfg, qsa_topk_cluster_kernel<4>, scores, score_stride, positions,
                                  rows, block_size, budget, out_blocks, out_stride, out_counts);
    }
    if (wins <= 8) {
        return cudaLaunchKernelEx(&cfg, qsa_topk_cluster_kernel<8>, scores, score_stride, positions,
                                  rows, block_size, budget, out_blocks, out_stride, out_counts);
    }
    if (wins <= kTopkClusterMaxRegWins) {
        return cudaLaunchKernelEx(&cfg, qsa_topk_cluster_kernel<16>, scores, score_stride,
                                  positions, rows, block_size, budget, out_blocks, out_stride,
                                  out_counts);
    }
    return cudaLaunchKernelEx(&cfg, qsa_topk_cluster_kernel<0>, scores, score_stride, positions,
                              rows, block_size, budget, out_blocks, out_stride, out_counts);
}

/// Single-CTA Radix Top-K for short/medium histories (`scored <= kTopkSingleMaxBlocks = 8192`).
template <int MaxWins = 2, int Threads = kTopkPartThreads>
__global__ void __launch_bounds__(Threads)
    qsa_topk_single_cta_kernel(const float* __restrict__ scores, std::int32_t score_stride,
                               const std::int32_t* __restrict__ positions, std::int32_t rows,
                               std::int32_t block_size, std::int32_t budget,
                               std::int32_t* __restrict__ out_blocks, std::int32_t out_stride,
                               std::int32_t* __restrict__ out_counts) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) { return; }

    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_bcast[2];
    __shared__ int s_warp_scan[(Threads / 32) + 1];

    const int pos = positions[row];
    if (pos < 0) {
        if (tid == 0) { out_counts[row] = 0; }
        return;
    }
    const int visible = pos + 1;
    const int scored  = visible / block_size;
    const int touched = (visible + block_size - 1) / block_size;
    std::int32_t* dst = out_blocks + static_cast<std::int64_t>(row) * out_stride;

    if (scored <= budget) {
        const int emit_n = min(touched, out_stride);
        for (int b = tid; b < emit_n; b += Threads) { dst[b] = b; }
        if (tid == 0) { out_counts[row] = emit_n; }
        return;
    }

    const int windows       = (scored + Threads - 1) / Threads;
    const float* row_scores = scores + static_cast<std::int64_t>(row) * score_stride;

    std::uint32_t keys[MaxWins];
#pragma unroll
    for (int w = 0; w < MaxWins; ++w) {
        const int b = w * Threads + tid;
        keys[w]     = b < scored ? ordered_score_key(row_scores[b]) : 0U;
    }

    std::uint32_t prefix = 0U;
    std::uint32_t mask   = 0U;
    int rem              = budget;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) { s_hist[tid] = 0U; }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < MaxWins; ++w) {
            const int b = w * Threads + tid;
            if (b < scored && ((keys[w] & mask) == prefix)) {
                atomicAdd(&s_hist[(keys[w] >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();
        if (tid < 32) {
            std::uint32_t next_prefix = 0U;
            std::uint32_t next_rem    = 0U;
            topk_choose_digit_warp0(s_hist, rem, prefix, shift, next_prefix, next_rem);
            if (tid == 0) {
                s_bcast[0] = next_prefix;
                s_bcast[1] = next_rem;
            }
        }
        __syncthreads();
        prefix = s_bcast[0];
        rem    = static_cast<int>(s_bcast[1]);
        mask |= (0xFFU << shift);
    }

    const std::uint32_t tau = prefix;
    int local_gt            = 0;
#pragma unroll
    for (int w = 0; w < MaxWins; ++w) {
        const int b = w * Threads + tid;
        if (b < scored && keys[w] > tau) { ++local_gt; }
    }
    int total_gt = 0;
    (void)block_exclusive_sum<Threads>(local_gt, s_warp_scan, total_gt);

    const int total_eq_budget = max(0, budget - total_gt);
    int eq_emitted            = 0;
    int out_pos               = 0;
#pragma unroll
    for (int w = 0; w < MaxWins; ++w) {
        if (w >= windows) { break; }
        const int b        = w * Threads + tid;
        const bool in_r    = b < scored;
        const bool is_gt   = in_r && (keys[w] > tau);
        const bool want_eq = eq_emitted < total_eq_budget;
        const bool is_eq   = want_eq && in_r && (keys[w] == tau);
        if (!__syncthreads_or(is_gt || is_eq)) { continue; }
        bool take_eq = false;
        if (want_eq && __syncthreads_or(is_eq)) {
            int win_eq_total     = 0;
            const int win_eq_idx = block_ballot_excl_sum<Threads>(is_eq, s_warp_scan, win_eq_total);
            take_eq              = is_eq && (eq_emitted + win_eq_idx < total_eq_budget);
            eq_emitted += min(win_eq_total, max(0, total_eq_budget - eq_emitted));
        }
        const bool take    = is_gt || take_eq;
        int win_take_total = 0;
        const int win_pos  = block_ballot_excl_sum<Threads>(take, s_warp_scan, win_take_total);
        if (take && out_pos + win_pos < out_stride) { dst[out_pos + win_pos] = b; }
        out_pos += win_take_total;
    }

    const int tail_n = touched - scored;
    if (tid < tail_n && (budget + tid) < out_stride) { dst[budget + tid] = scored + tid; }
    if (tid == 0) { out_counts[row] = min(budget + tail_n, out_stride); }
}

inline void launch_qsa_topk_single_cta(std::int32_t max_blocks, const float* scores,
                                       std::int32_t score_stride, const std::int32_t* positions,
                                       std::int32_t rows, std::int32_t block_size,
                                       std::int32_t budget, std::int32_t* out_blocks,
                                       std::int32_t out_stride, std::int32_t* out_counts,
                                       cudaStream_t stream) {
    const int wins = (max_blocks + kTopkPartThreads - 1) / kTopkPartThreads;
    if (wins <= 2) {
        qsa_topk_single_cta_kernel<2><<<rows, kTopkPartThreads, 0, stream>>>(
            scores, score_stride, positions, rows, block_size, budget, out_blocks, out_stride,
            out_counts);
    } else if (wins <= 4) {
        qsa_topk_single_cta_kernel<4><<<rows, kTopkPartThreads, 0, stream>>>(
            scores, score_stride, positions, rows, block_size, budget, out_blocks, out_stride,
            out_counts);
    } else if (wins <= 8) {
        qsa_topk_single_cta_kernel<8><<<rows, kTopkPartThreads, 0, stream>>>(
            scores, score_stride, positions, rows, block_size, budget, out_blocks, out_stride,
            out_counts);
    } else {
        qsa_topk_single_cta_kernel<16><<<rows, kTopkPartThreads, 0, stream>>>(
            scores, score_stride, positions, rows, block_size, budget, out_blocks, out_stride,
            out_counts);
    }
}

/// Exact single-CTA Top-K merging optional seed `carry` (`<= budget`) + filtered `(cand_keys,
/// cand_ids)` (`<= MaxCand`) with ascending `block_id` tie-breaking matching dense bit-for-bit.
template <int MaxCand = kTopkCandCap, int MaxTotal = kTopkCandMaxTotal,
          int Threads = kTopkPartThreads>
__global__ void __launch_bounds__(Threads)
    qsa_topk_cand_kernel(const std::uint32_t* __restrict__ carry_keys,
                         const std::int32_t* __restrict__ carry_ids,
                         const std::int32_t* __restrict__ carry_counts,
                         const std::uint32_t* __restrict__ cand_keys,
                         const std::int32_t* __restrict__ cand_ids,
                         const std::int32_t* __restrict__ cand_counts,
                         std::int32_t* __restrict__ overflow_rows,
                         std::int32_t* __restrict__ any_overflow,
                         const std::int32_t* __restrict__ positions, std::int32_t first_row,
                         std::int32_t row_count, std::int32_t block_size, std::int32_t budget,
                         std::int32_t* __restrict__ out_blocks, std::int32_t out_stride,
                         std::int32_t* __restrict__ out_counts) {
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= row_count) { return; }

    const int global_row = first_row + r;
    const int pos        = positions[global_row];
    std::int32_t* dst    = out_blocks + static_cast<std::int64_t>(global_row) * out_stride;
    if (pos < 0) {
        if (tid == 0) { out_counts[global_row] = 0; }
        return;
    }
    const int visible = pos + 1;
    const int scored  = visible / block_size;
    const int touched = (visible + block_size - 1) / block_size;
    if (scored <= budget) {
        const int emit_n = min(touched, out_stride);
        for (int b = tid; b < emit_n; b += Threads) { dst[b] = b; }
        if (tid == 0) { out_counts[global_row] = emit_n; }
        return;
    }

    if (overflow_rows[r] != 0) { return; }
    const int carry_cnt = (carry_counts != nullptr) ? carry_counts[r] : 0;
    const int filt_cnt  = cand_counts[r];
    const int raw_cnt   = carry_cnt + filt_cnt;
    if (filt_cnt > MaxCand || carry_cnt > budget || raw_cnt > MaxTotal || raw_cnt < budget ||
        budget > kTopkCandMaxBudget) {
        if (tid == 0) {
            overflow_rows[r] = 1;
            atomicOr(any_overflow, 1);
        }
        return;
    }

    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_bcast[2];
    __shared__ int s_warp_scan[(Threads / 32) + 1];
    __shared__ std::int32_t s_out[kTopkCandMaxBudget];

    constexpr int kMaxWins     = (MaxTotal + Threads - 1) / Threads;
    const std::uint32_t* row_ck =
        carry_keys != nullptr ? (carry_keys + static_cast<std::int64_t>(r) * budget) : nullptr;
    const std::int32_t* row_cid =
        carry_ids != nullptr ? (carry_ids + static_cast<std::int64_t>(r) * budget) : nullptr;
    const std::uint32_t* row_k = cand_keys + static_cast<std::int64_t>(r) * MaxCand;
    const std::int32_t* row_id = cand_ids + static_cast<std::int64_t>(r) * MaxCand;

    std::uint32_t keys[kMaxWins];
    std::int32_t ids[kMaxWins];
#pragma unroll
    for (int w = 0; w < kMaxWins; ++w) {
        const int i = w * Threads + tid;
        if (i < carry_cnt) {
            keys[w] = row_ck[i];
            ids[w]  = row_cid[i];
        } else if (i < raw_cnt) {
            const int fi = i - carry_cnt;
            keys[w]      = row_k[fi];
            ids[w]       = row_id[fi];
        } else {
            keys[w] = 0U;
            ids[w]  = 0x7FFFFFFF;
        }
    }

    std::uint32_t prefix = 0U;
    std::uint32_t mask   = 0U;
    int rem              = budget;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) { s_hist[tid] = 0U; }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kMaxWins; ++w) {
            const int i = w * Threads + tid;
            if (i < raw_cnt && ((keys[w] & mask) == prefix)) {
                atomicAdd(&s_hist[(keys[w] >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();
        if (tid < 32) {
            std::uint32_t next_prefix = 0U;
            std::uint32_t next_rem    = 0U;
            topk_choose_digit_warp0(s_hist, rem, prefix, shift, next_prefix, next_rem);
            if (tid == 0) {
                s_bcast[0] = next_prefix;
                s_bcast[1] = next_rem;
            }
        }
        __syncthreads();
        prefix = s_bcast[0];
        rem    = static_cast<int>(s_bcast[1]);
        mask |= (0xFFU << shift);
    }

    const std::uint32_t tau = prefix;
    int local_gt            = 0;
    int local_eq            = 0;
#pragma unroll
    for (int w = 0; w < kMaxWins; ++w) {
        const int i = w * Threads + tid;
        if (i < raw_cnt) {
            if (keys[w] > tau) { ++local_gt; }
            else if (keys[w] == tau) { ++local_eq; }
        }
    }
    int total_gt = 0;
    int total_eq = 0;
    (void)block_exclusive_sum<Threads>(local_gt, s_warp_scan, total_gt);
    (void)block_exclusive_sum<Threads>(local_eq, s_warp_scan, total_eq);
    const int eq_budget = max(0, budget - total_gt);

    std::int32_t cut_id = 0x7FFFFFFF;
    if (eq_budget == 0) {
        cut_id = -1;
    } else if (total_eq > eq_budget) {
        std::uint32_t id_prefix = 0U;
        std::uint32_t id_mask   = 0U;
        int id_rem              = eq_budget;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) { s_hist[tid] = 0U; }
            __syncthreads();
#pragma unroll
            for (int w = 0; w < kMaxWins; ++w) {
                const int i = w * Threads + tid;
                if (i < raw_cnt && keys[w] == tau) {
                    const std::uint32_t uid = static_cast<std::uint32_t>(ids[w]);
                    if ((uid & id_mask) == id_prefix) {
                        atomicAdd(&s_hist[(uid >> shift) & 0xFFU], 1U);
                    }
                }
            }
            __syncthreads();
            if (tid < 32) {
                std::uint32_t next_prefix = 0U;
                std::uint32_t next_rem    = 0U;
                topk_choose_digit_asc_warp0(s_hist, id_rem, id_prefix, shift, next_prefix,
                                            next_rem);
                if (tid == 0) {
                    s_bcast[0] = next_prefix;
                    s_bcast[1] = next_rem;
                }
            }
            __syncthreads();
            id_prefix = s_bcast[0];
            id_rem    = static_cast<int>(s_bcast[1]);
            id_mask |= (0xFFU << shift);
        }
        cut_id = static_cast<std::int32_t>(id_prefix);
    }

    int local_lt_cut = 0;
#pragma unroll
    for (int w = 0; w < kMaxWins; ++w) {
        const int i = w * Threads + tid;
        if (i < raw_cnt && keys[w] == tau && ids[w] < cut_id) { ++local_lt_cut; }
    }
    int total_lt_cut = 0;
    (void)block_exclusive_sum<Threads>(local_lt_cut, s_warp_scan, total_lt_cut);
    const int cut_eq_budget = max(0, eq_budget - total_lt_cut);

    int eq_emitted    = 0;
    int out_pos       = 0;
    const int windows = (raw_cnt + Threads - 1) / Threads;
#pragma unroll
    for (int w = 0; w < kMaxWins; ++w) {
        if (w >= windows) { break; }
        const int i        = w * Threads + tid;
        const bool in_r    = i < raw_cnt;
        const bool is_gt   = in_r && ((keys[w] > tau) || (keys[w] == tau && ids[w] < cut_id));
        const bool want_eq = eq_emitted < cut_eq_budget;
        const bool is_eq   = want_eq && in_r && (keys[w] == tau && ids[w] == cut_id);
        if (!__syncthreads_or(is_gt || is_eq)) { continue; }
        bool take_eq = false;
        if (want_eq && __syncthreads_or(is_eq)) {
            int win_eq_total     = 0;
            const int win_eq_idx = block_ballot_excl_sum<Threads>(is_eq, s_warp_scan, win_eq_total);
            take_eq              = is_eq && (eq_emitted + win_eq_idx < cut_eq_budget);
            eq_emitted += min(win_eq_total, max(0, cut_eq_budget - eq_emitted));
        }
        const bool take    = is_gt || take_eq;
        int win_take_total = 0;
        const int win_pos  = block_ballot_excl_sum<Threads>(take, s_warp_scan, win_take_total);
        if (take && out_pos + win_pos < budget) { s_out[out_pos + win_pos] = ids[w]; }
        out_pos += win_take_total;
    }

    const int sort_cnt = min(out_pos, budget);
    int sort_n         = 1;
    while (sort_n < sort_cnt) { sort_n <<= 1; }
    for (int i = sort_cnt + tid; i < sort_n; i += Threads) { s_out[i] = 0x7FFFFFFF; }
    __syncthreads();
    const int half_n = sort_n >> 1;
    for (int k = 2; k <= sort_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < half_n; p += Threads) {
                const int i           = ((p & ~(j - 1)) << 1) | (p & (j - 1));
                const int ixj         = i + j;
                const std::int32_t vi = s_out[i];
                const std::int32_t vj = s_out[ixj];
                const bool up         = ((i & k) == 0);
                if (up ? (vi > vj) : (vi < vj)) {
                    s_out[i]   = vj;
                    s_out[ixj] = vi;
                }
            }
            __syncthreads();
        }
    }

    const int write_n = min(sort_cnt, out_stride);
    for (int i = tid; i < write_n; i += Threads) { dst[i] = s_out[i]; }
    const int tail_n = touched - scored;
    if (tid < tail_n && (sort_cnt + tid) < out_stride) { dst[sort_cnt + tid] = scored + tid; }
    if (tid == 0) { out_counts[global_row] = min(sort_cnt + tail_n, out_stride); }
}

/// Partitioned Top-K stage 1 (`PART = 4096` blocks/partition, saturates all 170 SMs cleanly).
/// Emits `(ordered_score_u32, block_id)` in strictly ascending `block_id` order into partition slot
/// `slot_base + part_idx` (so chunks can concatenate after a previous carry slot at slot 0!).
template <int Threads = kTopkPartThreads>
__global__ void __launch_bounds__(Threads)
    qsa_topk_partition_kernel(const float* __restrict__ chunk_scores, std::int32_t chunk_stride,
                              const std::int32_t* __restrict__ positions, std::int32_t first_row,
                              std::int32_t row_count, std::int32_t chunk_block_begin,
                              std::int32_t chunk_blocks, std::int32_t block_size,
                              std::int32_t budget, std::int32_t total_slots,
                              std::int32_t slot_offset, std::uint32_t* __restrict__ cand_scores,
                              std::int32_t* __restrict__ cand_ids,
                              std::int32_t* __restrict__ cand_counts,
                              const std::int32_t* __restrict__ overflow_tile_rows = nullptr,
                              const std::int32_t* __restrict__ any_overflow       = nullptr) {
    if (any_overflow != nullptr && *any_overflow == 0) { return; }
    const int part = static_cast<int>(blockIdx.x);
    const int r    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    if (r >= row_count) { return; }
    if (overflow_tile_rows != nullptr && overflow_tile_rows[r] == 0) { return; }

    const int pos = positions[first_row + r];
    const int slot = slot_offset + part;
    const std::int64_t meta_idx = static_cast<std::int64_t>(r) * total_slots + slot;
    if (pos < 0) {
        if (tid == 0) { cand_counts[meta_idx] = 0; }
        return;
    }

    const int scored     = (pos + 1) / block_size;
    const int part_begin = chunk_block_begin + part * kTopkPartBlocks;
    const int part_end   = min(scored, min(chunk_block_begin + chunk_blocks, part_begin + kTopkPartBlocks));
    const int part_len   = part_end - part_begin;
    if (part_len <= 0) {
        if (tid == 0) { cand_counts[meta_idx] = 0; }
        return;
    }

    const std::int64_t cand_base = meta_idx * budget;
    const float* row_scores =
        chunk_scores + static_cast<std::int64_t>(r) * chunk_stride + (part_begin - chunk_block_begin);

    if (part_len <= budget) {
        for (int i = tid; i < part_len; i += Threads) {
            cand_scores[cand_base + i] = ordered_score_key(row_scores[i]);
            cand_ids[cand_base + i]    = part_begin + i;
        }
        if (tid == 0) { cand_counts[meta_idx] = part_len; }
        return;
    }

    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_bcast[2];
    __shared__ int s_warp_scan[(Threads / 32) + 1];

    constexpr int kMaxWins = (kTopkPartBlocks + Threads - 1) / Threads;
    const int windows      = (part_len + Threads - 1) / Threads;
    std::uint32_t keys[kMaxWins];
#pragma unroll
    for (int w = 0; w < kMaxWins; ++w) {
        const int i = w * Threads + tid;
        keys[w]     = i < part_len ? ordered_score_key(row_scores[i]) : 0U;
    }

    std::uint32_t prefix = 0U;
    std::uint32_t mask   = 0U;
    int rem              = budget;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) { s_hist[tid] = 0U; }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kMaxWins; ++w) {
            const int i = w * Threads + tid;
            if (i < part_len && ((keys[w] & mask) == prefix)) {
                atomicAdd(&s_hist[(keys[w] >> shift) & 0xFFU], 1U);
            }
        }
        __syncthreads();
        if (tid < 32) {
            std::uint32_t next_prefix = 0U;
            std::uint32_t next_rem    = 0U;
            topk_choose_digit_warp0(s_hist, rem, prefix, shift, next_prefix, next_rem);
            if (tid == 0) {
                s_bcast[0] = next_prefix;
                s_bcast[1] = next_rem;
            }
        }
        __syncthreads();
        prefix = s_bcast[0];
        rem    = static_cast<int>(s_bcast[1]);
        mask |= (0xFFU << shift);
    }

    const std::uint32_t tau = prefix;
    int local_gt            = 0;
#pragma unroll
    for (int w = 0; w < kMaxWins; ++w) {
        const int i = w * Threads + tid;
        if (i < part_len && keys[w] > tau) { ++local_gt; }
    }
    int total_gt = 0;
    (void)block_exclusive_sum<Threads>(local_gt, s_warp_scan, total_gt);

    const int total_eq_budget = max(0, budget - total_gt);
    int eq_emitted            = 0;
    int out_pos               = 0;
#pragma unroll
    for (int w = 0; w < kMaxWins; ++w) {
        if (w >= windows) { break; }
        const int i        = w * Threads + tid;
        const bool in_r    = i < part_len;
        const bool is_gt   = in_r && (keys[w] > tau);
        const bool want_eq = eq_emitted < total_eq_budget;
        const bool is_eq   = want_eq && in_r && (keys[w] == tau);
        if (!__syncthreads_or(is_gt || is_eq)) { continue; }
        bool take_eq = false;
        if (want_eq && __syncthreads_or(is_eq)) {
            int win_eq_total     = 0;
            const int win_eq_idx = block_ballot_excl_sum<Threads>(is_eq, s_warp_scan, win_eq_total);
            take_eq              = is_eq && (eq_emitted + win_eq_idx < total_eq_budget);
            eq_emitted += min(win_eq_total, max(0, total_eq_budget - eq_emitted));
        }
        const bool take    = is_gt || take_eq;
        int win_take_total = 0;
        const int win_pos  = block_ballot_excl_sum<Threads>(take, s_warp_scan, win_take_total);
        if (take && out_pos + win_pos < budget) {
            cand_scores[cand_base + out_pos + win_pos] = keys[w];
            cand_ids[cand_base + out_pos + win_pos]    = part_begin + i;
        }
        out_pos += win_take_total;
    }
    if (tid == 0) { cand_counts[meta_idx] = min(out_pos, budget); }
}

/// Partitioned Top-K stage 2: merges optional `in_carry` (previous chunks' top-`budget`, slot -1)
/// + `active_slots` partition slices [0, active_slots) per row into either:
/// - final ascending `out_blocks` + `out_counts` (`FinalEmit == true`), OR
/// - separate `out_carry_scores/out_carry_ids/out_carry_counts` (`FinalEmit == false`, zero aliasing).
template <bool FinalEmit, int Threads = kTopkPartThreads>
__global__ void __launch_bounds__(Threads)
    qsa_topk_merge_kernel(const std::uint32_t* __restrict__ in_carry_scores,
                          const std::int32_t* __restrict__ in_carry_ids,
                          const std::int32_t* __restrict__ in_carry_counts,
                          const std::uint32_t* __restrict__ cand_scores,
                          const std::int32_t* __restrict__ cand_ids,
                          const std::int32_t* __restrict__ cand_counts, std::int32_t total_slots,
                          std::int32_t active_slots, const std::int32_t* __restrict__ positions,
                          std::int32_t first_row, std::int32_t row_count, std::int32_t block_size,
                          std::int32_t budget, std::uint32_t* __restrict__ out_carry_scores,
                          std::int32_t* __restrict__ out_carry_ids,
                          std::int32_t* __restrict__ out_carry_counts,
                          std::int32_t* __restrict__ out_blocks, std::int32_t out_stride,
                          std::int32_t* __restrict__ out_counts,
                          const std::int32_t* __restrict__ overflow_tile_rows = nullptr,
                          const std::int32_t* __restrict__ any_overflow       = nullptr,
                          std::uint32_t* __restrict__ out_tau                 = nullptr,
                          std::int32_t* __restrict__ out_tau_max_id           = nullptr,
                          std::int32_t* __restrict__ reset_filt_counts        = nullptr,
                          std::int32_t* __restrict__ reset_ov_rows            = nullptr,
                          std::int32_t* __restrict__ reset_any_ov             = nullptr) {
    if (any_overflow != nullptr && *any_overflow == 0) { return; }
    const int r   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (r >= row_count) { return; }
    if (overflow_tile_rows != nullptr && overflow_tile_rows[r] == 0) { return; }

    if (tid == 0) {
        if (reset_filt_counts != nullptr) { reset_filt_counts[r] = 0; }
        if (reset_ov_rows != nullptr) { reset_ov_rows[r] = 0; }
        if (r == 0 && reset_any_ov != nullptr) { *reset_any_ov = 0; }
    }

    const int global_row = first_row + r;
    const int pos        = positions[global_row];
    if (pos < 0) {
        if (tid == 0) {
            if constexpr (FinalEmit) {
                out_counts[global_row] = 0;
            } else {
                out_carry_counts[r] = 0;
            }
            if (out_tau != nullptr) { out_tau[r] = 0xFFFFFFFFU; }
            if (out_tau_max_id != nullptr) { out_tau_max_id[r] = -1; }
        }
        return;
    }

    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_bcast[2];
    __shared__ int s_warp_scan[(Threads / 32) + 1];

    const std::int64_t meta_row   = static_cast<std::int64_t>(r) * total_slots;
    const std::int64_t carry_base = static_cast<std::int64_t>(r) * budget;
    const int carry_cnt           = (in_carry_counts != nullptr) ? in_carry_counts[r] : 0;
    const int start_s             = (in_carry_counts != nullptr) ? -1 : 0;

    int total_cands = carry_cnt;
    for (int s = 0; s < active_slots; ++s) { total_cands += cand_counts[meta_row + s]; }

    const int visible = pos + 1;
    const int scored  = visible / block_size;
    const int touched = (visible + block_size - 1) / block_size;

    const std::uint32_t* row_c_scores = cand_scores + meta_row * budget;
    const std::int32_t* row_c_ids     = cand_ids + meta_row * budget;

    auto slot_cnt = [&](int s) -> int { return s < 0 ? carry_cnt : cand_counts[meta_row + s]; };
    auto slot_scores = [&](int s) -> const std::uint32_t* {
        return s < 0 ? (in_carry_scores + carry_base) : (row_c_scores + static_cast<std::int64_t>(s) * budget);
    };
    auto slot_ids = [&](int s) -> const std::int32_t* {
        return s < 0 ? (in_carry_ids + carry_base) : (row_c_ids + static_cast<std::int64_t>(s) * budget);
    };

    auto write_item = [&](int idx, std::uint32_t key, std::int32_t bid) {
        if constexpr (FinalEmit) {
            if (idx < out_stride) {
                out_blocks[static_cast<std::int64_t>(global_row) * out_stride + idx] = bid;
            }
        } else {
            if (idx < budget) {
                out_carry_scores[carry_base + idx] = key;
                out_carry_ids[carry_base + idx]    = bid;
            }
        }
    };

    if (total_cands <= budget) {
        int out_pos = 0;
        for (int s = start_s; s < active_slots; ++s) {
            const int cnt                 = slot_cnt(s);
            const std::uint32_t* ss       = slot_scores(s);
            const std::int32_t* si        = slot_ids(s);
            for (int i = tid; i < cnt; i += Threads) { write_item(out_pos + i, ss[i], si[i]); }
            out_pos += cnt;
        }
        if constexpr (FinalEmit) {
            const int tail_n = touched - scored;
            if (tid < tail_n && out_pos + tid < out_stride) {
                out_blocks[static_cast<std::int64_t>(global_row) * out_stride + out_pos + tid] =
                    scored + tid;
            }
            if (tid == 0) { out_counts[global_row] = min(out_pos + tail_n, out_stride); }
        } else {
            if (tid == 0) {
                out_carry_counts[r] = out_pos;
                if (out_tau != nullptr) { out_tau[r] = 0xFFFFFFFFU; }
                if (out_tau_max_id != nullptr) { out_tau_max_id[r] = -1; }
            }
        }
        return;
    }

    // Cache packed slot scores + ids in SMEM once (`<= 9,216` entries = 17 slots * 513 blocks ~ 73.7 KB? Wait: keep scores only! `9216 * 4 = 36,864 B` static SMEM!)
    // Actually: `16` partitions + `1` carry = max `17 * 513 = 8,721 <= 9,216` scores (`36 KiB` static SMEM) -> 1 read instead of 6!
    constexpr int kMergeSmemCap = 9216;
    __shared__ std::uint32_t s_cands[kMergeSmemCap];
    const bool use_smem_cache = total_cands <= kMergeSmemCap;

    if (use_smem_cache) {
        int base_off = 0;
        for (int s = start_s; s < active_slots; ++s) {
            const int cnt           = slot_cnt(s);
            const std::uint32_t* ss = slot_scores(s);
            for (int i = tid; i < cnt; i += Threads) { s_cands[base_off + i] = ss[i]; }
            base_off += cnt;
        }
        __syncthreads();
    }

    // 4-pass 8-bit radix histogram across slots [start_s, active_slots).
    std::uint32_t prefix = 0U;
    std::uint32_t mask   = 0U;
    int rem              = budget;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) { s_hist[tid] = 0U; }
        __syncthreads();
        if (use_smem_cache) {
            for (int i = tid; i < total_cands; i += Threads) {
                const std::uint32_t k = s_cands[i];
                if ((k & mask) == prefix) { atomicAdd(&s_hist[(k >> shift) & 0xFFU], 1U); }
            }
        } else {
            for (int s = start_s; s < active_slots; ++s) {
                const int cnt           = slot_cnt(s);
                const std::uint32_t* ss = slot_scores(s);
                for (int i = tid; i < cnt; i += Threads) {
                    const std::uint32_t k = ss[i];
                    if ((k & mask) == prefix) { atomicAdd(&s_hist[(k >> shift) & 0xFFU], 1U); }
                }
            }
        }
        __syncthreads();
        if (tid < 32) {
            std::uint32_t next_prefix = 0U;
            std::uint32_t next_rem    = 0U;
            topk_choose_digit_warp0(s_hist, rem, prefix, shift, next_prefix, next_rem);
            if (tid == 0) {
                s_bcast[0] = next_prefix;
                s_bcast[1] = next_rem;
            }
        }
        __syncthreads();
        prefix = s_bcast[0];
        rem    = static_cast<int>(s_bcast[1]);
        mask |= (0xFFU << shift);
    }

    const std::uint32_t tau = prefix;
    int local_gt            = 0;
    if (use_smem_cache) {
        for (int i = tid; i < total_cands; i += Threads) {
            if (s_cands[i] > tau) { ++local_gt; }
        }
    } else {
        for (int s = start_s; s < active_slots; ++s) {
            const int cnt           = slot_cnt(s);
            const std::uint32_t* ss = slot_scores(s);
            for (int i = tid; i < cnt; i += Threads) {
                if (ss[i] > tau) { ++local_gt; }
            }
        }
    }
    int total_gt = 0;
    (void)block_exclusive_sum<Threads>(local_gt, s_warp_scan, total_gt);

    const int total_eq_budget = max(0, budget - total_gt);
    int eq_emitted            = 0;
    int out_pos               = 0;
    int my_max_eq_id          = -1;
    int smem_slot_off         = 0;
    for (int s = start_s; s < active_slots; ++s) {
        const int cnt           = slot_cnt(s);
        const std::uint32_t* ss = slot_scores(s);
        const std::int32_t* si  = slot_ids(s);
        for (int base = 0; base < cnt; base += Threads) {
            const int i           = base + tid;
            const bool in_r       = i < cnt;
            const std::uint32_t k = in_r ? (use_smem_cache ? s_cands[smem_slot_off + i] : ss[i]) : 0U;
            const bool is_gt      = in_r && (k > tau);
            const bool want_eq    = eq_emitted < total_eq_budget;
            const bool is_eq      = want_eq && in_r && (k == tau);
            if (!__syncthreads_or(is_gt || is_eq)) { continue; }
            bool take_eq = false;
            if (want_eq && __syncthreads_or(is_eq)) {
                int win_eq_total     = 0;
                const int win_eq_idx = block_ballot_excl_sum<Threads>(is_eq, s_warp_scan, win_eq_total);
                take_eq              = is_eq && (eq_emitted + win_eq_idx < total_eq_budget);
                eq_emitted += min(win_eq_total, max(0, total_eq_budget - eq_emitted));
            }
            const bool take    = is_gt || take_eq;
            int win_take_total = 0;
            const int win_pos  = block_ballot_excl_sum<Threads>(take, s_warp_scan, win_take_total);
            if (take) {
                const std::int32_t bid = si[i];
                write_item(out_pos + win_pos, k, bid);
                if (take_eq) { my_max_eq_id = max(my_max_eq_id, bid); }
            }
            out_pos += win_take_total;
        }
        smem_slot_off += cnt;
    }

    if constexpr (FinalEmit) {
        const int tail_n = touched - scored;
        if (tid < tail_n && out_pos + tid < out_stride) {
            out_blocks[static_cast<std::int64_t>(global_row) * out_stride + out_pos + tid] =
                scored + tid;
        }
        if (tid == 0) { out_counts[global_row] = min(out_pos + tail_n, out_stride); }
    } else {
        if (out_tau_max_id != nullptr) {
            const int max_eq_id = block_reduce_max<Threads>(my_max_eq_id, s_warp_scan);
            if (tid == 0) {
                out_carry_counts[r] = min(out_pos, budget);
                if (out_tau != nullptr) { out_tau[r] = tau; }
                out_tau_max_id[r] = max_eq_id;
            }
        } else if (tid == 0) {
            out_carry_counts[r] = min(out_pos, budget);
            if (out_tau != nullptr) { out_tau[r] = tau; }
        }
    }
}

/// Fast compact-to-bitmask scatter so non-NVFP4 paths share the same fast Top-K engine.
__global__ void qsa_scatter_mask_kernel(const std::int32_t* __restrict__ selected_blocks,
                                        const std::int32_t* __restrict__ selected_counts,
                                        std::int32_t selected_stride, std::int32_t rows,
                                        std::int32_t words, std::uint32_t* __restrict__ mask) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows) { return; }

    std::uint32_t* dst = mask + static_cast<std::int64_t>(row) * words;
    for (int w = tid; w < words; w += static_cast<int>(blockDim.x)) { dst[w] = 0U; }
    __syncthreads();

    const int cnt                 = selected_counts[row];
    const std::int32_t* row_blocks = selected_blocks + static_cast<std::int64_t>(row) * selected_stride;
    for (int i = tid; i < cnt; i += static_cast<int>(blockDim.x)) {
        const int b = row_blocks[i];
        if (b >= 0 && (b >> 5) < words) { atomicOr(&dst[b >> 5], 1U << (b & 31)); }
    }
}

} // namespace sinfer::ops::qsa_detail
