#pragma once

#include "api/ops/sparse_moe.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

namespace sinfer::ops::detail {

using ::sinfer::ops::SparseMoeGating;

struct SparseMoeRankedValue {
    float value;
    int id;
    int origin;
};

__device__ __forceinline__ bool sparse_moe_ranked_better(const SparseMoeRankedValue& a,
                                                         const SparseMoeRankedValue& b) {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}

__device__ __forceinline__ SparseMoeRankedValue sparse_moe_warp_best(SparseMoeRankedValue value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        SparseMoeRankedValue other;
        other.value  = __shfl_down_sync(kFullWarpMask, value.value, offset);
        other.id     = __shfl_down_sync(kFullWarpMask, value.id, offset);
        other.origin = __shfl_down_sync(kFullWarpMask, value.origin, offset);
        if (sparse_moe_ranked_better(other, value)) { value = other; }
    }
    value.value  = __shfl_sync(kFullWarpMask, value.value, 0);
    value.id     = __shfl_sync(kFullWarpMask, value.id, 0);
    value.origin = __shfl_sync(kFullWarpMask, value.origin, 0);
    return value;
}

// One warp selects the top-k of `Experts` router logits (each lane owns Experts/32 of them),
// renormalises them with a softmax, and -- where the mixture has an always-on expert -- reads
// its gate from logit `Experts`. A routed-only router has exactly `Experts` rows, so there is no
// such logit to read and `HasShared` is what says so; `shared_scale` is then untouched.
//
// Softmaxing every expert, taking the top k and renormalising the winners -- which is how
// Gemma 4's reference writes it -- is arithmetically this: the shared denominator cancels, so
// the winners' renormalised softmax is the softmax over the winners alone. `PerExpertScaled` is
// the one thing that reference adds that this did not already compute.
template <int Experts, int TopK, bool HasShared = true,
          SparseMoeGating Gating = SparseMoeGating::SoftmaxTopK, bool SharedGated = true,
          bool PerExpertScaled = false>
__device__ __forceinline__ void sparse_moe_select_top_k_warp(const float* scores, int* ids,
                                                             float* alpha, float* shared_scale,
                                                             float* selected_logits,
                                                             const float* router_bias = nullptr,
                                                             float routed_scale = 1.0f,
                                                             const float* per_expert_scale
                                                                 = nullptr) {
    static_assert(Experts % 32 == 0 && TopK >= 1 && TopK <= 32);
    constexpr int kPerLane = Experts / 32;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    SparseMoeRankedValue local[kPerLane];
#pragma unroll
    for (int item = 0; item < kPerLane; ++item) {
        const int id = lane + item * 32;
        // What the ranking sees. A softmax router ranks the logits themselves; a sigmoid one
        // ranks the score plus a learned per-expert bias, and the bias is dropped again once
        // the winners are known -- it steers which experts are chosen, not what they are worth.
        const float score = Gating == SparseMoeGating::SigmoidBiasTopK
                                ? sigmoid(scores[id]) + router_bias[id]
                                : scores[id];
        // A NaN ranks as -inf. NaN compares neither better nor worse than anything, so with a
        // row of NaN logits -- one non-finite value in the token's hidden state makes one -- the
        // warp reduction below kept lane 0's end-of-list sentinel once lane 0's own values were
        // taken, and every later rank came out as id 0x7fffffff (ranks 4..7 of Gemma 4's top 8
        // of 128). Each consumer indexes a table with the id -- the prefill route's per-expert
        // counts, and its tile bases 8 GiB past the buffer -- and the garbage offsets that follow
        // reach addresses terabytes from any allocation: cudaErrorIllegalAddress. Ranked as -inf,
        // an all-NaN row selects valid experts (the lowest ids win the tie) and its output stays
        // NaN, as its input was; a partly NaN row routes among its finite logits. Rows without a
        // NaN rank exactly as before.
        const float ranked = isnan(score) ? -CUDART_INF_F : score;
        local[item]        = {ranked, id, lane};
    }
#pragma unroll
    for (int i = 1; i < kPerLane; ++i) {
        const SparseMoeRankedValue value = local[i];
        int position                     = i;
        while (position > 0 && sparse_moe_ranked_better(value, local[position - 1])) {
            local[position] = local[position - 1];
            --position;
        }
        local[position] = value;
    }

    int cursor = 0;
#pragma unroll
    for (int rank = 0; rank < TopK; ++rank) {
        SparseMoeRankedValue candidate = cursor < kPerLane
                                             ? local[cursor]
                                             : SparseMoeRankedValue{-CUDART_INF_F, 0x7fffffff, lane};
        const SparseMoeRankedValue winner = sparse_moe_warp_best(candidate);
        if (lane == 0) {
            ids[rank]             = winner.id;
            selected_logits[rank] = winner.value;
        }
        if (lane == winner.origin) { ++cursor; }
        __syncwarp();
    }

    if constexpr (Gating == SparseMoeGating::SigmoidBiasTopK) {
        // The weight is the winner's own sigmoid score, without the bias that selected it,
        // renormalised over the winners and scaled.
        float weight = 0.0f;
        if (lane < TopK) { weight = sigmoid(scores[ids[lane]]); }
        float denominator = warp_reduce_sum(weight);
        denominator       = __shfl_sync(kFullWarpMask, denominator, 0);
        if (lane < TopK) { alpha[lane] = routed_scale * weight / denominator; }
    } else {
        float exponential = 0.0f;
        if (lane < TopK) { exponential = expf(selected_logits[lane] - selected_logits[0]); }
        float denominator = warp_reduce_sum(exponential);
        denominator       = __shfl_sync(kFullWarpMask, denominator, 0);
        if (lane < TopK) { alpha[lane] = exponential / denominator; }
    }
    if constexpr (PerExpertScaled) {
        // Gemma 4's router multiplies each winner's renormalised weight by a learned scale of
        // that expert's own. It runs after the renormalisation and only there: applied before
        // it, the denominator would divide it straight back out and the tensor would do
        // nothing -- which is what a checkpoint served without this looks like from the outside.
        if (lane < TopK) { alpha[lane] *= per_expert_scale[ids[lane]]; }
    }
    if constexpr (HasShared) {
        // An ungated shared expert is added with weight one, and its router has no row to read:
        // `scores[Experts]` would be one past the end of a table sized to the experts alone.
        if (lane == 0) { *shared_scale = SharedGated ? sigmoid(scores[Experts]) : 1.0f; }
    }
}

__device__ __forceinline__ std::uint32_t sparse_moe_ordered_bits(float v) {
    const std::uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float sparse_moe_ordered_float(std::uint32_t o) {
    return __uint_as_float((o & 0x80000000u) ? (o ^ 0x80000000u) : ~o);
}

// Register-light, bit-identical top-k selector using SM80+ hardware redux.sync.max/min on
// order-preserving IEEE-754 bits and an alive bitmask instead of a 24 B/item insertion sort and
// 3-way warp shuffle butterfly. Preserves exact lowest-id tie-break (including -0.0f vs +0.0f),
// NaN -> -inf ranking, and SoftmaxTopK winner-only expf/warp_reduce_sum association.
template <int Experts, int TopK, bool HasShared = true,
          SparseMoeGating Gating = SparseMoeGating::SoftmaxTopK, bool SharedGated = true,
          bool PerExpertScaled = false, bool LoadL2 = false>
__device__ __forceinline__ void sparse_moe_select_top_k_warp_fast(
    const float* scores, int* ids, float* alpha, float* shared_scale,
    float* selected_logits = nullptr, const float* router_bias = nullptr,
    float routed_scale = 1.0f, const float* per_expert_scale = nullptr,
    int* s_ids_row = nullptr) {
    static_assert(Experts % 32 == 0 && TopK >= 1 && TopK <= 32);
    constexpr int kPerLane = Experts / 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (kPerLane <= 31) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        auto load_f    = [](const float* ptr) -> float { return LoadL2 ? __ldcg(ptr) : *ptr; };

        float values[kPerLane];
#pragma unroll
        for (int item = 0; item < kPerLane; ++item) {
            const int id      = lane + item * 32;
            const float raw   = load_f(scores + id);
            const float score = Gating == SparseMoeGating::SigmoidBiasTopK
                                    ? sigmoid(raw) + router_bias[id]
                                    : raw;
            // Map NaN to -inf and canonicalize -0.0f -> +0.0f so equal-zero ties pick lowest id.
            values[item] = isnan(score) ? -CUDART_INF_F : (score + 0.0f);
        }

        std::uint32_t alive = (1u << kPerLane) - 1u;
        float selected      = 0.0f;
        float max_selected  = -CUDART_INF_F;
        int mine            = 0;

#pragma unroll
        for (int rank = 0; rank < TopK; ++rank) {
            std::uint32_t lbest = 0u;
            int lidx            = kPerLane;
#pragma unroll
            for (int item = 0; item < kPerLane; ++item) {
                if ((alive >> item) & 1u) {
                    const std::uint32_t k = sparse_moe_ordered_bits(values[item]);
                    if (k > lbest) {
                        lbest = k;
                        lidx  = item;
                    }
                }
            }
            const std::uint32_t top = __reduce_max_sync(kFullWarpMask, lbest);
            const int cand_id =
                (lbest == top && lidx < kPerLane) ? (lane + lidx * 32) : 0x7fffffff;
            const int expert = __reduce_min_sync(kFullWarpMask, cand_id);
            const float best = sparse_moe_ordered_float(top);
            if (rank == 0) { max_selected = best; }
            if ((expert & 31) == lane) { alive &= ~(1u << (expert >> 5)); }
            if (rank == lane) {
                selected = best;
                mine     = expert;
            }
        }

        if (lane < TopK) {
            ids[lane] = mine;
            if (s_ids_row != nullptr) { s_ids_row[lane] = mine; }
            if (selected_logits != nullptr) { selected_logits[lane] = selected; }
        }

        if constexpr (Gating == SparseMoeGating::SigmoidBiasTopK) {
            float weight = 0.0f;
            if (lane < TopK) { weight = sigmoid(load_f(scores + mine)); }
            float denominator = warp_reduce_sum(weight);
            denominator       = __shfl_sync(kFullWarpMask, denominator, 0);
            if (lane < TopK) { alpha[lane] = routed_scale * weight / denominator; }
        } else {
            float exponential = 0.0f;
            if (lane < TopK) { exponential = expf(selected - max_selected); }
            float denominator = warp_reduce_sum(exponential);
            denominator       = __shfl_sync(kFullWarpMask, denominator, 0);
            if (lane < TopK) { alpha[lane] = exponential / denominator; }
        }
        if constexpr (PerExpertScaled) {
            if (lane < TopK) { alpha[lane] *= per_expert_scale[mine]; }
        }
        if constexpr (HasShared) {
            if (lane == 0) {
                *shared_scale = SharedGated ? sigmoid(load_f(scores + Experts)) : 1.0f;
            }
        }
        return;
    }
#endif
    float fallback_sel[TopK];
    float* sel_ptr = selected_logits != nullptr ? selected_logits : fallback_sel;
    sparse_moe_select_top_k_warp<Experts, TopK, HasShared, Gating, SharedGated, PerExpertScaled>(
        scores, ids, alpha, shared_scale, sel_ptr, router_bias, routed_scale, per_expert_scale);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (s_ids_row != nullptr && lane < TopK) { s_ids_row[lane] = ids[lane]; }
}

} // namespace sinfer::ops::detail
