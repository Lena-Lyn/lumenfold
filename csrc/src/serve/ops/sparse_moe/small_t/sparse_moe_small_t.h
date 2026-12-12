#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "api/ops/sparse_moe.h"
#include "ops/sparse_moe/shared.h"
#include "ops/sparse_moe/tma_w4a16/tma_w4a16_moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace sinfer::ops::detail {

inline constexpr std::int32_t kSparseMoeSmallTMin = 2;
// The fixed kernel domain covers the largest codec-specific small-T frontier.
inline constexpr std::int32_t kSparseMoeSmallTMax = 46;

// D3 CTA shape: one path per CTA, three paths per CTA (Qwen3.6's nine paths only), or every
// path of a token in one CTA.
enum class SparseMoeSmallTD3Schedule : std::uint8_t {
    Paths1,
    Paths3,
    PathsAll,
};

enum class SparseMoeSmallTD4Schedule : std::uint8_t {
    Rows1,
    Rows2,
    Rows4,
};

struct SparseMoeSmallTPlan {
    std::int32_t tokens                   = 0;
    std::size_t workspace_bytes           = 0;
    SparseMoeSmallTD3Schedule d3_schedule = SparseMoeSmallTD3Schedule::Paths3;
    SparseMoeSmallTD4Schedule d4_schedule = SparseMoeSmallTD4Schedule::Rows1;
};

struct SparseMoeSmallTWorkspace {
    Tensor token_ids;
    Tensor token_alpha;
    Tensor shared_scale;
    Tensor scratch;
    /// The expert-major round: the paths grouped by expert.
    Tensor groups;
};

/// Whether small-T rounds fuse the router GEMV, top-k, and expert grouping into one kernel launch
/// (`LUMENFOLD_MOE_FUSED_ROUTER=0` restores the separate S1, S2, and expert-groups launches).
[[nodiscard]] inline bool sparse_moe_fused_router_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_MOE_FUSED_ROUTER");
        return raw == nullptr || raw[0] != '0';
    }();
    return enabled;
}

/// Whether small-T rounds take the expert-major gate/up (and down partials) where they qualify
/// (LUMENFOLD_MOE_EXPERT_MAJOR=0 keeps the per-path kernels), unless a test set the override.
[[nodiscard]] bool sparse_moe_expert_major_enabled() noexcept;
void sparse_moe_set_expert_major_override(int mode) noexcept;
/// Rounds the expert-major kernels took (host count), so a test can tell it exercised them.
[[nodiscard]] long sparse_moe_expert_major_rounds() noexcept;
void sparse_moe_count_expert_major_round() noexcept;

/// How many CTAs cover one router row in S1, by the width they have to cover.
///
/// S1 gives each thread four consecutive channels and each warp 128, so a partition must be a
/// whole number of warps: `hidden` has to divide by `partitions * 128`. Four for every mixture
/// whose width is a multiple of 512, which is every one this engine served until Gemma 4 --
/// whose 2,816 is 11 x 256 and takes two. Fixed at four it was a compile-time refusal of the
/// whole geometry, which is a strange way for an engine to say "this width is not a power of
/// two".
///
/// Fewer partitions means a wider CTA (11 warps rather than 5.5) and fewer of them, which is
/// the same total work; the partition count exists to give the router enough blocks to fill the
/// device, and at `router_rows * partitions` blocks even two is 256 for a 128-expert mixture.
[[nodiscard]] constexpr std::int32_t sparse_moe_router_partitions(std::int32_t hidden) noexcept {
    for (const std::int32_t partitions : {4, 2, 1}) {
        if (hidden % (partitions * 128) == 0) { return partitions; }
    }
    // Refused by the body's own static_assert, which names the width; returning one here keeps
    // the host-side workspace arithmetic total rather than dividing by zero on the way to it.
    return 1;
}

template <class Arena>
SparseMoeSmallTWorkspace allocate_sparse_moe_small_t_workspace(Arena& arena,
                                                               const SparseMoeGeometry& geometry,
                                                               std::int32_t tokens) {
    SparseMoeSmallTWorkspace out;
    const std::int32_t assignments = geometry.experts_per_token * tokens;
    out.token_ids                  = arena.alloc(DType::I32, {assignments}, 16);
    out.token_alpha                = arena.alloc(DType::FP32, {assignments}, 16);
    out.shared_scale               = arena.alloc(DType::FP32, {tokens}, 16);
    // Router uses [router_rows, router_partitions] (or [router_rows] fused) scores per token.
    // D3 then reuses scratch [0 .. paths * intermediate * tokens) for routed/shared SwiGLU
    // activations, and expert-major D4 stores [paths * hidden * tokens] partials right after it.
    const std::int64_t partials = static_cast<std::int64_t>(geometry.router_rows()) *
                                  sparse_moe_router_partitions(geometry.hidden);
    const std::int64_t activations_and_partials =
        static_cast<std::int64_t>(geometry.paths()) * (geometry.intermediate + geometry.hidden);
    const std::int32_t per_token =
        static_cast<std::int32_t>(std::max(partials, activations_and_partials));
    out.scratch = arena.alloc(DType::FP32, {per_token, tokens}, 256);
    out.groups                   = arena.alloc(DType::I32, {2 + 3 * assignments}, 16);
    return out;
}

[[nodiscard]] bool sparse_moe_uses_small_t(std::int32_t tokens) noexcept;
[[nodiscard]] std::size_t sparse_moe_small_t_workspace_bytes(const SparseMoeGeometry& geometry,
                                                             std::int32_t tokens);
[[nodiscard]] SparseMoeSmallTPlan resolve_sparse_moe_small_t_plan(const SparseMoeGeometry& geometry,
                                                                  std::int32_t tokens,
                                                                  QType routed_gate_up,
                                                                  QType routed_down);

void sparse_moe_small_t_launch(const SparseMoeGeometry& geometry, const Tensor& x,
                               const Tensor& router_x, const PreparedSparseMoeWeights& weights,
                               Tensor& destination, const SparseMoeSmallTPlan& plan,
                               const SparseMoeSmallTWorkspace& workspace, cudaStream_t stream,
                               const SparseMoeRoundHook* hook = nullptr,
                               SparseMoeEpilogue epilogue = SparseMoeEpilogue::AddResidual,
                               const SparseMoeSharedJoin* shared_join = nullptr);

} // namespace sinfer::ops::detail
