// lumenfold vendor patch (PATCHES.md #25): cutlass sm_120a blockscaled NVFP4
// GEMM instantiations (see w4fp4_cutlass_gemm.h). Isolated TU: cutlass is
// header-only and heavy; nothing else includes it.

#include "ops/linear/w8a8/w4fp4_cutlass_gemm.h"
#include "ops/linear/w8a8/w4fp4_plane.h"
#include "core/engine_context.h"
#include "ops/linear/plane_storage.h"

#include <cuda_bf16.h>
#include <cstdlib>
#include <string_view>
#include <type_traits>
#include <thread>

#include "cutlass/arch/arch.h"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"

namespace sinfer::ops::detail {
namespace {

using namespace cute;

// CTA 128x128x128 measured best at the 4B shapes (679-813 TF/s); the 27B's prompt rounds are
// measured on both this and 256x128x128 (the cooperative schedule's two consumer warpgroups
// each take 128 tokens), which is the tile vLLM's kernel runs.
template <bool WithResidual, class Tile = Shape<_128, _128, _128>,
          class Scheduler = cutlass::gemm::StaticPersistentScheduler,
          class EpilogueTile = cutlass::epilogue::collective::EpilogueTileAuto,
          bool SwapAB = false>
struct GemmDef {
    using OutElementType = cutlass::bfloat16_t;
    using CTAShape       = Tile;
    using Arch           = cutlass::arch::Sm120;
    using ClusterShape   = Shape<_1, _1, _1>;
    using ElementA       = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using LayoutA        = cutlass::layout::RowMajor;
    static constexpr int AlignmentA = 32;
    using ElementB       = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using LayoutB        = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentB = 32;
    using ElementC       = std::conditional_t<WithResidual, cutlass::bfloat16_t, void>;
    // Swapped, D is [rows, tokens] column-major: the same bytes as [tokens, rows] row-major.
    using LayoutC        = std::conditional_t<SwapAB, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<OutElementType>::value;
    using ElementCompute     = float;
    using ElementAccumulator = float;
    using OperatorClass      = cutlass::arch::OpClassBlockScaledTensorOp;
    using FusionOperation =
        cutlass::epilogue::fusion::LinearCombination<OutElementType, float, ElementC, float>;
    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        Arch, cutlass::arch::OpClassTensorOp, CTAShape, ClusterShape, EpilogueTile,
        ElementAccumulator, ElementCompute,
        ElementC, LayoutC, AlignmentC, OutElementType, LayoutC, AlignmentC,
        cutlass::epilogue::TmaWarpSpecialized, FusionOperation>::CollectiveOp;
    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        Arch, OperatorClass, ElementA, LayoutA, AlignmentA, ElementB, LayoutB, AlignmentB,
        ElementAccumulator, CTAShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop,
                                             CollectiveEpilogue, Scheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

// Keep callers isolated as before, but own their workspaces in the engine and
// distinguish pipeline devices. A capture may only reuse an eagerly prepared
// buffer; its lifetime must also survive the thread that prepared the graph.
constexpr std::size_t kStreamKWorkspaceBytes = std::size_t{64} << 20;
struct StreamKDeviceState {
    int device = 0;
    int sm_count = 0;
    std::mutex mutex;
    std::map<std::thread::id, std::unique_ptr<DeviceArena>> workspaces;
    StreamKDeviceState() {
        CUDA_CHECK(cudaGetDevice(&device));
        sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
    }
};
StreamKDeviceState& streamk_state() {
    return engine_slot<DevicePlaneStates<StreamKDeviceState>>().current();
}

void* streamk_workspace(std::size_t needed, cudaStream_t stream) {
    if (needed > kStreamKWorkspaceBytes) { return nullptr; }
    auto& state = streamk_state();
    const std::lock_guard<std::mutex> lock(state.mutex);
    auto& buffer = state.workspaces[std::this_thread::get_id()];
    if (!buffer) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capturing) != cudaSuccess ||
            capturing != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        buffer = try_plane_storage(kStreamKWorkspaceBytes);
    }
    return buffer ? buffer->base() : nullptr;
}

template <bool WithResidual, class Tile = Shape<_128, _128, _128>,
          class Scheduler = cutlass::gemm::StaticPersistentScheduler,
          class EpilogueTile = cutlass::epilogue::collective::EpilogueTileAuto, bool SwapAB = false>
bool launch(const std::uint8_t* act_codes, const std::uint8_t* act_sf_atom,
            const std::uint8_t* w_codes, const std::uint8_t* w_sf_atom, const float* alpha_one,
            void* c_bf16, void* d_bf16, std::int32_t tokens, std::int32_t n, std::int32_t k,
            cudaStream_t stream, float alpha = 1.0f) {
    using Def  = GemmDef<WithResidual, Tile, Scheduler, EpilogueTile, SwapAB>;
    using Gemm = typename Def::Gemm;
    using Cfg  = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    typename Gemm::Arguments args;
    args.mode          = cutlass::gemm::GemmUniversalMode::kGemm;
    // Swapped: the weight is A (M = rows) and the activation B (N = tokens); the tile's 256
    // rows then span weight rows, the activation is the operand every CTA re-reads, and D's
    // column-major [rows, tokens] is the engine's token-major store.
    const int rows_m = SwapAB ? n : tokens;
    const int cols_n = SwapAB ? tokens : n;
    args.problem_shape = make_shape(rows_m, cols_n, static_cast<int>(k), 1);
    args.mainloop.ptr_A   = reinterpret_cast<cutlass::float_e2m1_t const*>(SwapAB ? w_codes : act_codes);
    args.mainloop.ptr_B   = reinterpret_cast<cutlass::float_e2m1_t const*>(SwapAB ? act_codes : w_codes);
    args.mainloop.ptr_SFA = reinterpret_cast<cutlass::float_ue4m3_t const*>(SwapAB ? w_sf_atom : act_sf_atom);
    args.mainloop.ptr_SFB = reinterpret_cast<cutlass::float_ue4m3_t const*>(SwapAB ? act_sf_atom : w_sf_atom);
    if constexpr (WithResidual) {
        args.epilogue.ptr_C       = static_cast<cutlass::bfloat16_t const*>(c_bf16);
        args.epilogue.thread.beta = 1.0f;
    } else {
        args.epilogue.ptr_C = nullptr;
    }
    args.epilogue.ptr_D            = static_cast<cutlass::bfloat16_t*>(d_bf16);
    // A device pointer when the caller has one (the folded plane's constant one); otherwise the
    // value itself, which a graph capture can carry.
    args.epilogue.thread.alpha     = alpha;
    args.epilogue.thread.alpha_ptr = alpha_one;
    args.mainloop.dA =
        cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, {rows_m, k, 1});
    args.mainloop.dB =
        cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {cols_n, k, 1});
    args.epilogue.dC =
        cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, {rows_m, cols_n, 1});
    args.epilogue.dD         = args.epilogue.dC;
    args.mainloop.layout_SFA = Cfg::tile_atom_to_shape_SFA(args.problem_shape);
    args.mainloop.layout_SFB = Cfg::tile_atom_to_shape_SFB(args.problem_shape);
    args.hw_info.cluster_shape          = dim3(1, 1, 1);
    args.hw_info.cluster_shape_fallback = dim3(1, 1, 1);
    const auto& hardware = streamk_state();
    args.hw_info.device_id              = hardware.device;
    args.hw_info.sm_count               = hardware.sm_count;

    // One adapter per instantiation: initialize validates and sets kernel
    // attributes once; per-call updates go through initialize with a null
    // workspace (StaticPersistentScheduler needs none).
    static thread_local Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) { return false; }
    void* workspace = nullptr;
    if constexpr (std::is_same_v<Scheduler, cutlass::gemm::StreamKScheduler>) {
        workspace = streamk_workspace(Gemm::get_workspace_size(args), stream);
        if (workspace == nullptr) { return false; }
    }
    if (gemm.initialize(args, workspace, stream) != cutlass::Status::kSuccess) { return false; }
    return gemm.run(stream) == cutlass::Status::kSuccess;
}

int w4fp4_cutlass_forced_tile() {
    static const int forced = [] {
        const char* raw = std::getenv("LUMENFOLD_W4FP4_CUTLASS_TILE");
        if (raw == nullptr || *raw == '\0') { return -1; }
        const std::string_view v(raw);
        if (v == "128" || v == "0") { return 0; }
        if (v == "256" || v == "1") { return 1; }
        if (v == "256sk" || v == "2") { return 2; }
        if (v == "128sk" || v == "3") { return 3; }
        if (v == "256swap" || v == "4") { return 4; }
        if (v == "128swap" || v == "5") { return 5; }
        if (v == "128swapsk" || v == "6") { return 6; }
        return -1;
    }();
    return forced;
}

int select_w4fp4_tile(std::int32_t tokens, std::int32_t n, std::int32_t k, int sm_count) {
    const int forced = w4fp4_cutlass_forced_tile();
    if (forced >= 0) { return forced; }
    if (sm_count <= 0) { return 0; }

    const std::int64_t tiles_256 =
        static_cast<std::int64_t>((tokens + 255) / 256) * ((n + 127) / 128);
    const std::int64_t tiles_128 =
        static_cast<std::int64_t>((tokens + 127) / 128) * ((n + 127) / 128);
    const bool enough_k = k >= 2048;

    if (tokens >= 512) {
        if (enough_k) {
            // Narrow StreamK avoids coarse reduction tails on narrow row slices (e.g. k/v 512).
            if (tiles_256 < 64 && tiles_128 >= 16 && tiles_128 < sm_count * 2) { return 3; }
            const std::int64_t rem = tiles_256 % sm_count;
            if (tiles_256 < sm_count ||
                (tiles_256 < static_cast<std::int64_t>(sm_count) * 4 && rem != 0 &&
                 rem * 4 < static_cast<std::int64_t>(sm_count) * 3)) {
                return 2;
            }
        }
        return 1; // 256x128x128 Static
    }
    if (tokens > 128) {
        if (enough_k && tiles_128 < sm_count) { return 3; }
        if (tokens >= 256 && tiles_256 >= sm_count) { return 1; }
        return 0;
    }
    if (tokens <= 64) {
        if (enough_k && ((n + 127) / 128) < sm_count) { return 6; }
        if (n >= 8192) { return 5; }
        return 0;
    }
    if (tokens <= 128) {
        if (enough_k && ((n + 127) / 128) < sm_count) { return 6; }
        return 5;
    }
    return 0;
}

template <bool WithResidual>
bool dispatch_tile(const std::uint8_t* act_codes, const std::uint8_t* act_sf_atom,
                   const std::uint8_t* w_codes, const std::uint8_t* w_sf_atom,
                   const float* alpha_one, void* c_bf16, void* d_bf16, std::int32_t tokens,
                   std::int32_t n, std::int32_t k, int tile, cudaStream_t stream,
                   float alpha = 1.0f) {
    using Wide    = Shape<_256, _128, _128>;
    using Narrow  = Shape<_128, _128, _128>;
    using Static  = cutlass::gemm::StaticPersistentScheduler;
    using StreamK = cutlass::gemm::StreamKScheduler;
    switch (tile) {
    case 1:
        return launch<WithResidual, Wide, Static>(act_codes, act_sf_atom, w_codes, w_sf_atom,
                                                  alpha_one, c_bf16, d_bf16, tokens, n, k, stream,
                                                  alpha);
    case 2:
        if (launch<WithResidual, Wide, StreamK, Shape<_64, _32>>(act_codes, act_sf_atom, w_codes,
                                                                 w_sf_atom, alpha_one, c_bf16,
                                                                 d_bf16, tokens, n, k, stream,
                                                                 alpha)) {
            return true;
        }
        // Fallback to Wide Static if StreamK workspace isn't initialized under graph capture.
        return launch<WithResidual, Wide, Static>(act_codes, act_sf_atom, w_codes, w_sf_atom,
                                                  alpha_one, c_bf16, d_bf16, tokens, n, k, stream,
                                                  alpha);
    case 3:
        if (launch<WithResidual, Narrow, StreamK>(act_codes, act_sf_atom, w_codes, w_sf_atom,
                                                  alpha_one, c_bf16, d_bf16, tokens, n, k, stream,
                                                  alpha)) {
            return true;
        }
        return launch<WithResidual, Narrow, Static>(act_codes, act_sf_atom, w_codes, w_sf_atom,
                                                    alpha_one, c_bf16, d_bf16, tokens, n, k, stream,
                                                    alpha);
    case 4:
        return launch<WithResidual, Wide, Static, cutlass::epilogue::collective::EpilogueTileAuto,
                      true>(act_codes, act_sf_atom, w_codes, w_sf_atom, alpha_one, c_bf16, d_bf16,
                            tokens, n, k, stream, alpha);
    case 5:
        return launch<WithResidual, Narrow, Static, cutlass::epilogue::collective::EpilogueTileAuto,
                      true>(act_codes, act_sf_atom, w_codes, w_sf_atom, alpha_one, c_bf16, d_bf16,
                            tokens, n, k, stream, alpha);
    case 6:
        if (launch<WithResidual, Narrow, StreamK, cutlass::epilogue::collective::EpilogueTileAuto,
                   true>(act_codes, act_sf_atom, w_codes, w_sf_atom, alpha_one, c_bf16, d_bf16,
                         tokens, n, k, stream, alpha)) {
            return true;
        }
        return launch<WithResidual, Narrow, Static, cutlass::epilogue::collective::EpilogueTileAuto,
                      true>(act_codes, act_sf_atom, w_codes, w_sf_atom, alpha_one, c_bf16, d_bf16,
                            tokens, n, k, stream, alpha);
    default:
        return launch<WithResidual, Narrow, Static>(act_codes, act_sf_atom, w_codes, w_sf_atom,
                                                    alpha_one, c_bf16, d_bf16, tokens, n, k, stream,
                                                    alpha);
    }
}

const float* resolve_w4fp4_alpha_ptr(const std::uint8_t* w_codes, const float* alpha_one) noexcept {
    if (alpha_one == nullptr) { return nullptr; }
    const float* tensor_scale = w4fp4_tensor_scale_for_codes(w_codes);
    return tensor_scale != nullptr ? tensor_scale : alpha_one;
}

} // namespace

bool w4fp4_cutlass_gemm_store(const std::uint8_t* act_codes, const std::uint8_t* act_sf_atom,
                              const std::uint8_t* w_codes, const std::uint8_t* w_sf_atom,
                              const float* alpha_one, void* out_bf16, std::int32_t tokens,
                              std::int32_t n, std::int32_t k, cudaStream_t stream) {
    const int tile         = select_w4fp4_tile(tokens, n, k, streamk_state().sm_count);
    const float* alpha_ptr = resolve_w4fp4_alpha_ptr(w_codes, alpha_one);
    return dispatch_tile<false>(act_codes, act_sf_atom, w_codes, w_sf_atom, alpha_ptr, nullptr,
                                out_bf16, tokens, n, k, tile, stream);
}

bool w4fp4_cutlass_gemm_store_slice(const std::uint8_t* act_codes, const std::uint8_t* act_sf_atom,
                                    const std::uint8_t* w_codes, const std::uint8_t* w_sf_atom,
                                    const float* alpha_one, void* out_bf16, std::int32_t tokens,
                                    std::int32_t row_offset, std::int32_t slice_rows,
                                    std::int32_t k, cudaStream_t stream) {
    if (row_offset < 0 || slice_rows <= 0 || (row_offset & 127) != 0) { return false; }
    const std::int64_t k4_total = (k / 16 + 3) / 4;
    const auto* slice_codes     = w_codes + static_cast<std::int64_t>(row_offset) * (k / 2);
    const auto* slice_sf_atom =
        w_sf_atom + static_cast<std::int64_t>(row_offset / 128) * k4_total * 512;
    return w4fp4_cutlass_gemm_store(act_codes, act_sf_atom, slice_codes, slice_sf_atom, alpha_one,
                                    out_bf16, tokens, slice_rows, k, stream);
}

bool w4fp4_cutlass_gemm_residual(const std::uint8_t* act_codes, const std::uint8_t* act_sf_atom,
                                 const std::uint8_t* w_codes, const std::uint8_t* w_sf_atom,
                                 const float* alpha_one, void* residual_bf16, std::int32_t tokens,
                                 std::int32_t n, std::int32_t k, cudaStream_t stream) {
    const int tile         = select_w4fp4_tile(tokens, n, k, streamk_state().sm_count);
    const float* alpha_ptr = resolve_w4fp4_alpha_ptr(w_codes, alpha_one);
    return dispatch_tile<true>(act_codes, act_sf_atom, w_codes, w_sf_atom, alpha_ptr,
                               residual_bf16, residual_bf16, tokens, n, k, tile, stream);
}

bool nvfp4_cutlass_gemm(const std::uint8_t* act_codes, const std::uint8_t* act_sf_atom,
                        const std::uint8_t* w_codes, const std::uint8_t* w_sf_atom, float alpha,
                        void* residual_bf16, void* out_bf16, std::int32_t tokens, std::int32_t n,
                        std::int32_t k, int tile, cudaStream_t stream) {
    void* c = residual_bf16;
    void* d = residual_bf16 != nullptr ? residual_bf16 : out_bf16;
    if (residual_bf16 != nullptr) {
        return dispatch_tile<true>(act_codes, act_sf_atom, w_codes, w_sf_atom, nullptr, c, d,
                                   tokens, n, k, tile, stream, alpha);
    }
    return dispatch_tile<false>(act_codes, act_sf_atom, w_codes, w_sf_atom, nullptr, nullptr, d,
                                tokens, n, k, tile, stream, alpha);
}

} // namespace sinfer::ops::detail
