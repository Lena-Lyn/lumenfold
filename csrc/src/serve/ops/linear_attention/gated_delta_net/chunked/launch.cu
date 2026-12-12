#include "ops/linear_attention/gated_delta_net/launch.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"

#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string_view>

namespace sinfer::ops::detail::gated_delta_net {
namespace {

int g_fused_forced = -1;

// The one-kernel prefill (fused.cuh) walks each value head's prompt in one CTA, so it suits a GPU
// that one CTA a head at least half fills: on a DGX Spark (48 SMs) it runs 4-5x the three staged
// kernels for the 35B's 32 value heads and the 27B's 48, whose workspace round trips the Spark's
// memory cannot hide. On RTX 5090 (sm_count=170) the chunk-parallel staged pipeline measured 2.5x
// faster (13.4 vs 33.3 ms/chunk) because 8-stripe fused recomputes KKT/solve_tril/W/U 8x per head.
// LUMENFOLD_GDN_PREFILL=fused or =staged overrides.
bool fused_prefill(std::int32_t value_heads) {
    if (g_fused_forced >= 0) { return g_fused_forced == 1; }
    static const int env_forced = [] {
        const char* text = std::getenv("LUMENFOLD_GDN_PREFILL");
        if (text == nullptr) { return -1; }
        const std::string_view mode(text);
        return mode == "fused" ? 1 : mode == "staged" ? 0 : -1;
    }();
    if (env_forced >= 0) { return env_forced == 1; }
    return 2 * value_heads >= current_device_sm_count(170);
}

} // namespace

void chunked_fused_set_forced(int mode) noexcept { g_fused_forced = mode; }

bool chunked_fused_enabled(std::int32_t value_heads) {
    return fused_prefill(value_heads);
}

std::size_t chunked_workspace_bytes(std::int32_t value_heads, std::int32_t tokens) {
    if (tokens <= 0) { return 0; }
    // The one-kernel prefill keeps intermediate states in registers/shared memory and touches
    // zero staged workspace; return one aligned block so DeviceArena::alloc_bytes(bytes) stays nonzero.
    if (fused_prefill(value_heads)) { return chunked::kWorkspaceAlign; }
    return chunked::workspace_bytes(value_heads, tokens);
}

void launch_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, float scale, const Tensor& ssm_state_in,
                    Tensor& ssm_state_out, Tensor& out, void* workspace,
                    std::size_t workspace_bytes, cudaStream_t stream,
                    bool normalize_qk) {
    if (fused_prefill(v.ne[1])) {
        chunked::fused_config fused{};
        fused.H_qk         = q.ne[1];
        fused.H_v          = v.ne[1];
        fused.L            = q.ne[2];
        fused.q            = static_cast<const __nv_bfloat16*>(q.data);
        fused.k            = static_cast<const __nv_bfloat16*>(k.data);
        fused.v            = static_cast<const __nv_bfloat16*>(v.data);
        fused.g            = static_cast<const float*>(g.data);
        fused.beta         = static_cast<const float*>(beta.data);
        fused.state_in     = static_cast<const __nv_bfloat16*>(ssm_state_in.data);
        fused.state_out    = static_cast<__nv_bfloat16*>(ssm_state_out.data);
        fused.out          = static_cast<__nv_bfloat16*>(out.data);
        fused.scale        = scale;
        fused.valid_tokens = out.ne[2];
        fused.normalize_qk = normalize_qk;
        fused.stream       = stream;
        CUDA_CHECK(chunked::launch_fused(fused));
        return;
    }

    const auto layout = chunked::compute_workspace_layout(v.ne[1], q.ne[2]);
    if (workspace == nullptr || workspace_bytes < layout.total_bytes) { throw std::bad_alloc(); }

    const DeviceSpan backing{workspace, workspace_bytes};
    const Tensor g_cumsum = layout.g_cumsum.bind(backing);
    const Tensor W        = layout.W.bind(backing);
    const Tensor U        = layout.U.bind(backing);

    chunked::prepare_wy_wu_config prepare{};
    prepare.H_qk         = q.ne[1];
    prepare.H_v          = v.ne[1];
    prepare.L            = q.ne[2];
    prepare.k            = static_cast<const __nv_bfloat16*>(k.data);
    prepare.v            = static_cast<const __nv_bfloat16*>(v.data);
    prepare.g_in         = static_cast<const float*>(g.data);
    prepare.beta         = static_cast<const float*>(beta.data);
    prepare.W            = static_cast<__nv_bfloat16*>(W.data);
    prepare.U            = static_cast<__nv_bfloat16*>(U.data);
    prepare.g_cumsum_out = static_cast<float*>(g_cumsum.data);
    prepare.valid_tokens = v.ne[2];
    prepare.stream       = stream;
    CUDA_CHECK(chunked::launch_prepare_wy_wu(prepare));

    const Tensor v_new   = layout.v_new.bind(backing);
    const Tensor h_chunk = layout.h_chunk.bind(backing);

    chunked::state_passing_config state{};
    state.H_qk      = q.ne[1];
    state.H_v       = v.ne[1];
    state.L         = q.ne[2];
    state.W         = static_cast<const __nv_bfloat16*>(W.data);
    state.U         = static_cast<const __nv_bfloat16*>(U.data);
    state.k         = static_cast<const __nv_bfloat16*>(k.data);
    state.g_cumsum  = static_cast<const float*>(g_cumsum.data);
    state.state_in  = static_cast<const __nv_bfloat16*>(ssm_state_in.data);
    state.v_new     = static_cast<__nv_bfloat16*>(v_new.data);
    state.h_chunk   = static_cast<__nv_bfloat16*>(h_chunk.data);
    state.state_out = static_cast<__nv_bfloat16*>(ssm_state_out.data);
    state.stream    = stream;
    CUDA_CHECK(chunked::launch_state_passing(state));

    chunked::chunk_output_config output{};
    output.H_qk     = q.ne[1];
    output.H_v      = v.ne[1];
    output.L        = q.ne[2];
    output.q        = static_cast<const __nv_bfloat16*>(q.data);
    output.k        = static_cast<const __nv_bfloat16*>(k.data);
    output.v_new    = static_cast<const __nv_bfloat16*>(v_new.data);
    output.g_cumsum = static_cast<const float*>(g_cumsum.data);
    output.h_chunk  = static_cast<const __nv_bfloat16*>(h_chunk.data);
    output.attn_out = static_cast<__nv_bfloat16*>(out.data);
    output.scale    = scale;
    output.valid_tokens = out.ne[2];
    output.stream   = stream;
    CUDA_CHECK(chunked::launch_output(output));
}

} // namespace sinfer::ops::detail::gated_delta_net
