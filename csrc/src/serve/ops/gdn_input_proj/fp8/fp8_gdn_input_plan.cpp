#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"
#include "ops/linear/fp8/fp8_cublaslt.h"

#include "ops/linear/fp8/fp8_config.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

enum class Fp8GdnInputRoute : std::uint8_t {
    A16,
    A8,
};

bool is_27b_gdn(std::int32_t output_rows, std::int32_t input_rows) {
    return output_rows == Fp8GdnInputGeometry::kOutputRows &&
           input_rows == Fp8GdnInputGeometry::kInputRows;
}

bool is_qwen4_gdn(std::int32_t output_rows, std::int32_t input_rows) {
    return output_rows == Fp8Qwen4GdnInputGeometry::kOutputRows &&
           input_rows == Fp8Qwen4GdnInputGeometry::kInputRows;
}

Fp8GdnInputRoute resolve_route(std::int32_t output_rows, std::int32_t input_rows,
                               LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0) { throw std::invalid_argument("fp8 gdn_input_proj: T must be positive"); }
    if (!is_27b_gdn(output_rows, input_rows) && !is_qwen4_gdn(output_rows, input_rows)) {
        throw std::invalid_argument("fp8 gdn_input_proj: unsupported weight shape");
    }
    if (policy == LinearPolicy::A16Only) { return Fp8GdnInputRoute::A16; }
    if (policy != LinearPolicy::AllowA8) {
        throw std::invalid_argument("fp8 gdn_input_proj: unsupported policy");
    }
    const std::int32_t first_a8 = is_qwen4_gdn(output_rows, input_rows) ? 17 : 8;
    return tokens >= first_a8 ? Fp8GdnInputRoute::A8 : Fp8GdnInputRoute::A16;
}

} // namespace

std::size_t fp8_gdn_input_workspace_capacity_bytes(std::int32_t output_rows,
                                                   std::int32_t input_rows, LinearPolicy policy,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("fp8 gdn_input_proj workspace: invalid token interval");
    }
    (void)resolve_route(output_rows, input_rows, policy, min_tokens);
    const std::int32_t staging_rows = is_qwen4_gdn(output_rows, input_rows) ? 8192 : 10240;
    return resolve_route(output_rows, input_rows, policy, max_tokens) == Fp8GdnInputRoute::A8
               ? fp8_a8_workspace_capacity_bytes(max_tokens, input_rows,
                                                 fp8_cublaslt_route(max_tokens) ? staging_rows : 0)
               : 0;
}

void fp8_gdn_input_a16_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                cudaStream_t stream) {
    const bool qwen4              = is_qwen4_gdn(weight.n, weight.k);
    const std::int32_t kQkvRows   = qwen4 ? 8192 : 10240;
    const std::int32_t kZRows     = qwen4 ? 4096 : 6144;
    const std::int32_t kChunk     = qwen4 ? kFp8Qwen4LastA16MmaT
                                          : kFp8LinearSmallTMax<Fp8GdnInputGeometry>;
    for (std::int32_t token_begin = 0; token_begin < x.ne[1]; token_begin += kChunk) {
        const std::int32_t active = std::min(kChunk, x.ne[1] - token_begin);
        auto* input               = static_cast<std::uint8_t*>(x.data) +
                      static_cast<std::int64_t>(token_begin) * weight.k * sizeof(std::uint16_t);
        auto* qkv_output =
            static_cast<std::uint8_t*>(qkv.data) +
            static_cast<std::int64_t>(token_begin) * kQkvRows * sizeof(std::uint16_t);
        auto* z_output = static_cast<std::uint8_t*>(z.data) +
                         static_cast<std::int64_t>(token_begin) * kZRows * sizeof(std::uint16_t);
        Tensor input_chunk(input, DType::BF16, {weight.k, active});
        Tensor qkv_chunk(qkv_output, DType::BF16, {kQkvRows, active});
        Tensor z_chunk(z_output, DType::BF16, {kZRows, active});
        if (active == 1) {
            fp8_gdn_input_decode_launch(input_chunk, weight, qkv_chunk, z_chunk, stream);
        } else {
            fp8_gdn_input_small_t_launch(input_chunk, weight, qkv_chunk, z_chunk, stream);
        }
    }
}

void fp8_gdn_input_a8_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                               WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t staging_rows = is_qwen4_gdn(weight.n, weight.k) ? 8192 : 10240;
    auto scope                      = workspace.scope();
    const Fp8A8Workspace scratch    = allocate_fp8_a8_workspace(
        workspace, x.ne[1], weight.k, fp8_cublaslt_route(x.ne[1]) ? staging_rows : 0);
    fp8_gdn_input_a8_launch(x, weight, qkv, z, scratch, stream);
}

void fp8_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                            LinearPolicy policy, WorkspaceArena* workspace, cudaStream_t stream) {
    if (resolve_route(weight.n, weight.k, policy, x.ne[1]) == Fp8GdnInputRoute::A16) {
        fp8_gdn_input_a16_dispatch(x, weight, qkv, z, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("fp8 A8 gdn_input_proj requires caller workspace");
    }
    fp8_gdn_input_a8_dispatch(x, weight, qkv, z, *workspace, stream);
}

} // namespace sinfer::ops::detail
