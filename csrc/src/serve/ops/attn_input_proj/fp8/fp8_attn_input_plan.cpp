#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/linear/fp8/fp8_cublaslt.h"

#include "ops/linear/fp8/fp8_config.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace sinfer::ops::detail {
namespace {

enum class Fp8AttnInputRoute : std::uint8_t {
    A16,
    A8,
};

bool is_27b_attn(std::int32_t output_rows, std::int32_t input_rows) {
    return output_rows == Fp8AttnInputGeometry::kOutputRows &&
           input_rows == Fp8AttnInputGeometry::kInputRows;
}

bool is_qwen4_attn(std::int32_t output_rows, std::int32_t input_rows) {
    return output_rows == Fp8Qwen4AttnInputGeometry::kOutputRows &&
           input_rows == Fp8Qwen4AttnInputGeometry::kInputRows;
}

Fp8AttnInputRoute resolve_route(std::int32_t output_rows, std::int32_t input_rows,
                                LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0) { throw std::invalid_argument("fp8 attn_input_proj: T must be positive"); }
    if (!is_27b_attn(output_rows, input_rows) && !is_qwen4_attn(output_rows, input_rows)) {
        throw std::invalid_argument("fp8 attn_input_proj: unsupported weight shape");
    }
    if (policy == LinearPolicy::A16Only) { return Fp8AttnInputRoute::A16; }
    if (policy != LinearPolicy::AllowA8) {
        throw std::invalid_argument("fp8 attn_input_proj: unsupported policy");
    }
    const std::int32_t first_a8 = is_qwen4_attn(output_rows, input_rows) ? 17 : 11;
    return tokens >= first_a8 ? Fp8AttnInputRoute::A8 : Fp8AttnInputRoute::A16;
}

void launch_a16(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                Tensor& v, cudaStream_t stream) {
    const bool qwen4              = is_qwen4_attn(weight.n, weight.k);
    const std::int32_t kQRows     = qwen4 ? 4096 : 6144;
    const std::int32_t kKvRows    = qwen4 ? 512 : 1024;
    const std::int32_t kChunk     = qwen4 ? kFp8Qwen4LastA16MmaT
                                          : kFp8LinearSmallTMax<Fp8AttnInputGeometry>;
    for (std::int32_t token_begin = 0; token_begin < x.ne[1]; token_begin += kChunk) {
        const std::int32_t active = std::min(kChunk, x.ne[1] - token_begin);
        auto* input               = static_cast<std::uint8_t*>(x.data) +
                      static_cast<std::int64_t>(token_begin) * weight.k * sizeof(std::uint16_t);
        auto* query = static_cast<std::uint8_t*>(q.data) +
                      static_cast<std::int64_t>(token_begin) * kQRows * sizeof(std::uint16_t);
        auto* output_gate = static_cast<std::uint8_t*>(gate.data) +
                            static_cast<std::int64_t>(token_begin) * kQRows * sizeof(std::uint16_t);
        auto* key = static_cast<std::uint8_t*>(k.data) +
                    static_cast<std::int64_t>(token_begin) * kKvRows * sizeof(std::uint16_t);
        auto* value = static_cast<std::uint8_t*>(v.data) +
                      static_cast<std::int64_t>(token_begin) * kKvRows * sizeof(std::uint16_t);
        Tensor input_chunk(input, DType::BF16, {weight.k, active});
        Tensor query_chunk(query, DType::BF16, {kQRows, active});
        Tensor gate_chunk(output_gate, DType::BF16, {kQRows, active});
        Tensor key_chunk(key, DType::BF16, {kKvRows, active});
        Tensor value_chunk(value, DType::BF16, {kKvRows, active});
        if (active == 1) {
            fp8_attn_input_decode_launch(input_chunk, weight, query_chunk, gate_chunk, key_chunk,
                                         value_chunk, stream);
        } else {
            fp8_attn_input_small_t_launch(input_chunk, weight, query_chunk, gate_chunk, key_chunk,
                                          value_chunk, stream);
        }
    }
}

} // namespace

std::size_t fp8_attn_input_workspace_capacity_bytes(std::int32_t output_rows,
                                                    std::int32_t input_rows, LinearPolicy policy,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("fp8 attn_input_proj workspace: invalid token interval");
    }
    (void)resolve_route(output_rows, input_rows, policy, min_tokens);
    const std::int32_t staging_rows = is_qwen4_attn(output_rows, input_rows)
                                          ? 4096
                                          : kFp8AttnInputCublasLtStagingRows;
    return resolve_route(output_rows, input_rows, policy, max_tokens) == Fp8AttnInputRoute::A8
               ? fp8_a8_workspace_capacity_bytes(max_tokens, input_rows,
                                                 fp8_cublaslt_route(max_tokens) ? staging_rows : 0)
               : 0;
}

void fp8_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                             Tensor& k, Tensor& v, LinearPolicy policy, WorkspaceArena* workspace,
                             cudaStream_t stream) {
    if (resolve_route(weight.n, weight.k, policy, x.ne[1]) == Fp8AttnInputRoute::A16) {
        launch_a16(x, weight, q, gate, k, v, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("fp8 A8 attn_input_proj requires caller workspace");
    }
    const std::int32_t staging_rows = is_qwen4_attn(weight.n, weight.k)
                                          ? 4096
                                          : kFp8AttnInputCublasLtStagingRows;
    auto scope                   = workspace->scope();
    const Fp8A8Workspace scratch = allocate_fp8_a8_workspace(
        *workspace, x.ne[1], weight.k, fp8_cublaslt_route(x.ne[1]) ? staging_rows : 0);
    fp8_attn_input_a8_launch(x, weight, q, gate, k, v, scratch, stream);
}

} // namespace sinfer::ops::detail
