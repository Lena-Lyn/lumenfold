// sinfer::ops - sample wrapper: public api validation and dispatch.
#include "api/ops/sampling.h"

#include "ops/common/sampling_workspace.h"
#include "ops/launcher/sampling.h" // detail::sample_batch_launch

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace sinfer::ops {

void sampling_update_greedy_targets(const Tensor& logits, Tensor& targets,
                                    std::int32_t token_domain, const SamplingConfig* configs,
                                    cudaStream_t stream) {
    if ((logits.dtype != DType::BF16 && logits.dtype != DType::FP32) || targets.dtype != DType::I32 ||
        !logits.is_contiguous() || !targets.is_contiguous() || !logits.data || !targets.data ||
        !configs || token_domain <= 0 || token_domain > logits.ne[0] ||
        logits.ne[1] <= 0 || logits.ne[2] <= 0 || logits.ne[3] != 1 ||
        targets.ne[0] != logits.ne[1] || targets.ne[1] != logits.ne[2] ||
        targets.ne[2] != 1 || targets.ne[3] != 1) {
        throw std::invalid_argument("sampling_update_greedy_targets: invalid inputs");
    }
    detail::sampling_update_greedy_targets_launch(logits, targets, token_domain, configs, stream);
}

inline constexpr std::int32_t kSamplerWideBatchChunk = 128;

std::int32_t sampler_wide_batch_chunk() noexcept {
    static const std::int32_t chunk = [] {
        const char* raw = std::getenv("LUMENFOLD_SAMPLER_WIDE_CHUNK");
        if (raw != nullptr && *raw != '\0') {
            const long v = std::strtol(raw, nullptr, 10);
            if (v >= 1 && v <= kSamplerMaxColumns) { return static_cast<std::int32_t>(v); }
        }
        return std::min(kSamplerWideBatchChunk, kSamplerMaxColumns);
    }();
    return chunk;
}

std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain, std::int32_t min_lanes,
                                              std::int32_t max_lanes) {
    if (token_domain <= 0 || min_lanes <= 0 || max_lanes < min_lanes) {
        throw std::invalid_argument("sampling workspace: invalid profile or lane interval");
    }
    if (token_domain <= kSamplerTileItems) { return 0; }
    if (token_domain <= kSamplerSortTile) {
        if (min_lanes > kSamplerMaxColumns) { return 0; }
        return detail::sampling_workspace_exact_bytes(token_domain, std::min(max_lanes, kSamplerMaxColumns));
    }
    const std::int32_t capped_max = std::min(max_lanes, sampler_wide_batch_chunk());
    const std::int32_t capped_min = std::min(min_lanes, capped_max);
    auto bytes = detail::sampling_workspace_exact_bytes(token_domain, capped_max);
    if (capped_min <= kSamplerMaxColumns && capped_max > kSamplerMaxColumns) {
        bytes = std::max(bytes, detail::sampling_workspace_exact_bytes(token_domain, kSamplerMaxColumns));
    }
    return bytes;
}

void sample(const Tensor& logits, Tensor& out, std::int32_t token_domain,
            const SamplingConfig* configs, const Tensor& logical_positions, std::int32_t purpose,
            WorkspaceArena& workspace, cudaStream_t stream) {
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument("sample: logits must be BF16 or FP32");
    }
    if (out.dtype != DType::I32) { throw std::invalid_argument("sample: out must be I32"); }
    if (logits.ne[2] != 1 || logits.ne[3] != 1) {
        throw std::invalid_argument("sample: logits must be rank-2 [physical_rows,B]");
    }
    if (out.ne[1] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("sample: out must be rank-1 [B]");
    }
    if (logits.ne[0] <= 0) {
        throw std::invalid_argument("sample: physical rows must be positive");
    }
    if (token_domain <= 0 || token_domain > logits.ne[0]) {
        throw std::invalid_argument("sample: token_domain must be in [1, logits.ne[0]]");
    }
    if (out.ne[0] != logits.ne[1]) { throw std::invalid_argument("sample: out shape must be [B]"); }
    if (logical_positions.dtype != DType::I32 || logical_positions.ne[0] != logits.ne[1] ||
        logical_positions.ne[1] != 1 || logical_positions.ne[2] != 1 ||
        logical_positions.ne[3] != 1) {
        throw std::invalid_argument("sample: logical_positions must be I32 [logits.ne[1]]");
    }
    if (logits.ne[1] <= 0) { throw std::invalid_argument("sample: B must be positive"); }
    if (!logits.is_contiguous() || !out.is_contiguous() || !logical_positions.is_contiguous()) {
        throw std::invalid_argument("sample: logits/out/logical_positions must be contiguous");
    }
    if (logits.data == nullptr || out.data == nullptr || logical_positions.data == nullptr) {
        throw std::invalid_argument("sample: tensor data must be non-null");
    }
    if (configs == nullptr) { throw std::invalid_argument("sample: configs must be non-null"); }

    auto scratch_scope = workspace.scope();
    const std::int32_t total_batch = logits.ne[1];
    const std::int32_t wide_chunk = sampler_wide_batch_chunk();
    if (token_domain > kSamplerSortTile && total_batch > wide_chunk) {
        const std::size_t bytes =
            sampling_workspace_capacity_bytes(token_domain, wide_chunk, wide_chunk);
        const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
        for (std::int32_t offset = 0; offset < total_batch; offset += wide_chunk) {
            const std::int32_t chunk = std::min(wide_chunk, total_batch - offset);
            Tensor logits_chunk      = logits.slice(1, offset, chunk);
            Tensor out_chunk         = out.slice(0, offset, chunk);
            Tensor pos_chunk         = logical_positions.slice(0, offset, chunk);
            detail::sample_batch_launch(logits_chunk, out_chunk, token_domain, configs + offset,
                                        pos_chunk, purpose, scratch, stream);
        }
        return;
    }
    const std::size_t bytes =
        sampling_workspace_capacity_bytes(token_domain, total_batch, total_batch);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    detail::sample_batch_launch(logits, out, token_domain, configs, logical_positions, purpose,
                                scratch, stream);
}

} // namespace sinfer::ops
