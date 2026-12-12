#include "family/impl/runtime/instance.h"
#include "family/impl/runtime/schedule.h"

#include "api/ops/sampling.h"
#include "api/ops/position.h"
#include "api/ops/scatter.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

#include "api/ops/lora_store.h"
#include "api/ops/sampled_logprob.h"
#include "core/decode_graph.h"
#include "ops/linear/bf16/bf16_cublaslt.h"
#include "ops/linear/fp8/fp8_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_cublaslt.h"
#include "ops/linear/w8/cert_w8_head.h"

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS::schedule {
namespace {

bool any_ordinary_want_logprobs(const family::OrdinaryDecodeIngress& ingress,
                                std::int32_t batch_size) noexcept {
    for (std::int32_t r = 0; r < batch_size; ++r) {
        if (ingress.sampling[static_cast<std::size_t>(r)].top_logprobs >= 0) { return true; }
    }
    return false;
}

struct OrdinaryLogprobGraphEntry {
    int device_id           = -1;
    const void* base_exec   = nullptr;
    const void* egress_ptr  = nullptr;
    const void* head_qdata  = nullptr;
    int lora_active         = 0;
    int chained             = 0;
    std::uint32_t env_min   = 0;
    std::uint32_t env_max   = 0;
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
};

struct OrdinaryLogprobGraphRegistry {
    std::mutex mu;
    std::vector<std::unique_ptr<OrdinaryLogprobGraphEntry>> entries;
};

OrdinaryLogprobGraphRegistry& ordinary_logprob_graph_registry() {
    static OrdinaryLogprobGraphRegistry* r = new OrdinaryLogprobGraphRegistry();
    return *r;
}

template <class Body>
void run_ordinary_logprob_variant(OrdinaryBatchContext& state, DecodeGraphExecutable* base_exec,
                                  bool chained, ops::GqaExecutionEnvelope envelope, Body&& body) {
    if (base_exec == nullptr) {
        body();
        return;
    }
    const cudaStream_t stream = state.execution.device.stream;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusNone) {
        body();
        return;
    }
    int dev_id = 0;
    CUDA_CHECK(cudaGetDevice(&dev_id));
    const void* egress_ptr = state.frame.egress.data;
    const void* head_qdata = state.execution.model.output_head.qdata;
    const int lora_flag    = ops::lora_active() ? 1 : 0;
    const int chained_flag = chained ? 1 : 0;

    auto& reg = ordinary_logprob_graph_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->base_exec == base_exec &&
            entry->egress_ptr == egress_ptr && entry->head_qdata == head_qdata &&
            entry->lora_active == lora_flag && entry->chained == chained_flag &&
            entry->env_min == envelope.min_visible_keys &&
            entry->env_max == envelope.max_visible_keys && entry->exec.ready()) {
            entry->exec.launch(stream);
            return;
        }
    }
    ops::detail::bf16_cublaslt_prewarm();
    ops::detail::fp8_cublaslt_prewarm();
    ops::detail::nvfp4_cublaslt_prewarm();
    auto built         = std::make_unique<OrdinaryLogprobGraphEntry>();
    built->device_id   = dev_id;
    built->base_exec   = base_exec;
    built->egress_ptr  = egress_ptr;
    built->head_qdata  = head_qdata;
    built->lora_active = lora_flag;
    built->chained     = chained_flag;
    built->env_min     = envelope.min_visible_keys;
    built->env_max     = envelope.max_visible_keys;
    state.execution.work.reset();
    built->def.capture(stream, body);
    built->exec.instantiate(built->def);
    built->exec.upload(stream);
    built->exec.launch(stream);
    reg.entries.push_back(std::move(built));
}

auto ordinary_batch_body(OrdinaryBatchContext& state, std::int32_t batch_size,
                         ops::GqaExecutionEnvelope envelope, bool include_logprobs) {
    return [&state, batch_size, envelope, include_logprobs] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumBatchColumns)) {
            throw std::logic_error("ordinary decode batch state is incomplete");
        }

        family::OrdinaryDecodeState& ordinary = state.frame;
        CUDA_CHECK(cudaMemcpyAsync(ordinary.ingress.data, &state.host_ingress,
                                   sizeof(family::OrdinaryDecodeIngress), cudaMemcpyHostToDevice,
                                   state.execution.device.stream));

        TextContext card(state.execution.device, state.execution.model, state.execution.work, {},
                         state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache);
        card.set_ple_state(state.execution.ple);
        if (std::getenv("LUMENFOLD_TRACE_STAGE") != nullptr) {
            std::fprintf(stderr, "stage-trace: a decode round carries stage [%d, %d)\n",
                         state.execution.stage.first, state.execution.stage.last);
        }
        card.set_stage(state.execution.stage);

        Tensor tokens          = ordinary.tokens.slice(0, 0, batch_size);
        Tensor cache_positions = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor rope_positions  = ordinary.rope_positions.slice(0, 0, batch_size);
        Tensor kv_rows         = ordinary.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor lanes           = ordinary.lanes.slice(0, 0, batch_size);
        // Publish the round's adapter selection for the projection hooks. The slot
        // vector is frame-resident and the scratch store-resident, so a captured
        // graph records their addresses once and replays against what this round
        // staged. Cleared after the card runs, so a later round without adapters
        // cannot inherit these ids.
        Tensor lora_slots     = ordinary.lora_slots.slice(0, 0, batch_size);
        const bool lora_round = ops::lora_active();
        if (lora_round) {
            ops::LoraRound round;
            round.slots   = &lora_slots;
            round.scratch      = ops::lora_store_for_current_device().scratch(batch_size);
            round.uniform_cell = ops::lora_store_for_current_device().uniform_cell();
            ops::lora_set_round(round);
        }
        Tensor hidden          = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits          = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled         = ordinary.sampled_tokens.slice(0, 0, batch_size);

        std::optional<ops::ScopedCertW8Head> cert_head;
        if (!include_logprobs) {
            cert_head.emplace(ordinary.sampling, state.execution.model.geometry.token_domain,
                              batch_size, 1);
        }
        card.ordinary_decode_batch(tokens, cache_positions, rope_positions, kv_rows, lanes,
                                   envelope, hidden, logits);
        cert_head.reset();
        if (lora_round) { ops::lora_clear_round(); }
        if (!card.stage_finishes()) { return; } // a pipeline stage without the head: nothing to sample
        ops::scatter(hidden, lanes, state.continuation_hidden_store, state.execution.device.stream);
        ops::sample(logits, sampled, state.execution.model.geometry.token_domain,
                    ordinary.sampling, cache_positions,
                    ops::kSamplePurposeDecode, state.execution.work, state.execution.device.stream);
        if (include_logprobs) {
            Tensor sampled_logprobs = ordinary.sampled_logprobs.slice(0, 0, batch_size);
            ops::sampled_logprob(logits, sampled, sampled_logprobs,
                                 state.execution.model.geometry.token_domain, ordinary.sampling,
                                 state.execution.device.stream);
            auto* scores = reinterpret_cast<RawTokenScores*>(
                static_cast<std::byte*>(ordinary.egress.data) +
                offsetof(family::OrdinaryDecodeEgress, scores));
            ops::score_logprobs_device(logits, sampled, state.execution.model.geometry.token_domain,
                                       ordinary.sampling, scores, state.execution.device.stream);
        }
        const std::size_t egress_bytes = include_logprobs
            ? offsetof(family::OrdinaryDecodeEgress, scores) +
                  static_cast<std::size_t>(batch_size) * sizeof(RawTokenScores)
            : offsetof(family::OrdinaryDecodeEgress, scores);
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, ordinary.egress.data, egress_bytes,
                                   cudaMemcpyDeviceToHost, state.execution.device.stream));
    };
}

// Round chaining (PATCHES.md #32): the same round without the ingress H2D —
// the frame already holds the chained tokens/positions — and with chain ops
// at the tail: the sampled tokens become the next round's inputs and the
// positions advance, all in stream order, so consecutive rounds replay
// back-to-back with no host staging between them.
auto ordinary_batch_body_chained(OrdinaryBatchContext& state, std::int32_t batch_size,
                                 ops::GqaExecutionEnvelope envelope, bool include_logprobs) {
    return [&state, batch_size, envelope, include_logprobs] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumBatchColumns) ||
            state.chain_one.data == nullptr) {
            throw std::logic_error("chained decode batch state is incomplete");
        }

        family::OrdinaryDecodeState& ordinary = state.frame;
        TextContext card(state.execution.device, state.execution.model, state.execution.work, {},
                         state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache);
        card.set_ple_state(state.execution.ple);
        if (std::getenv("LUMENFOLD_TRACE_STAGE") != nullptr) {
            std::fprintf(stderr, "stage-trace: a decode round carries stage [%d, %d)\n",
                         state.execution.stage.first, state.execution.stage.last);
        }
        card.set_stage(state.execution.stage);

        Tensor tokens          = ordinary.tokens.slice(0, 0, batch_size);
        Tensor cache_positions = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor rope_positions  = ordinary.rope_positions.slice(0, 0, batch_size);
        Tensor kv_rows         = ordinary.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor lanes           = ordinary.lanes.slice(0, 0, batch_size);
        // Publish the round's adapter selection for the projection hooks. The slot
        // vector is frame-resident and the scratch store-resident, so a captured
        // graph records their addresses once and replays against what this round
        // staged. Cleared after the card runs, so a later round without adapters
        // cannot inherit these ids.
        Tensor lora_slots     = ordinary.lora_slots.slice(0, 0, batch_size);
        const bool lora_round = ops::lora_active();
        if (lora_round) {
            ops::LoraRound round;
            round.slots   = &lora_slots;
            round.scratch      = ops::lora_store_for_current_device().scratch(batch_size);
            round.uniform_cell = ops::lora_store_for_current_device().uniform_cell();
            ops::lora_set_round(round);
        }
        Tensor hidden          = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits          = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled         = ordinary.sampled_tokens.slice(0, 0, batch_size);

        std::optional<ops::ScopedCertW8Head> cert_head;
        if (!include_logprobs) {
            cert_head.emplace(ordinary.sampling, state.execution.model.geometry.token_domain,
                              batch_size, 1);
        }
        card.ordinary_decode_batch(tokens, cache_positions, rope_positions, kv_rows, lanes,
                                   envelope, hidden, logits);
        cert_head.reset();
        if (lora_round) { ops::lora_clear_round(); }
        if (!card.stage_finishes()) { return; } // a pipeline stage without the head: nothing to sample
        ops::scatter(hidden, lanes, state.continuation_hidden_store, state.execution.device.stream);
        ops::sample(logits, sampled, state.execution.model.geometry.token_domain,
                    ordinary.sampling, cache_positions,
                    ops::kSamplePurposeDecode, state.execution.work, state.execution.device.stream);
        if (include_logprobs) {
            Tensor sampled_logprobs = ordinary.sampled_logprobs.slice(0, 0, batch_size);
            ops::sampled_logprob(logits, sampled, sampled_logprobs,
                                 state.execution.model.geometry.token_domain, ordinary.sampling,
                                 state.execution.device.stream);
            auto* scores = reinterpret_cast<RawTokenScores*>(
                static_cast<std::byte*>(ordinary.egress.data) +
                offsetof(family::OrdinaryDecodeEgress, scores));
            ops::score_logprobs_device(logits, sampled, state.execution.model.geometry.token_domain,
                                       ordinary.sampling, scores, state.execution.device.stream);
        }
        const std::size_t egress_bytes = include_logprobs
            ? offsetof(family::OrdinaryDecodeEgress, scores) +
                  static_cast<std::size_t>(batch_size) * sizeof(RawTokenScores)
            : offsetof(family::OrdinaryDecodeEgress, scores);
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, ordinary.egress.data, egress_bytes,
                                   cudaMemcpyDeviceToHost, state.execution.device.stream));
        CUDA_CHECK(cudaMemcpyAsync(tokens.data, sampled.data,
                                   static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToDevice, state.execution.device.stream));
        ops::offset_i32_positions(cache_positions, state.chain_one, cache_positions,
                                  state.execution.device.stream);
        ops::offset_i32_positions(rope_positions, state.chain_one, rope_positions,
                                  state.execution.device.stream);
    };
}

} // namespace

void capture_ordinary_decode_batch_chained(OrdinaryBatchContext& state, std::int32_t batch_size,
                                           ops::GqaExecutionEnvelope envelope,
                                           DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body_chained(state, batch_size, envelope, false);
    capture_graph(state, definition, body);
}

void ordinary_decode_batch_chained(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::GqaExecutionEnvelope envelope,
                                   DecodeGraphExecutable* executable) {
    const bool include_logprobs = any_ordinary_want_logprobs(state.host_ingress, batch_size);
    auto body = ordinary_batch_body_chained(state, batch_size, envelope, include_logprobs);
    if (include_logprobs && executable != nullptr) {
        run_ordinary_logprob_variant(state, executable, true, envelope, body);
    } else {
        run_prepared(state, executable, body);
    }
}

void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::GqaExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body(state, batch_size, envelope, false);
    capture_graph(state, definition, body);
}

void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::GqaExecutionEnvelope envelope, DecodeGraphExecutable* executable) {
    const bool include_logprobs = any_ordinary_want_logprobs(state.host_ingress, batch_size);
    auto body = ordinary_batch_body(state, batch_size, envelope, include_logprobs);
    if (include_logprobs && executable != nullptr) {
        run_ordinary_logprob_variant(state, executable, false, envelope, body);
    } else {
        run_prepared(state, executable, body);
    }
}

void invalidate_ordinary_graphs_for_base_exec(const void* base_exec) {
    if (base_exec == nullptr) { return; }
    auto& reg = ordinary_logprob_graph_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (auto it = reg.entries.begin(); it != reg.entries.end();) {
        if (*it && (*it)->base_exec == base_exec) {
            (*it)->exec = DecodeGraphExecutable{};
            it          = reg.entries.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS::schedule
