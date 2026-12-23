#include "family/impl/runtime/instance.h"
#include "family/impl/runtime/schedule.h"

#include "api/ops/scatter.h"
#include "api/ops/lora_store.h"
#include "api/ops/speculative_round.h"
#include "family/impl/runtime/dspark_round.h"
#include "ops/linear/w8/cert_w8_head.h"

#include <cstdlib>

namespace sinfer::ops::detail {
[[nodiscard]] int speculative_round_get_tier_hint() noexcept;
} // namespace sinfer::ops::detail

namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS::schedule {

void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::GqaExecutionEnvelope envelope, const MixedTargetForward& mixed_target) {
    if (frame.replay_records == nullptr && !execution.model.gdn_layers.empty()) {
        throw std::logic_error("speculative target verify has no ReplaySSM record storage");
    }
    if (frame.ids.ne[0] == 1 || execution.model.gdn_layers.empty()) {
        card.set_gdn_state_action(GdnStateAction::UpdateInPlace, nullptr);
    } else {
        card.set_gdn_state_action(GdnStateAction::RecordForReplay, frame.replay_records);
    }
    {
        ops::ScopedLoraColumns adapter(frame.lora_columns);
        ops::ScopedCertW8Head cert_head(
            frame.sampling,
            execution.model.geometry.token_domain, frame.lanes.ne[0], frame.ids.ne[0]);
        if (mixed_target) {
            mixed_target(card, frame, envelope);
        } else if (frame.feature_sink != nullptr) {
            card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                     frame.valid_columns, frame.kv_table_rows, frame.lanes, envelope,
                                     frame.target_hidden, frame.target_logits, frame.target_tokens,
                                     *frame.feature_sink);
        } else {
            card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                     frame.valid_columns, frame.kv_table_rows, frame.lanes, envelope,
                                     frame.target_hidden, frame.target_logits, frame.target_tokens);
        }
    }
    if (execution.stage.last >= 0 && execution.stage.last < execution.model.geometry.layers) { return; }
    if (execution.constraints) { execution.constraints->enqueue(frame.drafts, execution.device.stream); }
    static const bool skip_sampled_greedy_targets = [] {
        const char* raw = std::getenv("LUMENFOLD_SKIP_SAMPLED_ARGMAX");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    if (!(skip_sampled_greedy_targets && frame.lanes.ne[0] == 1 &&
          ops::detail::speculative_round_get_tier_hint() >= 2)) {
        ops::sampling_update_greedy_targets(frame.target_logits, frame.target_tokens,
                                            execution.model.geometry.token_domain, frame.sampling,
                                            execution.device.stream);
    }
    const bool has_draft_dist = frame.ids.ne[0] > 1 && frame.draft_dist_ids.data != nullptr &&
                                frame.draft_dist_probs.data != nullptr &&
                                frame.draft_chosen_prob.data != nullptr;
    ops::speculative_accept_greedy_drafts(
        frame.target_tokens, frame.target_logits, frame.drafts, frame.current_extents,
        frame.frontiers, frame.anchors, frame.licensed_tokens, frame.licensed_counts,
        frame.accepted_drafts, execution.model.geometry.token_domain, frame.sampling,
        execution.work, execution.device.stream, frame.ids.ne[0] == 1,
        // the split routes of untruncated sampled rows (exact split / coupled): DSpark targets only; every other
        // target runs M7's accept launches exactly
        family::dspark_drafter<Variant>(execution.model.geometry),
        has_draft_dist ? &frame.draft_dist_ids : nullptr,
        has_draft_dist ? &frame.draft_dist_probs : nullptr,
        has_draft_dist ? &frame.draft_chosen_prob : nullptr);
    ops::speculative_select_accepted_hidden(frame.target_hidden, frame.accepted_drafts,
                                            frame.selected_hidden, execution.device.stream);
    ops::scatter(frame.selected_hidden, frame.lanes, continuation_hidden_store,
                 execution.device.stream);
}

} // namespace sinfer::family::detail::SINFER_FAMILY_RUNTIME_NS::schedule
