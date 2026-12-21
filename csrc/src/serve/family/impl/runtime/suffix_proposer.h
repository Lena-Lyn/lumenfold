#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace sinfer::family::detail {

inline bool dflash_suffix_spec_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_SUFFIX_SPEC");
        return !(raw != nullptr && std::strcmp(raw, "0") == 0);
    }();
    return enabled;
}

inline std::int32_t dflash_suffix_min_match() noexcept {
    static const std::int32_t min_match = [] {
        const char* raw = std::getenv("LUMENFOLD_SUFFIX_MIN_MATCH");
        if (raw == nullptr || raw[0] == '\0') { return std::int32_t{4}; }
        const long parsed = std::strtol(raw, nullptr, 10);
        if (parsed < 2) { return std::int32_t{2}; }
        if (parsed > 16) { return std::int32_t{16}; }
        return static_cast<std::int32_t>(parsed);
    }();
    return min_match;
}

inline bool dflash_suffix_override_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_SUFFIX_OVERRIDE");
        return raw != nullptr && std::strcmp(raw, "1") == 0;
    }();
    return enabled;
}

inline std::int32_t dflash_suffix_skip_min_match() noexcept {
    static const std::int32_t min_match = [] {
        const char* raw = std::getenv("LUMENFOLD_SUFFIX_SKIP_MIN_MATCH");
        if (raw == nullptr || raw[0] == '\0') {
            raw = std::getenv("LUMENFOLD_SUFFIX_SKIP_MATCH");
        }
        if (raw == nullptr || raw[0] == '\0') { return std::int32_t{20}; }
        const long parsed = std::strtol(raw, nullptr, 10);
        if (parsed < 8) { return std::int32_t{8}; }
        if (parsed > 64) { return std::int32_t{64}; }
        return static_cast<std::int32_t>(parsed);
    }();
    return min_match;
}

inline bool dflash_suffix_skip_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_SUFFIX_SKIP");
        return !(raw != nullptr && std::strcmp(raw, "0") == 0);
    }();
    return enabled;
}

struct SuffixRowResult {
    std::int32_t match_len      = 0;
    std::int32_t proposed_count = 0;
    float empirical_accept_rate = 0.0F;
    float empirical_obs         = 0.0F;
};

/// Bounded-window Suffix Automaton over a sequence's verified token history.
///
/// Always indexes `tokens[0 .. indexed_count - 1]` prior to querying `anchor` so every
/// suffix match ending at `anchor` is guaranteed to come from a strictly earlier offset.
/// Maintains exact `last_pos` on all suffix classes up to `kMaxQueryLength - 1` (and top
/// links of longer classes) for O(1) amortized updates and sub-microsecond longest-suffix
/// speculative proposals.
class SuffixAutomaton {
public:
    static constexpr std::int32_t kMaxQueryLength = 64;
    static constexpr std::int32_t kRetainWindow   = 16384;
    static constexpr std::int32_t kRebuildLimit   = 2 * kRetainWindow;

    SuffixAutomaton() { reset(0); }

    void reset(std::int32_t frontier_of_next_anchor) {
        tokens_.clear();
        nodes_.clear();
        edges_.clear();
        nodes_.push_back(Node{-1, 0, -1, -1});
        clear_table(256);
        last_                 = 0;
        tail_s63_             = 0;
        has_anchor_frontier_  = true;
        anchor_frontier_      = frontier_of_next_anchor;
    }

    /// Seeds up to `kRetainWindow` trailing verified tokens from `tokens[0 .. count - 1]` and
    /// aligns the automaton's expected next anchor frontier to `frontier`.
    void seed_prefix(const std::int32_t* tokens, std::int32_t count, std::int32_t frontier) {
        tokens_.clear();
        nodes_.clear();
        edges_.clear();
        const std::int32_t retain =
            (tokens != nullptr && count > 0) ? std::min<std::int32_t>(count, kRetainWindow) : 0;
        nodes_.reserve(static_cast<std::size_t>(retain) * 2U + 2U);
        edges_.reserve(static_cast<std::size_t>(retain) * 3U + 4U);
        tokens_.reserve(static_cast<std::size_t>(retain));
        nodes_.push_back(Node{-1, 0, -1, -1});
        clear_table(static_cast<std::size_t>(retain) * 2U + 256U);
        last_                = 0;
        tail_s63_            = 0;
        has_anchor_frontier_ = true;
        anchor_frontier_     = frontier;
        if (retain <= 0) { return; }
        const std::int32_t begin = count - retain;
        for (std::int32_t i = begin; i < count; ++i) { extend_internal(tokens[i]); }
    }

    [[nodiscard]] bool synced_to(std::int32_t frontier) const noexcept {
        return has_anchor_frontier_ && anchor_frontier_ == frontier;
    }

    [[nodiscard]] std::int32_t next_frontier() const noexcept { return anchor_frontier_; }

    /// Query the longest trailing match >= `min_match` ending at `anchor` (prior to committing
    /// `anchor` into the automaton). Returns number of draft tokens written to `out_drafts`
    /// (`0 <= count <= extent`), and optionally writes the matched suffix length to `out_match_len`.
    [[nodiscard]] std::int32_t propose(std::int32_t anchor, std::int32_t extent,
                                       std::int32_t min_match, std::int32_t* out_drafts,
                                       std::int32_t* out_match_len = nullptr) const {
        if (out_match_len != nullptr) { *out_match_len = 0; }
        if (extent <= 0 || tokens_.empty() || min_match < 2) { return 0; }

        const std::int32_t sz = static_cast<std::int32_t>(tokens_.size());
        std::int32_t best_len = 0;
        std::int32_t end_pos  = -1;

        for (std::int32_t u = tail_s63_; u != -1; u = nodes_[u].link) {
            const std::int32_t ei = find_edge(u, anchor);
            if (ei < 0) { continue; }
            const std::int32_t target = edges_[ei].to;
            const std::int32_t cand_pos = nodes_[target].last_pos;
            if (cand_pos < 0 || cand_pos >= sz) { continue; }
            // Verify match length backwards to guard against >32-hop deep state edge cases and
            // extend past kMaxQueryLength - 1 if earlier context matches longer.
            const std::int32_t max_u = std::min<std::int32_t>(nodes_[u].len + 1, cand_pos + 1);
            if (nodes_[u].len + 1 < min_match) { break; }
            if (max_u < min_match) { continue; }
            if (tokens_[cand_pos] != anchor) { continue; }
            std::int32_t verified = 1;
            const std::int32_t back_limit = std::min<std::int32_t>({cand_pos, sz, kMaxQueryLength - 1});
            while (verified <= back_limit &&
                   tokens_[cand_pos - verified] == tokens_[sz - verified]) {
                ++verified;
            }
            if (verified >= min_match) {
                best_len = verified;
                end_pos  = cand_pos;
                break;
            }
        }

        if (best_len < min_match || end_pos < 0) { return 0; }
        if (out_match_len != nullptr) { *out_match_len = best_len; }

        // Continuation tokens sit immediately after `end_pos`:
        // - Indices `< sz` come directly from `tokens_`.
        // - Index `== sz` is `anchor` itself!
        // - Indices `> sz` wrap periodically only when verified suffix spans >= 1 full period.
        const std::int32_t period    = sz - end_pos; // >= 1
        const bool allow_periodic    = (best_len >= period && best_len >= 3);
        const std::int32_t max_emit  = allow_periodic ? extent : std::min(extent, period);
        for (std::int32_t j = 0; j < max_emit; ++j) {
            const std::int32_t rel = (j < period) ? (j + 1) : ((j % period) + 1);
            const std::int32_t idx = end_pos + rel;
            out_drafts[j]          = (idx == sz) ? anchor : tokens_[idx];
        }
        return max_emit;
    }

    /// Append one verified token into the automaton and advance expected frontier by 1.
    void push_token(std::int32_t tok) {
        if (static_cast<std::int32_t>(tokens_.size()) >= kRebuildLimit) {
            rebuild_trailing_window(tok);
        } else {
            extend_internal(tok);
        }
        ++anchor_frontier_;
    }

private:
    struct Node {
        std::int32_t link     = -1;
        std::int32_t len      = 0;
        std::int32_t last_pos = -1;
        std::int32_t head     = -1;
    };

    struct Edge {
        std::int32_t tok  = 0;
        std::int32_t to   = -1;
        std::int32_t next = -1;
    };

    struct HashSlot {
        std::uint64_t key     = std::numeric_limits<std::uint64_t>::max();
        std::int32_t edge_idx = -1;
    };

    static constexpr std::uint64_t kEmptyKey = std::numeric_limits<std::uint64_t>::max();

    static std::uint64_t pack_key(std::int32_t state, std::int32_t tok) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(state)) << 32) |
               static_cast<std::uint32_t>(tok);
    }

    static std::size_t hash_key(std::uint64_t key, std::size_t mask) noexcept {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= key >> 27;
        key *= 0x94d049bb133111ebULL;
        key ^= key >> 31;
        return static_cast<std::size_t>(key) & mask;
    }

    void clear_table(std::size_t cap) {
        std::size_t pow2 = 256;
        while (pow2 < cap) { pow2 <<= 1; }
        table_.assign(pow2, HashSlot{});
        table_size_ = 0;
    }

    void rehash(std::size_t new_cap) {
        std::vector<HashSlot> next(new_cap);
        const std::size_t mask = new_cap - 1;
        for (const HashSlot& slot : table_) {
            if (slot.key == kEmptyKey) { continue; }
            std::size_t idx = hash_key(slot.key, mask);
            while (next[idx].key != kEmptyKey) { idx = (idx + 1) & mask; }
            next[idx] = slot;
        }
        table_.swap(next);
    }

    [[nodiscard]] std::int32_t find_edge(std::int32_t state, std::int32_t tok) const noexcept {
        const std::uint64_t key = pack_key(state, tok);
        const std::size_t mask  = table_.size() - 1;
        std::size_t idx         = hash_key(key, mask);
        while (table_[idx].key != kEmptyKey) {
            if (table_[idx].key == key) { return table_[idx].edge_idx; }
            idx = (idx + 1) & mask;
        }
        return -1;
    }

    void insert_table(std::int32_t state, std::int32_t tok, std::int32_t edge_idx) {
        if ((table_size_ + 1) * 10 >= table_.size() * 6) { rehash(table_.size() * 2); }
        const std::uint64_t key = pack_key(state, tok);
        const std::size_t mask  = table_.size() - 1;
        std::size_t idx         = hash_key(key, mask);
        while (table_[idx].key != kEmptyKey) {
            if (table_[idx].key == key) {
                table_[idx].edge_idx = edge_idx;
                return;
            }
            idx = (idx + 1) & mask;
        }
        table_[idx] = HashSlot{key, edge_idx};
        ++table_size_;
    }

    void add_edge(std::int32_t state, std::int32_t tok, std::int32_t to) {
        const std::int32_t ei = static_cast<std::int32_t>(edges_.size());
        edges_.push_back(Edge{tok, to, nodes_[state].head});
        nodes_[state].head = ei;
        insert_table(state, tok, ei);
    }

    void extend_internal(std::int32_t tok) {
        const std::int32_t pos = static_cast<std::int32_t>(tokens_.size());
        tokens_.push_back(tok);

        const std::int32_t cur = static_cast<std::int32_t>(nodes_.size());
        nodes_.push_back(Node{-1, nodes_[last_].len + 1, pos, -1});

        std::int32_t p = last_;
        while (p != -1) {
            const std::int32_t ei = find_edge(p, tok);
            if (ei >= 0) {
                const std::int32_t q = edges_[ei].to;
                if (nodes_[p].len + 1 == nodes_[q].len) {
                    nodes_[cur].link = q;
                } else {
                    const std::int32_t clone = static_cast<std::int32_t>(nodes_.size());
                    Node cloned              = nodes_[q];
                    cloned.len               = nodes_[p].len + 1;
                    cloned.head              = -1;
                    nodes_.push_back(cloned);
                    for (std::int32_t qei = nodes_[q].head; qei != -1; qei = edges_[qei].next) {
                        add_edge(clone, edges_[qei].tok, edges_[qei].to);
                    }
                    while (p != -1) {
                        const std::int32_t pei = find_edge(p, tok);
                        if (pei < 0 || edges_[pei].to != q) { break; }
                        edges_[pei].to = clone;
                        p              = nodes_[p].link;
                    }
                    nodes_[q].link   = clone;
                    nodes_[cur].link = clone;
                }
                break;
            }
            add_edge(p, tok, cur);
            p = nodes_[p].link;
        }
        if (nodes_[cur].link == -1) { nodes_[cur].link = 0; }
        last_ = cur;

        for (std::int32_t u = cur, hop = 0; u > 0 && hop < 32; u = nodes_[u].link, ++hop) {
            nodes_[u].last_pos = pos;
        }

        // Track exact SAM state containing the up-to-63-token suffix [start .. pos].
        const std::int32_t len = pos + 1;
        if (len < kMaxQueryLength) {
            tail_s63_ = cur;
        } else {
            const std::int32_t start = len - (kMaxQueryLength - 1);
            std::int32_t s           = 0;
            for (std::int32_t i = start; i <= pos; ++i) {
                const std::int32_t ei = find_edge(s, tokens_[i]);
                s                     = (ei >= 0) ? edges_[ei].to : 0;
            }
            tail_s63_ = s;
        }
        for (std::int32_t u = tail_s63_; u > 0; u = nodes_[u].link) {
            nodes_[u].last_pos = pos;
        }
    }

    void rebuild_trailing_window(std::int32_t new_tok) {
        const std::size_t keep = static_cast<std::size_t>(kRetainWindow - 1);
        std::vector<std::int32_t> retained;
        retained.reserve(kRetainWindow);
        if (tokens_.size() > keep) {
            retained.insert(retained.end(), tokens_.end() - static_cast<std::ptrdiff_t>(keep),
                            tokens_.end());
        } else {
            retained = tokens_;
        }
        retained.push_back(new_tok);

        const std::int32_t saved_frontier = anchor_frontier_;
        reset(saved_frontier);
        for (std::int32_t t : retained) { extend_internal(t); }
    }

    std::vector<std::int32_t> tokens_;
    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    std::vector<HashSlot> table_;
    std::size_t table_size_           = 0;
    std::int32_t last_                = 0;
    std::int32_t tail_s63_            = 0;
    std::int32_t anchor_frontier_     = 0;
    bool has_anchor_frontier_         = false;
};

/// Coordinates multi-lane SuffixAutomaton history across batched DFlash decode rounds.
/// Strictly matches egress tokens against subsequent ingress frontiers & anchors so cache
/// hits, preemptions, request turnovers, and variable batch schedules never mix sequences.
template <std::int32_t MaxBatch, std::int32_t MaxDrafts>
class SuffixBatchTracker {
public:
    void commit_previous_egress(const std::int32_t* licensed_counts,
                                const std::int32_t* licensed_tokens) {
        if (!pending_.active) { return; }
        pending_.active = false;
        if (licensed_counts == nullptr || licensed_tokens == nullptr) { return; }
        for (std::int32_t r = 0; r < pending_.batch_size; ++r) {
            const std::int32_t lane = pending_.lanes[r];
            if (lane < 0) { continue; }
            const std::int32_t count = licensed_counts[r];
            if (count <= 0 || count > pending_.width) { continue; }
            LaneState& ls = ensure_lane(lane);
            const std::int32_t* src =
                licensed_tokens + static_cast<std::size_t>(r) * pending_.width;
            if (ls.last_match_len >= 2 && !ls.last_proposed.empty()) {
                const std::int32_t n_prop = static_cast<std::int32_t>(ls.last_proposed.size());
                const std::int32_t lim    = std::min<std::int32_t>(count, n_prop);
                std::int32_t matched      = 0;
                while (matched < lim &&
                       src[matched] == ls.last_proposed[static_cast<std::size_t>(matched)]) {
                    ++matched;
                }
                const int b = LaneState::lookup_bucket(ls.last_match_len);
                ls.lookup_ok[b] =
                    ls.lookup_ok[b] * LaneState::kLookupDecay + static_cast<double>(matched);
                ls.lookup_bad[b] = ls.lookup_bad[b] * LaneState::kLookupDecay +
                                   static_cast<double>(matched < n_prop ? 1 : 0);
                ls.last_match_len = 0;
                ls.last_proposed.clear();
            }
            ls.pending_tokens.assign(src, src + count);
            ls.expected_next_frontier    = pending_.frontiers[r] + count;
            ls.expected_context_frontier = pending_.frontiers[r];
            ls.expected_anchor           = src[count - 1];
            ls.has_pending               = true;
        }
    }

    void reset_lane(std::int32_t lane) noexcept {
        if (pending_.active) {
            bool any_left = false;
            for (std::int32_t r = 0; r < pending_.batch_size; ++r) {
                if (pending_.lanes[r] == lane) {
                    pending_.lanes[r]     = -1;
                    pending_.frontiers[r] = 0;
                } else if (pending_.lanes[r] >= 0) {
                    any_left = true;
                }
            }
            if (!any_left) { pending_.active = false; }
        }
        if (lane < 0 || static_cast<std::size_t>(lane) >= lanes_.size()) { return; }
        LaneState& ls                = lanes_[static_cast<std::size_t>(lane)];
        ls.has_pending               = false;
        ls.has_context_frontier      = false;
        ls.expected_next_frontier    = 0;
        ls.expected_context_frontier = 0;
        ls.expected_anchor           = 0;
        ls.prev_context_frontier     = 0;
        ls.pending_tokens.clear();
        ls.reset_lookup_stats();
        ls.sam.reset(0);
    }

    void invalidate_lane(std::int32_t lane) noexcept { reset_lane(lane); }

    void seed_lane_if_needed(std::int32_t lane, std::int32_t frontier, std::int32_t anchor,
                             const std::int32_t* ledger_tokens, std::size_t ledger_size) {
        if (lane < 0 || frontier <= 0 || ledger_tokens == nullptr ||
            ledger_size < static_cast<std::size_t>(frontier)) {
            return;
        }
        LaneState& ls = ensure_lane(lane);
        if (ls.has_pending) {
            const std::int32_t count = static_cast<std::int32_t>(ls.pending_tokens.size());
            if (count > 0 && frontier == ls.expected_next_frontier && anchor == ls.expected_anchor &&
                ls.sam.synced_to(frontier - (count - 1))) {
                return;
            }
        } else if (ls.sam.synced_to(frontier)) {
            return;
        }
        ls.has_pending          = false;
        ls.has_context_frontier = false;
        ls.pending_tokens.clear();
        ls.reset_lookup_stats();
        ls.sam.seed_prefix(ledger_tokens, frontier, frontier);
    }

    template <class SuppressedFn>
    bool prepare_round(std::int32_t batch_size, std::int32_t k, const std::int32_t* row_lanes,
                       const std::int32_t* row_frontiers,
                       const std::int32_t* row_context_frontiers, const std::int32_t* row_anchors,
                       const std::int32_t* row_extents, std::int32_t min_match,
                       SuppressedFn&& is_suppressed, std::int32_t* out_override_tokens,
                       std::uint8_t* out_override_valid,
                       SuffixRowResult* out_row_results = nullptr,
                       std::int32_t active_rows         = -1) {
        if (batch_size <= 0 || batch_size > MaxBatch || k < 0 || k > MaxDrafts) {
            pending_.active = false;
            return false;
        }
        const std::int32_t real_rows =
            (active_rows >= 0 && active_rows < batch_size) ? active_rows : batch_size;
        bool any_override = false;
        if (k > 0 && out_override_valid != nullptr) {
            std::memset(out_override_valid, 0,
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(batch_size));
        }

        for (std::int32_t r = 0; r < batch_size; ++r) {
            if (out_row_results != nullptr) { out_row_results[r] = SuffixRowResult{}; }
            const std::int32_t lane = row_lanes[r];
            bool duplicate_lane     = false;
            if (r >= real_rows || lane < 0) {
                duplicate_lane = true;
            } else {
                for (std::int32_t prev = 0; prev < r; ++prev) {
                    if (pending_.lanes[prev] == lane) {
                        duplicate_lane = true;
                        break;
                    }
                }
            }
            if (duplicate_lane) {
                pending_.lanes[r]     = -1;
                pending_.frontiers[r] = 0;
                continue;
            }

            const std::int32_t frontier = row_frontiers[r];
            const std::int32_t ctx_frontier =
                (row_context_frontiers != nullptr) ? row_context_frontiers[r] : frontier;
            const std::int32_t anchor = row_anchors[r];
            const std::int32_t extent =
                k > 0 ? std::max<std::int32_t>(0, std::min<std::int32_t>(row_extents[r], k)) : 0;

            LaneState& ls = ensure_lane(lane);
            const bool ctx_monotonic =
                !ls.has_context_frontier || ctx_frontier >= ls.prev_context_frontier;
            if (ls.has_pending) {
                ls.has_pending = false;
                const std::int32_t count = static_cast<std::int32_t>(ls.pending_tokens.size());
                const bool ctx_ok =
                    (row_context_frontiers == nullptr) ||
                    (ctx_frontier <= frontier && ctx_monotonic &&
                     (ctx_frontier == ls.expected_context_frontier ||
                      ctx_frontier == frontier));
                if (count > 0 && ctx_ok && frontier == ls.expected_next_frontier &&
                    anchor == ls.expected_anchor &&
                    ls.sam.synced_to(frontier - (count - 1))) {
                    for (std::int32_t i = 0; i < count - 1; ++i) {
                        ls.sam.push_token(ls.pending_tokens[static_cast<std::size_t>(i)]);
                    }
                } else {
                    ls.reset_lookup_stats();
                    ls.sam.reset(frontier);
                }
            } else {
                const bool ctx_cont =
                    (row_context_frontiers == nullptr) ||
                    (ctx_frontier <= frontier && ctx_monotonic);
                if (!ctx_cont || !ls.sam.synced_to(frontier)) {
                    ls.reset_lookup_stats();
                    ls.sam.reset(frontier);
                }
            }

            std::int32_t match_len = 0;
            std::int32_t emitted   = 0;
            if (extent > 0) {
                std::int32_t scratch_tok[MaxDrafts]{};
                std::int32_t* dst_tok =
                    (out_override_tokens != nullptr)
                        ? (out_override_tokens + static_cast<std::size_t>(r) * k)
                        : scratch_tok;
                std::uint8_t* dst_mask =
                    (out_override_valid != nullptr)
                        ? (out_override_valid + static_cast<std::size_t>(r) * k)
                        : nullptr;
                const std::int32_t avail =
                    ls.sam.propose(anchor, extent, min_match, dst_tok, &match_len);
                for (std::int32_t c = 0; c < avail; ++c) {
                    if (is_suppressed(r, c, dst_tok[c])) { break; }
                    if (dst_mask != nullptr) { dst_mask[c] = 1; }
                    any_override = true;
                    ++emitted;
                }
                if (emitted > 0) {
                    ls.last_match_len = match_len;
                    ls.last_proposed.assign(dst_tok, dst_tok + emitted);
                } else {
                    ls.last_match_len = 0;
                    ls.last_proposed.clear();
                }
            } else {
                ls.last_match_len = 0;
                ls.last_proposed.clear();
            }
            if (out_row_results != nullptr && emitted > 0) {
                out_row_results[r] = SuffixRowResult{
                    .match_len             = match_len,
                    .proposed_count        = emitted,
                    .empirical_accept_rate = static_cast<float>(ls.lookup_rate(match_len)),
                    .empirical_obs         = static_cast<float>(ls.lookup_obs(match_len)),
                };
            }
            ls.sam.push_token(anchor);
            ls.prev_context_frontier = ctx_frontier;
            ls.has_context_frontier  = (row_context_frontiers != nullptr);

            pending_.lanes[r]     = lane;
            pending_.frontiers[r] = frontier;
        }
        pending_.batch_size = batch_size;
        pending_.width      = k + 1;
        pending_.active     = true;
        return any_override;
    }

    void cancel_pending() noexcept { pending_.active = false; }

private:
    struct LaneState {
        static constexpr int kLookupBuckets                   = 4;
        static constexpr double kLookupDecay                  = 0.97;
        static constexpr double kLookupPriorN                 = 4.0;
        static constexpr double kLookupPriorQ[kLookupBuckets] = {0.50, 0.65, 0.78, 0.85};

        static int lookup_bucket(std::int32_t match) noexcept {
            return match < 6 ? 0 : (match < 12 ? 1 : (match < 24 ? 2 : 3));
        }

        [[nodiscard]] double lookup_rate(std::int32_t match) const noexcept {
            if (match < 2) { return 0.0; }
            const int b = lookup_bucket(match);
            return (lookup_ok[b] + kLookupPriorN * kLookupPriorQ[b]) /
                   (lookup_ok[b] + lookup_bad[b] + kLookupPriorN);
        }

        [[nodiscard]] double lookup_obs(std::int32_t match) const noexcept {
            if (match < 2) { return 0.0; }
            const int b = lookup_bucket(match);
            return lookup_ok[b] + lookup_bad[b];
        }

        void reset_lookup_stats() noexcept {
            for (int b = 0; b < kLookupBuckets; ++b) {
                lookup_ok[b]  = 0.0;
                lookup_bad[b] = 0.0;
            }
            last_match_len = 0;
            last_proposed.clear();
        }

        SuffixAutomaton sam;
        bool has_pending                       = false;
        bool has_context_frontier              = false;
        std::int32_t expected_next_frontier    = 0;
        std::int32_t expected_context_frontier = 0;
        std::int32_t expected_anchor           = 0;
        std::int32_t prev_context_frontier     = 0;
        std::int32_t last_match_len            = 0;
        double lookup_ok[kLookupBuckets]{};
        double lookup_bad[kLookupBuckets]{};
        std::vector<std::int32_t> pending_tokens;
        std::vector<std::int32_t> last_proposed;
    };

    struct PendingLaunch {
        bool active                  = false;
        std::int32_t batch_size      = 0;
        std::int32_t width           = 0;
        std::int32_t lanes[MaxBatch]{};
        std::int32_t frontiers[MaxBatch]{};
    };

    LaneState& ensure_lane(std::int32_t lane) {
        const auto idx = static_cast<std::size_t>(lane);
        if (idx >= lanes_.size()) { lanes_.resize(idx + 1); }
        return lanes_[idx];
    }

    std::vector<LaneState> lanes_;
    PendingLaunch pending_;
};

} // namespace sinfer::family::detail
