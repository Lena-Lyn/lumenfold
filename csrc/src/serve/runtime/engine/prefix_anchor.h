#pragma once
// Adapted from jesdga95/basalt (MIT) src/program/serve/prefix_anchor.hpp:
// BPE boundary respelling matcher (meet_held) so multi-turn conversations whose newly tokenized
// prompt merges across a prior turn's token boundary still match and reuse the retained lane's
// resident KV + GDN + DFlash2 prefix byte-for-byte.

#include "api/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace sinfer::runtime::engine {

struct HeldMeet {
    std::int64_t held   = 0;
    std::int64_t resume = 0;
};

template <class BytesFn>
[[nodiscard]] inline HeldMeet meet_held(const TokenId* prompt, std::int64_t n,
                                       const TokenId* held, std::int64_t h, bool respell,
                                       BytesFn&& bytes_of) {
    if (n <= 0 || h <= 0) { return {}; }
    std::int64_t common = 0;
    const std::int64_t limit = std::min(n, h);
    while (common < limit && prompt[common] == held[common]) { ++common; }
    if (common == h || !respell) { return HeldMeet{.held = common, .resume = common}; }

    // Fast byte-walk starting from the common token prefix: check if held[common..h) spells an
    // exact byte prefix of prompt[common..n).
    std::int64_t hi = common;
    std::size_t hoff = 0;
    std::int64_t pi = common;
    std::size_t poff = 0;
    std::string h_piece = bytes_of(held[hi]);
    if (h_piece.empty()) { return HeldMeet{.held = common, .resume = common}; }
    std::string p_piece = (pi < n) ? bytes_of(prompt[pi]) : std::string{};

    std::int64_t best_held   = common;
    std::int64_t best_resume = common;

    while (hi < h && pi < n) {
        if (hoff == h_piece.size()) {
            ++hi;
            hoff = 0;
            if (hi == h) {
                if (poff == p_piece.size()) {
                    ++pi;
                    best_held   = h;
                    best_resume = pi;
                }
                break;
            }
            h_piece = bytes_of(held[hi]);
            if (h_piece.empty()) { break; }
        }
        if (poff == p_piece.size()) {
            if (hoff == 0) {
                best_held   = hi;
                best_resume = pi;
            }
            ++pi;
            poff = 0;
            if (pi == n) { break; }
            p_piece = bytes_of(prompt[pi]);
            if (p_piece.empty()) { break; }
        }
        const std::size_t take = std::min(h_piece.size() - hoff, p_piece.size() - poff);
        if (h_piece.compare(hoff, take, p_piece, poff, take) != 0) { break; }
        hoff += take;
        poff += take;
        if (hi + 1 == h && hoff == h_piece.size() && poff == p_piece.size()) {
            best_held   = h;
            best_resume = pi + 1;
            break;
        }
    }
    if (best_held > common && best_resume <= n && best_held < n) {
        return HeldMeet{.held = best_held, .resume = best_resume};
    }
    return HeldMeet{.held = common, .resume = common};
}

} // namespace sinfer::runtime::engine
