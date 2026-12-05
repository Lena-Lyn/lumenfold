// In-process bookkeeping for one lane's file snapshot. The bytes live in the
// directory; this only remembers the layout the resume copy needs.
#pragma once

#include "api/kv_tier.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sinfer::family::detail {

struct LaneFilePiece {
    std::size_t offset = 0;
    std::size_t bytes  = 0;
};

struct LaneFileSpillState {
    enum class Phase : std::uint8_t { Empty, Capturing, Sealed, Frozen, Restoring };

    Phase phase = Phase::Empty;
    std::string directory;
    std::shared_ptr<kvtier::Backend> store;
    std::uint32_t frontier      = 0;
    std::uint32_t chunks        = 0;
    std::uint32_t text_pages    = 0;
    std::uint32_t backend_pages = 0;
    std::uint64_t bytes         = 0;
    std::size_t block_bytes     = 0;
    std::vector<std::size_t> text_offset;
    std::vector<std::size_t> backend_offset;
    std::vector<LaneFilePiece> tail_text;
    std::vector<LaneFilePiece> tail_backend;
    std::vector<LaneFilePiece> window;
    std::vector<LaneFilePiece> state_pieces;
    std::vector<LaneFilePiece> checkpoint_state;
    std::vector<LaneFilePiece> checkpoint_window;
    std::vector<std::uint32_t> window_logical;
    std::vector<std::uint32_t> checkpoint_window_logical;
    std::vector<std::int32_t> window_physical;
    std::vector<std::int32_t> checkpoint_window_physical;
    std::vector<kvtier::ObjectRef> objects;
    bool has_checkpoint = false;
    std::uint32_t checkpoint_frontier = 0;
    std::vector<std::vector<std::byte>> staging;
    kvtier::Ticket ticket = 0;
    bool ticket_open      = false;
};

} // namespace sinfer::family::detail
