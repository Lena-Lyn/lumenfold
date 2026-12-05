// Named freeze of one running lane onto a directory the caller chooses.
// The bytes are KV-tier objects (1,024-token attention chunks, plus a boundary
// that holds the tail pages and the Gated DeltaNet / conv / tail / draft state).
// This is not the prefix host cache: nothing here allocates that pool, and a
// frozen lane is not restored because GPU pages came free.
#pragma once

#include <cstdint>
#include <string>

namespace sinfer {

struct LaneSpillCapture {
    std::uint32_t frontier      = 0;
    std::uint32_t chunks        = 0;
    std::uint32_t text_pages    = 0;
    std::uint32_t backend_pages = 0;
    std::uint64_t bytes         = 0;
    bool boundary               = false;
};

struct LaneSpillFit {
    bool fits                   = false;
    bool missing                = false;
    std::uint32_t text_pages    = 0;
    std::uint32_t backend_pages = 0;
    std::uint32_t free_text_pages    = 0;
    std::uint32_t free_backend_pages = 0;
};

/// One in-flight request, addressed by the id logged as `[req N]`.
/// GET /lanes returns these. `state` is prefilling, running, waiting, or frozen.
struct LaneSnapshot {
    std::uint64_t id = 0;
    std::string state;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t gen_tokens    = 0;
    std::string client_request_id;
    std::uint64_t spill_bytes = 0;
};

/// What POST /lanes/{id}/freeze, /resume and DELETE /lanes/{id} answer with.
struct LaneControlStatus {
    int http_status = 200;
    std::uint64_t id = 0;
    std::string state;
    std::string error;
    std::string dir;
    std::uint32_t frontier      = 0;
    std::uint32_t chunks        = 0;
    std::uint32_t text_pages    = 0;
    std::uint32_t backend_pages = 0;
    std::uint32_t free_text_pages    = 0;
    std::uint32_t free_backend_pages = 0;
    std::uint64_t bytes = 0;
    bool boundary = false;
    bool deleted  = false;
};

enum class LaneFilePoll : int { Pending = 0, Done = 1, Failed = -1 };

} // namespace sinfer
