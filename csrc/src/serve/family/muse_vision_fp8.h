#pragma once
// Private MXFP8 weight registry for Muse-Glimmer's vision tower (--vision-fp8).
// Kept separate from family/vision_fp8.h so program.h / vision_tower.h ABI stays unchanged.

#include "api/family/vision.h"
#include "ops/linear/mxfp8/mxfp8.h"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace sinfer::family {

struct MuseVisionFp8Block {
    ops::detail::Mxfp8Matrix query, key, value, output, fc1, fc2;
    bool has_fc1 = false;
};

struct MuseVisionFp8Weights {
    std::vector<MuseVisionFp8Block> blocks;
    std::array<ops::detail::Mxfp8Matrix, 3> projector{};
    bool has_projector = false;
    std::size_t bytes  = 0;
};

[[nodiscard]] std::shared_ptr<const MuseVisionFp8Weights>
find_muse_vision_fp8(const VisionWeights* vision);

} // namespace sinfer::family
