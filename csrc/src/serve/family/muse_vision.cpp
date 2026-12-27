#include "family/muse_vision.h"
#include "family/muse_vision_fp8.h"
#include "core/layout.h"
#include "api/ops/add_bias.h"
#include "api/ops/gelu.h"
#include "api/ops/layer_norm.h"
#include "api/ops/linear.h"
#include "api/ops/linear_bias.h"
#include "api/ops/residual_add.h"
#include "api/ops/rmsnorm.h"
#include "api/ops/rope.h"
#include "api/ops/scatter.h"
#include "api/ops/vision_attention.h"
#include "api/ops/vision_fp8.h"
#include "api/ops/vision_pos_embed.h"
#include "ops/linear/mxfp8/mxfp8.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sinfer::family {
namespace {
[[nodiscard]] std::int32_t muse_vision_fp8_attn_min_patches() noexcept {
    static const std::int32_t min_p = [] {
        if (const char* off = std::getenv("LUMENFOLD_VISION_FP8_ATTENTION");
            off != nullptr && std::string_view(off) == "0") {
            return std::numeric_limits<std::int32_t>::max();
        }
        if (const char* raw = std::getenv("LUMENFOLD_MUSE_VISION_FP8_ATTN_MIN_PATCHES")) {
            return static_cast<std::int32_t>(std::max(0L, std::strtol(raw, nullptr, 10)));
        }
        return std::int32_t{6144};
    }();
    return min_p;
}

struct Layout {
    TensorRegion x, a, b, q, k, v, ff, patches, shuffled, projected_a, projected_b, final;
    std::optional<LayoutRegion> fp8_codes, fp8_scales;
    std::size_t bytes;

    Layout(const VisionGeometry& g, std::size_t tokens) {
        if (!tokens || tokens > static_cast<std::size_t>(g.max_image_tokens) ||
            tokens > static_cast<std::size_t>(std::numeric_limits<int>::max()) / g.merge_unit()) {
            throw std::invalid_argument("Muse-Glimmer image exceeds its token budget");
        }
        const int p = static_cast<int>(tokens) * g.merge_unit();
        LayoutBuilder builder;
        const auto add = [&](DType type, std::initializer_list<int> shape) {
            return builder.add_tensor(type, shape, kVisionWorkspaceAlignment,
                                      "Muse-Glimmer vision");
        };
        const auto bf = [&](int h, int t) { return add(DType::BF16, {h, t}); };
        x             = bf(g.hidden, p);
        a             = bf(g.hidden, p);
        b             = bf(g.hidden, p);
        if (ops::vision_fp8()) {
            const std::int32_t block_widest = std::max(g.hidden, g.intermediate);
            const std::int32_t proj_widest  = std::max(g.merger_hidden(), g.projector_hidden);
            const std::size_t mxfp8_codes   = std::max(
                ops::detail::mxfp8_codes_bytes(p, block_widest),
                ops::detail::mxfp8_codes_bytes(static_cast<std::int32_t>(tokens), proj_widest));
            const std::size_t attn_scratch  =
                ops::vision_attention_fp8_scratch_bytes(g.head_dim(), g.heads, p);
            const std::size_t codes_bytes   = std::max(mxfp8_codes, attn_scratch);
            const std::size_t scales_bytes = std::max(
                ops::detail::mxfp8_scales_bytes(p, block_widest),
                ops::detail::mxfp8_scales_bytes(static_cast<std::int32_t>(tokens), proj_widest));
            fp8_codes  = builder.add(codes_bytes, kVisionWorkspaceAlignment,
                                     "Muse-Glimmer MXFP8 input");
            fp8_scales = builder.add(scales_bytes, kVisionWorkspaceAlignment,
                                     "Muse-Glimmer MXFP8 scales");
        }
        {
            auto phase = builder.scope();
            patches    = bf(g.patch_dim, p);
        }
        {
            auto phase = builder.scope();
            q          = bf(g.hidden, p);
            k          = bf(g.hidden, p);
            v          = bf(g.hidden, p);
        }
        {
            auto phase = builder.scope();
            ff         = bf(g.intermediate, p);
        }
        {
            auto phase  = builder.scope();
            shuffled    = bf(g.merger_hidden(), static_cast<int>(tokens));
            projected_a = bf(g.projector_hidden, static_cast<int>(tokens));
            projected_b = bf(g.projector_hidden, static_cast<int>(tokens));
            final       = bf(g.output_hidden, static_cast<int>(tokens));
        }
        bytes = builder.finish(kVisionWorkspaceAlignment);
        bytes += ops::vision_attention_workspace_capacity_bytes(p, p, 1, p);
    }
};

void upload(const void* source, Tensor& destination, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(),
                               cudaMemcpyHostToDevice, stream));
}

bool aligned16(const Tensor& t) noexcept {
    return t.data != nullptr && (reinterpret_cast<std::uintptr_t>(t.data) & 15U) == 0;
}

std::uint64_t hash_position_ids(const int* data, std::size_t count) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < count; ++i) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(data[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

struct MuseGridCache {
    int device_id = -1;
    int gh = 0;
    int gw = 0;
    int side = 0;
    int p = 0;
    std::uint64_t pos_ids_hash = 0;
    bool pos_embed_valid = false;

    std::vector<int> sparse_to_merged;
    std::vector<int> merged_to_sparse;
    std::vector<int> positions;
    std::vector<int> windows;
    std::vector<int> pos_indices;
    std::vector<float> pos_values;

    int* d_positions = nullptr;
    int* d_cu = nullptr;
    int* d_global_cu = nullptr;
    int* d_merged_to_sparse = nullptr;
    int* d_sparse_to_merged = nullptr;
    int* d_pos_indices = nullptr;
    float* d_pos_values = nullptr;
    std::size_t cap_positions = 0;
    std::size_t cap_cu = 0;
    std::size_t cap_m2s = 0;
    std::size_t cap_s2m = 0;
    std::size_t cap_pos_taps = 0;

    void free_all() noexcept {
        if (device_id < 0) { return; }
        int prev = -1;
        if (cudaGetDevice(&prev) == cudaSuccess && prev != device_id) {
            (void)cudaSetDevice(device_id);
        }
        auto rel = [](auto*& ptr) {
            if (ptr != nullptr) {
                (void)cudaFree(ptr);
                ptr = nullptr;
            }
        };
        rel(d_positions);
        rel(d_cu);
        rel(d_global_cu);
        rel(d_merged_to_sparse);
        rel(d_sparse_to_merged);
        rel(d_pos_indices);
        rel(d_pos_values);
        cap_positions = cap_cu = cap_m2s = cap_s2m = cap_pos_taps = 0;
        pos_embed_valid = false;
        if (prev >= 0 && prev != device_id) { (void)cudaSetDevice(prev); }
    }

    ~MuseGridCache() { free_all(); }

    void ensure_grid(int cur_dev, int new_gh, int new_gw, int new_side, int new_p,
                     cudaStream_t stream) {
        if (device_id != cur_dev) {
            free_all();
            device_id = cur_dev;
            gh = gw = side = p = 0;
        }
        if (gh == new_gh && gw == new_gw && side == new_side && p == new_p &&
            d_positions != nullptr && d_cu != nullptr && d_global_cu != nullptr &&
            d_merged_to_sparse != nullptr && d_sparse_to_merged != nullptr) {
            return;
        }
        gh = new_gh;
        gw = new_gw;
        side = new_side;
        p = new_p;
        pos_embed_valid = false;
        sparse_to_merged.assign(static_cast<std::size_t>(p), 0);
        merged_to_sparse.assign(static_cast<std::size_t>(p), 0);
        positions.assign(static_cast<std::size_t>(p) * 2U, 0);
        windows.assign(1U, 0);
        int cursor = 0;
        for (int wy = 0; wy < gh; wy += side) {
            for (int wx = 0; wx < gw; wx += side) {
                for (int y = wy; y < std::min(wy + side, gh); ++y) {
                    for (int col = wx; col < std::min(wx + side, gw); ++col) {
                        const int merged = ((y / 2) * (gw / 2) + col / 2) * 4 + (y % 2) * 2 + col % 2;
                        sparse_to_merged[static_cast<std::size_t>(cursor)] = merged;
                        merged_to_sparse[static_cast<std::size_t>(merged)] = cursor;
                        positions[static_cast<std::size_t>(cursor)]        = col + 1;
                        positions[static_cast<std::size_t>(p + cursor)]    = y + 1;
                        ++cursor;
                    }
                }
                windows.push_back(cursor);
            }
        }
        auto ensure_cap = [](int*& ptr, std::size_t& cap, std::size_t need) {
            if (ptr == nullptr || cap < need) {
                if (ptr != nullptr) { CUDA_CHECK(cudaFree(ptr)); }
                CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), need * sizeof(int)));
                cap = need;
            }
        };
        ensure_cap(d_positions, cap_positions, positions.size());
        ensure_cap(d_cu, cap_cu, windows.size());
        ensure_cap(d_merged_to_sparse, cap_m2s, merged_to_sparse.size());
        ensure_cap(d_sparse_to_merged, cap_s2m, sparse_to_merged.size());
        CUDA_CHECK(cudaMemcpyAsync(d_positions, positions.data(),
                                   positions.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_cu, windows.data(),
                                   windows.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        if (d_global_cu == nullptr) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_global_cu), 2 * sizeof(int)));
        }
        const int global_cu_host[2] = {0, p};
        CUDA_CHECK(cudaMemcpyAsync(d_global_cu, global_cu_host, 2 * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_merged_to_sparse, merged_to_sparse.data(),
                                   merged_to_sparse.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sparse_to_merged, sparse_to_merged.data(),
                                   sparse_to_merged.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    }

    void ensure_pos_embed(const int* position_ids, cudaStream_t stream) {
        const std::size_t count = static_cast<std::size_t>(p) * 2U;
        const std::uint64_t h   = hash_position_ids(position_ids, count);
        const std::size_t taps  = static_cast<std::size_t>(p) * 4U;
        if (pos_embed_valid && pos_ids_hash == h && d_pos_indices != nullptr &&
            d_pos_values != nullptr && cap_pos_taps >= taps) {
            return;
        }
        pos_indices.resize(taps);
        pos_values.resize(taps);
        for (int i = 0; i < p; ++i) {
            const float yf = (position_ids[i] + .5F) * side / gh - .5F;
            const float xf = (position_ids[p + i] + .5F) * side / gw - .5F;
            const int y0 = static_cast<int>(std::floor(yf)), x0 = static_cast<int>(std::floor(xf));
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const int y = y0 + dy, col = x0 + dx, tap = i * 4 + dy * 2 + dx;
                    pos_indices[static_cast<std::size_t>(tap)] =
                        std::clamp(y, 0, side - 1) * side + std::clamp(col, 0, side - 1);
                    pos_values[static_cast<std::size_t>(tap)] =
                        y < 0 || y >= side || col < 0 || col >= side
                            ? 0.F
                            : (dy ? yf - y0 : 1.F - (yf - y0)) * (dx ? xf - x0 : 1.F - (xf - x0));
                }
        }
        if (d_pos_indices == nullptr || d_pos_values == nullptr || cap_pos_taps < taps) {
            if (d_pos_indices != nullptr) { CUDA_CHECK(cudaFree(d_pos_indices)); }
            if (d_pos_values != nullptr) { CUDA_CHECK(cudaFree(d_pos_values)); }
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_pos_indices), taps * sizeof(int)));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_pos_values), taps * sizeof(float)));
            cap_pos_taps = taps;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pos_indices, pos_indices.data(),
                                   taps * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_values, pos_values.data(),
                                   taps * sizeof(float), cudaMemcpyHostToDevice, stream));
        pos_ids_hash    = h;
        pos_embed_valid = true;
    }
};
} // namespace

std::size_t muse_vision_workspace_bytes(const VisionGeometry& g, std::size_t tokens) {
    return Layout(g, tokens).bytes;
}

bool encode_muse_vision_step(const VisionGeometry& g, const VisionWeights& weights,
                             const VisionItemView& item, Tensor& output, WorkspaceArena& workspace,
                             cudaStream_t stream, const VisionContext::Probe& probe,
                             VisionEncodeState& state) {
    const auto& control = *item.control;
    if (control.segment_count != 1 || control.patch_count != control.merged_count * 4) {
        throw std::invalid_argument("Muse-Glimmer encodes one complete image at a time");
    }
    const int p = static_cast<int>(control.patch_count);
    const int tokens = static_cast<int>(control.merged_count);
    const Layout layout(g, control.merged_count);
    workspace.reset();
    const auto attention_bytes = ops::vision_attention_workspace_capacity_bytes(p, p, 1, p);
    const auto storage =
        workspace.alloc_bytes(layout.bytes - attention_bytes, kVisionWorkspaceAlignment);
    Tensor x = state.residual.data ? state.residual : layout.x.bind(storage);
    Tensor a = layout.a.bind(storage), b = layout.b.bind(storage);
    const auto tensor = [&](const std::string& name) -> const Tensor& {
        return weights.extra_tensors.at(name);
    };
    const auto linear = [&](const std::string& name, const Tensor& input, Tensor& out,
                            bool bias = false) {
        if (bias) {
            ops::linear_bias(input, weights.extra_linears.at(name), tensor(name + "_bias"), out,
                             stream);
        } else {
            ops::linear(input, weights.extra_linears.at(name), out, stream);
        }
    };
    const auto norm = [&](const std::string& name, const Tensor& input, Tensor& out) {
        ops::layer_norm(input, tensor(name + "/weight"), tensor(name + "/bias"), g.norm_epsilon,
                        out, stream);
    };

    std::shared_ptr<const MuseVisionFp8Weights> fp8;
    if (ops::vision_fp8() && layout.fp8_codes && layout.fp8_scales) {
        thread_local const VisionWeights* cached_key = nullptr;
        thread_local std::weak_ptr<const MuseVisionFp8Weights> cached_ptr;
        if (cached_key == &weights) {
            fp8 = cached_ptr.lock();
        }
        if (!fp8) {
            fp8 = find_muse_vision_fp8(&weights);
            cached_key = &weights;
            cached_ptr = fp8;
        }
    }
    ops::detail::Mxfp8Matrix fp8_in;
    if (fp8) {
        fp8_in.codes  = layout.fp8_codes->bind(storage).data;
        fp8_in.scales = layout.fp8_scales->bind(storage).data;
    }
    const auto quantize = [&](const Tensor& t) {
        fp8_in.rows = t.ne[1];
        fp8_in.k    = t.ne[0];
        ops::detail::mxfp8_quantize(t.data, t.ne[0], ops::detail::Mxfp8Transform::None, fp8_in,
                                    stream);
    };
    const auto mxfp8 = [&](const ops::detail::Mxfp8Matrix& w, const Tensor* bias, bool accumulate,
                           Tensor& out) {
        if (!ops::detail::mxfp8_gemm(w, fp8_in, bias != nullptr ? bias->data : nullptr, accumulate,
                                     out.data, stream)) {
            throw std::logic_error("Muse-Glimmer vision MXFP8 projection lost its plan");
        }
    };

    int cur_dev = 0;
    CUDA_CHECK(cudaGetDevice(&cur_dev));
    const int gh = control.grid.height, gw = control.grid.width;
    const int side = static_cast<int>(std::sqrt(g.position_embeddings));
    thread_local MuseGridCache cache;
    cache.ensure_grid(cur_dev, gh, gw, side, p, stream);

    if (state.phase == VisionEncodeState::Phase::Embedding) {
        Tensor patches = layout.patches.bind(storage);
        upload(item.patches.data(), patches, stream);
        linear("patch_embedding", patches, a);
        cache.ensure_pos_embed(control.position_ids.data(), stream);
        Tensor idx(cache.d_pos_indices, DType::I32, {4, p});
        Tensor val(cache.d_pos_values, DType::FP32, {4, p});
        ops::vision_pos_embed_add(tensor("position_embedding"), idx, val, a, stream);
        norm("pre_norm", a, b);
        Tensor perm(cache.d_merged_to_sparse, DType::I32, {p});
        ops::scatter(b, perm, x, stream);
        state.phase = VisionEncodeState::Phase::Blocks;
        return false;
    }
    if (state.phase == VisionEncodeState::Phase::Blocks) {
        const auto prefix = "layers/" + std::to_string(state.layer) + "/";
        Tensor q = layout.q.bind(storage), k = layout.k.bind(storage), v = layout.v.bind(storage);
        const bool is_global =
            (state.layer + 1) % 4 == 0 || state.layer + 1 == static_cast<std::size_t>(g.layers);

        const MuseVisionFp8Block* fblk = nullptr;
        const Tensor *qb = nullptr, *kb = nullptr, *vb = nullptr, *ob = nullptr, *f1b = nullptr,
                     *f2b = nullptr;
        if (fp8 && state.layer < fp8->blocks.size()) {
            const auto& cand = fp8->blocks[state.layer];
            qb  = &tensor(prefix + "attention/query_bias");
            kb  = &tensor(prefix + "attention/key_bias");
            vb  = &tensor(prefix + "attention/value_bias");
            ob  = &tensor(prefix + "attention/output_bias");
            f1b = &tensor(prefix + "mlp/fc1_bias");
            f2b = &tensor(prefix + "mlp/fc2_bias");
            using ops::detail::mxfp8_gemm_available;
            if (aligned16(*qb) && aligned16(*kb) && aligned16(*vb) && aligned16(*ob) &&
                aligned16(*f1b) && aligned16(*f2b) &&
                mxfp8_gemm_available(cand.query.rows, cand.query.k, p, true, false) &&
                mxfp8_gemm_available(cand.key.rows, cand.key.k, p, true, false) &&
                mxfp8_gemm_available(cand.value.rows, cand.value.k, p, true, false) &&
                mxfp8_gemm_available(cand.output.rows, cand.output.k, p, true, true) &&
                (!cand.has_fc1 || mxfp8_gemm_available(cand.fc1.rows, cand.fc1.k, p, true, false)) &&
                mxfp8_gemm_available(cand.fc2.rows, cand.fc2.k, p, true, true)) {
                fblk = &cand;
            }
        }

        norm(prefix + "norm1", x, a);
        if (fblk != nullptr) {
            quantize(a);
            mxfp8(fblk->query, qb, false, q);
            mxfp8(fblk->key, kb, false, k);
            mxfp8(fblk->value, vb, false, v);
        } else {
            linear(prefix + "attention/query", a, q, true);
            linear(prefix + "attention/key", a, k, true);
            linear(prefix + "attention/value", a, v, true);
        }
        Tensor qh = q.view({g.head_dim(), g.heads, p}), kh = k.view({g.head_dim(), g.heads, p}),
               vh       = v.view({g.head_dim(), g.heads, p}),
               attended = b.view({g.head_dim(), g.heads, p});
        Tensor pos(cache.d_positions, DType::I32, {p, 2});
        muse_vision_rope(pos, g.rope_theta, qh, kh, stream);
        if (is_global) {
            bool attn_done = false;
            if (fblk != nullptr && p >= muse_vision_fp8_attn_min_patches() &&
                layout.fp8_codes.has_value() && cache.d_global_cu != nullptr) {
                Tensor global_cu(cache.d_global_cu, DType::I32, {2});
                attn_done = ops::vision_attention_fp8(
                    qh, kh, vh, global_cu, workspace, layout.fp8_codes->bind(storage),
                    attended, stream);
            }
            if (!attn_done) {
                ops::vision_attention(qh, kh, vh, p, attended, stream);
            }
        } else {
            Tensor cu(cache.d_cu, DType::I32, {static_cast<int>(cache.windows.size())});
            ops::vision_attention(qh, kh, vh, cu, workspace, attended, stream);
        }
        if (fblk != nullptr) {
            quantize(b);
            mxfp8(fblk->output, ob, true, x);
        } else {
            linear(prefix + "attention/output", b, a, true);
            ops::residual_add(a, x, stream);
        }
        norm(prefix + "norm2", x, a);
        Tensor ff = layout.ff.bind(storage);
        if (fblk != nullptr) {
            if (fblk->has_fc1) {
                quantize(a);
                mxfp8(fblk->fc1, f1b, false, ff);
            } else {
                linear(prefix + "mlp/fc1", a, ff, true);
            }
            ops::gelu(ff, ops::GeluMode::Exact, stream);
            quantize(ff);
            mxfp8(fblk->fc2, f2b, true, x);
        } else {
            linear(prefix + "mlp/fc1", a, ff, true);
            ops::gelu(ff, ops::GeluMode::Exact, stream);
            linear(prefix + "mlp/fc2", ff, a, true);
            ops::residual_add(a, x, stream);
        }
        if (++state.layer == static_cast<std::size_t>(g.layers)) {
            state.phase = VisionEncodeState::Phase::Projection;
        }
        return false;
    }
    norm("post_norm", x, a);
    Tensor perm(cache.d_sparse_to_merged, DType::I32, {p});
    ops::scatter(a, perm, b, stream);
    Tensor shuffled = layout.shuffled.bind(storage), pa = layout.projected_a.bind(storage),
           pb = layout.projected_b.bind(storage), final = layout.final.bind(storage);
    muse_pixel_shuffle(b, shuffled, stream);
    using ops::detail::mxfp8_gemm_available;
    const bool use_fp8_proj =
        fp8 && fp8->has_projector &&
        mxfp8_gemm_available(fp8->projector[0].rows, fp8->projector[0].k, tokens, false, false) &&
        mxfp8_gemm_available(fp8->projector[1].rows, fp8->projector[1].k, tokens, false, false) &&
        mxfp8_gemm_available(fp8->projector[2].rows, fp8->projector[2].k, tokens, false, false);
    if (use_fp8_proj) {
        quantize(shuffled);
        mxfp8(fp8->projector[0], nullptr, false, pa);
        ops::gelu(pa, ops::GeluMode::Exact, stream);
        quantize(pa);
        mxfp8(fp8->projector[1], nullptr, false, pb);
        ops::gelu(pb, ops::GeluMode::Exact, stream);
        quantize(pb);
        mxfp8(fp8->projector[2], nullptr, false, final);
    } else {
        linear("projector/0", shuffled, pa);
        ops::gelu(pa, ops::GeluMode::Exact, stream);
        linear("projector/1", pa, pb);
        ops::gelu(pb, ops::GeluMode::Exact, stream);
        linear("projector/2", pb, final);
    }
    ops::rmsnorm_unweighted(final, 1.e-5F, output, stream);
    if (probe) { probe("vision.projected", output, -1, stream); }
    state.phase = VisionEncodeState::Phase::Complete;
    return true;
}
} // namespace sinfer::family
