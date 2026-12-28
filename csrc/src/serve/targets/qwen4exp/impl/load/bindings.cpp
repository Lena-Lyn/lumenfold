#include "targets/qwen4exp/impl/load/bindings.h"
#include "api/ops/linear.h"
#include "ops/hyper_connection/hc_fp8_mix.h"
#include "ops/linear/fp8/w8_to_fp8_inplace.h"
#include "ops/linear/ggml/ggml_dispatch.h"

#include "artifact/reader.h"
#include "artifact/linear_storage.h"
#include "artifact/typed_binding.h"
#include "family/impl/load/routed_nvfp4.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "core/device.h"
#include <cctype>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <span>
#include <unordered_map>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::targets::qwen4exp::detail {
namespace {

using artifact::NumericFormat;
using artifact::TensorPlacement;


// Placement of the layer being bound: Device for the layers this program runs, ValidateOnly
// for the layers of other pipeline stages (validated, never uploaded).
thread_local TensorPlacement g_layer_placement = TensorPlacement::Device;

artifact::ObjectHandle device(artifact::Binder& binder, const std::string& name,
                              NumericFormat format, std::initializer_list<std::uint64_t> shape) {
    return artifact::bind_tensor(binder, name, format, shape, g_layer_placement);
}

artifact::LinearBinding linear(artifact::Binder& binder, const std::string& name,
                               std::int32_t rows, std::int32_t columns) {
    return artifact::bind_linear(binder, name, rows, columns, g_layer_placement);
}

// As `host`, but marks the object for W8→Q4G32AM requantisation at bank load.
artifact::ObjectHandle host_q4(artifact::Binder& binder, HostBankPlan& bank,
                               const std::string& name, NumericFormat format,
                               std::initializer_list<std::uint64_t> shape) {
    const artifact::ObjectHandle handle =
        artifact::bind_tensor(binder, name, format, shape, TensorPlacement::ValidateOnly);
    const artifact::RowSplitGeometry geometry = artifact::row_split_geometry(
        format, std::span<const std::uint64_t>(shape.begin(), shape.size()));
    HostObjectPlan plan = family::host_plan(binder, handle, name);
    plan.q4_rows            = static_cast<std::int64_t>(*shape.begin());
    plan.q4_k               = static_cast<std::int32_t>(*(shape.begin() + 1));
    plan.q4_w8_scale_offset = geometry.scale_plane_offset;
    bank.objects.push_back(std::move(plan));
    return handle;
}


// Validates the object and records its mapping for the pinned host bank.
artifact::ObjectHandle host(artifact::Binder& binder, HostBankPlan& bank, const std::string& name,
                            NumericFormat format, std::initializer_list<std::uint64_t> shape) {
    const artifact::ObjectHandle handle =
        artifact::bind_tensor(binder, name, format, shape, TensorPlacement::ValidateOnly);
    bank.objects.push_back(host_plan(binder, handle, name));
    return handle;
}

HyperConnectionPlan bind_hc(const family::TextGeometry& g, artifact::Binder& binder, const std::string& prefix,
                            bool with_inject) {
    HyperConnectionPlan plan;
    plan.norm = device(binder, prefix + "norm", NumericFormat::FP32, {g.residual});
    // The low-rank projections are BF16 in a GGUF-made artifact and W8 in one converted from
    // the NVFP4 release; the mixer runs either.
    const auto projection = [&](const std::string& name, std::uint64_t rows, std::uint64_t columns) {
        artifact::LinearBinding binding =
            linear(binder, name, static_cast<std::int32_t>(rows), static_cast<std::int32_t>(columns));
        if (binding.format != NumericFormat::BF16 && binding.format != NumericFormat::W8G32_F16S) {
            throw artifact::ArtifactError(name + " must be BF16 or W8G32_F16S");
        }
        return binding;
    };
    plan.down = projection(prefix + "down", g.hc_low_rank, g.residual);
    plan.up   = projection(prefix + "up", g.residual, g.hc_low_rank);
    if (with_inject) {
        plan.inject = device(binder, prefix + "inject", NumericFormat::BF16, {g.hc_streams, g.residual});
    }
    return plan;
}

/// One full-attention block's weights. The MTP draft head binds the same set: its block is
/// structurally a trunk block, so it reads the same objects under its own prefix.
void bind_full_attention(const family::TextGeometry& g, artifact::Binder& binder, const std::string& prefix,
                         FullAttentionPlan& out) {
    out.query_key_gate_value =
        linear(binder, prefix + "query_key_gate_value", (2 * g.query_size() + 2 * g.kv_size()), g.hidden);
    out.query_norm = device(binder, prefix + "query_norm", NumericFormat::BF16,
                            {g.head_dim});
    out.key_norm   = device(binder, prefix + "key_norm", NumericFormat::BF16,
                            {g.head_dim});
    out.output     = linear(binder, prefix + "output", g.hidden, g.query_size());
    // QSA indexer (design/INFERENCE.md, phase 4): resident on the layers this program runs;
    // the selection only engages past `dense_exact_context`.
    out.indexer.query =
        device(binder, prefix + "indexer/query", NumericFormat::BF16,
               {static_cast<std::uint64_t>(g.indexer_heads) * g.indexer_head_dim,
                g.hidden});
    out.indexer.key = device(binder, prefix + "indexer/key", NumericFormat::BF16,
                             {g.indexer_head_dim, g.hidden});
    out.indexer.query_norm = device(binder, prefix + "indexer/query_norm", NumericFormat::BF16,
                                    {g.indexer_head_dim});
    out.indexer.key_norm   = device(binder, prefix + "indexer/key_norm", NumericFormat::BF16,
                                    {g.indexer_head_dim});
}

MoePlan bind_moe(const family::TextGeometry& g, artifact::Binder& binder, HostBankPlan& bank, const std::string& prefix,
                 family::BankPlanes planes, bool ggml_artifact) {
    // What the bank presents for each routed half. A converted artifact already stores W8
    // row-split planes, and only an explicit `Q4` asks the bank to requantise them. A
    // GGUF-native one names the file's blocks, and the bank either keeps them as they lie (the
    // gather decodes each group on its way into the pool) or turns them into planes on the way
    // into pinned memory -- which planes is per object under `Auto`, so a half stored 4-bit
    // affine becomes Q4G32AM by an exact repack and a wider one becomes W8.
    NumericFormat gate_up_format          = NumericFormat::W8G32_F16S;
    NumericFormat down_format             = NumericFormat::W8G32_F16S;
    family::BankPlanes gate_up_planes     = family::BankPlanes::Native;
    family::BankPlanes down_planes        = family::BankPlanes::Native;
    bool gate_up_nvfp4_offloaded          = false;
    bool down_nvfp4_offloaded             = false;
    const auto routed = [&](const std::string& name, std::initializer_list<std::uint64_t> shape,
                            NumericFormat& format, family::BankPlanes& half,
                            bool& nvfp4_offloaded) {
        const auto rows    = static_cast<std::int32_t>(*shape.begin());
        const auto columns = static_cast<std::int32_t>(*(shape.begin() + 1));
        const auto* stored = std::get_if<artifact::TensorDescriptor>(binder.reader().find(name));
        if (stored != nullptr && stored->format == NumericFormat::NVFP4) {
            if (binder.offloads(name) && g_layer_placement == TensorPlacement::Device) {
                // Offload NVFP4 routed experts to pinned host W8/Q4 planes via the family row
                // decoder (`host_decode.cpp`): undo gate/up half swap and apply per-expert
                // second-level weight scales while filling the bank.
                nvfp4_offloaded = true;
                const artifact::ObjectHandle handle =
                    host(binder, bank, name, NumericFormat::NVFP4, shape);
                HostObjectPlan& object_plan = bank.objects.back();
                const bool is_gate_up = name.ends_with("routed_gate_up");
                object_plan.swap_half_rows =
                    is_gate_up ? static_cast<std::int32_t>(g.intermediate) : 0;
                object_plan.scale_rows =
                    static_cast<std::int32_t>(is_gate_up ? g.intermediate : g.hidden);
                const auto* scale_desc = binder.reader().find(name + "_scale");
                if (scale_desc == nullptr) {
                    throw artifact::ArtifactError(name + "_scale is missing");
                }
                const auto scale_bytes = binder.reader().payload(*scale_desc).data;
                const std::size_t expected_floats =
                    static_cast<std::size_t>(is_gate_up ? 2 * g.experts : g.experts);
                if (scale_bytes.size() != expected_floats * sizeof(float)) {
                    throw artifact::ArtifactError(name + "_scale size mismatch");
                }
                object_plan.row_scales.resize(expected_floats);
                std::memcpy(object_plan.row_scales.data(), scale_bytes.data(), scale_bytes.size());
                const family::BankPlanes chosen =
                    family::bank_as_planes(object_plan, rows, columns, QType::NVFP4, planes);
                half   = chosen;
                format = NumericFormat::W8G32_F16S;
                return handle;
            }
            format = NumericFormat::NVFP4;
            const artifact::ObjectHandle handle =
                artifact::bind_tensor(binder, name, NumericFormat::NVFP4, shape, g_layer_placement);
            family::require_identity_divisor(binder, handle, name, rows, columns);
            return handle;
        }
        if (!binder.offloads(name) || g_layer_placement == TensorPlacement::ValidateOnly) {
            const auto binding = artifact::bind_linear(binder, name, rows, columns, g_layer_placement);
            format = binding.format;
            return binding.object;
        }
        if (planes == family::BankPlanes::Q4 && !ggml_artifact) {
            // The requantiser reads W8 planes, which is what a converted artifact stores.
            half = family::BankPlanes::Q4;
            return host_q4(binder, bank, name, NumericFormat::W8G32_F16S, shape);
        }
        const artifact::LinearBinding binding = host_linear(binder, bank, name, rows, columns);
        format = binding.format;
        const family::BankPlanes chosen = family::bank_as_planes(
            bank.objects.back(), rows, columns, artifact::qtype_for(binding.format), planes);
        if (chosen != family::BankPlanes::Native) {
            half   = chosen;
            format = NumericFormat::W8G32_F16S; // what the bank presents to the runtime
        }
        return binding.object;
    };
    MoePlan plan{
        .router_shared_gate = device(binder, prefix + "router_shared_gate", NumericFormat::BF16,
                                     {g.experts + 1, g.hidden}),
        .routed_gate_up = routed(prefix + "routed_gate_up", {g.experts * 2 * g.intermediate, g.hidden},
                                 gate_up_format, gate_up_planes, gate_up_nvfp4_offloaded),
        .routed_down    = routed(prefix + "routed_down", {g.experts * g.hidden, g.intermediate},
                                 down_format, down_planes, down_nvfp4_offloaded),
        .routed_gate_up_format = gate_up_format,
        .routed_down_format    = down_format,
        .routed_gate_up_planes = gate_up_planes,
        .routed_down_planes    = down_planes,
        .shared_gate_up = linear(binder, prefix + "shared_gate_up", 2 * static_cast<std::uint64_t>(g.shared_intermediate), static_cast<std::uint64_t>(g.hidden)),
        .shared_down =
            linear(binder, prefix + "shared_down", static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(g.shared_intermediate)),
    };
    // NVFP4 carries its second level per expert per projection; the gate/up block stacks up and
    // gate, so it has two entries per expert and down one.
    if (plan.routed_gate_up_format == NumericFormat::NVFP4) {
        plan.routed_gate_up_scale =
            device(binder, prefix + "routed_gate_up_scale", NumericFormat::FP32, {2 * g.experts});
        plan.routed_gate_up_act_scale =
            device(binder, prefix + "routed_gate_up_act_scale", NumericFormat::FP32, {g.experts});
        plan.routed_gate_up_alpha =
            device(binder, prefix + "routed_gate_up_alpha", NumericFormat::FP32, {g.experts});
    } else if (gate_up_nvfp4_offloaded) {
        (void)artifact::bind_tensor(binder, prefix + "routed_gate_up_scale", NumericFormat::FP32,
                                    {2 * g.experts}, TensorPlacement::ValidateOnly);
        (void)artifact::bind_tensor(binder, prefix + "routed_gate_up_act_scale", NumericFormat::FP32,
                                    {g.experts}, TensorPlacement::ValidateOnly);
        (void)artifact::bind_tensor(binder, prefix + "routed_gate_up_alpha", NumericFormat::FP32,
                                    {g.experts}, TensorPlacement::ValidateOnly);
    }
    if (plan.routed_down_format == NumericFormat::NVFP4) {
        plan.routed_down_scale =
            device(binder, prefix + "routed_down_scale", NumericFormat::FP32, {g.experts});
        plan.routed_down_act_scale =
            device(binder, prefix + "routed_down_act_scale", NumericFormat::FP32, {g.experts});
        plan.routed_down_alpha =
            device(binder, prefix + "routed_down_alpha", NumericFormat::FP32, {g.experts});
    } else if (down_nvfp4_offloaded) {
        (void)artifact::bind_tensor(binder, prefix + "routed_down_scale", NumericFormat::FP32,
                                    {g.experts}, TensorPlacement::ValidateOnly);
        (void)artifact::bind_tensor(binder, prefix + "routed_down_act_scale", NumericFormat::FP32,
                                    {g.experts}, TensorPlacement::ValidateOnly);
        (void)artifact::bind_tensor(binder, prefix + "routed_down_alpha", NumericFormat::FP32,
                                    {g.experts}, TensorPlacement::ValidateOnly);
    }
    return plan;
}

template <class T>
void read_i32_array(artifact::Binder& binder, artifact::ObjectHandle handle, std::vector<T>& out) {
    const auto bytes = binder.payload(handle).data;
    if (bytes.size() < out.size() * sizeof(std::int32_t)) {
        throw artifact::ArtifactError("PLE hash constant object is too short");
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::int32_t value = 0;
        std::memcpy(&value, bytes.data() + i * sizeof(std::int32_t), sizeof(value));
        out[i] = static_cast<T>(value);
    }
}

// IQ4_NL rows are head_dim/32*18 bytes. An FP8 table is larger: the E4M3 code plane plus one
// repeated copy of the scalar per row. The two sizes cannot meet, so the byte count says which
// artifact this is.
struct PleTableLayout {
    bool fp8                 = false;
    std::uint64_t bytes      = 0;
    std::uint64_t scale_offset = 0;
    int scale_word           = 0;
    std::int32_t row_bytes   = 0;
};

PleTableLayout ple_table_layout(const family::TextGeometry& g, bool fp8) {
    PleTableLayout out;
    out.fp8 = fp8;
    if (!fp8) {
        out.row_bytes = g.ple_table_row_bytes();
        out.bytes     = static_cast<std::uint64_t>(g.ple_table_rows) *
                        static_cast<std::uint64_t>(out.row_bytes);
        return out;
    }
    const std::uint64_t shape[2] = {static_cast<std::uint64_t>(g.ple_table_rows),
                                    static_cast<std::uint64_t>(g.ple_head_dim)};
    out.row_bytes = g.ple_head_dim;
    if (g.ple_head_dim % 128 == 0) {
        const auto geo = artifact::row_scale_f32_geometry(NumericFormat::FP8_E4M3FN_ROW_F32S, shape);
        out.bytes        = geo.encoded_bytes;
        out.scale_offset = geo.scale_plane_offset;
        out.scale_word   = 4;
    } else {
        const auto geo = artifact::row_scale_geometry(NumericFormat::FP8_E4M3FN_ROW_BF16S, shape);
        out.bytes        = geo.encoded_bytes;
        out.scale_offset = geo.scale_plane_offset;
        out.scale_word   = 2;
    }
    return out;
}

float ple_scale_word(const std::byte* word, int scale_word) {
    if (scale_word == 4) {
        float value = 0.0f;
        std::memcpy(&value, word, sizeof(value));
        return value;
    }
    std::uint16_t bits = 0;
    std::memcpy(&bits, word, sizeof(bits));
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

float read_ple_scale(const std::byte* bytes, std::size_t bytes_n, const PleTableLayout& layout,
                     std::int64_t rows) {
    if (layout.scale_word != 2 && layout.scale_word != 4) {
        throw artifact::ArtifactError("PLE FP8 scale word has an unexpected width");
    }
    const auto plane = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(layout.scale_word);
    if (rows <= 0 || layout.scale_offset > bytes_n ||
        bytes_n - layout.scale_offset < plane) {
        throw artifact::ArtifactError("PLE FP8 scale plane is missing");
    }
    const auto* first = bytes + layout.scale_offset;
    const auto word   = static_cast<std::size_t>(layout.scale_word);
    for (std::uint64_t row = 1; row < static_cast<std::uint64_t>(rows); ++row) {
        if (std::memcmp(first, first + row * word, word) != 0) {
            throw artifact::ArtifactError("PLE FP8 table must carry one scalar, repeated on every row");
        }
    }
    const float scale = ple_scale_word(first, layout.scale_word);
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
        throw artifact::ArtifactError("PLE FP8 scale must be finite and positive");
    }
    return scale;
}

ops::HyperConnectionWeights load_hc(const family::TextGeometry& g, const artifact::MaterializedArtifact& backing,
                                    const HyperConnectionPlan& plan, bool with_inject) {
    ops::HyperConnectionWeights out;
    out.norm = artifact::materialized_tensor(backing, plan.norm, NumericFormat::FP32,
                                             {static_cast<std::int32_t>(g.residual)});
    out.down = artifact::materialized_linear(backing, plan.down, static_cast<std::int32_t>(g.hc_low_rank),
                                             static_cast<std::int32_t>(g.residual));
    out.up   = artifact::materialized_linear(backing, plan.up, static_cast<std::int32_t>(g.residual),
                                             static_cast<std::int32_t>(g.hc_low_rank));
    if (with_inject) {
        out.inject = artifact::materialized_weight(backing, plan.inject, NumericFormat::BF16,
                                                   static_cast<std::int32_t>(g.hc_streams),
                                                   static_cast<std::int32_t>(g.residual));
    }
    return out;
}


SparseMoePayload load_moe(const family::TextGeometry& g, const artifact::MaterializedArtifact& backing, const HostBank& bank,
                          const MoePlan& plan, ops::HyperConnectionWeights mix) {
    SparseMoePayload out;
    out.geometry = g;
    out.gate_up_planes        = plan.routed_gate_up_planes;
    out.down_planes           = plan.routed_down_planes;
    out.op.router_shared_gate = artifact::materialized_weight(
        backing, plan.router_shared_gate, NumericFormat::BF16,
        static_cast<std::int32_t>(g.experts + 1), static_cast<std::int32_t>(g.hidden));
    // Each half as the bank made it. A Q4G32AM object carries its own plane layout, so its
    // Weight holds only the mapped base pointer and shape metadata (the slot cache is then
    // mandatory: no kernel ever reads it as W8 planes -- expert_slot_weights swaps in the
    // pool's). Blocks the bank kept are read by the gather's codec; W8 planes are the pool's
    // own layout, copied straight through.
    const auto routed = [&](artifact::ObjectHandle handle, family::BankPlanes planes,
                            NumericFormat format, std::int32_t rows, std::int32_t columns) {
        if (format == NumericFormat::NVFP4) {
            return family::routed_nvfp4_weight(backing, handle, rows, columns);
        }
        if (bank.find(handle) == nullptr) {
            return artifact::materialized_weight(backing, handle, format, rows, columns);
        }
        const HostObject& object = bank.object(handle);
        if (family::bank_planes_are_affine(planes)) {
            return family::host_affine_weight(planes, object, rows, columns);
        }
        if (format != NumericFormat::W8G32_F16S) {
            return host_ggml_weight(object, format, rows, columns);
        }
        return host_w8_weight(object, rows, columns);
    };
    out.op.routed_gate_up = routed(plan.routed_gate_up, plan.routed_gate_up_planes,
                                   plan.routed_gate_up_format,
                                   static_cast<std::int32_t>(g.experts * 2 * g.intermediate),
                                   static_cast<std::int32_t>(g.hidden));
    out.op.routed_down    = routed(plan.routed_down, plan.routed_down_planes,
                                   plan.routed_down_format,
                                   static_cast<std::int32_t>(g.experts * g.hidden),
                                   static_cast<std::int32_t>(g.intermediate));
    out.op.shared_gate_up = artifact::materialized_linear(backing, plan.shared_gate_up, 2 * g.shared_intermediate,
        g.hidden);
    out.op.shared_down = artifact::materialized_linear(backing, plan.shared_down,
                                                       g.hidden, g.shared_intermediate);
    out.op.experts_per_token = g.experts_per_token;
    const auto scales = [&](const std::optional<artifact::ObjectHandle>& handle, std::int32_t count) {
        return handle.has_value()
                   ? static_cast<const float*>(
                         artifact::materialized_tensor(backing, *handle, NumericFormat::FP32, {count}).data)
                   : nullptr;
    };
    const auto experts = static_cast<std::int32_t>(g.experts);
    out.op.routed_gate_up_scale     = scales(plan.routed_gate_up_scale, 2 * experts);
    out.op.routed_gate_up_act_scale = scales(plan.routed_gate_up_act_scale, experts);
    out.op.routed_gate_up_alpha     = scales(plan.routed_gate_up_alpha, experts);
    out.op.routed_down_scale        = scales(plan.routed_down_scale, experts);
    out.op.routed_down_act_scale    = scales(plan.routed_down_act_scale, experts);
    out.op.routed_down_alpha        = scales(plan.routed_down_alpha, experts);
    out.mix                  = std::move(mix);
    if (const auto* object = bank.find(plan.routed_gate_up)) {
        out.host_gate_up = static_cast<const std::byte*>(object->host);
        out.host_down = static_cast<const std::byte*>(bank.object(plan.routed_down).host);
    }
    return out;
}

// The shortlist's ids must be distinct tokens of the tokenizer: the proposal maps a row's
// argmax back through them.
void validate_draft_ids(const artifact::Binder& binder, artifact::ObjectHandle handle,
                        const family::TextGeometry& g) {
    const auto bytes = binder.payload(handle).data;
    std::vector<bool> seen(static_cast<std::size_t>(g.token_domain), false);
    for (std::size_t i = 0; i < static_cast<std::size_t>(g.draft_vocab); ++i) {
        std::uint32_t id = 0;
        std::memcpy(&id, bytes.data() + i * sizeof(std::uint32_t), sizeof(id));
        if (id >= seen.size() || seen[id]) {
            throw artifact::ArtifactError("invalid draft-head token ids");
        }
        seen[id] = true;
    }
}

} // namespace

family::TextGeometry resolved_geometry(const artifact::Reader& reader) {
    auto geometry = family::TextGeometry::resolved_qwen4exp(reader.geometry(), reader.layer_types());
    if (geometry.layers == 40 && geometry.hidden == 2048 && geometry.experts == 256 &&
        geometry.max_context == 262144 && std::abs(geometry.rope_theta - 10000000.0F) <= 1.0F &&
        geometry.rope_yarn_factor == 0.0F) {
        // Qwen4-35B-A3B is natively trained to 1M context (rope_type = "default"); early
        // .sinfer conversions inherited Flash-Next's 262,144 max_context ceiling, which caused
        // automatic KV pool sizing to apply a bogus auto-YaRN stretch.
        geometry.max_context = 1048576;
    }
    if (!reader.dflash_geometry().empty()) {
        geometry.dflash = family::DFlashGeometry::resolved(
            reader.dflash_geometry(), reader.dflash_target_layers(),
            geometry.hidden, geometry.layers, geometry.output_rows);
    }
    artifact::resolve_linear_storage(reader, geometry);
    return geometry;
}


float read_f32_scalar(std::span<const std::byte> bytes, const char* what) {
    if (bytes.size() != sizeof(float)) {
        throw artifact::ArtifactError(std::string(what) + ": expected 4-byte FP32 scalar");
    }
    float v = 0.0F;
    std::memcpy(&v, bytes.data(), sizeof(v));
    if (!std::isfinite(v) || v < 0.0F) {
        throw artifact::ArtifactError(std::string(what) + ": expected finite non-negative float");
    }
    return v;
}

bool parse_env_layer_range(int num_layers, int& out_lo, int& out_hi) {
    const char* raw = std::getenv("LUMENFOLD_ABLATION_LAYER_RANGE");
    if (raw == nullptr || raw[0] == '\0') { return false; }
    int lo = -1, hi = -1;
    if (std::sscanf(raw, "%d-%d", &lo, &hi) != 2 || lo < 0 || hi < lo || hi >= num_layers) {
        throw std::invalid_argument(std::string("invalid LUMENFOLD_ABLATION_LAYER_RANGE: ") + raw);
    }
    out_lo = lo;
    out_hi = hi;
    return true;
}

struct JsonCursor {
    const std::string& s;
    std::size_t pos = 0;

    void ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) { ++pos; }
    }
    char peek() { ws(); return pos < s.size() ? s[pos] : '\0'; }
    void expect(char ch) {
        ws();
        if (pos >= s.size() || s[pos] != ch) {
            throw std::runtime_error("safetensors header parse error");
        }
        ++pos;
    }
    std::string parse_str() {
        expect('"');
        std::string out;
        while (pos < s.size()) {
            const char c = s[pos++];
            if (c == '"') { return out; }
            if (c == '\\' && pos < s.size()) {
                const char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') { out.push_back(e); }
                else if (e == 'n') { out.push_back('\n'); }
                else if (e == 't') { out.push_back('\t'); }
                else if (e == 'r') { out.push_back('\r'); }
                else { out.push_back(e); }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string in safetensors header");
    }
    std::int64_t parse_i64() {
        ws();
        std::size_t start = pos;
        if (pos < s.size() && s[pos] == '-') { ++pos; }
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) { ++pos; }
        return std::stoll(s.substr(start, pos - start));
    }
    void skip_value() {
        const char c = peek();
        if (c == '"') { (void)parse_str(); }
        else if (c == '{') {
            expect('{');
            if (peek() != '}') {
                for (;;) {
                    (void)parse_str();
                    expect(':');
                    skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect('}');
        } else if (c == '[') {
            expect('[');
            if (peek() != ']') {
                for (;;) {
                    skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect(']');
        } else {
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
                   !std::isspace(static_cast<unsigned char>(s[pos]))) {
                ++pos;
            }
        }
    }
};

struct SafeTensorMeta {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

std::unordered_map<std::string, SafeTensorMeta> parse_st_header(const std::string& header) {
    JsonCursor c{header};
    std::unordered_map<std::string, SafeTensorMeta> out;
    c.expect('{');
    if (c.peek() == '}') { c.expect('}'); return out; }
    for (;;) {
        std::string key = c.parse_str();
        c.expect(':');
        if (key == "__metadata__") {
            c.skip_value();
        } else {
            SafeTensorMeta meta;
            c.expect('{');
            if (c.peek() != '}') {
                for (;;) {
                    const std::string field = c.parse_str();
                    c.expect(':');
                    if (field == "dtype") {
                        meta.dtype = c.parse_str();
                    } else if (field == "shape") {
                        c.expect('[');
                        if (c.peek() != ']') {
                            for (;;) {
                                meta.shape.push_back(c.parse_i64());
                                if (c.peek() == ',') { c.expect(','); continue; }
                                break;
                            }
                        }
                        c.expect(']');
                    } else if (field == "data_offsets") {
                        c.expect('[');
                        meta.begin = static_cast<std::uint64_t>(c.parse_i64());
                        c.expect(',');
                        meta.end = static_cast<std::uint64_t>(c.parse_i64());
                        c.expect(']');
                    } else {
                        c.skip_value();
                    }
                    if (c.peek() == ',') { c.expect(','); continue; }
                    break;
                }
            }
            c.expect('}');
            out.emplace(std::move(key), std::move(meta));
        }
        if (c.peek() == ',') { c.expect(','); continue; }
        c.expect('}');
        break;
    }
    return out;
}

void skip_gguf_value(std::ifstream& f, std::uint32_t vtype) {
    auto read_u64 = [&]() {
        std::uint64_t v = 0;
        f.read(reinterpret_cast<char*>(&v), 8);
        return v;
    };
    switch (vtype) {
    case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
    case 2: case 3: f.seekg(2, std::ios::cur); break;
    case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
    case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
    case 8: {
        const std::uint64_t n = read_u64();
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        break;
    }
    case 9: {
        std::uint32_t etype = 0;
        std::uint64_t count = 0;
        f.read(reinterpret_cast<char*>(&etype), 4);
        f.read(reinterpret_cast<char*>(&count), 8);
        for (std::uint64_t i = 0; i < count; ++i) { skip_gguf_value(f, etype); }
        break;
    }
    default:
        throw std::runtime_error("unsupported GGUF metadata type in --ablation-file");
    }
}

void upload_normalized_ablation(std::vector<float>& vec, float strength, std::int32_t hidden,
                                SparseMoePayload& dst,
                                std::vector<std::shared_ptr<void>>& owned) {
    double sq = 0.0;
    for (float x : vec) {
        if (!std::isfinite(x)) {
            throw std::invalid_argument("ablation vector contains non-finite value");
        }
        sq += static_cast<double>(x) * static_cast<double>(x);
    }
    const double norm = std::sqrt(sq);
    if (!(norm > 1e-6 && std::isfinite(norm))) {
        throw std::invalid_argument("ablation vector has degenerate norm");
    }
    const float inv_norm = static_cast<float>(1.0 / norm);
    for (float& x : vec) { x *= inv_norm; }
    if (!std::isfinite(strength) || strength < 0.0F) {
        throw std::invalid_argument("ablation strength must be finite and non-negative");
    }
    if (strength == 0.0F) { return; }
    const std::size_t bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    void* dev = nullptr;
    CUDA_CHECK(cudaMalloc(&dev, bytes));
    owned.emplace_back(dev, [](void* p) { if (p) { (void)cudaFree(p); } });
    CUDA_CHECK(cudaMemcpy(dev, vec.data(), bytes, cudaMemcpyHostToDevice));
    dst.ablation_vector   = Tensor(dev, DType::FP32, {hidden});
    dst.ablation_strength = strength;
}

void load_ablation_override_file(const std::string& path, const BindingPlan& plan,
                                 RuntimeModelView& runtime,
                                 std::vector<std::shared_ptr<void>>& owned) {
    const auto& g = plan.geometry;
    const std::int32_t hidden = static_cast<std::int32_t>(g.hidden);
    const std::size_t vec_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    int range_lo = 0, range_hi = static_cast<int>(g.layers) - 1;
    const bool has_range = parse_env_layer_range(static_cast<int>(g.layers), range_lo, range_hi);

    // Build trunk-layer -> SparseMoePayload* lookup respecting resident layers.
    std::vector<SparseMoePayload*> slots(static_cast<std::size_t>(g.layers), nullptr);
    std::size_t fi = 0, gi = 0;
    for (std::size_t layer = 0; layer < static_cast<std::size_t>(g.layers); ++layer) {
        const TextLayerPlan& src = plan.text_layers[layer];
        if (!src.resident) {
            if (src.is_full_attention) { ++fi; } else { ++gi; }
            continue;
        }
        slots[layer] = src.is_full_attention ? &runtime.full_layers.at(fi++).post_mixer
                                             : &runtime.gdn_layers.at(gi++).post_mixer;
    }

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { throw std::runtime_error("failed to open --ablation-file: " + path); }
    const auto file_size = static_cast<std::uint64_t>(f.tellg());
    if (file_size < 8) { throw std::runtime_error("--ablation-file truncated: " + path); }
    f.seekg(0, std::ios::beg);
    char magic[4] = {};
    f.read(magic, 4);
    std::size_t loaded = 0;
    if (std::memcmp(magic, "GGUF", 4) == 0) {
        std::uint32_t version = 0;
        std::uint64_t n_tensors = 0, n_kv = 0;
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&n_tensors), 8);
        f.read(reinterpret_cast<char*>(&n_kv), 8);
        if (!f || (version != 2 && version != 3)) {
            throw std::runtime_error("--ablation-file unsupported GGUF version: " + path);
        }
        auto read_gguf_str = [&]() {
            std::uint64_t len = 0;
            f.read(reinterpret_cast<char*>(&len), 8);
            if (!f || len > (1ULL << 20)) {
                throw std::runtime_error("--ablation-file invalid GGUF string");
            }
            std::string s(len, '\0');
            f.read(s.data(), static_cast<std::streamsize>(len));
            return s;
        };
        std::uint64_t alignment = 32;
        for (std::uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_gguf_str();
            std::uint32_t vtype = 0;
            f.read(reinterpret_cast<char*>(&vtype), 4);
            if (key == "general.alignment" && vtype == 4) {
                std::uint32_t a = 32;
                f.read(reinterpret_cast<char*>(&a), 4);
                alignment = a;
            } else {
                skip_gguf_value(f, vtype);
            }
        }
        struct GgufInfo { int layer; std::uint64_t offset; };
        std::vector<GgufInfo> infos;
        for (std::uint64_t i = 0; i < n_tensors; ++i) {
            const std::string name = read_gguf_str();
            std::uint32_t ndims = 0;
            f.read(reinterpret_cast<char*>(&ndims), 4);
            std::vector<std::uint64_t> dims(ndims);
            for (std::uint32_t d = 0; d < ndims; ++d) {
                f.read(reinterpret_cast<char*>(&dims[d]), 8);
            }
            std::uint32_t ttype = 0;
            std::uint64_t offset = 0;
            f.read(reinterpret_cast<char*>(&ttype), 4);
            f.read(reinterpret_cast<char*>(&offset), 8);
            if (name.starts_with("direction.")) {
                const int layer = std::stoi(name.substr(10));
                if (ttype != 0 || dims.size() != 1 || dims[0] != static_cast<std::uint64_t>(hidden)) {
                    throw std::invalid_argument("--ablation-file " + name + " must be F32 [hidden]");
                }
                infos.push_back({layer, offset});
            }
        }
        const std::uint64_t pos = static_cast<std::uint64_t>(f.tellg());
        const std::uint64_t data_base = ((pos + alignment - 1) / alignment) * alignment;
        std::vector<float> buf(static_cast<std::size_t>(hidden));
        for (const auto& info : infos) {
            if (info.layer < range_lo || info.layer > range_hi) { continue; }
            if (info.layer < 0 || info.layer >= static_cast<int>(g.layers) || !slots[info.layer]) { continue; }
            if (data_base + info.offset + vec_bytes > file_size) {
                throw std::runtime_error("--ablation-file GGUF tensor out of bounds");
            }
            f.seekg(static_cast<std::streamoff>(data_base + info.offset), std::ios::beg);
            f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(vec_bytes));
            if (!f) { throw std::runtime_error("--ablation-file failed reading GGUF direction"); }
            upload_normalized_ablation(buf, plan.ablation_scale, hidden, *slots[info.layer], owned);
            if (slots[info.layer]->ablation_vector.data != nullptr) { ++loaded; }
        }
    } else {
        f.seekg(0, std::ios::beg);
        std::uint64_t header_len = 0;
        f.read(reinterpret_cast<char*>(&header_len), 8);
        if (!f || header_len == 0 || header_len > (64ULL << 20) || 8 + header_len > file_size) {
            throw std::runtime_error("--ablation-file invalid safetensors header: " + path);
        }
        std::string header(header_len, '\0');
        f.read(header.data(), static_cast<std::streamsize>(header_len));
        const std::uint64_t data_base = 8 + header_len;
        const auto entries = parse_st_header(header);
        const auto read_bytes = [&](const SafeTensorMeta& e, std::size_t expected, const std::string& name) {
            if (e.dtype != "F32" || e.end < e.begin || e.end - e.begin != expected ||
                data_base + e.end > file_size) {
                throw std::invalid_argument("--ablation-file invalid F32 tensor: " + name);
            }
            std::vector<std::byte> out(expected);
            f.seekg(static_cast<std::streamoff>(data_base + e.begin), std::ios::beg);
            f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected));
            if (!f) { throw std::runtime_error("--ablation-file failed reading: " + name); }
            return out;
        };
        for (int layer = range_lo; layer <= range_hi; ++layer) {
            if (!slots[layer]) { continue; }
            const std::string ls = std::to_string(layer);
            const std::pair<std::string, std::string> cands[3] = {
                {"ablation/layers/" + ls + "/mlp/vector", "ablation/layers/" + ls + "/mlp/strength"},
                {"layers." + ls + ".mlp.ablation_vector", "layers." + ls + ".mlp.ablation_strength"},
                {"V.layers." + ls + ".mlp.V", "V.layers." + ls + ".mlp.s"},
            };
            for (const auto& [vk, sk] : cands) {
                const auto vit = entries.find(vk);
                if (vit == entries.end()) { continue; }
                const auto vraw = read_bytes(vit->second, vec_bytes, vk);
                std::vector<float> vec(static_cast<std::size_t>(hidden));
                std::memcpy(vec.data(), vraw.data(), vec_bytes);
                float strength = 1.0F;
                if (const auto sit = entries.find(sk); sit != entries.end()) {
                    const auto sraw = read_bytes(sit->second, sizeof(float), sk);
                    strength = read_f32_scalar(sraw, sk.c_str());
                }
                strength *= plan.ablation_scale;
                upload_normalized_ablation(vec, strength, hidden, *slots[layer], owned);
                if (slots[layer]->ablation_vector.data != nullptr) { ++loaded; }
                break;
            }
        }
    }
    if (loaded == 0) {
        throw std::invalid_argument("--ablation-file contained no matching vectors: " + path);
    }
    std::fprintf(stderr,
                 "[qwen4exp] directional ablation: %zu layers active (scale=%.4g, range=%s, source=%s)\n",
                 loaded, static_cast<double>(plan.ablation_scale),
                 has_range ? std::getenv("LUMENFOLD_ABLATION_LAYER_RANGE") : "all", path.c_str());
}

ArtifactLoadPlan bind_artifact(artifact::Binder& binder, family::StartupFeatures features,
                               int stage_first, int stage_last, family::BankPlanes bank_planes,
                               LoadProgress progress,
                               const std::string& ablation_file,
                               float ablation_scale,
                               bool no_ablation) {
    const bool staged = stage_last > 0;
    ArtifactLoadPlan load_plan;
    BindingPlan& out    = load_plan.bindings;
    out.ablation_file   = ablation_file;
    out.ablation_scale  = ablation_scale;
    out.no_ablation     = no_ablation;
    out.host_bank.progress = std::move(progress);
    const bool load_bundled_ablation = !out.no_ablation && out.ablation_file.empty();
    // Required checkpoint metadata controls every shape bound below.
    out.geometry        = resolved_geometry(binder.reader());
    const auto& g = out.geometry;
    out.text_layers.resize(g.layers);
    out.ple_multipliers.resize(g.ple_ngram);
    out.ple_head_offsets.resize(g.ple_heads());
    out.ple_head_vocab_sizes.resize(g.ple_heads());
    out.frontend        = family::bind_frontend_resources(binder);
    out.features        = features;
    // Whether the artifact stores the GGUF's own blocks or W8 row-split planes: the two take
    // different routes into the bank, and only the first can become Q4G32AM without a
    // requantisation.
    const auto* routed0 = binder.reader().find("text/layers/0/mlp/routed_gate_up");
    const auto* routed0_tensor =
        routed0 != nullptr ? std::get_if<artifact::TensorDescriptor>(routed0) : nullptr;
    const bool routed_is_ggml =
        routed0_tensor != nullptr && routed0_tensor->layout == artifact::StorageLayout::GgmlBlocksV1;
    // A GGUF-native artifact's experts leave the file's block format as they enter the bank --
    // the same bank a converted artifact builds, so the gather is a copy and the host expert
    // path reads planes at memory speed. The blocks stay blocks only under
    // LUMENFOLD_HOST_BANK_NATIVE=1, the A/B switch, where every miss decodes on its way
    // to the device.
    const bool keep_native = std::getenv("LUMENFOLD_HOST_BANK_NATIVE") != nullptr;
    const family::BankPlanes planes =
        (routed_is_ggml && keep_native) ? family::BankPlanes::Native : bank_planes;
    out.token_embedding = linear(binder, "text/token_embedding", g.output_rows, g.hidden);

    for (std::size_t layer = 0; layer < g.layers; ++layer) {
        TextLayerPlan& target    = out.text_layers[layer];
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        target.resident = !staged || (static_cast<int>(layer) >= stage_first &&
                                      static_cast<int>(layer) < stage_last);
        g_layer_placement = target.resident ? TensorPlacement::Device : TensorPlacement::ValidateOnly;
        target.hc_attention      = bind_hc(g, binder, prefix + "hc_attn/", true);
        target.hc_mlp            = bind_hc(g, binder, prefix + "hc_ffn/", true);
        target.is_full_attention = g.layer_attends(static_cast<int>(layer));
        if (target.is_full_attention) {
            bind_full_attention(g, binder, prefix + "attention/", target.attention);
        } else {
            target.gdn.a_log   = device(binder, prefix + "gdn/a_log", NumericFormat::FP32,
                                        {g.gdn_value_heads});
            target.gdn.dt_bias = device(binder, prefix + "gdn/dt_bias", NumericFormat::FP32,
                                        {g.gdn_value_heads});
            target.gdn.convolution =
                device(binder, prefix + "gdn/convolution", NumericFormat::BF16,
                       {g.gdn_conv_kernel, g.convolution_dim()});
            target.gdn.a_b_projection =
                device(binder, prefix + "gdn/a_b_projection", NumericFormat::BF16,
                       {2 * g.gdn_value_heads, g.hidden});
            target.gdn.query_key_value_z =
                linear(binder, prefix + "gdn/query_key_value_z", (g.convolution_dim() + g.value_dim()), g.hidden);
            target.gdn.norm   = device(binder, prefix + "gdn/norm", NumericFormat::BF16,
                                       {g.gdn_value_head_dim});
            target.gdn.output = linear(binder, prefix + "gdn/output", g.hidden, g.value_dim());
        }
        target.has_ple = g.ple_ngram > 0 && static_cast<int>(layer) == g.ple_layer;
        if (target.has_ple) {
            target.ple.key   = device(binder, prefix + "ple/key", NumericFormat::BF16,
                                      {g.residual, g.ple_embed()});
            target.ple.value = device(binder, prefix + "ple/value", NumericFormat::BF16,
                                      {g.hidden, g.ple_embed()});
            target.ple.norm_key =
                device(binder, prefix + "ple/norm_key", NumericFormat::FP32, {g.residual});
            target.ple.norm_query =
                device(binder, prefix + "ple/norm_query", NumericFormat::FP32, {g.residual});
            target.ple.norm_conv =
                device(binder, prefix + "ple/norm_conv", NumericFormat::FP32, {g.residual});
            target.ple.convolution = device(binder, prefix + "ple/convolution", NumericFormat::BF16,
                                            {g.ple_conv_kernel, g.residual});
        }
        target.moe = bind_moe(g, binder, out.host_bank, prefix + "mlp/", planes, routed_is_ggml);
        const std::string ab_prefix = "ablation/layers/" + std::to_string(layer) + "/mlp/";
        if (binder.has(ab_prefix + "vector")) {
            const TensorPlacement ab_place =
                (load_bundled_ablation && target.resident) ? TensorPlacement::Device
                                                           : TensorPlacement::ValidateOnly;
            target.moe.ablation_vector = artifact::bind_tensor(
                binder, ab_prefix + "vector", NumericFormat::FP32,
                {static_cast<std::uint64_t>(g.hidden)}, ab_place);
            if (binder.has(ab_prefix + "strength")) {
                target.moe.ablation_strength = artifact::bind_tensor(
                    binder, ab_prefix + "strength", NumericFormat::FP32, {},
                    TensorPlacement::ValidateOnly);
                if (load_bundled_ablation) {
                    target.moe.ablation_strength_value = read_f32_scalar(
                        binder.payload(*target.moe.ablation_strength).data,
                        "qwen4exp mlp ablation strength");
                }
            } else if (load_bundled_ablation) {
                target.moe.ablation_strength_value = 1.0F;
            }
        }
    }
    g_layer_placement = TensorPlacement::Device;

    out.output_mix  = bind_hc(g, binder, "text/output_hc/", false);
    out.output_head = linear(binder, "text/output_head", g.output_rows, g.hidden);

    // The shortlist draft head: rows of the output head for the most frequent tokens, which
    // `--lm-head-draft` proposes through instead of the full vocabulary. Bound whenever the
    // artifact carries it, resident only when the run asked for it.
    const bool has_draft_head = binder.has("text/draft_head");
    if (features.optimized_proposal() && (!has_draft_head || g.draft_vocab <= 0)) {
        throw std::runtime_error(
            "--lm-head-draft needs an artifact converted with a draft head (text/draft_head)");
    }
    if (has_draft_head) {
        const TensorPlacement placement =
            features.optimized_proposal() ? TensorPlacement::Device : TensorPlacement::ValidateOnly;
        out.draft_head = artifact::bind_linear(binder, "text/draft_head", g.draft_vocab, g.hidden,
                                               placement);
        out.draft_head_token_ids = artifact::bind_tensor(
            binder, "text/draft_head_token_ids", NumericFormat::I32,
            {static_cast<std::uint64_t>(g.draft_vocab)}, placement);
        validate_draft_ids(binder, out.draft_head_token_ids, g);
    }

    // The NextN draft head. Bound whenever the artifact carries one, because every object an
    // artifact holds has to be consumed by the target that reads it -- but resident only when
    // the run asked for a draft head, since it is 2.75 GB of weights that an ordinary run
    // never touches.
    out.mtp.present = binder.has("mtp/input_projection");
    if (out.mtp.present != (g.mtp_layers > 0)) {
        throw artifact::ArtifactError("MTP metadata disagrees with the stored objects");
    }
    if (out.mtp.present) {
        MtpPlan& mtp      = out.mtp;
        // ...and on a pipeline, only on the stage that runs the head: the last one.
        mtp.resident      = features.mtp() && (!staged || stage_last >= out.geometry.layers);
        g_layer_placement = mtp.resident ? TensorPlacement::Device : TensorPlacement::ValidateOnly;
        mtp.embedding_norm = device(binder, "mtp/embedding_norm", NumericFormat::BF16, {g.hidden});
        mtp.hidden_norm    = device(binder, "mtp/hidden_norm", NumericFormat::FP32, {g.residual});
        // fc_embedding and fc_hidden fused side by side, so one matmul over
        // concat(embedding_norm(e), hidden_norm(h)) is fc_embedding@e + fc_hidden@h.
        mtp.input_projection = linear(binder, "mtp/input_projection", g.hidden, 2 * g.hidden);
        mtp.layer.is_full_attention = true;
        mtp.layer.hc_attention      = bind_hc(g, binder, "mtp/layer/hc_attn/", true);
        bind_full_attention(g, binder, "mtp/layer/attention/", mtp.layer.attention);
        mtp.layer.hc_mlp = bind_hc(g, binder, "mtp/layer/hc_ffn/", true);
        mtp.layer.moe    = bind_moe(g, binder, out.host_bank, "mtp/layer/mlp/", planes, routed_is_ggml);
        mtp.head_mix     = bind_hc(g, binder, "mtp/head_hc/", false);
        g_layer_placement = TensorPlacement::Device;
    }

    if (g.ple_ngram) {
        const artifact::ObjectHandle multipliers =
            artifact::bind_tensor(binder, "text/ple/multipliers", NumericFormat::I32,
                                  {2 * g.ple_ngram}, TensorPlacement::ValidateOnly);
        const artifact::ObjectHandle offsets =
            artifact::bind_tensor(binder, "text/ple/head_offsets", NumericFormat::I32,
                                  {g.ple_heads()}, TensorPlacement::ValidateOnly);
        const artifact::ObjectHandle vocab_sizes =
            artifact::bind_tensor(binder, "text/ple/head_vocab_sizes", NumericFormat::I32,
                                  {g.ple_heads()}, TensorPlacement::ValidateOnly);
        std::vector<std::uint32_t> halves(2 * g.ple_ngram);
        read_i32_array(binder, multipliers, halves);
        for (int i = 0; i < g.ple_ngram; ++i) {
            out.ple_multipliers[static_cast<std::size_t>(i)] =
                static_cast<std::uint64_t>(halves[static_cast<std::size_t>(2 * i)]) |
                (static_cast<std::uint64_t>(halves[static_cast<std::size_t>(2 * i + 1)]) << 32U);
        }
        read_i32_array(binder, offsets, out.ple_head_offsets);
        read_i32_array(binder, vocab_sizes, out.ple_head_vocab_sizes);
        std::int64_t previous_end = 0;
        for (int head = 0; head < g.ple_heads(); ++head) {
            const std::int64_t offset = out.ple_head_offsets[head];
            const std::int64_t count = out.ple_head_vocab_sizes[head];
            if (offset < previous_end || count <= 0 || offset + count > g.ple_table_rows) {
                throw artifact::ArtifactError("PLE hash ranges overlap or exceed the stored table");
            }
            previous_end = offset + count;
        }

        // Host memory, not the GPU. ValidateOnly keeps the bytes off the card; the bank then
        // pins the artifact's file view. IQ4_NL is the GGUF table. FP8 is the Qwen4 safetensors
        // table (E4M3 codes plus the one scale). A checkpoint carries one of them.
        const auto* fp8_object = binder.reader().find("text/ple/table.fp8");
        const auto* iq4_object = binder.reader().find("text/ple/table.iq4nl");
        if (fp8_object != nullptr && iq4_object != nullptr) {
            throw artifact::ArtifactError("PLE table is stored both as FP8 and as IQ4_NL");
        }
        const bool fp8 = fp8_object != nullptr;
        if (!fp8 && iq4_object == nullptr) {
            throw artifact::ArtifactError("PLE table is missing");
        }
        if (fp8) {
            const auto* tensor = std::get_if<artifact::TensorDescriptor>(fp8_object);
            const auto expected_format = g.ple_head_dim % 128 == 0 ? NumericFormat::FP8_E4M3FN_ROW_F32S
                                                                    : NumericFormat::FP8_E4M3FN_ROW_BF16S;
            if (tensor == nullptr || tensor->format != expected_format) {
                throw artifact::ArtifactError("PLE FP8 table format does not match its head width");
            }
        }
        const char* table_name = fp8 ? "text/ple/table.fp8" : "text/ple/table.iq4nl";
        const NumericFormat table_format =
            fp8 ? (g.ple_head_dim % 128 == 0 ? NumericFormat::FP8_E4M3FN_ROW_F32S
                                             : NumericFormat::FP8_E4M3FN_ROW_BF16S)
                : NumericFormat::IQ4_NL;
        out.ple_table = artifact::bind_tensor(
            binder, table_name, table_format,
            {static_cast<std::uint64_t>(g.ple_table_rows), static_cast<std::uint64_t>(g.ple_head_dim)},
            TensorPlacement::ValidateOnly);
        {
            const auto payload = binder.payload(out.ple_table).data;
            const PleTableLayout layout = ple_table_layout(g, fp8);
            if (payload.size() != layout.bytes) {
                throw artifact::ArtifactError("PLE table has " + std::to_string(payload.size()) +
                                              " bytes, expected " + std::to_string(layout.bytes));
            }
            if (fp8) { (void)read_ple_scale(payload.data(), payload.size(), layout, g.ple_table_rows); }
            out.host_bank.objects.push_back({out.ple_table, payload, table_name});
        }

    }

    // Optional tower dimensions are declared separately in the artifact.
    out.has_vision = binder.has("vision/patch_embedding");
    if (!out.has_vision && features.vision) {
        throw std::runtime_error(
            "flash-next: --vision was requested but this artifact carries no vision tower "
            "(it was converted from a source that has none)");
    }
    if (out.has_vision) {
        out.vision_geometry = family::VisionGeometry::resolved(binder.reader().vision_geometry());
        const auto& vg = out.vision_geometry;
        if (vg.output_hidden != g.hidden) { throw artifact::ArtifactError("vision output width disagrees with text"); }
        const artifact::TensorPlacement vision_placement =
            features.vision ? artifact::TensorPlacement::Device
                            : artifact::TensorPlacement::ValidateOnly;
        out.vision_backbone =
            family::bind_vision_backbone(binder, vision_placement, vg);
        out.vision_merger_input =
            family::bind_vision_merger_input(binder, vision_placement, vg);
        out.vision_merger_fc2 = artifact::bind_linear(
            binder, "vision/merger/fc2", g.hidden, vg.merger_hidden(), vision_placement);
        out.vision_merger_fc2_bias =
            artifact::bind_tensor(binder, "vision/merger/fc2_bias", artifact::NumericFormat::BF16,
                                  {g.hidden}, vision_placement);
        out.vision_merger_norm =
            family::bind_vision_merger_norm(binder, vision_placement, vg);
    }

    out.has_dflash = g.dflash.layers > 0;
    out.dflash = family::bind_dflash(binder, g, features);

    load_plan.materialization = binder.finish();
    for (auto& object : out.host_bank.objects) {
        object.artifact_instance = binder.reader().instance_id();
    }
    auto layer_bank = family::collect_host_bank(binder, load_plan.materialization);
    out.host_bank.objects.insert(out.host_bank.objects.end(),
                                 std::make_move_iterator(layer_bank.objects.begin()),
                                 std::make_move_iterator(layer_bank.objects.end()));
    return load_plan;
}

/// One full-attention block's weights, out of the artifact and into the runtime view. The
/// NextN draft head loads through here too: its block is a trunk block, so it is the same
/// statements over the same objects.
void load_full_attention(const family::TextGeometry& g, artifact::MaterializedArtifact& backing, const FullAttentionPlan& attention,
                         ops::HyperConnectionWeights mix_attn, FullAttentionWeights& target) {
    target.projection.geometry = g;
    target.projection.mix                  = std::move(mix_attn);
    target.projection.query_key_gate_value = artifact::materialized_linear(backing, attention.query_key_gate_value,
        (2 * g.query_size() + 2 * g.kv_size()), static_cast<std::int32_t>(g.hidden));
    target.query_norm = artifact::materialized_tensor(backing, attention.query_norm,
                                                      NumericFormat::BF16, {g.head_dim});
    target.key_norm   = artifact::materialized_tensor(backing, attention.key_norm,
                                                      NumericFormat::BF16, {g.head_dim});
    target.projection.indexer.query = artifact::materialized_weight(
        backing, attention.indexer.query, NumericFormat::BF16,
        static_cast<std::int32_t>(g.indexer_heads) * g.indexer_head_dim,
        static_cast<std::int32_t>(g.hidden));
    target.projection.indexer.key = artifact::materialized_weight(
        backing, attention.indexer.key, NumericFormat::BF16, g.indexer_head_dim,
        static_cast<std::int32_t>(g.hidden));
    target.projection.indexer.query_norm = artifact::materialized_tensor(
        backing, attention.indexer.query_norm, NumericFormat::BF16, {g.indexer_head_dim});
    target.projection.indexer.key_norm = artifact::materialized_tensor(
        backing, attention.indexer.key_norm, NumericFormat::BF16, {g.indexer_head_dim});
    target.output = artifact::materialized_linear(backing, attention.output,
                                                  static_cast<std::int32_t>(g.hidden),
                                                  g.query_size());
}

LoadedModelData::LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)), host_bank(HostBank::shared(plan.host_bank)) {
    host_bank->attach(backing);
    // The layer storage is sized here, not by the type: the counts come from the
    // geometry these weights were bound against.
    const auto& g = plan.geometry;
    runtime.geometry = g;
    const auto full_count = std::count_if(plan.text_layers.begin(), plan.text_layers.end(),
                                         [](const auto& layer) { return layer.is_full_attention; });
    runtime.full_layers.resize(full_count);
    runtime.gdn_layers.resize(g.layers - full_count);
    frontend = family::take_frontend_resources(backing, plan.frontend);

    runtime.weights_arena   = &backing.device_arena();
    runtime.features        = plan.features;
    if (plan.features.vision) {
        const auto& vg = plan.vision_geometry;
        runtime.vision_geometry = vg;
        auto& vision = runtime.vision.emplace();
        vision.common = family::materialize_vision_common(
            backing, plan.vision_backbone, plan.vision_merger_input, plan.vision_merger_norm, vg);
        vision.merger_fc2 = artifact::materialized_linear(backing, plan.vision_merger_fc2,
                                                          vg.output_hidden, vg.merger_hidden());
        vision.merger_fc2_bias = artifact::materialized_tensor(backing, plan.vision_merger_fc2_bias,
                                                               NumericFormat::BF16, {g.hidden});
    }
    runtime.token_embedding = artifact::materialized_linear(backing, plan.token_embedding, static_cast<std::int32_t>(g.output_rows),
        static_cast<std::int32_t>(g.hidden));

    const bool use_bundled_ablation = !plan.no_ablation && plan.ablation_file.empty();
    std::size_t bundled_ablation_count = 0;
    std::size_t full_index = 0;
    std::size_t gdn_index  = 0;
    for (std::size_t layer = 0; layer < g.layers; ++layer) {
        const TextLayerPlan& source = plan.text_layers[layer];
        if (!source.resident) { // another stage's layer: keep the index bookkeeping only
            if (source.is_full_attention) { ++full_index; } else { ++gdn_index; }
            continue;
        }
        ops::HyperConnectionWeights mix_attn = load_hc(g, backing, source.hc_attention, true);
        ops::HyperConnectionWeights mix_mlp  = load_hc(g, backing, source.hc_mlp, true);
        if (source.is_full_attention) {
            FullAttentionWeights& target = runtime.full_layers.at(full_index++);
            load_full_attention(g, backing, source.attention, std::move(mix_attn), target);
            target.post_mixer = load_moe(g, backing, *host_bank, source.moe, std::move(mix_mlp));
            target.post_mixer.layer = static_cast<std::int32_t>(layer);
            if (use_bundled_ablation && source.moe.ablation_vector.has_value()) {
                const float strength = source.moe.ablation_strength_value * plan.ablation_scale;
                if (strength != 0.0F) {
                    target.post_mixer.ablation_vector = artifact::materialized_tensor(
                        backing, *source.moe.ablation_vector, NumericFormat::FP32,
                        {static_cast<std::int32_t>(g.hidden)});
                    target.post_mixer.ablation_strength = strength;
                    ++bundled_ablation_count;
                }
            }
        } else {
            GdnWeights& target = runtime.gdn_layers.at(gdn_index++);
            target.projection.geometry = g;
            target.projection.a_log =
                artifact::materialized_tensor(backing, source.gdn.a_log, NumericFormat::FP32,
                                              {g.gdn_value_heads});
            target.projection.dt_bias =
                artifact::materialized_tensor(backing, source.gdn.dt_bias, NumericFormat::FP32,
                                              {g.gdn_value_heads});
            target.convolution = artifact::materialized_tensor(
                backing, source.gdn.convolution, NumericFormat::BF16,
                {g.convolution_dim(), g.gdn_conv_kernel});
            target.projection.a_b_projection = artifact::materialized_weight(
                backing, source.gdn.a_b_projection, NumericFormat::BF16,
                2 * g.gdn_value_heads, static_cast<std::int32_t>(g.hidden));
            target.projection.query_key_value_z = artifact::materialized_linear(backing, source.gdn.query_key_value_z,
                (g.convolution_dim() + g.value_dim()), static_cast<std::int32_t>(g.hidden));
            target.projection.mix = std::move(mix_attn);
            target.norm = artifact::materialized_tensor(backing, source.gdn.norm, NumericFormat::BF16,
                                                        {g.gdn_value_head_dim});
            target.output = artifact::materialized_linear(backing, source.gdn.output,
                static_cast<std::int32_t>(g.hidden), static_cast<std::int32_t>(g.value_dim()));
            target.post_mixer = load_moe(g, backing, *host_bank, source.moe, std::move(mix_mlp));
            target.post_mixer.layer = static_cast<std::int32_t>(layer);
            if (use_bundled_ablation && source.moe.ablation_vector.has_value()) {
                const float strength = source.moe.ablation_strength_value * plan.ablation_scale;
                if (strength != 0.0F) {
                    target.post_mixer.ablation_vector = artifact::materialized_tensor(
                        backing, *source.moe.ablation_vector, NumericFormat::FP32,
                        {static_cast<std::int32_t>(g.hidden)});
                    target.post_mixer.ablation_strength = strength;
                    ++bundled_ablation_count;
                }
            }
        }
        if (source.has_ple) {
            PleWeights& ple = runtime.ple;
            ple.layer       = static_cast<int>(layer);
            ple.op.key      = artifact::materialized_weight(backing, source.ple.key,
                                                            NumericFormat::BF16,
                                                            static_cast<std::int32_t>(g.residual),
                                                            g.ple_embed());
            ple.op.value    = artifact::materialized_weight(backing, source.ple.value,
                                                            NumericFormat::BF16,
                                                            static_cast<std::int32_t>(g.hidden),
                                                            g.ple_embed());
            ple.op.norm_key = artifact::materialized_tensor(backing, source.ple.norm_key,
                                                            NumericFormat::FP32,
                                                            {static_cast<std::int32_t>(g.residual)});
            ple.op.norm_query = artifact::materialized_tensor(
                backing, source.ple.norm_query, NumericFormat::FP32,
                {static_cast<std::int32_t>(g.residual)});
            ple.op.norm_conv = artifact::materialized_tensor(
                backing, source.ple.norm_conv, NumericFormat::FP32,
                {static_cast<std::int32_t>(g.residual)});
            ple.op.convolution = artifact::materialized_tensor(
                backing, source.ple.convolution, NumericFormat::BF16,
                {static_cast<std::int32_t>(g.residual), g.ple_conv_kernel});
        }
    }
    if (!plan.no_ablation && !plan.ablation_file.empty()) {
        load_ablation_override_file(plan.ablation_file, plan, runtime, owned_ablation_storage);
    } else if (bundled_ablation_count > 0) {
        std::fprintf(stderr,
                     "[qwen4exp] directional ablation: %zu bundled layers active (scale=%.4g)\n",
                     bundled_ablation_count, static_cast<double>(plan.ablation_scale));
    }
    if (full_index != runtime.full_layers.size() || gdn_index != runtime.gdn_layers.size()) {
        throw std::logic_error("qwen4exp text topology binding is incomplete");
    }
    {
        // Wire each layer's MoE side-stream L2 preload hint to the next layer's dense input projection.
        constexpr std::size_t kMaxMoeL2PreloadBytes = std::size_t{8} << 20;
        std::size_t fi = 0, gi = 0;
        SparseMoePayload* prev_pm = nullptr;
        for (const TextLayerPlan& source : plan.text_layers) {
            if (!source.resident) {
                if (source.is_full_attention) { ++fi; } else { ++gi; }
                continue;
            }
            SparseMoePayload* cur_pm = nullptr;
            const Weight* cur_in     = nullptr;
            if (source.is_full_attention) {
                FullAttentionWeights& lw = runtime.full_layers.at(fi++);
                cur_pm = &lw.post_mixer;
                cur_in = &lw.projection.query_key_gate_value;
            } else {
                GdnWeights& lw = runtime.gdn_layers.at(gi++);
                cur_pm = &lw.post_mixer;
                cur_in = &lw.projection.query_key_value_z;
            }
            if (prev_pm != nullptr && cur_in != nullptr && cur_in->payload != nullptr &&
                cur_in->payload_bytes >= 65536U) {
                prev_pm->next_preload_ptr   = cur_in->payload;
                prev_pm->next_preload_bytes = std::min<std::size_t>(
                    static_cast<std::size_t>(cur_in->payload_bytes), kMaxMoeL2PreloadBytes);
            }
            prev_pm = cur_pm;
        }
    }

    // The NextN draft head. Its block loads through the trunk's own loader, because it is a
    // trunk block; only the fold on the way in and the mixer on the way out are its own.
    runtime.mtp_head.present = plan.mtp.present && plan.mtp.resident;
    if (runtime.mtp_head.present) {
        MtpHeadWeights& head = runtime.mtp_head;
        head.embedding_norm  = artifact::materialized_tensor(
            backing, plan.mtp.embedding_norm, NumericFormat::BF16,
            {static_cast<std::int32_t>(g.hidden)});
        head.hidden_norm = artifact::materialized_tensor(
            backing, plan.mtp.hidden_norm, NumericFormat::FP32,
            {static_cast<std::int32_t>(g.residual)});
        head.input_projection = artifact::materialized_linear(backing, plan.mtp.input_projection,
            static_cast<std::int32_t>(g.hidden), static_cast<std::int32_t>(2 * g.hidden));
        head.head_mix = load_hc(g, backing, plan.mtp.head_mix, false);
        load_full_attention(g, backing, plan.mtp.layer.attention,
                            load_hc(g, backing, plan.mtp.layer.hc_attention, true),
                            runtime.mtp_block);
        runtime.mtp_block.post_mixer =
            load_moe(g, backing, *host_bank, plan.mtp.layer.moe,
                     load_hc(g, backing, plan.mtp.layer.hc_mlp, true));
        // The head's own expert bank, past the trunk's layers: the slot cache keys on this.
        runtime.mtp_block.post_mixer.layer = static_cast<std::int32_t>(g.layers);
    }

    runtime.output_mix  = load_hc(g, backing, plan.output_mix, false);
    runtime.output_head = artifact::materialized_linear(backing, plan.output_head,
                                                        static_cast<std::int32_t>(g.output_rows),
                                                        static_cast<std::int32_t>(g.hidden));
    if (plan.features.optimized_proposal()) {
        auto& proposal     = runtime.optimized_proposal.emplace();
        proposal.head      = artifact::materialized_linear(backing, plan.draft_head, g.draft_vocab,
                                                           static_cast<std::int32_t>(g.hidden));
        proposal.token_ids = artifact::materialized_tensor(backing, plan.draft_head_token_ids,
                                                           NumericFormat::I32, {g.draft_vocab});
    }
    if (plan.features.dflash()) {
        runtime.dflash = family::materialize_dflash(plan.dflash, backing, g);
    }

    if (ops::detail::inplace_fp8_enabled() && g.hidden == 2048) {
        ops::detail::W8ToFp8InplaceConverter fp8_converter;
        const auto try_convert = [&](Weight& w) {
            if (ops::detail::can_convert_w8_to_fp8_inplace(w)) {
                fp8_converter.convert(w, nullptr);
            }
        };
        const auto convert_hc = [&](ops::HyperConnectionWeights& hc) {
            if (!ops::detail::hc_fp8_enabled()) { return; }
            try_convert(hc.down);
            try_convert(hc.up);
        };
        for (auto& layer : runtime.full_layers) {
            convert_hc(layer.projection.mix);
            try_convert(layer.projection.query_key_gate_value);
            try_convert(layer.output);
            convert_hc(layer.post_mixer.mix);
            try_convert(layer.post_mixer.op.shared_gate_up);
            try_convert(layer.post_mixer.op.shared_down);
        }
        for (auto& layer : runtime.gdn_layers) {
            convert_hc(layer.projection.mix);
            try_convert(layer.projection.query_key_value_z);
            try_convert(layer.output);
            convert_hc(layer.post_mixer.mix);
            try_convert(layer.post_mixer.op.shared_gate_up);
            try_convert(layer.post_mixer.op.shared_down);
        }
        if (runtime.mtp_head.present) {
            try_convert(runtime.mtp_head.input_projection);
            convert_hc(runtime.mtp_head.head_mix);
            convert_hc(runtime.mtp_block.projection.mix);
            try_convert(runtime.mtp_block.projection.query_key_gate_value);
            try_convert(runtime.mtp_block.output);
            convert_hc(runtime.mtp_block.post_mixer.mix);
            try_convert(runtime.mtp_block.post_mixer.op.shared_gate_up);
            try_convert(runtime.mtp_block.post_mixer.op.shared_down);
        }
        convert_hc(runtime.output_mix);
        if (runtime.output_head.qdata != runtime.token_embedding.qdata) {
            try_convert(runtime.output_head);
        }
        if (runtime.optimized_proposal.has_value()) {
            try_convert(runtime.optimized_proposal->head);
        }
        if (runtime.dflash.has_value()) {
            auto& df = *runtime.dflash;
            try_convert(df.feature_projection);
            try_convert(df.selector_projection);
            for (auto& layer : df.layers) {
                try_convert(layer.query_key_value);
                if (layer.query_key_value.qtype == QType::FP8_E4M3FN_ROW_BF16S) {
                    layer.context_key = ops::weight_rows(
                        layer.query_key_value, g.dflash.query_size(), g.dflash.kv_size());
                    layer.context_value = ops::weight_rows(
                        layer.query_key_value, g.dflash.query_size() + g.dflash.kv_size(),
                        g.dflash.kv_size());
                }
                try_convert(layer.attention_output);
                try_convert(layer.gate_up);
                try_convert(layer.down);
                try_convert(layer.attention_conv_projection);
                try_convert(layer.mlp_conv_projection);
            }
        }
        fp8_converter.finish(nullptr);
    }

    if (g.ple_ngram) {
        PleWeights& ple = runtime.ple;
        ple.hash.ngram  = g.ple_ngram;
        ple.hash.heads  = g.ple_heads();
        ple.hash.eos_token = g.ple_eos_token;
        for (int i = 0; i < g.ple_ngram; ++i) {
            ple.hash.multipliers[i] = plan.ple_multipliers[static_cast<std::size_t>(i)];
        }
        for (int h = 0; h < g.ple_heads(); ++h) {
            ple.hash.head_offsets[h]     = plan.ple_head_offsets[static_cast<std::size_t>(h)];
            ple.hash.head_vocab_sizes[h] = plan.ple_head_vocab_sizes[static_cast<std::size_t>(h)];
        }
        const HostObject& stored = host_bank->object(plan.ple_table);
        const auto iq4           = ple_table_layout(g, false);
        const auto fp8           = ple_table_layout(g, true);
        ple.table.rows           = stored.device; // pinned host mapping, not a device allocation
        ple.table.row_count      = g.ple_table_rows;
        ple.table.head_dim       = g.ple_head_dim;
        if (stored.bytes == iq4.bytes) {
            ple.table.format    = ops::NgramPleTableFormat::IQ4_NL;
            ple.table.row_bytes = iq4.row_bytes;
            ple.table.scale     = 1.0f;
        } else if (stored.bytes == fp8.bytes) {
            ple.table.format    = ops::NgramPleTableFormat::FP8_E4M3;
            ple.table.row_bytes = fp8.row_bytes;
            ple.table.scale     = read_ple_scale(static_cast<const std::byte*>(stored.host), stored.bytes,
                                                 fp8, g.ple_table_rows);
        } else {
            throw artifact::ArtifactError("PLE table has " + std::to_string(stored.bytes) +
                                          " bytes, expected IQ4_NL " + std::to_string(iq4.bytes) +
                                          " or FP8 " + std::to_string(fp8.bytes));
        }
    }
}

} // namespace sinfer::targets::qwen4exp::detail
