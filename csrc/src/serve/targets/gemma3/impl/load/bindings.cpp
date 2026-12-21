#include "targets/gemma3/impl/load/bindings.h"

#include "targets/gemma3/impl/config.h"

#include "artifact/linear_storage.h"
#include "artifact/typed_binding.h"
#include "core/device.h"
#include "ops/linear/marlin/marlin_nvfp4.h"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

namespace sinfer::targets::gemma3_270m::detail {
namespace {

using artifact::NumericFormat;

static_assert(TextConfig::query_projection_rows == TextConfig::query_size,
              "Gemma 3 attention is ungated; a gated projection would be read at the wrong stride");

NumericFormat endpoint_format(WeightsProfile weights_profile) {
    switch (weights_profile) {
    case WeightsProfile::GroupwiseInt:
        return NumericFormat::W8G32_F16S;
    case WeightsProfile::Nvfp4Mixed:
        return NumericFormat::NVFP4_A16;
    }
    throw std::invalid_argument("gemma3: invalid weights profile");
}

WeightPlan bind_weight(artifact::Binder& binder, std::string_view name, NumericFormat,
                       std::initializer_list<std::uint64_t> shape) {
    if (shape.size() != 2) { throw std::logic_error("bind_weight: rank-two shape"); }
    const auto dims = std::vector<std::uint64_t>(shape);
    const artifact::LinearBinding binding =
        artifact::bind_linear(binder, name, static_cast<std::int32_t>(dims[0]),
                              static_cast<std::int32_t>(dims[1]));
    return WeightPlan{.object = binding.object, .format = binding.format, .linear = binding};
}

Weight materialized_weight(const artifact::MaterializedArtifact& materialized,
                           const WeightPlan& plan, std::int32_t rows, std::int32_t columns) {
    return artifact::materialized_linear(materialized, plan.linear, rows, columns);
}

Tensor materialized_norm(const artifact::MaterializedArtifact& materialized,
                         artifact::ObjectHandle handle, std::int32_t width) {
    return artifact::materialized_tensor(materialized, handle, NumericFormat::BF16, {width});
}

void adopt_if_nvfp4_a16(Weight& weight, cudaStream_t stream = nullptr) {
    if (weight.qtype == QType::NVFP4_A16 && weight.layout == QuantLayout::BlockScaleK16M128x4) {
        ops::detail::nvfp4_marlin_adopt(weight, 1, nullptr, 1, stream);
    }
}

float read_f32_scalar(std::span<const std::byte> bytes, std::string_view label) {
    if (bytes.size() < 4) {
        throw artifact::ArtifactError("ablation strength too short: " + std::string(label));
    }
    std::uint32_t bits = 0;
    std::memcpy(&bits, bytes.data(), sizeof(bits));
    const float val = std::bit_cast<float>(bits);
    if (!std::isfinite(val)) {
        throw artifact::ArtifactError("ablation strength is not finite: " + std::string(label));
    }
    return val;
}

// Minimal dependency-free safetensors header reader for --ablation-file (FP32 edit files like
// OpenUncensored/abliteration_edit.safetensors).
struct SafeTensorEntry {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

class MiniJsonCursor {
public:
    explicit MiniJsonCursor(std::string_view s) : s_(s) {}
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }
    char peek() {
        skip_ws();
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }
    void expect(char c) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != c) {
            throw std::invalid_argument(std::string("ablation safetensors header: expected '") + c + "'");
        }
        ++pos_;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') { return out; }
            if (c == '\\') {
                if (pos_ >= s_.size()) { throw std::invalid_argument("ablation header: truncated escape"); }
                const char e = s_[pos_++];
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::invalid_argument("ablation header: unterminated string");
    }
    std::int64_t parse_i64() {
        skip_ws();
        const std::size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') { ++pos_; }
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') { ++pos_; }
        if (pos_ == start) { throw std::invalid_argument("ablation header: expected integer"); }
        return std::stoll(std::string(s_.substr(start, pos_ - start)));
    }
    void skip_value() {
        const char c = peek();
        if (c == '"') { (void)parse_string(); return; }
        if (c == '{') {
            expect('{');
            if (peek() == '}') { expect('}'); return; }
            for (;;) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { expect(','); continue; }
                expect('}');
                return;
            }
        }
        if (c == '[') {
            expect('[');
            if (peek() == ']') { expect(']'); return; }
            for (;;) {
                skip_value();
                if (peek() == ',') { expect(','); continue; }
                expect(']');
                return;
            }
        }
        while (pos_ < s_.size() && s_[pos_] != ',' && s_[pos_] != '}' && s_[pos_] != ']') { ++pos_; }
    }
private:
    std::string_view s_;
    std::size_t pos_ = 0;
};

std::map<std::string, SafeTensorEntry> parse_safetensors_header(std::string_view json) {
    std::map<std::string, SafeTensorEntry> out;
    MiniJsonCursor c(json);
    c.expect('{');
    if (c.peek() == '}') { c.expect('}'); return out; }
    for (;;) {
        std::string key = c.parse_string();
        c.expect(':');
        if (key == "__metadata__") {
            c.skip_value();
        } else {
            SafeTensorEntry entry;
            c.expect('{');
            if (c.peek() != '}') {
                for (;;) {
                    const std::string field = c.parse_string();
                    c.expect(':');
                    if (field == "dtype") {
                        entry.dtype = c.parse_string();
                    } else if (field == "shape") {
                        c.expect('[');
                        if (c.peek() != ']') {
                            for (;;) {
                                entry.shape.push_back(c.parse_i64());
                                if (c.peek() == ',') { c.expect(','); continue; }
                                break;
                            }
                        }
                        c.expect(']');
                    } else if (field == "data_offsets") {
                        c.expect('[');
                        entry.begin = static_cast<std::uint64_t>(c.parse_i64());
                        c.expect(',');
                        entry.end = static_cast<std::uint64_t>(c.parse_i64());
                        c.expect(']');
                    } else {
                        c.skip_value();
                    }
                    if (c.peek() == ',') { c.expect(','); continue; }
                    break;
                }
            }
            c.expect('}');
            out.emplace(std::move(key), std::move(entry));
        }
        if (c.peek() == ',') { c.expect(','); continue; }
        c.expect('}');
        break;
    }
    return out;
}

void load_ablation_override_file(const std::string& path, const family::TextGeometry& g,
                                 float scale, std::vector<FullAttentionWeights>& layers,
                                 std::vector<std::shared_ptr<void>>& owned) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { throw std::runtime_error("failed to open --ablation-file: " + path); }
    const auto file_size = static_cast<std::uint64_t>(f.tellg());
    if (file_size < 8) { throw std::runtime_error("--ablation-file is truncated: " + path); }
    f.seekg(0, std::ios::beg);
    std::uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    if (!f || header_len == 0 || header_len > 64ULL * 1024ULL * 1024ULL || 8 + header_len > file_size) {
        throw std::runtime_error("--ablation-file has invalid safetensors header: " + path);
    }
    std::string header(header_len, '\0');
    f.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!f) { throw std::runtime_error("failed to read --ablation-file header: " + path); }
    const std::uint64_t data_base = 8 + header_len;
    const auto entries = parse_safetensors_header(header);
    const std::size_t vec_bytes = static_cast<std::size_t>(g.hidden) * sizeof(float);

    const auto read_entry_bytes = [&](const SafeTensorEntry& e, std::size_t expected, const std::string& name) {
        if (e.dtype != "F32") {
            throw std::invalid_argument("--ablation-file tensor " + name + " must be F32");
        }
        if (e.end < e.begin || e.end - e.begin != expected || data_base + e.end > file_size) {
            throw std::invalid_argument("--ablation-file tensor " + name + " has unexpected byte size");
        }
        std::vector<std::byte> buf(expected);
        f.seekg(static_cast<std::streamoff>(data_base + e.begin), std::ios::beg);
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expected));
        if (!f) { throw std::runtime_error("--ablation-file failed reading tensor: " + name); }
        return buf;
    };

    std::size_t loaded_count = 0;
    for (std::size_t layer = 0; layer < static_cast<std::size_t>(g.layers); ++layer) {
        if (!layers[layer].input_norm.data) { continue; }
        const std::string lidx = std::to_string(layer);
        const auto bind_one = [&](const char* kind, Tensor& dst_vec, float& dst_strength) {
            const std::string vname = "V.layers." + lidx + "." + kind + ".V";
            const std::string sname = "V.layers." + lidx + "." + kind + ".s";
            const auto vit = entries.find(vname);
            if (vit == entries.end()) { return; }
            const auto& ve = vit->second;
            const bool shape_ok =
                (ve.shape.size() == 1 && ve.shape[0] == g.hidden) ||
                (ve.shape.size() == 2 && ve.shape[0] == g.hidden && ve.shape[1] == 1);
            if (!shape_ok) {
                throw std::invalid_argument("--ablation-file shape mismatch on " + vname);
            }
            const auto vbytes = read_entry_bytes(ve, vec_bytes, vname);
            float strength = 1.0F;
            if (const auto sit = entries.find(sname); sit != entries.end()) {
                const auto sbytes = read_entry_bytes(sit->second, sizeof(float), sname);
                strength = read_f32_scalar(sbytes, sname);
            }
            strength *= scale;
            if (!std::isfinite(strength)) {
                throw std::invalid_argument("--ablation-file non-finite scaled strength on " + vname);
            }
            if (strength == 0.0F) {
                dst_vec = Tensor{};
                dst_strength = 0.0F;
                return;
            }
            void* dev = nullptr;
            CUDA_CHECK(cudaMalloc(&dev, vec_bytes));
            owned.emplace_back(dev, [](void* p) { if (p) { (void)cudaFree(p); } });
            CUDA_CHECK(cudaMemcpy(dev, vbytes.data(), vec_bytes, cudaMemcpyHostToDevice));
            dst_vec = Tensor(dev, DType::FP32, {g.hidden});
            dst_strength = strength;
            ++loaded_count;
        };
        bind_one("attn", layers[layer].projection.ablation_vector, layers[layer].projection.ablation_strength);
        bind_one("mlp", layers[layer].post_mixer.ablation_vector, layers[layer].post_mixer.ablation_strength);
    }
    if (loaded_count == 0) {
        throw std::invalid_argument("--ablation-file contained no matching V.layers.*.{attn,mlp}.V tensors: " + path);
    }
    std::fprintf(stderr, "ablation: loaded %zu FP32 directional vectors from %s (scale=%.4g)\n",
                 loaded_count, path.c_str(), static_cast<double>(scale));
}

DensePostMixerPayload load_mlp(const MlpPlan& plan,
                               const artifact::MaterializedArtifact& materialized,
                               const family::TextGeometry& g,
                               bool use_bundled_ablation, float ablation_scale) {
    DensePostMixerPayload out;
    if (plan.gate_up.has_value()) {
        out.fused_gate_up =
            materialized_weight(materialized, *plan.gate_up, 2 * g.intermediate, g.hidden);
        adopt_if_nvfp4_a16(out.fused_gate_up);
    } else {
        out.gate = materialized_weight(materialized, plan.gate, g.intermediate, g.hidden);
        out.up   = materialized_weight(materialized, plan.up, g.intermediate, g.hidden);
        adopt_if_nvfp4_a16(out.gate);
        adopt_if_nvfp4_a16(out.up);
    }
    out.down = materialized_weight(materialized, plan.down, g.hidden, g.intermediate);
    adopt_if_nvfp4_a16(out.down);
    out.rms_epsilon      = g.post_norm_epsilon > 0 ? g.post_norm_epsilon : g.rms_epsilon;
    out.next_rms_epsilon = g.rms_epsilon;
    out.post_feedforward_norm =
        materialized_norm(materialized, plan.post_feedforward_norm, g.hidden);
    if (use_bundled_ablation && plan.ablation_vector.has_value()) {
        const float strength = plan.ablation_strength_value * ablation_scale;
        if (strength != 0.0F) {
            out.ablation_vector = materialized_tensor(materialized, *plan.ablation_vector,
                                                      NumericFormat::FP32, {g.hidden});
            out.ablation_strength = strength;
        }
    }
    return out;
}

void bind_text_layers(artifact::Binder& binder, WeightsProfile weights_profile, BindingPlan& out) {
    const family::TextGeometry& g = out.geometry;
    out.text_layers.resize(static_cast<std::size_t>(g.layers));
    const NumericFormat weights = endpoint_format(weights_profile);
    const bool load_bundled_ablation = !out.no_ablation && out.ablation_file.empty();
    const artifact::TensorPlacement ablation_place =
        load_bundled_ablation ? artifact::TensorPlacement::Device
                              : artifact::TensorPlacement::ValidateOnly;
    for (std::size_t layer = 0; layer < static_cast<std::size_t>(g.layers); ++layer) {
        TextLayerPlan& target    = out.text_layers[layer];
        target.resident = binder.contains_layer(static_cast<int>(layer));
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        target.input_norm = artifact::bind_device_tensor(binder, prefix + "input_norm",
                                                         NumericFormat::BF16, {g.hidden});
        target.attention.post_attention_norm =
            artifact::bind_device_tensor(binder, prefix + "post_attention_norm",
                                         NumericFormat::BF16, {g.hidden});
        target.pre_feedforward_norm =
            artifact::bind_device_tensor(binder, prefix + "pre_feedforward_norm",
                                         NumericFormat::BF16, {g.hidden});
        target.mlp.post_feedforward_norm =
            artifact::bind_device_tensor(binder, prefix + "post_feedforward_norm",
                                         NumericFormat::BF16, {g.hidden});
        target.attention.query = bind_weight(binder, prefix + "attention/query", weights,
                                             {g.query_size(), g.hidden});
        target.attention.key   = bind_weight(binder, prefix + "attention/key", weights,
                                             {g.kv_size(), g.hidden});
        target.attention.value = bind_weight(binder, prefix + "attention/value", weights,
                                             {g.kv_size(), g.hidden});
        if (binder.reader().identity().architecture == "muse_glimmer") {
            target.attention.output_gate = bind_weight(binder, prefix + "attention/gate", weights,
                                                       {g.query_size(), g.hidden});
        }
        target.attention.query_norm = artifact::bind_device_tensor(
            binder, prefix + "attention/query_norm", NumericFormat::BF16, {g.head_dim});
        target.attention.key_norm = artifact::bind_device_tensor(
            binder, prefix + "attention/key_norm", NumericFormat::BF16, {g.head_dim});
        target.attention.output = bind_weight(binder, prefix + "attention/output", weights,
                                              {g.hidden, g.query_size()});
        if (binder.has(prefix + "mlp/gate_up")) {
            target.mlp.gate_up = bind_weight(binder, prefix + "mlp/gate_up", weights,
                                             {2 * g.intermediate, g.hidden});
        } else {
            target.mlp.gate = bind_weight(binder, prefix + "mlp/gate", weights,
                                          {g.intermediate, g.hidden});
            target.mlp.up   = bind_weight(binder, prefix + "mlp/up", weights,
                                          {g.intermediate, g.hidden});
        }
        target.mlp.down = bind_weight(binder, prefix + "mlp/down", weights,
                                      {g.hidden, g.intermediate});
        const std::string aprefix = "ablation/layers/" + std::to_string(layer) + "/";
        if (binder.has(aprefix + "attention/vector")) {
            target.attention.ablation_vector = artifact::bind_tensor(
                binder, aprefix + "attention/vector", NumericFormat::FP32,
                {static_cast<std::uint64_t>(g.hidden)}, ablation_place);
            if (binder.has(aprefix + "attention/strength")) {
                target.attention.ablation_strength = artifact::bind_tensor(
                    binder, aprefix + "attention/strength", NumericFormat::FP32, {},
                    artifact::TensorPlacement::ValidateOnly);
                if (load_bundled_ablation) {
                    target.attention.ablation_strength_value = read_f32_scalar(
                        binder.payload(*target.attention.ablation_strength).data,
                        "attention ablation strength");
                }
            }
        }
        if (binder.has(aprefix + "mlp/vector")) {
            target.mlp.ablation_vector = artifact::bind_tensor(
                binder, aprefix + "mlp/vector", NumericFormat::FP32,
                {static_cast<std::uint64_t>(g.hidden)}, ablation_place);
            if (binder.has(aprefix + "mlp/strength")) {
                target.mlp.ablation_strength = artifact::bind_tensor(
                    binder, aprefix + "mlp/strength", NumericFormat::FP32, {},
                    artifact::TensorPlacement::ValidateOnly);
                if (load_bundled_ablation) {
                    target.mlp.ablation_strength_value = read_f32_scalar(
                        binder.payload(*target.mlp.ablation_strength).data,
                        "mlp ablation strength");
                }
            }
        }
    }
}

} // namespace

family::TextGeometry resolved_geometry(const artifact::Reader& reader) {
    auto g = family::TextGeometry::resolved_gemma3(reader.geometry(), reader.layer_types());
    artifact::resolve_linear_storage(reader, g);
    return g;
}

ArtifactLoadPlan bind_artifact(artifact::Binder& binder, WeightsProfile weights_profile,
                               family::StartupFeatures features,
                               const std::string& ablation_file,
                               float ablation_scale,
                               bool no_ablation) {
    ArtifactLoadPlan load_plan;
    BindingPlan& out = load_plan.bindings;
    out.geometry       = resolved_geometry(binder.reader());
    out.ablation_file  = ablation_file;
    out.ablation_scale = ablation_scale;
    out.no_ablation    = no_ablation;
    const family::TextGeometry& g = out.geometry;
    out.frontend = (binder.has("vision/patch_embedding") ? family::bind_frontend_resources(binder)
                                                        : family::bind_text_only_frontend_resources(binder));
    out.features = features;

    if (binder.reader().identity().architecture == "muse_glimmer") {
        family::bind_muse_vision(binder, out, g, features.vision);
        if (!binder.reader().dflash_geometry().empty()) {
            out.geometry.dflash = family::DFlashGeometry::resolved(
                binder.reader().dflash_geometry(), binder.reader().dflash_target_layers(),
                g.hidden, g.layers, g.output_rows);
        }
        // Place the 197 MiB DFlash-2 selector codebooks in GPU VRAM whenever post-weight free VRAM
        // still leaves > 2 GiB headroom (bind_artifact runs before MaterializedArtifact allocates
        // target weights, so sum non-offloaded artifact tensors from the manifest first).
        // LUMENFOLD_DFLASH_HOST_CODEBOOKS=1 forces pinned host fallback.
        bool host_codebooks = true;
        if (const char* raw = std::getenv("LUMENFOLD_DFLASH_HOST_CODEBOOKS");
            raw != nullptr && raw[0] != '\0') {
            host_codebooks = (std::strcmp(raw, "1") == 0);
        } else {
            std::uint64_t expected_device_bytes = 0;
            for (const auto& obj : binder.reader().objects()) {
                if (!std::holds_alternative<artifact::TensorDescriptor>(obj)) { continue; }
                const std::string_view name = artifact::object_name(obj);
                if (binder.offloads(name)) { continue; }
                if (!features.vision && name.starts_with("vision/")) { continue; }
                if (!features.dflash() && name.starts_with("dflash/")) { continue; }
                expected_device_bytes += artifact::object_bytes(obj);
            }
            constexpr std::uint64_t kCodebookHeadroomBytes = std::uint64_t{2} << 30;
            std::size_t free_vram  = 0;
            std::size_t total_vram = 0;
            if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
                host_codebooks =
                    !(static_cast<std::uint64_t>(free_vram) >
                      expected_device_bytes + kCodebookHeadroomBytes);
            } else {
                (void)cudaGetLastError();
                host_codebooks = true;
            }
        }
        out.dflash = family::bind_dflash(binder, out.geometry, features, host_codebooks);
    } else {
        family::bind_gemma_vision(binder, out, g, features.vision);
    }
    if (features.mtp() || (features.dflash() && binder.reader().identity().architecture != "muse_glimmer")) {
        throw std::runtime_error("gemma3-270m carries no draft head (no MTP block, no DFlash "
                                 "tower); run without --spec");
    }

    const NumericFormat vocabulary_format = endpoint_format(weights_profile);
    out.token_embedding = bind_weight(binder, "text/token_embedding", vocabulary_format,
                                      {static_cast<std::uint64_t>(g.output_rows),
                                       static_cast<std::uint64_t>(g.hidden)});
    bind_text_layers(binder, weights_profile, out);
    out.final_norm = artifact::bind_device_tensor(binder, "text/final_norm", NumericFormat::BF16,
                                                  {static_cast<std::uint64_t>(g.hidden)});
    out.output_head = binder.has("text/output_head")
                          ? bind_weight(binder, "text/output_head", vocabulary_format,
                                        {static_cast<std::uint64_t>(g.output_rows),
                                         static_cast<std::uint64_t>(g.hidden)})
                          : out.token_embedding;

    load_plan.materialization = binder.finish();
    out.host_bank = family::collect_host_bank(binder, load_plan.materialization);
    return load_plan;
}

LoadedModelData::LoadedModelData(BindingPlan plan, artifact::MaterializedArtifact materialized)
    : backing(std::move(materialized)),
      host_bank(plan.host_bank.objects.empty() ? nullptr : family::HostBank::shared(plan.host_bank)) {
    if (host_bank) { host_bank->attach(backing); }
    runtime.geometry = plan.geometry;
    const family::TextGeometry& g = runtime.geometry;
    runtime.full_layers.resize(static_cast<std::size_t>(g.layers));
    runtime.gdn_layers.resize(kGdnLayers);
    frontend = (plan.vision_geometry.gemma_version || plan.vision_geometry.muse_glimmer)
                   ? family::take_frontend_resources(backing, plan.frontend)
                   : family::take_text_only_frontend_resources(backing, plan.frontend);
    runtime.vision_geometry = plan.vision_geometry;
    if (plan.features.vision) {
        runtime.vision = family::materialize_gemma_vision(backing, plan);
        for (auto& [name, weight] : runtime.vision->extra_linears) {
            (void)name;
            adopt_if_nvfp4_a16(weight);
        }
    }

    runtime.weights_arena = &backing.device_arena();
    runtime.features      = plan.features;
    if (plan.features.dflash()) {
        runtime.dflash = family::materialize_dflash(plan.dflash, backing, g);
        if (host_bank && runtime.dflash.has_value() && !plan.host_bank.objects.empty()) {
            const auto only_converted_dflash_conv = [&]() {
                const auto& layers = runtime.dflash->layers;
                for (const auto& obj : plan.host_bank.objects) {
                    bool matched = false;
                    for (std::size_t l = 0; l < layers.size(); ++l) {
                        const std::string pfx = "dflash/layers/" + std::to_string(l) + "/";
                        if (obj.name == pfx + "attention_conv/kernel_projection" &&
                            layers[l].attention_conv_projection.qtype == QType::NVFP4_A16) {
                            matched = true;
                            break;
                        }
                        if (obj.name == pfx + "mlp_conv/kernel_projection" &&
                            layers[l].mlp_conv_projection.qtype == QType::NVFP4_A16) {
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) { return false; }
                }
                return true;
            };
            if (only_converted_dflash_conv()) {
                host_bank->detach(backing);
                host_bank.reset();
                std::fprintf(
                    stderr,
                    "gemma3: DFlash NVFP4 conv: released pinned host bank of %zu BF16 conv weights\n",
                    plan.host_bank.objects.size());
            }
        }
    }

    // Keep token_embedding raw (BlockScaleK16M128x4) for ops::embedding; NEVER Marlin-adopt it.
    runtime.token_embedding = materialized_weight(backing, plan.token_embedding,
                                                  g.output_rows, g.hidden);
    const bool use_bundled_ablation = !plan.no_ablation && plan.ablation_file.empty();
    std::size_t bundled_ablation_count = 0;
    for (std::size_t layer = 0; layer < static_cast<std::size_t>(g.layers); ++layer) {
        const TextLayerPlan& source  = plan.text_layers[layer];
        if (!source.resident) { continue; }
        FullAttentionWeights& target = runtime.full_layers.at(layer);
        target.input_norm = materialized_norm(backing, source.input_norm, g.hidden);
        target.projection = AttentionProjectionPayload{
            .query = materialized_weight(backing, source.attention.query, g.query_size(), g.hidden),
            .key   = materialized_weight(backing, source.attention.key, g.kv_size(), g.hidden),
            .value = materialized_weight(backing, source.attention.value, g.kv_size(), g.hidden),
            .post_attention_norm = materialized_norm(
                backing, source.attention.post_attention_norm, g.hidden),
            .rms_epsilon      = g.post_norm_epsilon > 0 ? g.post_norm_epsilon : g.rms_epsilon,
            .next_rms_epsilon = g.rms_epsilon,
        };
        adopt_if_nvfp4_a16(target.projection.query);
        adopt_if_nvfp4_a16(target.projection.key);
        adopt_if_nvfp4_a16(target.projection.value);
        if (source.attention.output_gate) {
            target.projection.output_gate = materialized_weight(
                backing, *source.attention.output_gate, g.query_size(), g.hidden);
            adopt_if_nvfp4_a16(target.projection.output_gate);
        }
        if (use_bundled_ablation && source.attention.ablation_vector.has_value()) {
            const float strength = source.attention.ablation_strength_value * plan.ablation_scale;
            if (strength != 0.0F) {
                target.projection.ablation_vector = materialized_tensor(
                    backing, *source.attention.ablation_vector, NumericFormat::FP32, {g.hidden});
                target.projection.ablation_strength = strength;
                ++bundled_ablation_count;
            }
        }
        target.query_norm = materialized_norm(backing, source.attention.query_norm, g.head_dim);
        target.key_norm   = materialized_norm(backing, source.attention.key_norm, g.head_dim);
        target.output     = materialized_weight(backing, source.attention.output, g.hidden, g.query_size());
        adopt_if_nvfp4_a16(target.output);
        target.post_attention_norm = materialized_norm(backing, source.pre_feedforward_norm, g.hidden);
        target.post_mixer          = load_mlp(source.mlp, backing, g, use_bundled_ablation, plan.ablation_scale);
        if (target.post_mixer.ablation_vector.data != nullptr) { ++bundled_ablation_count; }
    }
    if (!plan.no_ablation && !plan.ablation_file.empty()) {
        load_ablation_override_file(plan.ablation_file, g, plan.ablation_scale,
                                    runtime.full_layers, owned_ablation_buffers);
    } else if (bundled_ablation_count > 0) {
        std::fprintf(stderr, "ablation: enabled %zu bundled FP32 directional vectors (scale=%.4g)\n",
                     bundled_ablation_count, static_cast<double>(plan.ablation_scale));
    }
    static_assert(kGdnLayers == 0, "a Gemma 3 layer is never a linear mixer");

    runtime.final_norm = materialized_norm(backing, plan.final_norm, g.hidden);
    runtime.output_head = materialized_weight(backing, plan.output_head, g.output_rows, g.hidden);
    if (plan.output_head.object.index != plan.token_embedding.object.index) {
        adopt_if_nvfp4_a16(runtime.output_head);
    }
}

} // namespace sinfer::targets::gemma3_270m::detail
