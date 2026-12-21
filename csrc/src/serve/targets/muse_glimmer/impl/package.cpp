#include "api/targets/muse_glimmer/package.h"
#include "targets/muse_glimmer/impl/variant.h"
#include "artifact/linear_storage.h"
#include "family/impl/runtime/target_support.h"
#include "ops/linear/bf16/bf16_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "api/ops/dflash2.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sinfer::targets::muse_glimmer {
namespace {
Package::WeightsProfile inferred_profile(const family::TextGeometry& g) noexcept {
    for (const auto& [name, storage] : g.linear_storage) {
        (void)name;
        for (const QType fmt : storage.formats) {
            if (fmt == QType::NVFP4 || fmt == QType::NVFP4_A16) {
                return Package::WeightsProfile::Nvfp4Mixed;
            }
        }
    }
    return Package::WeightsProfile::GroupwiseInt;
}

// Fast single-pass tokenizer.json scanner for calibrated multilingual (EN + ZH + Code)
// DFlash-2 NVFP4 shortlist construction (~15 ms on 28 MB tokenizer.json, stops right after
// "vocab" closes before the 24 MB "merges" section).
// Priority order (later truncated to budget and sorted ascending in dflash2.cpp):
//   0: single-byte tokens [0..255]
//   1: non-reserved added/special tokens (e.g. <|begin_of_text|>, <|im_end|>, <|think|>)
//   2: ALL Han ideographs + CJK punctuation/fullwidth + CJK 2-byte UTF-8 stems (lowest ID first)
//   3: pure ASCII tokens (EN / Code / JSON / numbers / whitespace, lowest ID first)
//   4: remaining BPE tokens (lowest ID first, up to kMaxStaticBase)
const std::array<std::int16_t, 324>& gpt2_unicode_to_byte() noexcept {
    static const std::array<std::int16_t, 324> table = [] {
        std::array<std::int16_t, 324> t{};
        t.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) { direct[static_cast<std::size_t>(b)] = true; }
        for (int b = 161; b <= 172; ++b) { direct[static_cast<std::size_t>(b)] = true; }
        for (int b = 174; b <= 255; ++b) { direct[static_cast<std::size_t>(b)] = true; }
        int next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            if (direct[static_cast<std::size_t>(b)]) {
                t[static_cast<std::size_t>(b)] = static_cast<std::int16_t>(b);
            } else {
                t[static_cast<std::size_t>(next_cp++)] = static_cast<std::int16_t>(b);
            }
        }
        return t;
    }();
    return table;
}

void skip_json_ws(std::string_view s, std::size_t& p) noexcept {
    while (p < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[p]);
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++p;
        } else {
            break;
        }
    }
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') { return c - '0'; }
    if (c >= 'a' && c <= 'f') { return 10 + (c - 'a'); }
    if (c >= 'A' && c <= 'F') { return 10 + (c - 'A'); }
    return -1;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0x10FFFFU) {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

bool parse_json_string(std::string_view s, std::size_t& p, std::string& out) {
    out.clear();
    if (p >= s.size() || s[p] != '"') { return false; }
    ++p;
    while (p < s.size()) {
        const char c = s[p++];
        if (c == '"') { return true; }
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (p >= s.size()) { return false; }
        const char esc = s[p++];
        switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
            if (p + 4 > s.size()) { return false; }
            std::uint32_t u = 0;
            for (int i = 0; i < 4; ++i) {
                const int d = hex_nibble(s[p++]);
                if (d < 0) { return false; }
                u = (u << 4) | static_cast<std::uint32_t>(d);
            }
            if (u >= 0xD800U && u <= 0xDBFFU && p + 6 <= s.size() && s[p] == '\\' &&
                s[p + 1] == 'u') {
                std::uint32_t lo = 0;
                bool ok          = true;
                for (int i = 0; i < 4; ++i) {
                    const int d = hex_nibble(s[p + 2 + i]);
                    if (d < 0) {
                        ok = false;
                        break;
                    }
                    lo = (lo << 4) | static_cast<std::uint32_t>(d);
                }
                if (ok && lo >= 0xDC00U && lo <= 0xDFFFU) {
                    p += 6;
                    u = 0x10000U + (((u - 0xD800U) << 10) | (lo - 0xDC00U));
                }
            }
            append_utf8(out, u);
            break;
        }
        default: out.push_back(esc); break;
        }
    }
    return false;
}

bool parse_json_int(std::string_view s, std::size_t& p, std::int32_t& out) noexcept {
    skip_json_ws(s, p);
    if (p >= s.size()) { return false; }
    bool neg = false;
    if (s[p] == '-') {
        neg = true;
        ++p;
    }
    if (p >= s.size() || s[p] < '0' || s[p] > '9') { return false; }
    std::int64_t val = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        val = val * 10 + (s[p] - '0');
        ++p;
    }
    out = static_cast<std::int32_t>(neg ? -val : val);
    return true;
}

bool is_cjk_codepoint(std::uint32_t cp) noexcept {
    return (cp >= 0x4E00U && cp <= 0x9FFFU) || (cp >= 0x3400U && cp <= 0x4DBFU) ||
           (cp >= 0x3000U && cp <= 0x303FU) || (cp >= 0xFF00U && cp <= 0xFFEFU) ||
           (cp >= 0x20000U && cp <= 0x2A6DFU);
}

enum class TokenClass : std::uint8_t { Other = 0, Ascii = 1, Cjk = 2 };

TokenClass classify_gpt2_token(std::string_view key, std::string& byte_buf) {
    const auto& u2b = gpt2_unicode_to_byte();
    byte_buf.clear();
    bool all_mapped = true;
    for (std::size_t i = 0; i < key.size();) {
        const unsigned char b0 = static_cast<unsigned char>(key[i]);
        std::uint32_t cp       = 0;
        if (b0 < 0x80U) {
            cp = b0;
            ++i;
        } else if ((b0 & 0xE0U) == 0xC0U && i + 1 < key.size()) {
            cp = ((b0 & 0x1FU) << 6) | (static_cast<unsigned char>(key[i + 1]) & 0x3FU);
            i += 2;
        } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < key.size()) {
            cp = ((b0 & 0x0FU) << 12) | ((static_cast<unsigned char>(key[i + 1]) & 0x3FU) << 6) |
                 (static_cast<unsigned char>(key[i + 2]) & 0x3FU);
            i += 3;
        } else if ((b0 & 0xF8U) == 0xF0U && i + 3 < key.size()) {
            cp = ((b0 & 0x07U) << 18) | ((static_cast<unsigned char>(key[i + 1]) & 0x3FU) << 12) |
                 ((static_cast<unsigned char>(key[i + 2]) & 0x3FU) << 6) |
                 (static_cast<unsigned char>(key[i + 3]) & 0x3FU);
            i += 4;
        } else {
            all_mapped = false;
            break;
        }
        if (cp < u2b.size() && u2b[cp] >= 0) {
            byte_buf.push_back(static_cast<char>(u2b[cp]));
        } else {
            // Non-byte-level direct UTF-8 character (e.g. if SentencePiece/raw UTF-8).
            if (is_cjk_codepoint(cp)) { return TokenClass::Cjk; }
            all_mapped = false;
        }
    }
    if (!all_mapped || byte_buf.empty()) { return TokenClass::Other; }

    bool all_ascii = true;
    for (std::size_t i = 0; i < byte_buf.size();) {
        const unsigned char b0 = static_cast<unsigned char>(byte_buf[i]);
        if (b0 < 0x80U) {
            ++i;
            continue;
        }
        all_ascii = false;
        if ((b0 & 0xE0U) == 0xC0U && i + 1 < byte_buf.size() &&
            (static_cast<unsigned char>(byte_buf[i + 1]) & 0xC0U) == 0x80U) {
            i += 2;
        } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < byte_buf.size() &&
                   (static_cast<unsigned char>(byte_buf[i + 1]) & 0xC0U) == 0x80U &&
                   (static_cast<unsigned char>(byte_buf[i + 2]) & 0xC0U) == 0x80U) {
            const std::uint32_t cp =
                ((b0 & 0x0FU) << 12) |
                ((static_cast<unsigned char>(byte_buf[i + 1]) & 0x3FU) << 6) |
                (static_cast<unsigned char>(byte_buf[i + 2]) & 0x3FU);
            if (is_cjk_codepoint(cp)) { return TokenClass::Cjk; }
            i += 3;
        } else if ((b0 & 0xF8U) == 0xF0U && i + 3 < byte_buf.size() &&
                   (static_cast<unsigned char>(byte_buf[i + 1]) & 0xC0U) == 0x80U &&
                   (static_cast<unsigned char>(byte_buf[i + 2]) & 0xC0U) == 0x80U &&
                   (static_cast<unsigned char>(byte_buf[i + 3]) & 0xC0U) == 0x80U) {
            const std::uint32_t cp =
                ((b0 & 0x07U) << 18) |
                ((static_cast<unsigned char>(byte_buf[i + 1]) & 0x3FU) << 12) |
                ((static_cast<unsigned char>(byte_buf[i + 2]) & 0x3FU) << 6) |
                (static_cast<unsigned char>(byte_buf[i + 3]) & 0x3FU);
            if (is_cjk_codepoint(cp)) { return TokenClass::Cjk; }
            i += 4;
        } else {
            ++i;
        }
    }
    return all_ascii ? TokenClass::Ascii : TokenClass::Other;
}

std::vector<std::int32_t> build_calibrated_shortlist_base(std::string_view tokenizer_json,
                                                          std::int32_t token_domain) {
    if (tokenizer_json.empty() || token_domain <= 4096) { return {}; }
    std::vector<std::int32_t> specials;
    std::vector<std::int32_t> cjk_ids;
    std::vector<std::int32_t> ascii_ids;
    std::vector<std::int32_t> other_ids;
    cjk_ids.reserve(16384);
    ascii_ids.reserve(131072);
    other_ids.reserve(65536);

    // 1. Scan "added_tokens": [ { "id": ..., "content": ... }, ... ]
    if (const std::size_t at_pos = tokenizer_json.find("\"added_tokens\"");
        at_pos != std::string_view::npos) {
        std::size_t p = at_pos + 14;
        while (p < tokenizer_json.size() && tokenizer_json[p] != '[') { ++p; }
        if (p < tokenizer_json.size()) {
            ++p; // '['
            std::string key;
            std::string str_val;
            while (p < tokenizer_json.size()) {
                skip_json_ws(tokenizer_json, p);
                if (p >= tokenizer_json.size() || tokenizer_json[p] == ']') { break; }
                if (tokenizer_json[p] == ',') {
                    ++p;
                    continue;
                }
                if (tokenizer_json[p] != '{') { break; }
                ++p;
                std::int32_t tok_id = -1;
                std::string content;
                while (p < tokenizer_json.size()) {
                    skip_json_ws(tokenizer_json, p);
                    if (p >= tokenizer_json.size() || tokenizer_json[p] == '}') {
                        if (p < tokenizer_json.size()) { ++p; }
                        break;
                    }
                    if (tokenizer_json[p] == ',') {
                        ++p;
                        continue;
                    }
                    if (!parse_json_string(tokenizer_json, p, key)) { break; }
                    skip_json_ws(tokenizer_json, p);
                    if (p >= tokenizer_json.size() || tokenizer_json[p] != ':') { break; }
                    ++p;
                    skip_json_ws(tokenizer_json, p);
                    if (key == "id") {
                        (void)parse_json_int(tokenizer_json, p, tok_id);
                    } else if (key == "content") {
                        (void)parse_json_string(tokenizer_json, p, content);
                    } else if (p < tokenizer_json.size() && tokenizer_json[p] == '"') {
                        (void)parse_json_string(tokenizer_json, p, str_val);
                    } else {
                        while (p < tokenizer_json.size() && tokenizer_json[p] != ',' &&
                               tokenizer_json[p] != '}') {
                            ++p;
                        }
                    }
                }
                if (tok_id >= 0 && tok_id < token_domain &&
                    content.rfind("<|reserved_special_token_", 0) != 0) {
                    specials.push_back(tok_id);
                }
            }
        }
    }

    // 2. Scan "vocab": { "<token>": <id>, ... } and stop immediately at '}'.
    const std::size_t vocab_pos = tokenizer_json.find("\"vocab\"");
    if (vocab_pos == std::string_view::npos) { return {}; }
    std::size_t p = vocab_pos + 7;
    while (p < tokenizer_json.size() && tokenizer_json[p] != '{') { ++p; }
    if (p >= tokenizer_json.size()) { return {}; }
    ++p; // '{'

    std::string tok_str;
    std::string byte_buf;
    tok_str.reserve(64);
    byte_buf.reserve(64);
    while (p < tokenizer_json.size()) {
        skip_json_ws(tokenizer_json, p);
        if (p >= tokenizer_json.size() || tokenizer_json[p] == '}') { break; }
        if (tokenizer_json[p] == ',') {
            ++p;
            continue;
        }
        if (!parse_json_string(tokenizer_json, p, tok_str)) { break; }
        skip_json_ws(tokenizer_json, p);
        if (p >= tokenizer_json.size() || tokenizer_json[p] != ':') { break; }
        ++p;
        std::int32_t tok_id = -1;
        if (!parse_json_int(tokenizer_json, p, tok_id)) { break; }
        if (tok_id < 256 || tok_id >= token_domain) { continue; }
        const TokenClass cls = classify_gpt2_token(tok_str, byte_buf);
        if (cls == TokenClass::Cjk) {
            cjk_ids.push_back(tok_id);
        } else if (cls == TokenClass::Ascii) {
            ascii_ids.push_back(tok_id);
        } else {
            other_ids.push_back(tok_id);
        }
    }

    if (cjk_ids.empty() && ascii_ids.empty()) { return {}; }
    std::sort(specials.begin(), specials.end());
    std::sort(cjk_ids.begin(), cjk_ids.end());
    std::sort(ascii_ids.begin(), ascii_ids.end());
    std::sort(other_ids.begin(), other_ids.end());

    constexpr std::size_t kMaxStaticBase = 98304U;
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(token_domain), 0U);
    std::vector<std::int32_t> out;
    out.reserve(std::min<std::size_t>(kMaxStaticBase, static_cast<std::size_t>(token_domain)));
    const auto push_id = [&](std::int32_t id) {
        if (out.size() >= kMaxStaticBase || id < 0 || id >= token_domain) { return; }
        if (seen[static_cast<std::size_t>(id)] == 0U) {
            seen[static_cast<std::size_t>(id)] = 1U;
            out.push_back(id);
        }
    };
    for (std::int32_t b = 0; b < std::min<std::int32_t>(256, token_domain); ++b) { push_id(b); }
    for (const std::int32_t id : specials) { push_id(id); }
    for (const std::int32_t id : cjk_ids) { push_id(id); }
    for (const std::int32_t id : ascii_ids) { push_id(id); }
    for (const std::int32_t id : other_ids) { push_id(id); }
    return out;
}
} // namespace

family::TextGeometry Package::declared_geometry(const artifact::Reader& reader) {
    auto g = family::TextGeometry::resolved_gemma3(reader.geometry(), reader.layer_types());
    if (!reader.dflash_geometry().empty()) {
        g.dflash = family::DFlashGeometry::resolved(reader.dflash_geometry(), reader.dflash_target_layers(),
            g.hidden, g.layers, g.output_rows);
    }
    artifact::resolve_linear_storage(reader, g);
    return g;
}

ModelSamplingDefaults Package::sampling_defaults(std::string_view) {
    ModelSamplingDefaults out;
    out.thinking     = {.temperature = 1.0F, .top_k = 64, .top_p = 0.95F};
    out.non_thinking = out.thinking;
    return out;
}

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    if (identity.architecture != target_key) {
        throw std::invalid_argument("unsupported Muse-Glimmer artifact architecture: " +
                                    identity.architecture);
    }
    if (identity.weights_id == "nvfp4-mixed") { return WeightsProfile::Nvfp4Mixed; }
    if (identity.weights_id == "groupwise-int") { return WeightsProfile::GroupwiseInt; }
    throw std::invalid_argument("unsupported Muse-Glimmer weights_id: " + identity.weights_id);
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    return gemma3_270m::Package::plan_load(binder, options, weights_profile);
}

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    // Materialize fused qkvg W4A4 weight planes before KV capacity auto sizes the device pool
    // (registry.cpp reads free_after_adapter_banks immediately after make_frontend), so neither
    // startup nor elastic KV expansion can collide with lazy allocations.
    const auto& runtime = loaded_data(model).runtime;
    for (const auto& layer : runtime.full_layers) {
        if (layer.input_norm.data == nullptr) { continue; }
        const auto& p = layer.projection;
        if (p.query.qdata != nullptr && p.output_gate.qdata != nullptr &&
            p.key.qdata != nullptr && p.value.qdata != nullptr) {
            const Weight ws[4] = {p.query, p.output_gate, p.key, p.value};
            ops::detail::nvfp4_prewarm_fused_projections(ws, nullptr);
        }
    }
    if (runtime.dflash.has_value()) {
        for (const auto& layer : runtime.dflash->layers) {
            if (layer.query.qdata != nullptr && layer.key.qdata != nullptr &&
                layer.value.qdata != nullptr) {
                const Weight ws[3] = {layer.query, layer.key, layer.value};
                ops::detail::nvfp4_prewarm_fused_projections(ws, nullptr);
            }
            if (layer.context_key.qdata != nullptr && layer.context_value.qdata != nullptr) {
                const Weight ws[2] = {layer.context_key, layer.context_value};
                ops::detail::nvfp4_prewarm_fused_projections(ws, nullptr);
            }
        }
    }
    if (runtime.dflash.has_value() && runtime.output_head.qdata != nullptr &&
        (runtime.output_head.qtype == QType::NVFP4 ||
         runtime.output_head.qtype == QType::NVFP4_A16)) {
        const char* shortlist_env = std::getenv("LUMENFOLD_NVFP4_DFLASH_SHORTLIST");
        const bool shortlist_requested =
            shortlist_env != nullptr && shortlist_env[0] != '\0' &&
            !(shortlist_env[0] == '0' && shortlist_env[1] == '\0');
        if (shortlist_requested) {
            auto base_ids = build_calibrated_shortlist_base(
                loaded_data(model).frontend.tokenizer_json, runtime.geometry.token_domain);
            if (!base_ids.empty()) {
                ops::detail::dflash_shortlist_register_static_base(runtime.output_head,
                                                                   std::move(base_ids));
            }
        }
        const std::int32_t top_k =
            runtime.geometry.dflash.selector_top_k > 0 ? runtime.geometry.dflash.selector_top_k
                                                       : 16;
        (void)ops::detail::dflash_shortlist_prepare(
            runtime.output_head, nullptr, runtime.geometry.token_domain, 64, top_k);
    }
    return gemma3_270m::Package::make_frontend(model, options);
}

Package::SequencePlanner
Package::make_sequence_planner(DeviceContext& device, const EngineOptions& options,
                               WeightsProfile profile, const family::TextGeometry& geometry,
                               const family::VisionGeometry& vision_geometry) {
    return family::make_sequence_planner<detail::Variant>(device, options, profile, geometry,
                                                          vision_geometry);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan, DeviceContext& device) {
    ops::detail::bf16_cublaslt_prewarm();
    const auto& runtime = loaded_data(model).runtime;
    return family::create_program<detail::Variant>(
        runtime, inferred_profile(runtime.geometry), std::move(plan), device);
}
} // namespace sinfer::targets::muse_glimmer
