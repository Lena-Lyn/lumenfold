// The tokenizer_config.json chat-template statement, in every form HF writes
// it, against the template the artifact serves.
//
// The check exists so that the template served is the checkpoint's own. It was
// once relaxed to compare only when the key held a string, which meant every
// other form -- HF's multi-template list, an explicit null, a stray object --
// skipped validation entirely and the artifact's template was served with no
// cross-check at all. That is a worse outcome than the refusal it replaced,
// because nothing surfaces: the model still answers, in the wrong format.
//
// Three JSON strings and no tokenizer, so this runs where the full frontend
// test skips for want of real tokenizer resources.
#include <api/family/frontend.h>
#include <api/family/frontend_resources.h>
#include <api/family/prepared_prompt.h>

#include "family/impl/frontend/test_access.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

// SentencePiece shape: byte_fallback true, so the byte-level pad and prefix
// rules do not apply and the chat-template contract is what is under test.
constexpr std::string_view kTokenizerJson =
    R"({"model":{"type":"BPE","byte_fallback":true},"added_tokens":[]})";
constexpr std::string_view kJinja = "{{ messages }}";

int failures = 0;

sinfer::family::FrontendResources resources(std::string_view tokenizer_config,
                                            std::string_view jinja = kJinja) {
    sinfer::family::FrontendResources out;
    out.tokenizer_json        = kTokenizerJson;
    out.tokenizer_config_json = tokenizer_config;
    out.chat_template_jinja   = jinja;
    return out;
}

std::string config_with(std::string_view chat_template_member) {
    std::string out = R"({"pad_token":"</s>")";
    if (!chat_template_member.empty()) {
        out += ",";
        out += chat_template_member;
    }
    out += "}";
    return out;
}

void accepts(const char* label, std::string_view chat_template_member,
             std::string_view jinja = kJinja) {
    const std::string config = config_with(chat_template_member);
    try {
        sinfer::family::FrontendTestAccess::check_tokenizer_config(resources(config, jinja));
    } catch (const std::exception& error) {
        std::cerr << label << ": refused what it should accept: " << error.what() << '\n';
        ++failures;
    }
}

void refuses(const char* label, std::string_view chat_template_member, std::string_view needle,
             std::string_view jinja = kJinja) {
    const std::string config = config_with(chat_template_member);
    try {
        sinfer::family::FrontendTestAccess::check_tokenizer_config(resources(config, jinja));
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find(needle) == std::string_view::npos) {
            std::cerr << label << ": refused without naming the reason (wanted \"" << needle
                      << "\"): " << error.what() << '\n';
            ++failures;
        }
        return;
    }
    std::cerr << label << ": accepted what it should refuse\n";
    ++failures;
}

std::vector<std::uint8_t> solid_ppm(int width, int height, std::uint8_t value) {
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm;
    ppm.reserve(header.size() +
                static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    ppm.insert(ppm.end(), static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3,
               value);
    return ppm;
}

void test_vision_budget_scales_with_media_live_bytes() {
    constexpr std::string_view kTemplate =
        "{% for message in messages %}{{ message.content }}{% endfor %}";
    sinfer::family::FrontendResources vision_resources;
    vision_resources.chat_template_jinja = kTemplate;
    vision_resources.tokenizer_json =
        R"({"model":{"type":"BPE","vocab":{"x":0,"hello":1,"user":2},"merges":[]},)"
        R"("added_tokens":[)"
        R"({"id":6,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"({"id":248053,"content":"<|vision_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"({"id":248054,"content":"<|vision_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"({"id":248056,"content":"<|image_pad|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"({"id":248057,"content":"<|video_pad|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true})"
        R"(]})";
    vision_resources.tokenizer_config_json =
        R"({"add_bos_token":false,"add_prefix_space":false,"pad_token":"<|endoftext|>",)"
        R"("chat_template":"{% for message in messages %}{{ message.content }}{% endfor %}",)"
        R"("added_tokens_decoder":{)"
        R"("6":{"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"("248053":{"content":"<|vision_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"("248054":{"content":"<|vision_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"("248056":{"content":"<|image_pad|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
        R"("248057":{"content":"<|video_pad|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true})"
        R"(}})";
    vision_resources.generation_config_json = R"({"eos_token_id":[6]})";
    vision_resources.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    vision_resources.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";

    const auto make_many_large = [](int count) {
        const std::vector<std::uint8_t> image_bytes = solid_ppm(2048, 1536, 127);
        sinfer::ChatMessage message;
        message.role = sinfer::ChatRole::User;
        for (int index = 0; index < count; ++index) {
            sinfer::MessagePart image;
            image.kind              = sinfer::MessagePartKind::Media;
            image.media.kind        = sinfer::MediaKind::Image;
            image.media.bytes       = image_bytes;
            image.media.media_type  = "image/x-portable-pixmap";
            image.media.source_name = "large-" + std::to_string(index) + ".ppm";
            message.parts.push_back(std::move(image));
        }
        sinfer::PromptInput input;
        input.messages.push_back(std::move(message));
        return input;
    };

    sinfer::family::FrontendOptions wide_options;
    wide_options.vision_enabled       = true;
    wide_options.max_context          = 1'048'576;
    wide_options.media_cache_bytes    = 64ULL << 20;
    wide_options.media_live_bytes     = sinfer::kDefaultMediaLiveBytes;
    wide_options.registered_tokenizer = false;
    {
        const auto wide_frontend =
            sinfer::family::FrontendTestAccess::create_component_with(vision_resources, wide_options);
        const auto wide_prepared = wide_frontend.prepare(make_many_large(12));
        const auto& wide_data    = sinfer::family::FrontendTestAccess::inspect(wide_prepared);
        if (wide_data.vision_items.size() != 12 || wide_data.prepare.vision_tokens != 36'864 ||
            wide_data.prepare.raw_patches != 147'456) {
            std::cerr << "1M-context vision frontend did not scale past 32K vision tokens\n";
            ++failures;
        }
    }

    sinfer::family::FrontendOptions tight_options;
    tight_options.vision_enabled       = true;
    tight_options.max_context          = 1'048'576;
    tight_options.media_cache_bytes    = 32ULL << 20;
    tight_options.media_live_bytes     = 64ULL << 20;
    tight_options.registered_tokenizer = false;
    const auto tight_frontend =
        sinfer::family::FrontendTestAccess::create_component_with(vision_resources, tight_options);
    {
        const auto one_prepared = tight_frontend.prepare(make_many_large(1));
        if (sinfer::family::FrontendTestAccess::inspect(one_prepared).prepare.vision_tokens !=
            3'072) {
            std::cerr << "tight-budget vision frontend rejected a single fitting image\n";
            ++failures;
        }
    }
    bool rejected_over_budget = false;
    try {
        (void)tight_frontend.prepare(make_many_large(2));
    } catch (const sinfer::RequestError& error) {
        const std::string_view msg(error.what());
        rejected_over_budget = error.kind() == sinfer::RequestErrorKind::MediaBudgetExceeded &&
                               msg.find('(') != std::string_view::npos &&
                               msg.find('>') != std::string_view::npos;
    }
    if (!rejected_over_budget) {
        std::cerr << "tight-budget vision frontend did not enforce scaled live-byte budget\n";
        ++failures;
    }
}

} // namespace

int main() {
    for (const auto pad : {R"({"content":"<pad>","normalized":true})", R"({"content":7})", R"({})"}) {
        auto assets = resources(std::string(R"({"pad_token":)") + pad + "}");
        bool rejected = false;
        try { sinfer::family::FrontendTestAccess::check_tokenizer_config(assets); }
        catch (const std::exception&) { rejected = true; }
        const bool valid = std::string_view(pad).find("<pad>") != std::string_view::npos;
        if (rejected == valid) { ++failures; }
    }

    for (const std::string_view prefix : {"null", "false", "true"}) {
        auto assets = resources("{\"pad_token\":\"</s>\",\"add_prefix_space\":" +
                                std::string(prefix) + "}");
        assets.tokenizer_json = R"({"model":{"type":"BPE","byte_fallback":false}})";
        bool rejected = false;
        try {
            sinfer::family::FrontendTestAccess::check_tokenizer_config(assets);
        } catch (const std::exception&) {
            rejected = true;
        }
        if (rejected != (prefix == "true")) {
            std::cerr << "incorrect handling of add_prefix_space: " << prefix << '\n';
            ++failures;
        }
    }
    // The two forms a checkpoint may state, and the one it may omit.
    accepts("string, equal", R"("chat_template":"{{ messages }}")");
    accepts("absent", "");
    accepts("list with a default entry",
            R"("chat_template":[{"name":"default","template":"{{ messages }}"}])");
    accepts("list, default among others",
            R"("chat_template":[{"name":"tool_use","template":"other"},)"
            R"({"name":"default","template":"{{ messages }}"}])");

    // Disagreement, in either form, is the case the check is for.
    refuses("string, different", R"("chat_template":"other")", "does not match");
    refuses("list, default differs",
            R"("chat_template":[{"name":"default","template":"other"}])", "does not match");

    // The forms that used to skip validation. Each must be refused by name:
    // accepting them is how a disagreeing template reached the engine unchecked.
    refuses("null", R"("chat_template":null)", "must be a string or a list");
    refuses("number", R"("chat_template":7)", "must be a string or a list");
    refuses("object", R"("chat_template":{"name":"default"})", "must be a string or a list");
    refuses("list of strings", R"("chat_template":["{{ messages }}"])",
            "not a {name, template} object");
    refuses("list entry missing template", R"("chat_template":[{"name":"default"}])",
            "not a {name, template} object");
    refuses("list with no default",
            R"("chat_template":[{"name":"tool_use","template":"a"},)"
            R"({"name":"rag","template":"b"}])",
            "no \"default\" entry");
    refuses("empty list", R"("chat_template":[])", "no \"default\" entry");

    // The artifact must carry a template at all, whatever the config says.
    refuses("no jinja", R"("chat_template":"{{ messages }}")", "no frontend/chat_template.jinja",
            "");

    test_vision_budget_scales_with_media_live_bytes();

    std::cout << (failures == 0 ? "PASS" : "FAIL") << " tokenizer_config chat template\n";
    return failures == 0 ? 0 : 1;
}
