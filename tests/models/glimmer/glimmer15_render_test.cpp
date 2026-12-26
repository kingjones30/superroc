// SPEC-glim15 6c: Glimmer15Render byte-identical to the jinja2 goldens of the
// pinned 1.5 chat template, and the tokenized prompt equal to the GGUF
// tokenizer's encode of the golden text. CPU only; opens GLIMMER15_GGUF
// (tokenizer only). Exit 0 pass, 1 fail, 77 skipped (GLIMMER15_GGUF unset or
// unreadable, goldens file unreadable).
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/qwen/tokenizer.hpp"

#ifndef SUPERROC_GLIMMER15_RENDER_GOLDENS
#define SUPERROC_GLIMMER15_RENDER_GOLDENS ""
#endif

namespace {

namespace tok = superroc::tokenization;
using superroc::json::Value;

int Fail(const std::string& message) {
  std::cerr << "FAIL glimmer15_render_test: " << message << "\n";
  return 1;
}

tok::ChatRole ParseRole(std::string_view role) {
  if (role == "system") {
    return tok::ChatRole::kSystem;
  }
  if (role == "developer") {
    return tok::ChatRole::kDeveloper;
  }
  if (role == "assistant") {
    return tok::ChatRole::kAssistant;
  }
  if (role == "tool") {
    return tok::ChatRole::kTool;
  }
  return tok::ChatRole::kUser;
}

tok::ChatMessage ParseMessage(const Value& value) {
  tok::ChatMessage message(ParseRole(value.member_str("role")),
                           value.member_str("content"));
  message.name = value.member_str("name");
  message.thought = value.member_str("reasoning_content");
  message.tool_call_id = value.member_str("tool_call_id");
  if (const Value* image = value.find("image_offset")) {
    const auto bytes = std::make_shared<const std::vector<std::uint8_t>>(
        std::vector<std::uint8_t>{0});
    message.images.push_back({image->as_size(), bytes});
  }
  if (const Value* calls = value.find("tool_calls")) {
    for (const Value& call : calls->items()) {
      tok::ChatMessage::ToolCall parsed;
      parsed.id = call.member_str("id");
      parsed.name = call.member_str("name");
      if (const Value* arguments = call.find("arguments")) {
        for (const Value& argument : arguments->items()) {
          const Value* is_string = argument.find("is_string");
          parsed.arguments.push_back(
              {argument.member_str("name"), argument.member_str("value"),
               is_string != nullptr && is_string->as_bool()});
        }
      }
      message.tool_calls.push_back(std::move(parsed));
    }
  }
  return message;
}

tok::ChatTool ParseTool(const Value& value) {
  tok::ChatTool tool;
  tool.name = value.member_str("name");
  tool.description = value.member_str("description");
  tool.parameters_json = value.member_str("parameters_json", "{}");
  if (const Value* defer_loading = value.find("defer_loading")) {
    tool.defer_loading = defer_loading->as_bool();
  }
  const Value* is_namespace = value.find("is_namespace");
  tool.is_namespace = is_namespace != nullptr && is_namespace->as_bool();
  if (const Value* members = value.find("tools")) {
    for (const Value& member : members->items()) {
      tool.namespace_tools.push_back(ParseTool(member));
    }
  }
  return tool;
}

tok::QwenReasoningEffort ParseEffort(const std::string& effort) {
  if (effort == "low") {
    return tok::QwenReasoningEffort::kLow;
  }
  if (effort == "medium") {
    return tok::QwenReasoningEffort::kMedium;
  }
  if (effort == "high") {
    return tok::QwenReasoningEffort::kHigh;
  }
  return tok::QwenReasoningEffort::kXHigh;
}

std::optional<Value> LoadGoldens() {
  const char* path = SUPERROC_GLIMMER15_RENDER_GOLDENS;
  if (path == nullptr || *path == '\0') {
    std::cerr << "SKIP glimmer15_render_test: goldens path not set\n";
    return std::nullopt;
  }
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    std::cerr << "SKIP glimmer15_render_test: cannot open " << path << "\n";
    return std::nullopt;
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  try {
    return superroc::json::parse(buffer.str());
  } catch (const std::exception& error) {
    std::cerr << "FAIL glimmer15_render_test: goldens parse: " << error.what()
              << "\n";
    return std::nullopt;
  }
}

std::size_t CommonPrefix(const std::string& rendered,
                         const std::string& golden) {
  const std::size_t common = std::min(rendered.size(), golden.size());
  std::size_t at = 0;
  while (at < common && rendered[at] == golden[at]) {
    ++at;
  }
  return at;
}

}  // namespace

int main() {
  // Fixtures stay as the maker's template: no closed thought in earlier turns.
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
  const char* env = std::getenv("GLIMMER15_GGUF");
  if (env == nullptr) {
    std::cerr << "SKIP glimmer15_render_test: GLIMMER15_GGUF is not set\n";
    return 77;
  }
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(env, &error);
  if (reader == nullptr) {
    std::cerr << "SKIP glimmer15_render_test: " << env
              << " unreadable: " << error << "\n";
    return 77;
  }
  if (!tok::HasGlimmer15Template(*reader)) {
    return Fail(std::string(env) +
                " does not carry the pinned 1.5 chat template");
  }
  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    return Fail("tokenizer: " + error);
  }
  const auto goldens = LoadGoldens();
  if (!goldens.has_value() || !goldens->is_object()) {
    return 77;
  }
  if (goldens->member_str("template_sha256") !=
      std::string(tok::kGlimmer15ChatTemplateSha256)) {
    return Fail("goldens file was rendered from another template");
  }

  const Value* cases = goldens->find("cases");
  if (cases == nullptr || !cases->is_array()) {
    return Fail("goldens file has no cases");
  }
  std::size_t passed = 0;
  for (const Value& case_value : cases->items()) {
    const std::string name = case_value.member_str("name");

    tok::ChatTemplateOptions options;
    options.add_generation_prompt =
        case_value.find("add_generation_prompt") == nullptr
            ? true
            : case_value.find("add_generation_prompt")->as_bool(true);
    options.current_date = goldens->member_str("current_date");
    if (const Value* effort = case_value.find("reasoning_effort")) {
      options.reasoning_effort = ParseEffort(effort->str());
    }
    if (const Value* enable = case_value.find("enable_thinking")) {
      options.enable_thinking = enable->as_bool();
    }
    if (const Value* schema = case_value.find("response_format_json")) {
      options.json_schema_json = schema->str();
    }
    std::vector<tok::ChatMessage> messages;
    if (const Value* message_list = case_value.find("messages")) {
      for (const Value& message : message_list->items()) {
        messages.push_back(ParseMessage(message));
      }
    }
    std::vector<tok::ChatTool> tools;
    if (const Value* tool_list = case_value.find("tools")) {
      for (const Value& tool : tool_list->items()) {
        tools.push_back(ParseTool(tool));
      }
    }

    std::string render_error;
    std::vector<std::size_t> image_offsets;
    const auto rendered =
        tok::Glimmer15Render(*tokenizer, messages, tools, options,
                             &render_error, nullptr, &image_offsets);
    if (!rendered.has_value()) {
      return Fail(name + ": render refused: " + render_error);
    }
    const std::string golden_text = case_value.member_str("rendered");
    if (*rendered != golden_text) {
      const std::size_t at = CommonPrefix(*rendered, golden_text);
      std::ostringstream detail;
      detail << name << ": render differs at byte " << at << " of "
             << golden_text.size() << " (got " << rendered->size()
             << "): got '";
      detail.write(rendered->data() + std::min(at, rendered->size()),
                   std::min<std::size_t>(64, rendered->size() - at));
      detail << "', expected '";
      detail.write(golden_text.data() + at,
                   std::min<std::size_t>(64, golden_text.size() - at));
      detail << "'";
      return Fail(detail.str());
    }

    const auto tokenized = tok::Glimmer15RenderAndTokenize(
        *tokenizer, messages, tools, options, &render_error);
    std::size_t images = 0;
    for (const auto& message : messages)
      images += message.images.size();
    if (images != image_offsets.size())
      return Fail(name + ": wrong image marker count");
    if (images != 0) {
      // The text-only entry point cannot expand a resized image grid.
      if (tokenized ||
          render_error != "Glimmer images require the vision prompt path")
        return Fail(name + ": text tokenizer did not reject image input");
      for (auto offset : image_offsets) {
        if (golden_text.compare(offset, 9, "<|patch|>") != 0)
          return Fail(name + ": wrong image marker offset");
      }
      ++passed;
      continue;
    }
    if (!tokenized.has_value()) {
      return Fail(name + ": tokenize refused: " + render_error);
    }
    tok::TokenizerOptions encode_options;
    encode_options.add_bos = false;
    encode_options.parse_special_tokens = true;
    const std::vector<tok::TokenId> plain =
        tokenizer->Encode(golden_text, encode_options);
    if (*tokenized != plain) {
      std::ostringstream detail;
      detail << name << ": token ids differ from the tokenizer encode: "
             << tokenized->size() << " vs " << plain.size();
      for (std::size_t t = 0; t < std::min(tokenized->size(), plain.size());
           ++t) {
        if ((*tokenized)[t] != plain[t]) {
          detail << ", first at " << t << ": " << (*tokenized)[t] << " vs "
                 << plain[t];
          break;
        }
      }
      return Fail(detail.str());
    }
    ++passed;
  }
  {
    setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "1", 1);
    tok::ChatTool tool;
    tool.name = "get_weather";
    tool.description = "Get weather";
    tool.parameters_json = R"({"type":"object"})";
    const std::vector<tok::ChatTool> tools{tool};
    const std::vector<tok::ChatMessage> p1_messages{
        {tok::ChatRole::kUser, "A"}};
    const std::vector<tok::ChatMessage> p2_messages{
        {tok::ChatRole::kUser, "A"},
        {tok::ChatRole::kAssistant, "text"},
        {tok::ChatRole::kUser, "B"},
    };
    tok::ChatTemplateOptions off;
    off.add_generation_prompt = true;
    off.enable_thinking = false;
    off.current_date = goldens->member_str("current_date");
    std::string error;
    const auto p1 = tok::Glimmer15Render(*tokenizer, p1_messages, tools, off,
                                         &error, nullptr, nullptr);
    const auto p2 = tok::Glimmer15Render(*tokenizer, p2_messages, tools, off,
                                         &error, nullptr, nullptr);
    if (!p1.has_value() || !p2.has_value() ||
        p2->rfind(*p1 + " to=user<|message|>" + "text", 0) != 0) {
      return Fail("closed history: P2 does not start with P1+to=user+text");
    }
    setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
    const auto p2_off = tok::Glimmer15Render(*tokenizer, p2_messages, tools,
                                             off, &error, nullptr, nullptr);
    if (!p2_off.has_value() ||
        p2_off->rfind(*p1 + " to=user<|message|>" + "text", 0) == 0) {
      return Fail("switch off: closed thought in earlier turn");
    }
    tok::ChatTemplateOptions on;
    on.add_generation_prompt = true;
    on.enable_thinking = true;
    on.current_date = goldens->member_str("current_date");
    setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
    const auto on0 = tok::Glimmer15Render(*tokenizer, p2_messages, tools, on,
                                          &error, nullptr, nullptr);
    setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "1", 1);
    const auto on1 = tok::Glimmer15Render(*tokenizer, p2_messages, tools, on,
                                          &error, nullptr, nullptr);
    if (!on0.has_value() || !on1.has_value() || *on0 != *on1) {
      return Fail("thinking on: switch changes output");
    }
    std::cout << "PASS glimmer15 closed history\n";
  }
  std::cout << "PASS glimmer15_render_test: " << passed << " cases\n";
  return 0;
}
