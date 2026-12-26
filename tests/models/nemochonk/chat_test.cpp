// The native NemoChonk renderer against jinja2 goldens: byte-identical text
// and identical token ids for eleven fixtures, plus the output parser.
// Reads the model file and the golden JSON named on the command line; skips
// (77) without them.
#include "src/models/nemochonk/chat.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/models/effort_levels_check.hpp"

namespace {

using superroc::json::Value;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTool;
using superroc::tokenization::kNemoChonkThinkCloseId;
using superroc::tokenization::kNemoChonkThinkOpenId;
using superroc::tokenization::NemoChonkChatOptions;
using superroc::tokenization::NemoChonkControlTokenId;
using superroc::tokenization::NemoChonkEmptyThinkPrefill;
using superroc::tokenization::NemoChonkImageMarker;
using superroc::tokenization::NemoChonkOutput;
using superroc::tokenization::NemoChonkReasoningEffort;
using superroc::tokenization::NemoChonkRender;
using superroc::tokenization::NemoChonkRenderAndTokenize;
using superroc::tokenization::NemoChonkThinkingDisabled;
using superroc::tokenization::ParseNemoChonkOutput;
using superroc::tokenization::QwenReasoningEffort;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::ResolveNemoChonkChatOptions;
using superroc::tokenization::TokenId;
using superroc::tokenization::TokenizerOptions;

int g_failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
  }
}

std::string Join(const std::vector<TokenId>& ids) {
  std::string out;
  for (std::size_t index = 0; index < ids.size(); ++index) {
    if (index != 0) {
      out += ", ";
    }
    out += std::to_string(ids[index]);
  }
  return out;
}

ChatRole ParseRole(std::string_view role) {
  if (role == "system") {
    return ChatRole::kSystem;
  }
  if (role == "assistant") {
    return ChatRole::kAssistant;
  }
  if (role == "tool") {
    return ChatRole::kTool;
  }
  return ChatRole::kUser;
}

// Message content is a string or a list of text/image parts; ChatMessage
// carries the text as content and the images as offsets into it.
void FillContent(const Value& message, ChatMessage* out) {
  const Value* content = message.find("content");
  if (content == nullptr) {
    return;
  }
  if (content->is_string()) {
    out->content = content->str();
    return;
  }
  if (!content->is_array()) {
    return;
  }
  for (const Value& part : content->items()) {
    const std::string type = part.member_str("type");
    if (type == "text") {
      out->content += part.member_str("text");
    } else if (type == "image" || type == "image_url") {
      ChatMessage::ImagePart image;
      image.offset = out->content.size();
      out->images.push_back(std::move(image));
    }
  }
}

ChatMessage::ToolCall ParseCall(const Value& call) {
  ChatMessage::ToolCall out;
  out.id = call.member_str("id");
  const Value* function = call.find("function");
  if (function == nullptr) {
    return out;
  }
  out.name = function->member_str("name");
  const Value* arguments = function->find("arguments");
  if (arguments == nullptr || !arguments->is_object()) {
    return out;
  }
  for (const auto& [name, value] : arguments->members()) {
    ChatMessage::ToolArgument argument;
    argument.name = name;
    argument.is_string = value.is_string();
    argument.value = value.is_string() ? value.str() : value.dump();
    out.arguments.push_back(std::move(argument));
  }
  return out;
}

ChatMessage ParseMessage(const Value& message) {
  ChatMessage out;
  out.role = ParseRole(message.member_str("role"));
  FillContent(message, &out);
  out.thought = message.member_str("reasoning_content");
  out.tool_call_id = message.member_str("tool_call_id");
  const Value* calls = message.find("tool_calls");
  if (calls != nullptr && calls->is_array()) {
    for (const Value& call : calls->items()) {
      out.tool_calls.push_back(ParseCall(call));
    }
  }
  return out;
}

std::string FirstDifference(std::string_view left, std::string_view right) {
  const std::size_t limit = std::min(left.size(), right.size());
  for (std::size_t index = 0; index < limit; ++index) {
    if (left[index] != right[index]) {
      return "first difference at byte " + std::to_string(index) + ": ours \"" +
             std::string(left.substr(index, 24)) + "\" golden \"" +
             std::string(right.substr(index, 24)) + "\"";
    }
  }
  return "prefix matches; lengths " + std::to_string(left.size()) + " vs " +
         std::to_string(right.size());
}

// Encodes a reply written with control tokens: the control strings become
// their ids and the gaps are text (the rule the renderer uses).
std::vector<TokenId> TokensFor(const QwenTokenizer& tokenizer,
                               std::string_view text) {
  TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = false;
  std::vector<TokenId> tokens;
  std::string gap;
  std::size_t position = 0;
  const auto flush = [&]() {
    if (!gap.empty()) {
      const auto encoded = tokenizer.Encode(gap, options);
      tokens.insert(tokens.end(), encoded.begin(), encoded.end());
      gap.clear();
    }
  };
  while (position < text.size()) {
    bool matched = false;
    for (const auto& control :
         superroc::tokenization::kNemoChonkControlTokens) {
      if (text.compare(position, control.text.size(), control.text) == 0) {
        flush();
        tokens.push_back(control.id);
        position += control.text.size();
        matched = true;
        break;
      }
    }
    if (!matched) {
      gap.push_back(text[position]);
      ++position;
    }
  }
  flush();
  return tokens;
}

void CheckParse(const QwenTokenizer& tokenizer, std::string_view reply,
                std::string_view reasoning, std::string_view content,
                std::span<const std::string> call_names,
                std::span<const std::string> call_arguments,
                bool ended_with_eos, const std::string& label) {
  const auto tokens = TokensFor(tokenizer, reply);
  const NemoChonkOutput output = ParseNemoChonkOutput(tokens, tokenizer);
  Check(output.reasoning_content == reasoning,
        label + ": reasoning_content \"" + output.reasoning_content +
            "\" != \"" + std::string(reasoning) + "\"");
  Check(output.content == content, label + ": content \"" + output.content +
                                       "\" != \"" + std::string(content) +
                                       "\"");
  Check(output.tool_calls.size() == call_names.size(),
        label + ": tool_calls " + std::to_string(output.tool_calls.size()) +
            " != " + std::to_string(call_names.size()));
  for (std::size_t index = 0;
       index < output.tool_calls.size() && index < call_names.size(); ++index) {
    Check(output.tool_calls[index].name == call_names[index],
          label + ": call name \"" + output.tool_calls[index].name +
              "\" != \"" + std::string(call_names[index]) + "\"");
    if (index < call_arguments.size()) {
      Check(output.tool_calls[index].arguments_json == call_arguments[index],
            label + ": call arguments \"" +
                output.tool_calls[index].arguments_json + "\" != \"" +
                call_arguments[index] + "\"");
    }
  }
  Check(output.ended_with_eos == ended_with_eos,
        label + ": ended_with_eos " +
            std::to_string(output.ended_with_eos ? 1 : 0) +
            " != " + std::to_string(ended_with_eos ? 1 : 0));
}

}  // namespace

int main(int argc, char** argv) {
  using superroc::core::GgufReader;

  if (argc < 3) {
    std::cerr << "usage: chat_test <model.gguf> <chat_golden.json>\n";
    return 77;
  }

  std::string error;
  const auto reader = GgufReader::OpenFile(argv[1], &error);
  if (!reader) {
    std::cerr << "open failed: " << error << '\n';
    return EXIT_FAILURE;
  }
  const auto tokenizer = QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cerr << "tokenizer failed: " << error << '\n';
    return EXIT_FAILURE;
  }

  // The renderer is the pinned template; the artifact must carry it.
  const auto chat_template =
      reader->GetMetadataString("tokenizer.chat_template");
  Check(chat_template.has_value(), "artifact carries tokenizer.chat_template");
  if (chat_template.has_value()) {
    const auto bytes = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(chat_template->data()),
        chat_template->size());
    Check(superroc::crypto::Sha256Hex(bytes) ==
              superroc::tokenization::kNemoChonkChatTemplateSha256,
          "artifact template sha256 equals the pin (got " +
              superroc::crypto::Sha256Hex(bytes) + ")");
  }

  std::ifstream golden_file(argv[2]);
  if (!golden_file) {
    std::cerr << "cannot read golden file " << argv[2] << '\n';
    return EXIT_FAILURE;
  }
  std::ostringstream buffer;
  buffer << golden_file.rdbuf();
  Value golden;
  try {
    golden = superroc::json::parse(buffer.str());
  } catch (const std::exception& exc) {
    std::cerr << "golden parse failed: " << exc.what() << '\n';
    return EXIT_FAILURE;
  }
  Check(golden.member_str("template_sha256") ==
            superroc::tokenization::kNemoChonkChatTemplateSha256,
        "golden names the pinned template");

  const Value* cases = golden.find("cases");
  Check(cases != nullptr && cases->is_array() && cases->size() == 11,
        "golden holds the eleven fixtures");
  if (cases == nullptr || !cases->is_array()) {
    return EXIT_FAILURE;
  }

  for (const Value& test_case : cases->items()) {
    const std::string name = test_case.member_str("name");
    std::vector<ChatMessage> messages;
    const Value* golden_messages = test_case.find("messages");
    if (golden_messages != nullptr && golden_messages->is_array()) {
      for (const Value& message : golden_messages->items()) {
        messages.push_back(ParseMessage(message));
      }
    }
    std::vector<ChatTool> tools;
    const Value* golden_tools = test_case.find("tools");
    if (golden_tools != nullptr && golden_tools->is_array()) {
      for (const Value& tool : golden_tools->items()) {
        const Value* function = tool.find("function");
        if (function == nullptr) {
          continue;
        }
        ChatTool parsed;
        parsed.name = function->member_str("name");
        parsed.description = function->member_str("description");
        const Value* parameters = function->find("parameters");
        parsed.parameters_json =
            parameters == nullptr ? "{}" : parameters->dump();
        tools.push_back(std::move(parsed));
      }
    }

    NemoChonkChatOptions options;
    const std::string effort = test_case.member_str("reasoning_effort", "high");
    if (effort == "low") {
      options.chat.reasoning_effort = QwenReasoningEffort::kLow;
    } else if (effort == "max") {
      options.chat.reasoning_effort = QwenReasoningEffort::kXHigh;
    } else {
      options.chat.reasoning_effort = QwenReasoningEffort::kHigh;
    }
    const Value* schema = test_case.find("json_schema");
    if (schema != nullptr && !schema->is_null()) {
      options.json_schema = schema->dump();
    }

    std::string render_error;
    const auto rendered =
        NemoChonkRender(messages, tools, options, &render_error);
    Check(rendered.has_value(),
          name + ": render succeeded (" + render_error + ")");
    if (!rendered.has_value()) {
      continue;
    }
    const std::string expected = test_case.member_str("rendered");
    Check(*rendered == expected, name + ": rendered bytes identical; " +
                                     FirstDifference(*rendered, expected));

    const auto tokens = NemoChonkRenderAndTokenize(*tokenizer, messages, tools,
                                                   options, &render_error);
    Check(tokens.has_value(),
          name + ": tokenize succeeded (" + render_error + ")");
    const Value* golden_tokens = test_case.find("tokens");
    if (!tokens.has_value() || golden_tokens == nullptr ||
        !golden_tokens->is_array()) {
      continue;
    }
    std::vector<TokenId> expected_tokens;
    expected_tokens.reserve(golden_tokens->size());
    for (const Value& token : golden_tokens->items()) {
      expected_tokens.push_back(static_cast<TokenId>(token.as_size()));
    }
    Check(*tokens == expected_tokens, name + ": token ids identical; ours [" +
                                          Join(*tokens) + "] golden [" +
                                          Join(expected_tokens) + "]");
  }

  // The control table, the effort map and the output parser.
  struct ControlCase {
    std::string_view text;
    TokenId id;
  };
  constexpr ControlCase kControls[] = {
      {"<s>", 1},
      {"</s>", 2},
      {"[INST]", 3},
      {"[/INST]", 4},
      {"[AVAILABLE_TOOLS]", 5},
      {"[/AVAILABLE_TOOLS]", 6},
      {"[TOOL_RESULTS]", 7},
      {"[/TOOL_RESULTS]", 8},
      {"[TOOL_CALLS]", 9},
      {"[IMG]", 10},
      {"[SYSTEM_PROMPT]", 17},
      {"[/SYSTEM_PROMPT]", 18},
      {"[ARGS]", 32},
      {"[THINK]", 34},
      {"[/THINK]", 35},
      {"[MODEL_SETTINGS]", 36},
      {"[/MODEL_SETTINGS]", 37},
  };
  for (const ControlCase& control : kControls) {
    const auto id = NemoChonkControlTokenId(control.text);
    Check(id.has_value() && *id == control.id,
          "control id for " + std::string(control.text));
  }
  Check(!NemoChonkControlTokenId("[NOPE]").has_value(),
        "unknown control string has no id");
  {
    superroc::ReasoningOptions off;
    off.enabled = false;
    Check(NemoChonkReasoningEffort(
              ResolveNemoChonkChatOptions(off).chat.reasoning_effort) == "low",
          "engine thinking disabled maps to low");
    superroc::ReasoningOptions plain;
    Check(
        NemoChonkReasoningEffort(
            ResolveNemoChonkChatOptions(plain).chat.reasoning_effort) == "high",
        "engine default maps to high");
    superroc::ReasoningOptions minimal;
    minimal.effort = superroc::ReasoningEffort::kMinimal;
    Check(NemoChonkReasoningEffort(
              ResolveNemoChonkChatOptions(minimal).chat.reasoning_effort) ==
              "low",
          "engine minimal maps to low");
    superroc::ReasoningOptions medium;
    medium.effort = superroc::ReasoningEffort::kMedium;
    Check(NemoChonkReasoningEffort(
              ResolveNemoChonkChatOptions(medium).chat.reasoning_effort) ==
              "high",
          "engine medium maps to high");
    superroc::ReasoningOptions max;
    max.effort = superroc::ReasoningEffort::kMax;
    Check(NemoChonkReasoningEffort(
              ResolveNemoChonkChatOptions(max).chat.reasoning_effort) == "max",
          "engine max maps to max");
  }
  Check(NemoChonkReasoningEffort(QwenReasoningEffort::kDefault) == "high" &&
            NemoChonkReasoningEffort(QwenReasoningEffort::kMedium) == "high" &&
            NemoChonkReasoningEffort(QwenReasoningEffort::kHigh) == "high" &&
            NemoChonkReasoningEffort(QwenReasoningEffort::kLow) == "low" &&
            NemoChonkReasoningEffort(QwenReasoningEffort::kXHigh) == "max",
        "engine effort maps to low/high/max");
  const std::string wrong_level = superroc::testing::CheckEffortLevels(
      superroc::tokenization::NemoChonkReasoningEffortLevels(),
      [](superroc::ReasoningEffort effort) {
        return NemoChonkRender(
            std::vector<ChatMessage>{{ChatRole::kUser, "Hello"}}, {},
            ResolveNemoChonkChatOptions({.effort = effort}));
      });
  Check(wrong_level.empty(), "listed effort levels: " + wrong_level);

  // Thinking off (step 22): the engine's disabled state renders the smallest
  // effort and pre-fills the empty thought block as the first assistant
  // tokens. The budget tags (step 23) have to be single vocabulary ids, which
  // is what lets the serve path arm a token budget for this family.
  {
    superroc::ReasoningOptions off;
    off.enabled = false;
    superroc::ReasoningOptions on;
    on.enabled = true;
    superroc::ReasoningOptions plain;
    Check(NemoChonkThinkingDisabled(off), "thinking disabled is recognised");
    Check(!NemoChonkThinkingDisabled(on), "thinking enabled is not disabled");
    Check(!NemoChonkThinkingDisabled(plain),
          "an unset switch keeps the template default");
    const auto options = ResolveNemoChonkChatOptions(off);
    Check(options.chat.reasoning_effort == QwenReasoningEffort::kLow,
          "thinking off renders the smallest effort");
    const auto prefill = NemoChonkEmptyThinkPrefill();
    Check(prefill.size() == 2 && prefill[0] == kNemoChonkThinkOpenId &&
              prefill[1] == kNemoChonkThinkCloseId,
          "the prefill is exactly [THINK] then [/THINK]");
    Check(kNemoChonkThinkOpenId == 34 && kNemoChonkThinkCloseId == 35,
          "the thought controls are ids 34 and 35");
  }
  {
    // The template writes the thought block only when reasoning is present;
    // the scoring variant writes the empty block before the answer.
    std::vector<ChatMessage> messages;
    messages.emplace_back(ChatRole::kUser, "Hi");
    messages.emplace_back(ChatRole::kAssistant, "Hello.");
    NemoChonkChatOptions options;
    options.chat.reasoning_effort = QwenReasoningEffort::kLow;
    std::string render_error;
    const auto native = NemoChonkRender(messages, {}, options, &render_error);
    Check(native.has_value(), "native render succeeded (" + render_error + ")");
    if (native.has_value()) {
      Check(native->find("[THINK]") == std::string::npos,
            "the native render has no empty thought block");
    }
    NemoChonkChatOptions with_empty = options;
    with_empty.empty_thought_block = true;
    const auto empty = NemoChonkRender(messages, {}, with_empty, &render_error);
    Check(empty.has_value(),
          "empty-block render succeeded (" + render_error + ")");
    if (empty.has_value()) {
      Check(empty->find("[/INST][THINK][/THINK]Hello.") != std::string::npos,
            "the empty thought block sits between [/INST] and the answer");
    }
    const auto tokens = NemoChonkRenderAndTokenize(*tokenizer, messages, {},
                                                   with_empty, &render_error);
    Check(tokens.has_value(), "empty-block tokenize succeeded");
    if (tokens.has_value()) {
      const auto open = std::ranges::find(*tokens, kNemoChonkThinkOpenId);
      const bool pair = open != tokens->end() && (open + 1) != tokens->end() &&
                        *(open + 1) == kNemoChonkThinkCloseId;
      Check(pair, "the empty block is the two control ids in order");
    }
  }
  {
    // The off shape's generation prompt is the history render followed by the
    // empty thought block. The next request renders the assistant turn that
    // answered it back into history, so that render has to carry the same
    // block: otherwise the two prompts diverge right after [/INST] and the
    // retained session cannot be reused (the gateway's 0/47 turn-2 case).
    superroc::ReasoningOptions off;
    off.enabled = false;
    const auto options = ResolveNemoChonkChatOptions(off);
    Check(options.empty_thought_block,
          "thinking off writes the empty thought block in history");
    std::string render_error;
    std::vector<ChatMessage> first;
    first.emplace_back(ChatRole::kUser, "Hi");
    std::vector<TokenId> prompt;
    if (const auto rendered = NemoChonkRenderAndTokenize(
            *tokenizer, first, {}, options, &render_error)) {
      prompt = *rendered;
      const auto prefill = NemoChonkEmptyThinkPrefill();
      prompt.insert(prompt.end(), prefill.begin(), prefill.end());
    } else {
      Check(false, "off prompt render succeeded (" + render_error + ")");
    }
    std::vector<ChatMessage> continued = first;
    continued.emplace_back(ChatRole::kAssistant, "Hello.");
    continued.emplace_back(ChatRole::kUser, "Again");
    if (const auto rendered = NemoChonkRenderAndTokenize(
            *tokenizer, continued, {}, options, &render_error)) {
      Check(!prompt.empty() && rendered->size() > prompt.size() &&
                std::equal(prompt.begin(), prompt.end(), rendered->begin()),
            "the next turn's prompt extends the off prompt and its reply");
    } else {
      Check(false, "off continuation render succeeded (" + render_error + ")");
    }
  }
  {
    // The budget tags are vocabulary ids, never their spelling: the text
    // encoder splits "[THINK]" into several pieces, so the serve budget can
    // only be armed through a control mapping.
    TokenizerOptions options;
    options.add_bos = false;
    options.add_eos = false;
    options.parse_special_tokens = false;
    const auto as_text = tokenizer->Encode("[THINK]", options);
    Check(as_text.size() != 1 || as_text[0] != kNemoChonkThinkOpenId,
          "the thought opener does not encode as its control id as text");
  }

  {
    // Every image part has one [IMG] id, and the markers name the part behind
    // each of them in token order. The second tool result answers the first
    // call, so the prompt shows its picture before the other one.
    std::vector<ChatMessage> messages;
    messages.emplace_back(ChatRole::kUser, "first second");
    messages.back().images.resize(2);
    messages.back().images[0].offset = 12;  // After the text.
    messages.back().images[1].offset = 6;   // Between the words.
    messages.emplace_back(ChatRole::kAssistant, "");
    for (const char* id : {"aaaaaaaaa", "bbbbbbbbb"}) {
      ChatMessage::ToolCall call;
      call.id = id;
      call.name = "look";
      messages.back().tool_calls.push_back(std::move(call));
    }
    for (const char* id : {"bbbbbbbbb", "aaaaaaaaa"}) {
      messages.emplace_back(ChatRole::kTool, "shot ");
      messages.back().tool_call_id = id;
      messages.back().images.resize(1);
      messages.back().images[0].offset = 5;
    }
    messages.emplace_back(ChatRole::kUser, "And the text [IMG]?");
    std::string render_error;
    std::vector<NemoChonkImageMarker> markers;
    const auto tokens = NemoChonkRenderAndTokenize(*tokenizer, messages, {}, {},
                                                   &render_error, &markers);
    Check(tokens.has_value(), "image render succeeded (" + render_error + ")");
    if (tokens.has_value()) {
      std::vector<std::size_t> places;
      for (std::size_t index = 0; index < tokens->size(); ++index) {
        if ((*tokens)[index] == 10) {
          places.push_back(index);
        }
      }
      Check(places.size() == 4 && markers.size() == 4,
            "four pictures have four image ids, the written one is text");
      bool match = markers.size() == places.size();
      for (std::size_t index = 0; match && index < places.size(); ++index) {
        match = markers[index].token_index == places[index];
      }
      Check(match, "the markers are the places of the image ids");
      if (markers.size() == 4) {
        Check(markers[0].image == &messages[0].images[1] &&
                  markers[1].image == &messages[0].images[0],
              "pictures of a message come in the order of their offsets");
        Check(markers[2].image == &messages[3].images[0] &&
                  markers[3].image == &messages[2].images[0],
              "tool pictures follow the order of the calls");
        const auto plain =
            NemoChonkRenderAndTokenize(*tokenizer, messages, {}, {});
        Check(plain == tokens, "asking for markers does not change the prompt");
      }
    }
  }
  {
    CheckParse(*tokenizer, "[THINK]Two plus two is four.[/THINK]4.</s>",
               "Two plus two is four.", "4.", {}, {}, true,
               "reasoning then answer");
  }
  {
    // [THINK] without [/THINK]: the reasoning runs to eos, no answer.
    CheckParse(*tokenizer, "[THINK]still thinking</s>", "still thinking", "",
               {}, {}, true, "unclosed think");
  }
  {
    const std::vector<std::string> names = {"clock", "clock"};
    const std::vector<std::string> arguments = {"{\"zone\": \"Europe/Paris\"}",
                                                "{\"zone\": \"Asia/Tokyo\"}"};
    CheckParse(*tokenizer,
               "[THINK]ok[/THINK][TOOL_CALLS]clock[ARGS]{\"zone\": "
               "\"Europe/Paris\"}[TOOL_CALLS]clock[ARGS]{\"zone\": "
               "\"Asia/Tokyo\"}</s>",
               "ok", "", names, arguments, true, "two calls");
  }
  {
    CheckParse(*tokenizer, "Plain answer.", "", "Plain answer.", {}, {}, false,
               "plain answer, no eos");
  }

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "ALL OK\n";
  return EXIT_SUCCESS;
}
