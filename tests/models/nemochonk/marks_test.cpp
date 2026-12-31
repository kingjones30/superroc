// The marks of the template read as marks in a raw prompt: the ids of a
// rendered text are the ids of the render-and-tokenize path, a spelling that
// is no mark stays text, and the picture mark stays text as well. The
// tokenizer is a small one of its own, so the test needs no model file; it
// reads the golden JSON of the chat template named on the command line.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::json::Value;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTool;
using superroc::tokenization::kNemoChonkControlTokens;
using superroc::tokenization::kNemoChonkImageMark;
using superroc::tokenization::kNemoChonkThinkCloseId;
using superroc::tokenization::kNemoChonkThinkOpenId;
using superroc::tokenization::NemoChonkChatOptions;
using superroc::tokenization::NemoChonkRender;
using superroc::tokenization::NemoChonkRenderAndTokenize;
using superroc::tokenization::NemoChonkTokenizeMarks;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;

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

// A tokenizer of its own: the control strings are single pieces at the ids
// the table names, and every byte has a piece of its own, so a text that
// spells no mark encodes to its bytes. It registers no specials, so a mark
// is found by the marks path itself and not by the tokenizer's table.
std::unique_ptr<QwenTokenizer> MakeTokenizer() {
  std::vector<std::string> vocabulary;
  vocabulary.reserve(512);
  for (std::size_t index = 0; index < 256; ++index) {
    vocabulary.push_back("<unused" + std::to_string(index) + ">");
  }
  for (const auto& entry : kNemoChonkControlTokens) {
    vocabulary[entry.id] = std::string(entry.text);
  }
  for (int byte = 0; byte < 256; ++byte) {
    char buffer[8];
    std::snprintf(buffer, sizeof(buffer), "<0x%02X>",
                  static_cast<unsigned int>(byte));
    vocabulary.push_back(buffer);
  }
  std::string error;
  auto tokenizer =
      QwenTokenizer::CreateFromVocabulary(vocabulary, {}, {}, &error);
  if (tokenizer == nullptr) {
    std::cerr << "tokenizer failed: " << error << '\n';
  }
  return tokenizer;
}

// Whether a text spells a mark of the table. The picture mark does not
// count: it stands for a picture and not for a spelling.
bool SpellsAMark(std::string_view text) {
  for (const auto& entry : kNemoChonkControlTokens) {
    if (entry.text == kNemoChonkImageMark) {
      continue;
    }
    if (text.find(entry.text) != std::string_view::npos) {
      return true;
    }
  }
  return false;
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

ChatMessage ParseMessage(const Value& message) {
  ChatMessage out;
  out.role = ParseRole(message.member_str("role"));
  FillContent(message, &out);
  out.thought = message.member_str("reasoning_content");
  out.tool_call_id = message.member_str("tool_call_id");
  const Value* calls = message.find("tool_calls");
  if (calls != nullptr && calls->is_array()) {
    for (const Value& call : calls->items()) {
      ChatMessage::ToolCall parsed;
      parsed.id = call.member_str("id");
      const Value* function = call.find("function");
      if (function != nullptr) {
        parsed.name = function->member_str("name");
        const Value* arguments = function->find("arguments");
        if (arguments != nullptr && arguments->is_object()) {
          for (const auto& [name, value] : arguments->members()) {
            ChatMessage::ToolArgument argument;
            argument.name = name;
            argument.is_string = value.is_string();
            argument.value = value.is_string() ? value.str() : value.dump();
            parsed.arguments.push_back(std::move(argument));
          }
        }
      }
      out.tool_calls.push_back(std::move(parsed));
    }
  }
  return out;
}

ChatTool ParseTool(const Value& tool) {
  ChatTool out;
  const Value* function = tool.find("function");
  if (function == nullptr) {
    return out;
  }
  out.name = function->member_str("name");
  out.description = function->member_str("description");
  const Value* parameters = function->find("parameters");
  out.parameters_json = parameters == nullptr ? "{}" : parameters->dump();
  return out;
}

// The text of a case that the render writes as it is. A mark that a person
// spells there is read as the mark by the raw prompt, so such a case cannot
// be compared with the render-and-tokenize path.
bool TextSpellsAMark(const std::vector<ChatMessage>& messages,
                     const std::vector<ChatTool>& tools) {
  for (const ChatMessage& message : messages) {
    if (SpellsAMark(message.content) || SpellsAMark(message.thought)) {
      return true;
    }
    for (const ChatMessage::ToolCall& call : message.tool_calls) {
      if (SpellsAMark(call.name)) {
        return true;
      }
      for (const ChatMessage::ToolArgument& argument : call.arguments) {
        if (SpellsAMark(argument.value)) {
          return true;
        }
      }
    }
  }
  for (const ChatTool& tool : tools) {
    if (SpellsAMark(tool.description) || SpellsAMark(tool.parameters_json)) {
      return true;
    }
  }
  return false;
}

bool HasPicture(const std::vector<ChatMessage>& messages) {
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: marks_test <chat_golden.json>\n";
    return 77;
  }

  std::ifstream golden_file(argv[1]);
  if (!golden_file) {
    std::cerr << "cannot read golden file " << argv[1] << '\n';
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
  const Value* cases = golden.find("cases");
  Check(cases != nullptr && cases->is_array() && !cases->empty(),
        "golden holds a non-empty cases array");
  if (cases == nullptr || !cases->is_array()) {
    return EXIT_FAILURE;
  }

  const auto tokenizer = MakeTokenizer();
  if (tokenizer == nullptr) {
    return EXIT_FAILURE;
  }

  // Every prompt of the golden: the rendered text read as marks gives the
  // ids of the render-and-tokenize path.
  std::size_t checked = 0;
  std::size_t left_out = 0;
  std::size_t with_picture = 0;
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
        tools.push_back(ParseTool(tool));
      }
    }

    if (HasPicture(messages)) {
      std::cout << "left out: " << name << " (a picture)\n";
      ++left_out;
      ++with_picture;
      continue;
    }
    if (TextSpellsAMark(messages, tools)) {
      std::cout << "left out: " << name << " (the text spells a mark)\n";
      ++left_out;
      continue;
    }

    NemoChonkChatOptions options;
    const std::string effort = test_case.member_str("reasoning_effort", "high");
    if (effort == "low") {
      options.chat.reasoning_strength = "low";
    } else if (effort == "max") {
      options.chat.reasoning_strength = "max";
    } else {
      options.chat.reasoning_strength = "high";
    }
    const Value* schema = test_case.find("json_schema");
    if (schema != nullptr && !schema->is_null()) {
      options.json_schema = schema->dump();
    }

    std::string error;
    const auto rendered = NemoChonkRender(messages, tools, options, &error);
    Check(rendered.has_value(), name + ": render succeeded (" + error + ")");
    if (!rendered.has_value()) {
      continue;
    }
    const std::string expected = test_case.member_str("rendered");
    Check(*rendered == expected, name + ": rendered bytes identical");

    const auto rendered_tokens = NemoChonkRenderAndTokenize(
        *tokenizer, messages, tools, options, &error);
    Check(rendered_tokens.has_value(),
          name + ": render and tokenize succeeded (" + error + ")");
    if (!rendered_tokens.has_value()) {
      continue;
    }
    const auto marked = NemoChonkTokenizeMarks(*rendered, *tokenizer);
    Check(*rendered_tokens == marked,
          name +
              ": the rendered text read as marks gives the ids of the "
              "render and tokenize path; ours [" +
              Join(marked) + "] the path [" + Join(*rendered_tokens) + "]");
    if (*rendered_tokens == marked) {
      ++checked;
    }
  }
  Check(checked + left_out == cases->size(),
        "every prompt of the golden is compared or left out with a reason");
  Check(with_picture == 1, "the golden holds one prompt with a picture");

  // A text without a mark is the same as the tokenizer's own encoding.
  for (const std::string& text :
       {"Hello, world!", "What is 17*23? Reply with the number only.",
        "a < b and c > d", "Paris."}) {
    Check(NemoChonkTokenizeMarks(text, *tokenizer) == tokenizer->Encode(text),
          "a text without a mark is the text: " + text);
  }

  // A spelling that is no mark stays text.
  for (const std::string& text : {"[NOPE]", "[THINK", "["}) {
    Check(NemoChonkTokenizeMarks(text, *tokenizer) == tokenizer->Encode(text),
          "a spelling that is no mark stays text: " + text);
  }

  // The start and the end of text are marks as well.
  {
    const auto begin = NemoChonkTokenizeMarks("<s>", *tokenizer);
    Check(begin.size() == 1 && begin[0] == 1,
          "the start of text is its mark; ours [" + Join(begin) + "]");
    const auto end = NemoChonkTokenizeMarks("</s>", *tokenizer);
    Check(end.size() == 1 && end[0] == 2,
          "the end of text is its mark; ours [" + Join(end) + "]");
  }

  // Two marks side by side are two ids.
  {
    const auto pair = NemoChonkTokenizeMarks("[THINK][/THINK]", *tokenizer);
    Check(pair.size() == 2 && pair[0] == kNemoChonkThinkOpenId &&
              pair[1] == kNemoChonkThinkCloseId,
          "two marks side by side are two ids; ours [" + Join(pair) + "]");
  }
  {
    const auto pair = NemoChonkTokenizeMarks("[INST][/INST]", *tokenizer);
    Check(pair.size() == 2 && pair[0] == 3 && pair[1] == 4,
          "the turn marks side by side are two ids; ours [" + Join(pair) + "]");
  }

  // The picture mark stays text: a raw prompt brings no picture.
  {
    const auto picture = NemoChonkTokenizeMarks("[IMG]", *tokenizer);
    Check(picture == tokenizer->Encode("[IMG]"),
          "the picture mark stays text; ours [" + Join(picture) + "]");
  }

  // The text of a reply keeps a mark that somebody spells as letters.
  {
    const auto as_text =
        tokenizer->Encode("[THINK]", {.parse_special_tokens = false});
    Check(as_text.size() != 1 || as_text[0] != kNemoChonkThinkOpenId,
          "the text path reads [THINK] as text; ours [" + Join(as_text) + "]");
    const auto as_mark = NemoChonkTokenizeMarks("[THINK]", *tokenizer);
    Check(as_mark.size() == 1 && as_mark[0] == kNemoChonkThinkOpenId,
          "the raw prompt reads [THINK] as the mark; ours [" + Join(as_mark) +
              "]");
  }

  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "marks_test: ALL OK (" << checked << " prompts)\n";
  return EXIT_SUCCESS;
}
