// Chats as the makers of MiniCPM-o 5.5 and MiniCPM-V 4.7 write them. Both
// templates leave the thoughts of earlier questions out and put an empty one in
// front of every earlier reply; MiniCPM-o also thinks only when asked to.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/maker_profile.hpp"
#include "src/models/maker_model.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace {

namespace json = superroc::json;
using superroc::MakerModel;
using superroc::MakerProfileOf;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTool;
using superroc::tokenization::QwenChatTemplate;
using superroc::tokenization::ResolveChatOptions;

void Expect(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAIL minicpm_chat_test: " << what << "\n";
    std::exit(1);
  }
}

std::string ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

/// A model file that holds nothing but the given strings.
class Header {
public:
  Header() {
    buffer_.insert(buffer_.end(), {'G', 'G', 'U', 'F'});
    Append(std::uint32_t{3});
    Append(std::uint64_t{0});
    Append(std::uint64_t{0});
  }
  Header& Add(std::string_view key, std::string_view value) {
    Append(key);
    Append(static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    Append(value);
    ++count_;
    return *this;
  }
  [[nodiscard]] MakerModel Identify() {
    auto bytes = buffer_;
    std::memcpy(bytes.data() + 16, &count_, sizeof(count_));
    bytes.resize((bytes.size() + 31) / 32 * 32, 0);
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenMemory(
        bytes.data(), bytes.size(), &error);
    Expect(reader != nullptr, error);
    return superroc::models::IdentifyMakerModel(*reader);
  }

private:
  template<typename T>
  void Append(T value) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&value);
    buffer_.insert(buffer_.end(), p, p + sizeof(T));
  }
  void Append(std::string_view text) {
    Append(static_cast<std::uint64_t>(text.size()));
    buffer_.insert(buffer_.end(), text.begin(), text.end());
  }

  std::vector<std::uint8_t> buffer_;
  std::uint64_t count_{0};
};

MakerModel Identify(std::string_view architecture, std::string_view text) {
  return Header()
      .Add("general.architecture", architecture)
      .Add("tokenizer.ggml.pre", "qwen35")
      .Add("tokenizer.chat_template", text)
      .Identify();
}

ChatMessage BuildMessage(const json::Value& node) {
  ChatMessage out;
  const auto role = node.member_str("role");
  out.role = role == "system"      ? ChatRole::kSystem
             : role == "user"      ? ChatRole::kUser
             : role == "assistant" ? ChatRole::kAssistant
                                   : ChatRole::kTool;
  out.content = node.member_str("content");
  out.thought = node.member_str("reasoning_content");
  out.tool_call_id = node.member_str("tool_call_id");
  if (const json::Value* calls = node.find("tool_calls"); calls != nullptr) {
    for (const json::Value& entry : calls->items()) {
      const json::Value* function = entry.find("function");
      Expect(function != nullptr, "a call names its function");
      ChatMessage::ToolCall call;
      call.id = entry.member_str("id");
      call.name = function->member_str("name");
      if (const auto* arguments = function->find("arguments")) {
        for (const auto& [name, value] : arguments->members()) {
          ChatMessage::ToolArgument argument;
          argument.name = name;
          argument.is_string = value.is_string();
          argument.value = value.is_string() ? value.str() : value.tojson();
          call.arguments.push_back(std::move(argument));
        }
      }
      out.tool_calls.push_back(std::move(call));
    }
  }
  return out;
}

ChatTool BuildTool(const json::Value& node) {
  ChatTool tool;
  tool.definition_json = node.dump();
  if (const json::Value* function = node.find("function")) {
    tool.name = function->member_str("name");
    tool.description = function->member_str("description");
    if (const auto* parameters = function->find("parameters"))
      tool.parameters_json = parameters->dump();
  }
  return tool;
}

std::string Render(MakerModel model, const std::vector<ChatMessage>& messages,
                   const std::vector<ChatTool>& tools = {},
                   const superroc::ReasoningOptions& wish = {},
                   std::size_t* stable = nullptr) {
  std::string error;
  const auto text = QwenChatTemplate::Render(
      messages, tools, ResolveChatOptions(MakerProfileOf(model), wish), &error,
      nullptr, stable);
  Expect(text.has_value(), error);
  return *text;
}

void TestMakerTexts() {
  const json::Value models =
      json::parse(ReadFile(SUPERROC_MINICPM_CHAT_RENDER_FIXTURE));
  Expect(models.is_array() && models.items().size() == 2, "two models");
  for (const json::Value& entry : models.items()) {
    const auto model = Identify("qwen35moe", entry.member_str("template"));
    Expect(MakerProfileOf(model).name == entry.member_str("model"),
           "the template tells " + entry.member_str("model"));
    const auto& cases = entry.find("cases")->items();
    Expect(cases.size() == 11, "eleven chats");
    for (const json::Value& chat : cases) {
      std::vector<ChatMessage> messages;
      for (const auto& node : chat.find("messages")->items())
        messages.push_back(BuildMessage(node));
      std::vector<ChatTool> tools;
      for (const auto& node : chat.find("tools")->items())
        tools.push_back(BuildTool(node));
      superroc::ReasoningOptions wish;
      if (const auto* thinking = chat.find("enable_thinking"))
        wish.enabled = thinking->as_bool(true);
      const auto text = Render(model, messages, tools, wish);
      if (text != chat.member_str("text")) {
        std::cerr << "maker: " << chat.member_str("text") << "\nours: " << text
                  << "\n";
        Expect(false, entry.member_str("model") + ", " +
                          chat.member_str("name") + ": not the maker's text");
      }
    }
  }
}

void TestRecognition() {
  constexpr std::string_view kDrops =
      "{%- if loop.index0 > ns.last_query_index and reasoning_content %}";
  constexpr std::string_view kCloses =
      R"({{- '\n<think>\n\n</think>\n\n' + content }})";
  constexpr std::string_view kOpens = R"({{- '<think>\n\n</think>\n\n' }})";
  constexpr std::string_view kOnRequest =
      "{%- if enable_thinking is defined and enable_thinking is true %}";
  const auto join = [](auto... parts) {
    std::string text;
    (text.append(parts), ...);
    return text;
  };
  Expect(
      Identify("qwen35moe", join(kDrops, kCloses)) == MakerModel::kMiniCpmV47,
      "an empty thought before earlier replies");
  Expect(Identify("qwen35moe", join(kDrops, kCloses, kOnRequest)) ==
             MakerModel::kMiniCpmO55,
         "and no thought of its own accord");
  // An empty thought that only opens the answer says nothing about history.
  Expect(Identify("qwen35", join(kDrops, kOpens)) == MakerModel::kQwen35,
         "Qwen3.5 stays Qwen3.5");
  Expect(Identify("qwen35", join(kDrops, kOpens, kOnRequest)) ==
             MakerModel::kQwen35OnRequest,
         "a small Qwen3.5 thinks on request");
  Expect(Identify("qwen35", join(kCloses)) == MakerModel::kUnspecified,
         "a template that keeps its thoughts");
}

void TestPromptCache() {
  const ChatMessage question{ChatRole::kUser, "One"};
  const ChatMessage next{ChatRole::kUser, "Two"};
  const ChatMessage plain{ChatRole::kAssistant, "First"};
  const ChatMessage thought{ChatRole::kAssistant, "First", "", "OLD"};
  for (const auto model : {MakerModel::kMiniCpmO55, MakerModel::kMiniCpmV47}) {
    // A client may send the thought of an earlier reply back or leave it out.
    const auto later = Render(model, {question, plain, next});
    Expect(later == Render(model, {question, thought, next}),
           "an earlier turn reads the same with and without its thought");
    // What was written without a thought stands as it is in the next request.
    const superroc::ReasoningOptions off{.enabled = false};
    const auto first = Render(model, {question}, {}, off);
    Expect(later.starts_with(first + "First<|im_end|>\n"),
           "the next request begins with the prompt and the reply before it");
    ChatMessage call{ChatRole::kAssistant, "Look."};
    call.tool_calls.push_back({.id = "1", .name = "look", .arguments = {}});
    const ChatMessage result{ChatRole::kTool, "seen"};
    std::size_t stable = 0;
    const auto loop = Render(model, {question, call, result}, {}, off, &stable);
    Expect(loop.substr(0, stable).ends_with("</tool_response><|im_end|>\n"),
           "a reply without a thought does not change with the next question");
    Expect(Render(model, {question, call, result, plain, next}, {}, off)
               .starts_with(loop.substr(0, stable)),
           "and the next question finds it");
    call.thought = "NEW";
    (void)Render(model, {question, call, result}, {}, {.enabled = true},
                 &stable);
    Expect(stable == Render(model, {question}, {}, off).size() -
                         std::string_view(
                             "<|im_start|>assistant\n<think>\n\n</think>\n\n")
                             .size(),
           "a reply with a thought does, so the saved state ends before it");
  }
}

}  // namespace

int main() {
  TestMakerTexts();
  TestRecognition();
  TestPromptCache();
  std::cout << "minicpm_chat_test passed\n";
  return 0;
}
