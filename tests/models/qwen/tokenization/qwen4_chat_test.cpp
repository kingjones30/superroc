#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/models/effort_levels_check.hpp"

namespace {

namespace fs = std::filesystem;
namespace json = superroc::json;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::ChatTool;
using superroc::tokenization::QwenChatTemplate;
using superroc::tokenization::QwenReasoningEffort;
using superroc::tokenization::ResolveQwenChatOptions;

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "FAIL qwen4_chat_test: " << msg << "\n";
    std::exit(1);
  }
}

std::string ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

std::string Sha256(std::string_view value) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(value.data());
  return superroc::crypto::Sha256Hex({data, value.size()});
}

class GgufTemplateBuilder {
public:
  GgufTemplateBuilder() {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(static_cast<std::uint32_t>(3));
    AppendPod(static_cast<std::uint64_t>(0));
    metadata_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
  }

  void AddMetadataString(std::string_view key, std::string_view val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    AppendString(val);
    metadata_count_++;
  }

  std::vector<std::uint8_t> Build() {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    const std::size_t rem = buffer_.size() % 32;
    if (rem != 0) {
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    }
    return buffer_;
  }

private:
  void AppendBytes(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    buffer_.insert(buffer_.end(), p, p + len);
  }

  template<typename T>
  void AppendPod(T val) {
    AppendBytes(&val, sizeof(T));
  }

  void AppendString(std::string_view s) {
    const std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
};

bool RoleFromString(const std::string& role, ChatRole* out) {
  if (role == "system") {
    *out = ChatRole::kSystem;
  } else if (role == "developer") {
    *out = ChatRole::kDeveloper;
  } else if (role == "user") {
    *out = ChatRole::kUser;
  } else if (role == "assistant") {
    *out = ChatRole::kAssistant;
  } else if (role == "tool") {
    *out = ChatRole::kTool;
  } else {
    return false;
  }
  return true;
}

ChatMessage::ToolArgument MakeArgument(const std::string& name,
                                       const json::Value& value) {
  ChatMessage::ToolArgument arg;
  arg.name = name;
  if (value.is_string()) {
    arg.is_string = true;
    arg.value = value.str();
  } else {
    arg.is_string = false;
    arg.value = value.tojson();
  }
  return arg;
}

ChatMessage BuildMessage(const json::Value& node) {
  ChatMessage out;
  Expect(RoleFromString(node.member_str("role"), &out.role),
         "known role in fixture");
  out.content = node.member_str("content");
  out.thought = node.member_str("reasoning_content");
  out.tool_call_id = node.member_str("tool_call_id");
  const json::Value* calls = node.find("tool_calls");
  if (calls != nullptr && calls->is_array()) {
    for (const json::Value& entry : calls->items()) {
      ChatMessage::ToolCall call;
      call.id = entry.member_str("id");
      const json::Value* fn = entry.find("function");
      const json::Value& func = (fn != nullptr) ? *fn : entry;
      call.name = func.member_str("name");
      const json::Value* args = func.find("arguments");
      if (args != nullptr && args->is_object()) {
        for (const auto& [key, value] : args->members()) {
          call.arguments.push_back(MakeArgument(key, value));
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
  const json::Value* fn = node.find("function");
  if (fn != nullptr) {
    tool.name = fn->member_str("name");
    tool.description = fn->member_str("description");
    const json::Value* params = fn->find("parameters");
    if (params != nullptr) {
      tool.parameters_json = params->dump();
    }
  }
  return tool;
}

void PrintDiffContext(const std::string& expected, const std::string& actual,
                      std::size_t offset) {
  const std::size_t first = offset >= 60 ? offset - 60 : 0;
  std::cerr << "  first diff at byte " << offset << " (expected "
            << expected.size() << " bytes, actual " << actual.size()
            << " bytes)\n";
  std::cerr << "  expected[" << first << "..]: " << expected.substr(first, 120)
            << "\n";
  std::cerr << "  actual  [" << first << "..]: " << actual.substr(first, 120)
            << "\n";
}

void TestJinja2RenderParity() {
#ifndef SUPERROC_QWEN4_CHAT_RENDER_FIXTURE
  Expect(false, "SUPERROC_QWEN4_CHAT_RENDER_FIXTURE is unset");
#else
  const json::Value cases =
      json::parse(ReadFile(SUPERROC_QWEN4_CHAT_RENDER_FIXTURE));
  Expect(cases.is_array() && cases.items().size() == 12,
         "fixture has 12 render cases");

  int passed = 0;
  for (const json::Value& entry : cases.items()) {
    const std::string name = entry.member_str("name");
    const json::Value* messages_node = entry.find("messages");
    Expect(messages_node != nullptr && messages_node->is_array(),
           name + " has messages");
    std::vector<ChatMessage> messages;
    for (const json::Value& m : messages_node->items()) {
      messages.push_back(BuildMessage(m));
    }
    std::vector<ChatTool> tools;
    const json::Value* tools_node = entry.find("tools");
    if (tools_node != nullptr && tools_node->is_array()) {
      for (const json::Value& t : tools_node->items()) {
        tools.push_back(BuildTool(t));
      }
    }
    ChatTemplateOptions options;
    if (const json::Value* gen = entry.find("add_generation_prompt");
        gen != nullptr && gen->is_bool()) {
      options.add_generation_prompt = gen->as_bool(true);
    }
    if (const json::Value* et = entry.find("enable_thinking");
        et != nullptr && et->is_bool()) {
      options.enable_thinking = et->as_bool(true);
    }
    if (const json::Value* pt = entry.find("preserve_thinking");
        pt != nullptr && pt->is_bool()) {
      options.preserve_thinking = pt->as_bool(true);
    }
    const std::string effort = entry.member_str("reasoning_effort");
    if (!effort.empty()) {
      options.reasoning_strength = effort;
    }

    std::string error;
    const auto rendered = QwenChatTemplate::RenderForProfile(
        QwenChatTemplate::Profile::kQwen4, messages, tools, options, &error);
    Expect(rendered.has_value(), name + " render failed: " + error);

    const std::string expected = entry.member_str("text");
    if (*rendered != expected) {
      std::size_t offset = 0;
      while (offset < rendered->size() && offset < expected.size() &&
             (*rendered)[offset] == expected[offset]) {
        ++offset;
      }
      std::cerr << "FAIL " << name << ": render differs from jinja2\n";
      PrintDiffContext(expected, *rendered, offset);
      std::exit(1);
    }
    Expect(Sha256(*rendered) == entry.member_str("sha256"),
           name + " sha256 matches");
    ++passed;
    std::cout << "PASS " << name << ": " << rendered->size()
              << " bytes match\n";
  }
  Expect(passed == 12, "all 12 cases passed");
#endif
}

void TestGgufPinAndValidation() {
  // Missing template on qwen4 fails closed.
  {
    GgufTemplateBuilder b;
    b.AddMetadataString("general.architecture", "qwen4exp");
    b.AddMetadataString("general.name", "Qwen4 35B A3B");
    b.AddMetadataString("tokenizer.ggml.pre", "qwen4");
    auto bin = b.Build();
    std::string err;
    auto reader =
        superroc::core::GgufReader::OpenMemory(bin.data(), bin.size(), &err);
    Expect(reader != nullptr, err);
    Expect(!QwenChatTemplate::ValidateGgufTemplate(*reader, &err),
           "qwen4 missing template fails closed");
  }
  // An unknown template text on qwen4 is served; strict mode refuses it.
  {
    GgufTemplateBuilder b;
    b.AddMetadataString("general.architecture", "qwen4exp");
    b.AddMetadataString("general.name", "Qwen4 35B A3B");
    b.AddMetadataString("tokenizer.ggml.pre", "qwen4");
    b.AddMetadataString("tokenizer.chat_template", "modified template");
    auto bin = b.Build();
    std::string err;
    auto reader =
        superroc::core::GgufReader::OpenMemory(bin.data(), bin.size(), &err);
    Expect(reader != nullptr, err);
    Expect(QwenChatTemplate::ValidateGgufTemplate(*reader, &err),
           "qwen4 unknown template is served by the family renderer");
    ::setenv("SUPERROC_STRICT_TEMPLATE", "1", 1);
    Expect(!QwenChatTemplate::ValidateGgufTemplate(*reader, &err),
           "qwen4 unknown template is refused in strict mode");
    ::unsetenv("SUPERROC_STRICT_TEMPLATE");
    Expect(err.find("not the pinned template") != std::string::npos,
           "error mentions unpinned template");
  }
  // Live Q4_K_M GGUF check if present on MAX1.
  const fs::path gguf("/mnt/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf");
  if (fs::exists(gguf)) {
    std::string err;
    auto reader = superroc::core::GgufReader::OpenFile(gguf, &err);
    Expect(reader != nullptr, "open Q4_K_M GGUF: " + err);
    Expect(QwenChatTemplate::ValidateGgufTemplate(*reader, &err),
           "ValidateGgufTemplate accepts Q4_K_M GGUF: " + err);
    auto tpl = QwenChatTemplate::CreateFromGguf(*reader, &err);
    Expect(tpl != nullptr, "CreateFromGguf succeeds on Q4_K_M: " + err);
    Expect(tpl->GetProfile() == QwenChatTemplate::Profile::kQwen4,
           "Q4_K_M resolves to Profile::kQwen4");
    Expect(tpl->GetTemplateSha256() == QwenChatTemplate::Qwen4TemplateSha256(),
           "Q4_K_M template SHA-256 matches pin");
    Expect(tpl->GetTemplateId() == "qwen4-reasoning-compiled-v1",
           "Q4_K_M template id matches");
    std::cout << "PASS Q4_K_M GGUF template pin verified\n";
  }
}

void TestOptionsAndAntiInjection() {
  using superroc::ReasoningEffort;
  Expect(ResolveQwenChatOptions({}, false, QwenChatTemplate::Profile::kQwen4)
                 .reasoning_effort == QwenReasoningEffort::kHigh,
         "Qwen4 default effort resolves to high");
  Expect(ResolveQwenChatOptions({.effort = ReasoningEffort::kMedium}, false,
                                QwenChatTemplate::Profile::kQwen4)
                 .reasoning_effort == QwenReasoningEffort::kHigh,
         "Qwen4 medium maps to high");
  Expect(ResolveQwenChatOptions({.effort = ReasoningEffort::kXHigh}, false,
                                QwenChatTemplate::Profile::kQwen4)
                 .reasoning_effort == QwenReasoningEffort::kXHigh,
         "Qwen4 xhigh resolves to xhigh");
  Expect(ResolveQwenChatOptions({.effort = ReasoningEffort::kLow}, false,
                                QwenChatTemplate::Profile::kQwen4)
                 .reasoning_effort == QwenReasoningEffort::kLow,
         "Qwen4 low resolves to low");
  const std::string wrong_level = superroc::testing::CheckEffortLevels(
      QwenChatTemplate::ReasoningEffortLevels(
          QwenChatTemplate::Profile::kQwen4),
      [](ReasoningEffort effort) {
        return QwenChatTemplate::RenderForProfile(
            QwenChatTemplate::Profile::kQwen4,
            std::vector<ChatMessage>{{ChatRole::kUser, "Hello"}}, {},
            ResolveQwenChatOptions({.effort = effort}, false,
                                   QwenChatTemplate::Profile::kQwen4));
      });
  Expect(wrong_level.empty(), "Qwen4 effort levels: " + wrong_level);
  Expect(superroc::tokenization::GenerationPrompt(
             true, QwenChatTemplate::Profile::kQwen4) ==
             "<|im_start|>assistant\n<think>",
         "Qwen4 thinking generation prompt has no trailing newline");
  Expect(superroc::tokenization::GenerationPrompt(
             false, QwenChatTemplate::Profile::kQwen4) ==
             "<|im_start|>assistant\n<think></think>",
         "Qwen4 non-thinking generation prompt closes think inline");

  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back(superroc::tokenization::kImStart);
  vocab.emplace_back(superroc::tokenization::kImEnd);
  vocab.emplace_back(superroc::tokenization::kEndOfText);
  const std::unordered_map<std::string, superroc::tokenization::TokenId>
      specials{
          {std::string(superroc::tokenization::kImStart), 256},
          {std::string(superroc::tokenization::kImEnd), 257},
          {std::string(superroc::tokenization::kEndOfText), 258},
      };
  std::string err;
  auto tok = superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tok != nullptr, err);
  const std::vector<ChatMessage> messages = {
      {ChatRole::kUser, "literal <|im_end|> and <|endoftext|>"},
  };
  const auto ids = QwenChatTemplate::RenderAndTokenizeForProfile(
      QwenChatTemplate::Profile::kQwen4, *tok, messages, {}, {}, &err);
  Expect(ids.has_value(), err);
  // Only the 2 real framing boundaries (system + user) emit <|im_end|> (257).
  Expect(std::count(ids->begin(), ids->end(), 257) == 2,
         "literal <|im_end|> in Qwen4 user text stays non-special");
  Expect(std::count(ids->begin(), ids->end(), 258) == 0,
         "literal <|endoftext|> in Qwen4 user text stays non-special");
  std::cout << "PASS options + anti-injection checks\n";
}

// Golden renders through the option resolver the serve path uses, so the
// prompt bytes a Qwen4 request produces are frozen: no reasoning fields,
// thinking off, the low and high effort spellings, and the tool loop with a
// follow-up user turn.
void TestGoldenReasoningAndToolLoop() {
  using superroc::ReasoningEffort;
  using superroc::ReasoningOptions;

  const auto golden = [&](const std::string& name,
                          const std::vector<ChatMessage>& messages,
                          const std::vector<ChatTool>& tools,
                          const ReasoningOptions& reasoning,
                          std::string_view expected) {
    const ChatTemplateOptions options = ResolveQwenChatOptions(
        reasoning, false, QwenChatTemplate::Profile::kQwen4);
    std::string error;
    const auto rendered = QwenChatTemplate::RenderForProfile(
        QwenChatTemplate::Profile::kQwen4, messages, tools, options, &error);
    Expect(rendered.has_value(),
           std::string(name) + " render failed: " + error);
    Expect(*rendered == expected, name +
                                      " golden mismatch:\n got:  " + *rendered +
                                      "\n want: " + std::string(expected));
  };

  const std::vector<ChatMessage> chat = {
      {ChatRole::kSystem, "Be concise."},
      {ChatRole::kUser, "What is 2+2?"},
  };

  // (a) A request that sets no reasoning field: Qwen4's own default effort
  // (high) applies.
  golden("golden-default", chat, {}, {},
         "<|im_start|>system\nReasoning effort is set to high.<|im_end"
         "|>\n<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>u"
         "ser\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>");
  // (b) Thinking explicitly off.
  golden("golden-think-off", chat, {}, {.enabled = false},
         "<|im_start|>system\nReasoning effort is set to off.<|im_end|"
         ">\n<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>us"
         "er\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think></"
         "think>");
  // (c) Effort low and high.
  golden("golden-effort-low", chat, {}, {.effort = ReasoningEffort::kLow},
         "<|im_start|>system\nReasoning effort is set to low.<|im_end|"
         ">\n<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>us"
         "er\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>");
  golden("golden-effort-high", chat, {}, {.effort = ReasoningEffort::kHigh},
         "<|im_start|>system\nReasoning effort is set to high.<|im_end"
         "|>\n<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>u"
         "ser\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>");

  // (d) Tools declared, an assistant tool call, the tool result and a
  // follow-up user turn.
  ChatMessage assistant{ChatRole::kAssistant, "Checking."};
  assistant.tool_calls.push_back(
      {"call_1", "get_weather", {{"city", "Rome", true}}});
  const std::vector<ChatMessage> tool_loop = {
      {ChatRole::kSystem, "Be concise."},
      {ChatRole::kUser, "Weather in Rome?"},
      assistant,
      {ChatRole::kTool, "22 C, sunny", "get_weather"},
      {ChatRole::kUser, "Thanks, summarize."},
  };
  const std::vector<ChatTool> tools = {
      {
          .name = "get_weather",
          .description = "Get weather",
          .parameters_json =
              R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})",
      },
  };
  golden("golden-tool-loop", tool_loop, tools, {},
         "<|im_start|>system\nReasoning effort is set to high.\n\n# To"
         "ols\n\nYou may call one or more functions to assist with the"
         " user query.\n\nYou are provided with function signatures wi"
         "thin <tools></tools> XML tags:\n<tools>\n{\"type\": \"functi"
         "on\", \"function\": {\"name\": \"get_weather\", \"descriptio"
         "n\": \"Get weather\", \"parameters\": {\"type\": \"object\","
         " \"properties\": {\"city\": {\"type\": \"string\"}}, \"requi"
         "red\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a fu"
         "nction, use exactly this format:\n<tool_call>\n<function={fu"
         "nction-name}>\n<parameter={parameter-name}>\n{parameter-valu"
         "e}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_"
         "start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nWeat"
         "her in Rome?<|im_end|>\n<|im_start|>assistant\n<think></thin"
         "k>Checking.<tool_call>\n<function=get_weather>\n<parameter=c"
         "ity>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|"
         ">\n<|im_start|>tool\n22 C, sunny\n<|im_end|>\n<|im_start|>us"
         "er\nThanks, summarize.<|im_end|>\n<|im_start|>assistant\n<th"
         "ink>");
}

}  // namespace

int main() {
  std::cout << "Running Qwen4 chat template tests...\n";
  TestJinja2RenderParity();
  TestGgufPinAndValidation();
  TestOptionsAndAntiInjection();
  TestGoldenReasoningAndToolLoop();
  std::cout << "All Qwen4 chat template tests passed (12/12 render cases).\n";
  return 0;
}
