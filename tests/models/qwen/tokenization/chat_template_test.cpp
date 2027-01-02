#include "src/models/qwen/chat_template.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
#include "src/models/maker_model.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen/vision/prompt.hpp"
#include "tests/models/chat_template_golden_helpers.hpp"

using superroc::tokenization::kEndOfText;
using superroc::tokenization::kImagePad;
using superroc::tokenization::kImEnd;
using superroc::tokenization::kImStart;

// The old Qwen scan, without quoted calls: defined beside ScanQwenToolCall in
// the Qwen chat template.
namespace superroc::tokenization {
QwenToolCallScan ScanQwenToolCallWithoutQuotedCalls(std::string_view text);
}  // namespace superroc::tokenization

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

std::string Sha256(std::string_view value) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(value.data());
  return superroc::crypto::Sha256Hex({data, value.size()});
}

std::string ReadText(std::string_view path) {
  std::ifstream input(std::string(path), std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

// Simple in-memory GGUF builder for template tests
class GgufTemplateBuilder {
public:
  GgufTemplateBuilder() {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(static_cast<std::uint32_t>(3));
    tensor_count_pos_ = buffer_.size();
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
    std::size_t rem = buffer_.size() % 32;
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
    std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t tensor_count_pos_{0};
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
};

void TestBasicChatRendering() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();
  Expect(tpl != nullptr, "CreateDefault succeeds");

  std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kSystem,
       "You are a concise assistant.", "", ""},
      {superroc::tokenization::ChatRole::kUser, "What is 2+2?", "", ""},
  };

  superroc::tokenization::ChatTemplateOptions opts;
  opts.add_generation_prompt = true;
  opts.enable_thinking = false;

  std::string err;
  auto rendered = tpl->Render(messages, opts, &err);
  Expect(rendered.has_value(), "Render succeeds: " + err);

  const std::string expected =
      "<|im_start|>system\nYou are a concise assistant.<|im_end|>\n"
      "<|im_start|>user\nWhat is 2+2?<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n\n</think>\n\n";

  Expect(*rendered == expected, "Rendered output matches ChatML golden");
}

void TestThinkingFraming() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();

  std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, "Solve this equation.", "", ""},
      {superroc::tokenization::ChatRole::kAssistant, "The roots are 2 and 3.",
       "", "First let's factor the polynomial."},
  };

  superroc::tokenization::ChatTemplateOptions opts;
  opts.add_generation_prompt = true;
  opts.enable_thinking = true;
  opts.reasoning_strength = "medium";

  auto rendered = tpl->Render(messages, opts);
  Expect(rendered.has_value(), "Render with thinking succeeds");

  const std::string expected =
      "<|im_start|>user\nSolve this equation.<|im_end|>\n"
      "<|im_start|>assistant\n<think>\nFirst let's factor the "
      "polynomial.\n</think>\n\n"
      "The roots are 2 and 3.<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n";

  Expect(*rendered == expected,
         "Rendered output includes thinking blocks and prompt");
}

void TestHistoricalThinkingDoesNotEnableNewThinking() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();
  const std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, "Name one color.", "", ""},
      {superroc::tokenization::ChatRole::kAssistant, "Red", "",
       "I should answer with one color."},
      {superroc::tokenization::ChatRole::kUser, "Name another.", "", ""},
  };

  superroc::tokenization::ChatTemplateOptions opts;
  opts.add_generation_prompt = true;
  opts.enable_thinking = false;
  const auto rendered = tpl->Render(messages, opts);
  Expect(rendered.has_value(), "Historical thinking renders");
  Expect(*rendered ==
             "<|im_start|>user\nName one color.<|im_end|>\n"
             "<|im_start|>assistant\n<think>\nI should answer with one "
             "color.\n</think>\n\nRed<|im_end|>\n"
             "<|im_start|>user\nName another.<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n\n</think>\n\n",
         "Historical reasoning round-trips without changing the next prompt");
}

void TestReasoningEffortAndPreservation() {
  const std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kSystem, "System rules.", "", ""},
      {superroc::tokenization::ChatRole::kDeveloper, "Developer rules.", "",
       ""},
      {superroc::tokenization::ChatRole::kUser, "First question.", "", ""},
      {superroc::tokenization::ChatRole::kAssistant, "First answer.", "",
       "Old private reasoning."},
      {superroc::tokenization::ChatRole::kUser, "Second question.", "", ""},
  };

  superroc::tokenization::ChatTemplateOptions options;
  options.enable_thinking = true;
  options.reasoning_strength = "low";
  options.preserve_thinking = false;
  const auto rendered =
      superroc::tokenization::QwenChatTemplate::Render(messages, options);
  Expect(rendered.has_value(), "Reasoning options render");
  Expect(rendered->find("Reasoning effort is set to low.") != std::string::npos,
         "Low effort instruction is compiled into the system message");
  Expect(rendered->find("System rules.\nDeveloper rules.") != std::string::npos,
         "Leading system and developer messages are merged");
  Expect(rendered->find("Old private reasoning.") == std::string::npos,
         "Historical reasoning is dropped when preservation is disabled");
  Expect(rendered->find("First answer.") != std::string::npos,
         "Visible historical assistant content is retained");
  Expect(rendered->ends_with("<|im_start|>assistant\n<think>\n"),
         "Thinking generation starts inside the reasoning block");
}

void TestMakerOfAFile() {
  using superroc::MakerModel;
  // A model file: what its own template says, not what its name says.
  const auto maker = [](const std::string& name, const std::string& pre,
                        const std::string& text) {
    GgufTemplateBuilder builder;
    builder.AddMetadataString("general.name", name);
    builder.AddMetadataString("tokenizer.ggml.pre", pre);
    if (!text.empty()) {
      builder.AddMetadataString("tokenizer.chat_template", text);
    }
    const auto binary = builder.Build();
    std::string err;
    const auto reader = superroc::core::GgufReader::OpenMemory(
        binary.data(), binary.size(), &err);
    Expect(reader != nullptr, "Effort level GGUF opens");
    return superroc::models::IdentifyMakerModel(*reader);
  };
  std::string reference = ReadText(SUPERROC_QWEN38_CHAT_TEMPLATE_REFERENCE);
  if (reference.ends_with('\n')) {
    reference.pop_back();
  }
  Expect(maker("Qwen3.8-27B", "qwen35", reference) == MakerModel::kQwen38,
         "The pinned Qwen3.8 template");
  Expect(maker("Finetune", "qwen35", reference + " ") == MakerModel::kQwen38,
         "A reworded template that kept the levels");
  Expect(maker("Qwen4-35B-A3B", "qwen4", reference) == MakerModel::kQwen4,
         "The Qwen4 pre-tokenizer selects Qwen4");
  Expect(maker("Qwen3.8-distill", "qwen35",
               "{% if enable_thinking %}<think>{% endif %}") ==
             MakerModel::kUnspecified,
         "A template without levels");
  Expect(maker("Qwen3.5-9B", "qwen35", "") == MakerModel::kUnspecified,
         "No template, no levels");
  // Whether thoughts of earlier questions stay is the maker's choice too.
  Expect(maker("Qwen3.5-9B", "qwen35",
               "{%- if loop.index0 > ns.last_query_index %}<think>") ==
             MakerModel::kQwen35,
         "The rule of the Qwen3.5 template");
  Expect(maker("Qwen3.6-27B", "qwen35",
               "{%- if (preserve_thinking is defined and preserve_thinking is "
               "true) or (loop.index0 > ns.last_query_index) %}<think>") ==
             MakerModel::kQwen35,
         "The rule of the Qwen3.6 template");
  Expect(maker("Qwen3.8-distill", "qwen35",
               "{%- if preserve_thinking is undefined or preserve_thinking is "
               "true or loop.index0 > ns.last_query_index %}<think>") ==
             MakerModel::kUnspecified,
         "The rule of the Qwen3.8 template keeps them");
  {
    using superroc::tokenization::ChatRole;
    const std::vector<superroc::tokenization::ChatMessage> talk = {
        {ChatRole::kUser, "One"},
        {ChatRole::kAssistant, "First", "", "OLD"},
        {ChatRole::kUser, "Two"}};
    const auto render = [&](MakerModel model, std::optional<bool> preserve) {
      return superroc::tokenization::QwenChatTemplate::Render(
                 talk, superroc::tokenization::ResolveChatOptions(
                           superroc::MakerProfileOf(model),
                           {.preserve_thinking = preserve}))
          .value_or("");
    };
    Expect(render(MakerModel::kQwen35, {})
                   .find("<|im_start|>assistant\nFirst<|im_end|>") !=
               std::string::npos,
           "Qwen3.5 leaves an earlier thought and its frame out");
    Expect(render(MakerModel::kQwen35, true).find("<think>\nOLD\n</think>") !=
               std::string::npos,
           "A request keeps it");
    Expect(
        render(MakerModel::kUnspecified, {}).find("OLD") != std::string::npos,
        "Other files keep it");
  }
  // Without levels the prompt says nothing about one.
  using superroc::tokenization::ChatRole;
  const std::vector<superroc::tokenization::ChatMessage> hello = {
      {ChatRole::kUser, "Hello"}};
  const auto text = superroc::tokenization::QwenChatTemplate::Render(
      hello, superroc::tokenization::ResolveChatOptions(
                 superroc::MakerProfileOf(MakerModel::kUnspecified),
                 {.effort = superroc::ReasoningEffort::kLow}));
  Expect(text && text->find("Reasoning effort") == std::string::npos,
         "No sentence about an effort the model was never taught");
}

void TestBoundedOutputLimit() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();

  std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, std::string(2000, 'A'), "", ""},
  };

  superroc::tokenization::ChatTemplateOptions opts;
  opts.max_output_bytes = 100;  // Intentionally tiny limit

  std::string err;
  auto rendered = tpl->Render(messages, opts, &err);
  Expect(!rendered.has_value(),
         "Render fails closed when exceeding max_output_bytes");
  Expect(err.find("exceeds maximum bound") != std::string::npos,
         "Error reports bound exceeded");
}

void TestRenderedPromptBoundFollowsContext() {
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  using superroc::tokenization::ChatTemplateOptions;
  using superroc::tokenization::QwenChatTemplate;
  using superroc::tokenization::RenderedPromptBoundBytes;
  constexpr std::size_t kMiB = 1024ULL * 1024ULL;
  Expect(RenderedPromptBoundBytes(0) == kMiB, "zero context keeps 1 MiB");
  Expect(RenderedPromptBoundBytes(4096) == kMiB,
         "small contexts keep the 1 MiB floor");
  Expect(RenderedPromptBoundBytes(262144) == 262144ULL * 128ULL,
         "native Flash-Next context scales the bound");
  Expect(RenderedPromptBoundBytes(409600) == 409600ULL * 128ULL,
         "extended context scales the bound");
  // ~1.05 MB rendered, far below a 262,144-token context.
  const std::vector<ChatMessage> messages = {
      {ChatRole::kUser, std::string(1100000, 'a'), "", ""}};
  ChatTemplateOptions options;
  Expect(!QwenChatTemplate::Render(messages, options).has_value(),
         "the default 1 MiB bound still refuses");
  options.max_output_bytes = RenderedPromptBoundBytes(262144);
  Expect(QwenChatTemplate::Render(messages, options).has_value(),
         "a context-sized bound admits a prompt the context can hold");
}

// Optional upstream templates, without redistributing a finetune's files.
void TestAgentVenusTemplates(const char* dir) {
  using Template = superroc::tokenization::QwenChatTemplate;
  using Profile = Template::Profile;
  for (const bool small : {true, false}) {
    const auto raw =
        ReadText(std::string(dir) + (small ? "/35.jinja" : "/125.jinja"));
    Expect(!raw.empty(), "Venus template is readable");
    const auto profile = small ? Profile::kQwen4 : Profile::kQwen38Reasoning;
    const auto load = [&](const std::string& text) {
      GgufTemplateBuilder b;
      b.AddMetadataString("tokenizer.ggml.pre", small ? "qwen4" : "qwen35");
      b.AddMetadataString("tokenizer.chat_template", text);
      auto bytes = b.Build();
      std::string error;
      auto reader = superroc::core::GgufReader::OpenMemory(
          bytes.data(), bytes.size(), &error);
      Expect(reader != nullptr, error);
      Expect(Template::ProfileFor(*reader) == profile, "Venus tokenizer");
      return Template::CreateFromGguf(*reader, &error);
    };
    const auto unpinned = [small](const auto& tpl) {
      if (small)
        return !tpl;  // Qwen4 strict mode refuses unknown templates.
      return tpl && tpl->GetProfile() == Profile::kLegacyChatMl;
    };
    ::setenv("SUPERROC_STRICT_TEMPLATE", "1", 1);
    ::unsetenv("SUPERROC_AGENT_VENUS_TEMPLATE");
    Expect(unpinned(load(raw)), "Venus opt-in defaults off");
    ::setenv("SUPERROC_AGENT_VENUS_TEMPLATE", "1", 1);
    const auto tpl = load(raw);
    Expect(tpl && tpl->GetProfile() == profile &&
               tpl->GetTemplateSha256() == Sha256(raw) &&
               Template::CreateDefault(raw)->GetProfile() == profile,
           "Exact Venus template keeps its digest and profile");
    Expect(unpinned(load(raw + " ")), "Modified Venus template stays unpinned");
    ::unsetenv("SUPERROC_AGENT_VENUS_TEMPLATE");
    ::unsetenv("SUPERROC_STRICT_TEMPLATE");
  }
}

void TestGgufTemplateExtraction() {
  GgufTemplateBuilder builder;
  builder.AddMetadataString("general.name", "Qwen3.8-27B");
  std::string reference = ReadText(SUPERROC_QWEN38_CHAT_TEMPLATE_REFERENCE);
  Expect(!reference.empty(), "Pinned Qwen template reference is readable");
  if (reference.ends_with('\n')) {
    reference.pop_back();
  }
  builder.AddMetadataString("tokenizer.chat_template", reference);

  auto binary = builder.Build();

  std::string err;
  auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &err);
  Expect(reader != nullptr, "Reader open succeeds");

  auto tpl =
      superroc::tokenization::QwenChatTemplate::CreateFromGguf(*reader, &err);
  Expect(tpl != nullptr, "Template extracted from GGUF");
  Expect(tpl->GetTemplateString().find("preserve_thinking") !=
             std::string_view::npos,
         "Template string matches GGUF header");
  Expect(
      tpl->GetProfile() ==
          superroc::tokenization::QwenChatTemplate::Profile::kQwen38Reasoning,
      "Recognized Qwen3.8 template profile is classified");
  Expect(tpl->GetTemplateId() == "qwen38-reasoning-compiled-v3",
         "Compiled template version is stable");
  Expect(tpl->GetTemplateSha256().size() == 64,
         "Embedded template provenance is hashed");
  Expect(tpl->GetTemplateSha256() ==
             superroc::tokenization::QwenChatTemplate::OfficialTemplateSha256(),
         "Pinned upstream template hash is recognized exactly");

  // An unpinned Qwen3.8 template is not rejected: the product loads it and
  // renders the generic Qwen ChatML formatter, reporting the observed hash
  // (Some finetunes ship a modified template and must
  // load). Assert that contract and, above all, that the look-alike is never
  // treated as, or labelled with, the pinned reasoning template.
  GgufTemplateBuilder lookalike_builder;
  lookalike_builder.AddMetadataString("general.name", "Qwen3.8-27B");
  const std::string lookalike_template =
      "{% set enable_thinking = true %}{% set preserve_thinking = true %}"
      "<|im_start|><think>";
  lookalike_builder.AddMetadataString("tokenizer.chat_template",
                                      lookalike_template);
  const auto lookalike_binary = lookalike_builder.Build();
  auto lookalike_reader = superroc::core::GgufReader::OpenMemory(
      lookalike_binary.data(), lookalike_binary.size(), &err);
  Expect(lookalike_reader != nullptr, "Look-alike GGUF opens");
  std::string lookalike_err;
  const auto lookalike =
      superroc::tokenization::QwenChatTemplate::CreateFromGguf(
          *lookalike_reader, &lookalike_err);
  Expect(lookalike != nullptr,
         "Unpinned Qwen3.8 template loads with the generic ChatML fallback");
  Expect(
      lookalike->GetProfile() !=
          superroc::tokenization::QwenChatTemplate::Profile::kQwen38Reasoning,
      "An unpinned template is not classified as the pinned reasoning one");
  Expect(lookalike->GetTemplateSha256() !=
             superroc::tokenization::QwenChatTemplate::OfficialTemplateSha256(),
         "The fallback does not claim the pinned upstream template hash");
  Expect(lookalike_err.find("is not pinned") != std::string::npos,
         "The fallback reports the unpinned template");
  Expect(lookalike_err.find(Sha256(lookalike_template)) != std::string::npos,
         "The report names the observed template hash");
}

void TestHuggingFaceRenderedGoldens() {
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  using superroc::tokenization::ChatTemplateOptions;
  using superroc::tokenization::QwenChatTemplate;
  using superroc::tokenization::ResolveQwenChatOptions;

  const std::vector<ChatMessage> base = {
      {ChatRole::kUser, "Name one color.", "", ""},
  };
  const std::vector<ChatMessage> history = {
      {ChatRole::kUser, "Name one color.", "", ""},
      {ChatRole::kAssistant, "Red", "", "I should answer with one color."},
      {ChatRole::kUser, "Name another.", "", ""},
  };
  std::ifstream input = superroc::testing::chat_goldens::OpenGoldens();
  Expect(input.good(), "Template fixture opens");
  const auto fixture = superroc::json::parse(std::string{
      std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()});
  const auto check =
      [&](const std::vector<ChatMessage>& messages,
          const ChatTemplateOptions& options, std::string_view name,
          std::span<const superroc::tokenization::ChatTool> tools = {}) {
        const auto rendered =
            QwenChatTemplate::Render(messages, tools, options);
        Expect(rendered.has_value(), "Qwen Hugging Face golden renders");
        const auto expected =
            superroc::testing::chat_goldens::GoldenCase(fixture, "qwen", name)
                .member_str("rendered_sha256");
        Expect(Sha256(*rendered) == expected,
               "Qwen rendered bytes match the pinned Hugging Face golden");
      };

  ChatTemplateOptions options;
  check(base, options, "thinking_xhigh");
  check(base, ResolveQwenChatOptions({}), "thinking_xhigh");
  options.enable_thinking = false;
  check(base, options, "chat");

  options.enable_thinking = true;
  options.reasoning_strength = "low";
  check(base, options, "thinking_low");
  options.reasoning_strength = "medium";
  check(base, options, "thinking_medium");
  options.reasoning_strength = "xhigh";
  check(base, options, "thinking_xhigh");
  for (const auto effort :
       {superroc::ReasoningEffort::kLow, superroc::ReasoningEffort::kMedium,
        superroc::ReasoningEffort::kXHigh}) {
    const auto resolved = ResolveQwenChatOptions({.effort = effort});
    const auto expected = effort == superroc::ReasoningEffort::kLow ? "low"
                          : effort == superroc::ReasoningEffort::kMedium
                              ? "medium"
                              : "xhigh";
    options.reasoning_strength = expected;
    Expect(resolved.enable_thinking && resolved.preserve_thinking,
           "Effort selection retains official thinking/history defaults");
    Expect(QwenChatTemplate::Render(base, resolved) ==
               QwenChatTemplate::Render(base, options),
           "Shared CLI/server effort resolution matches the native template");
  }
  check(base,
        ResolveQwenChatOptions(
            {.enabled = false, .effort = superroc::ReasoningEffort::kLow}),
        "chat");

  options.reasoning_strength = "medium";
  options.preserve_thinking = false;
  check(history, options, "history_drop");
  options.enable_thinking = false;
  options.preserve_thinking = true;
  check(history, options, "history_preserve");
  const std::vector<superroc::tokenization::ChatTool> tools = {
      {.name = "get_weather",
       .description = "Get weather",
       .parameters_json =
           R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"}};
  std::vector<ChatMessage> system_tools{{ChatRole::kSystem, "Be concise."},
                                        base[0]};
  check(system_tools, {}, "system_tools", tools);
  system_tools.insert(system_tools.begin() + 1,
                      {ChatRole::kDeveloper, "Use metric units."});
  check(system_tools, {}, "developer_tools", tools);

  auto image = std::make_shared<const std::vector<std::uint8_t>>(1, 0);
  std::vector<ChatMessage> vision{
      {ChatRole::kUser, "\u2003 before  after \u00a0"},
      {ChatRole::kAssistant, "Done."},
      {ChatRole::kUser, " \t \n"}};
  vision[0].images.push_back({std::string("\u2003 before ").size(), image});
  vision[2].images.push_back({2, image});
  options = {};
  options.enable_thinking = false;
  check(vision, options, "vision_whitespace");
  options.add_vision_id = true;
  check(vision, options, "vision_ids");
  std::vector<std::size_t> offsets;
  const auto rendered =
      QwenChatTemplate::Render(vision, {}, options, nullptr, &offsets);
  Expect(offsets.size() == 2, "Every image retains a placeholder offset");
  for (const auto offset : offsets)
    Expect(rendered->substr(offset, 13) == kImagePad,
           "Image offsets follow whitespace trimming and Picture prefixes");

  ChatMessage call{ChatRole::kAssistant, "", "", "Use the tool."};
  call.tool_calls.push_back({.name = "get_weather",
                             .arguments = {{.name = "city", .value = "Rome"}}});
  options = {};
  options.reasoning_strength = "medium";
  options.preserve_thinking = false;
  check(
      {base[0], call, {ChatRole::kUser, "<tool_response>21 C</tool_response>"}},
      options, "tool_loop_preserve");
  for (const auto role : {ChatRole::kSystem, ChatRole::kDeveloper}) {
    const std::vector<ChatMessage> late{{ChatRole::kSystem, "Be concise."},
                                        history[0],
                                        history[1],
                                        {role, "Late instructions"},
                                        history[2]};
    const std::vector<ChatMessage> without{late[0], late[1], late[2], late[4]};
    const auto rendered = QwenChatTemplate::Render(late, tools, options);
    auto expected = QwenChatTemplate::Render(without, tools, options);
    Expect(rendered && expected, "Late system/developer messages render");
    // Everything else is as without the message, the leading turn included.
    const auto question = expected->rfind("<|im_start|>user\n");
    expected->insert(question,
                     "<|im_start|>system\nLate instructions<|im_end|>\n");
    Expect(*rendered == *expected,
           "Late system/developer messages are a turn where they were sent");
  }
  // The reference refuses a chat without a user message; clients send them.
  for (const auto& [role, turn] : {std::pair{ChatRole::kSystem, "system"},
                                   std::pair{ChatRole::kDeveloper, "system"},
                                   std::pair{ChatRole::kAssistant, "assistant"},
                                   std::pair{ChatRole::kTool, "user"}}) {
    std::string error;
    const auto alone = QwenChatTemplate::Render(
        std::vector<ChatMessage>{{role, "No user query"}}, {}, &error);
    const auto start = alone ? alone->find(std::string("<|im_start|>") + turn)
                             : std::string::npos;
    Expect(alone && start < alone->find("No user query") &&
               alone->find("No user query") != std::string::npos,
           std::string("A chat with only this message renders: ") + turn + " " +
               error);
  }
  Expect(QwenChatTemplate::Render(
             std::vector<ChatMessage>{
                 {ChatRole::kUser, "<tool_response>result</tool_response>"}})
             .has_value(),
         "A wrapped tool response alone renders");
}

void TestRenderAndTokenize() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();

  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  vocab.emplace_back("<think>");
  vocab.emplace_back("</think>");

  std::unordered_map<std::string, superroc::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {"<think>", 258},
      {"</think>", 259},
  };

  std::string err;
  auto tokenizer = superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tokenizer != nullptr, "Tokenizer initialized");

  std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, "Hello", "", ""},
  };

  superroc::tokenization::ChatTemplateOptions opts;
  opts.add_generation_prompt = true;

  opts.enable_thinking = false;
  auto token_ids = tpl->RenderAndTokenize(*tokenizer, messages, opts, &err);
  Expect(token_ids.has_value(), "RenderAndTokenize succeeds: " + err);
  Expect(!token_ids->empty(), "Token IDs not empty");

  auto decoded = tokenizer->Decode(*token_ids);
  const std::string expected =
      "<|im_start|>user\nHello<|im_end|>\n"
      "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  Expect(decoded == expected, "Decoded tokens match rendered prompt exactly");
}

// Issue #383: message text is text. A client that sends the characters of a
// vocabulary token must not inject that control token into the prompt — an
// injected `<|im_end|>` is a turn end sitting in the middle of a conversation,
// which is what the model then imitates. The literal characters still reach
// the model, and the framing around them stays framing.
void TestContentSpellingATokenIsNotParsedAsOne() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();

  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  vocab.emplace_back("<think>");
  vocab.emplace_back("</think>");

  vocab.emplace_back(kEndOfText);

  std::unordered_map<std::string, superroc::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {"<think>", 258},
      {"</think>", 259},
      {std::string(kEndOfText), 260},
  };

  std::string err;
  auto tokenizer = superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tokenizer != nullptr, "Tokenizer initialized: " + err);

  const std::string text =
      "the vocabulary token `<|endoftext|>` is written here as prose, and the "
      "thinking phase ends with `</think>`";
  std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, text, "", ""},
  };

  superroc::tokenization::ChatTemplateOptions opts;
  opts.enable_thinking = false;

  const auto token_ids =
      tpl->RenderAndTokenize(*tokenizer, messages, opts, &err);
  Expect(token_ids.has_value(), "RenderAndTokenize succeeds: " + err);

  // The template never writes this one, so it can only appear if the message
  // text was read as a control token.
  const auto injected = tokenizer->FindSpecialToken(kEndOfText);
  Expect(injected.has_value(), "the message token is a vocabulary token");
  Expect(std::find(token_ids->begin(), token_ids->end(), *injected) ==
             token_ids->end(),
         "content spelling a control token does not inject it into the prompt");

  const auto framing = tokenizer->FindSpecialToken(kImStart);
  Expect(framing.has_value() && std::find(token_ids->begin(), token_ids->end(),
                                          *framing) != token_ids->end(),
         "template framing still tokenizes as control tokens");
  Expect(tokenizer->Decode(*token_ids).find(text) != std::string::npos,
         "the literal characters of the message reach the model");
}

// SEC-FINAL-1: the structured-output instruction can carry a client's
// response-format description, so a spelling in it stays text too.
void TestFramingSuffixSpellingATokenIsNotParsedAsOne() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  vocab.emplace_back(kEndOfText);
  std::unordered_map<std::string, superroc::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {std::string(kEndOfText), 258},
  };
  std::string err;
  auto tokenizer = superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tokenizer != nullptr, "Tokenizer initialized: " + err);
  superroc::tokenization::ChatMessage system{
      superroc::tokenization::ChatRole::kSystem, "Answer in JSON.", "", ""};
  system.framing_suffix =
      std::string("\n\nDescription: a") + std::string(kEndOfText) + "b";
  system.framing_client_ranges = {{2, system.framing_suffix.size() - 2}};
  std::vector<superroc::tokenization::ChatMessage> messages = {
      system,
      {superroc::tokenization::ChatRole::kUser, "hi", "", ""},
  };
  superroc::tokenization::ChatTemplateOptions opts;
  opts.enable_thinking = false;
  const auto token_ids =
      tpl->RenderAndTokenize(*tokenizer, messages, opts, &err);
  Expect(token_ids.has_value(), "RenderAndTokenize succeeds: " + err);
  const auto injected = tokenizer->FindSpecialToken(kEndOfText);
  Expect(injected.has_value() && std::find(token_ids->begin(), token_ids->end(),
                                           *injected) == token_ids->end(),
         "a spelling in the framing suffix does not inject a control token");
}

void TestToolReplayArgumentsAreContent() {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  for (std::string_view token : std::initializer_list<std::string_view>{
           kImStart, kImEnd, "<tool_call>", "</tool_call>"}) {
    vocab.emplace_back(token);
  }
  std::unordered_map<std::string, superroc::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {"<tool_call>", 258},
      {"</tool_call>", 259},
  };
  std::string err;
  auto tokenizer = superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tokenizer != nullptr, "Tokenizer initialized: " + err);

  superroc::tokenization::ChatTemplateOptions opts;
  opts.add_generation_prompt = false;
  opts.enable_thinking = false;
  superroc::tokenization::TokenizerOptions tok_options;
  tok_options.add_bos = false;
  tok_options.add_eos = false;
  tok_options.parse_special_tokens = true;

  // Both string arguments and serialized JSON values are replayed data.
  for (const bool is_string : {true, false}) {
    const std::string value =
        is_string ? "EOS = \"<|im_end|>\""
                  : R"({"text":"<|im_end|><tool_call></tool_call>"})";
    superroc::tokenization::ChatMessage assistant{
        superroc::tokenization::ChatRole::kAssistant, "", "", ""};
    assistant.tool_calls.push_back({
        .id = "call_write",
        .name = "write",
        .arguments = {{.name = "content",
                       .value = value,
                       .is_string = is_string}},
    });
    const std::vector<superroc::tokenization::ChatMessage> messages = {
        {superroc::tokenization::ChatRole::kUser, "Write this file.", "", ""},
        std::move(assistant),
        {superroc::tokenization::ChatRole::kTool, value, "", ""},
    };
    std::vector<superroc::tokenization::ContentSpan> spans;
    const auto rendered = superroc::tokenization::QwenChatTemplate::Render(
        messages, {}, opts, &err, nullptr, nullptr, &spans);
    Expect(rendered.has_value(), "Tool replay renders: " + err);
    const auto argument_offset = rendered->find(value);
    const auto result_offset =
        rendered->find(value, argument_offset + value.size());
    Expect(argument_offset != std::string::npos &&
               result_offset != std::string::npos,
           "The argument and result retain their literal bytes");
    const auto argument =
        superroc::tokenization::QwenChatTemplate::EncodeRendered(
            *tokenizer, *rendered, argument_offset,
            argument_offset + value.size(), spans, tok_options);
    const auto result =
        superroc::tokenization::QwenChatTemplate::EncodeRendered(
            *tokenizer, *rendered, result_offset, result_offset + value.size(),
            spans, tok_options);
    auto text_options = tok_options;
    text_options.parse_special_tokens = false;
    Expect(argument == result &&
               argument == tokenizer->Encode(value, text_options),
           "Replayed argument token IDs match tool-result text, including "
           "literal EOS");

    const auto direct =
        superroc::tokenization::QwenChatTemplate::RenderAndTokenize(
            *tokenizer, messages, opts, &err);
    Expect(direct.has_value(), "Tool replay tokenizes: " + err);
    const auto prepared = superroc::models::qwen::vision::Prepare(
        *tokenizer, messages, {}, opts, {}, 1024);
    Expect(prepared.tokens == *direct,
           "Serving and direct tokenization agree on replayed arguments");
    Expect(tokenizer->Decode(*direct) == *rendered,
           "Replay preserves the rendered conversation exactly");
    Expect(std::count(direct->begin(), direct->end(), 257) == 3,
           "Only actual message boundaries become end-of-turn tokens");
    Expect(std::count(direct->begin(), direct->end(), 258) == 1 &&
               std::count(direct->begin(), direct->end(), 259) == 1,
           "Native tool-call tags stay framing while argument spellings stay "
           "text");
  }
}

void TestNewLiteralTokenDoesNotRetokenizeHistory() {
  using namespace superroc::tokenization;
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  for (std::string_view token : std::initializer_list<std::string_view>{
           kImStart, kImEnd, "<tool_call>", "</tool_call>", ".\n"})
    vocab.emplace_back(token);
  const std::vector<std::string> merges = {". \n"};
  const std::unordered_map<std::string, TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {"<tool_call>", 258},
      {"</tool_call>", 259}};
  std::string error;
  auto tokenizer =
      QwenTokenizer::CreateFromVocabulary(vocab, merges, specials, &error);
  Expect(tokenizer != nullptr, "Tokenizer with boundary merge: " + error);
  ChatMessage assistant{ChatRole::kAssistant, ""};
  assistant.tool_calls.push_back(
      {.id = "read-1",
       .name = "read",
       .arguments = {{.name = "path", .value = "file"}}});
  std::vector<ChatMessage> history{{ChatRole::kUser, "Read the file."},
                                   assistant,
                                   {ChatRole::kTool, "Done."}};
  ChatTemplateOptions options;
  options.add_generation_prompt = false;
  options.enable_thinking = false;
  const auto before =
      QwenChatTemplate::RenderAndTokenize(*tokenizer, history, options);
  Expect(before.has_value(), "History tokenizes");
  Expect(
      std::find(before->begin(), before->end(), 260) != before->end(),
      "Fixture merges content punctuation with the following framing newline");
  history.push_back({ChatRole::kUser, "The literal text <tool_call> is data."});
  const auto after =
      QwenChatTemplate::RenderAndTokenize(*tokenizer, history, options);
  Expect(
      after && after->size() > before->size() &&
          std::equal(before->begin(), before->end(), after->begin()),
      "A new literal control spelling leaves every historical token unchanged");
  Expect(std::count(before->begin(), before->end(), 258) ==
             std::count(after->begin(), after->end(), 258),
         "Literal spelling does not add a structural tool opener");
}

/// The server prepares every request through models::qwen::vision::Prepare,
/// text-only ones included, so the reading of message content as text (#383)
/// has to hold there too. The synthetic vocabulary and the message are the ones
/// the template test above uses: the same conversation must tokenize the same
/// way whichever entry point reads it.
void TestVisionPreparationReadsContentAsText() {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  vocab.emplace_back("<think>");
  vocab.emplace_back("</think>");
  vocab.emplace_back(kEndOfText);

  std::unordered_map<std::string, superroc::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {"<think>", 258},
      {"</think>", 259},
      {std::string(kEndOfText), 260},
  };

  std::string err;
  auto tokenizer = superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tokenizer != nullptr, "Tokenizer initialized: " + err);

  const std::string text = "Literal <|endoftext|> text";
  std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, text, "", ""},
  };
  superroc::tokenization::ChatTemplateOptions opts;
  opts.enable_thinking = false;

  const auto injected = tokenizer->FindSpecialToken(kEndOfText);
  Expect(injected.has_value(), "the message token is a vocabulary token");

  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();
  const auto direct = tpl->RenderAndTokenize(*tokenizer, messages, opts, &err);
  Expect(direct.has_value(), "RenderAndTokenize succeeds: " + err);
  Expect(std::find(direct->begin(), direct->end(), *injected) == direct->end(),
         "the template path does not inject the control token");

  // No images, which is the common case: the serving path still goes through
  // the vision preparation, and it must read the message as text as well.
  const auto prepared = superroc::models::qwen::vision::Prepare(
      *tokenizer, messages, {}, opts, {}, 512);
  Expect(std::find(prepared.tokens.begin(), prepared.tokens.end(), *injected) ==
             prepared.tokens.end(),
         "vision::Prepare does not inject a control token a message spelled");
  Expect(!prepared.tokens.empty() &&
             tokenizer->Decode(prepared.tokens).find(text) != std::string::npos,
         "the literal characters of the message reach the model");

  const auto framing = tokenizer->FindSpecialToken(kImStart);
  Expect(framing.has_value() &&
             std::find(prepared.tokens.begin(), prepared.tokens.end(),
                       *framing) != prepared.tokens.end(),
         "template framing still tokenizes as control tokens");
}

/// A picture in the message changes the framing the prompt is built from, and
/// the content around it still reads as text. The preparation walks an
/// image-bearing prompt in slices, so the helper is asked here with those same
/// boundaries, image placeholders included. Decoding the picture itself needs
/// the model's projector, which this test has no reason to carry: the
/// image-inputs functional suite covers that path end to end.
void TestEncodeRenderedReadsImageContentAsText() {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  for (std::string_view token : std::initializer_list<std::string_view>{
           kImStart, kImEnd, "<think>", "</think>", kEndOfText, kImagePad}) {
    vocab.emplace_back(token);
  }

  std::unordered_map<std::string, superroc::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {"<think>", 258},
      {"</think>", 259},
      {std::string(kEndOfText), 260},
      {std::string(kImagePad), 261},
  };

  std::string err;
  auto tokenizer = superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tokenizer != nullptr, "Tokenizer initialized: " + err);

  const std::string text = "Literal <|endoftext|> text";
  std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, text, "", ""},
  };
  // Rendering only, so the placeholder is enough: nothing decodes these bytes.
  messages.back().images.push_back(
      {0, std::make_shared<const std::vector<std::uint8_t>>(1, 0)});
  superroc::tokenization::ChatTemplateOptions opts;
  opts.enable_thinking = false;

  const auto injected = tokenizer->FindSpecialToken(kEndOfText);
  const auto framing = tokenizer->FindSpecialToken(kImStart);
  Expect(injected.has_value() && framing.has_value(),
         "the message and framing tokens are vocabulary tokens");

  std::vector<std::size_t> offsets;
  std::vector<superroc::tokenization::ContentSpan> spans;
  const auto rendered = superroc::tokenization::QwenChatTemplate::Render(
      messages, {}, opts, &err, &offsets, nullptr, &spans);
  Expect(rendered.has_value(), "an image-bearing prompt renders: " + err);
  Expect(offsets.size() == 1 &&
             rendered->substr(offsets[0], std::string_view(kImagePad).size()) ==
                 kImagePad,
         "the picture becomes an image placeholder");

  superroc::tokenization::TokenizerOptions tok_options;
  tok_options.add_bos = false;
  tok_options.add_eos = false;
  tok_options.parse_special_tokens = true;
  const auto encode = [&](std::size_t begin, std::size_t end) {
    return superroc::tokenization::QwenChatTemplate::EncodeRendered(
        *tokenizer, *rendered, begin, end, spans, tok_options);
  };
  const auto whole = encode(0, rendered->size());
  const auto up_to_image = encode(0, offsets[0]);
  const auto after_image = encode(offsets[0] + 13, rendered->size());
  const auto count =
      [&](const std::vector<superroc::tokenization::TokenId>& ids) {
        return std::count(ids.begin(), ids.end(), *injected);
      };
  std::cout << "  image-bearing prompt: " << rendered->size() << " bytes, "
            << whole.size() << " tokens whole, " << up_to_image.size()
            << " before the picture, " << after_image.size()
            << " after; injected " << count(whole) << "/" << count(up_to_image)
            << "/" << count(after_image) << "\n";

  Expect(
      count(whole) == 0 && count(up_to_image) == 0 && count(after_image) == 0,
      "no slice of an image-bearing prompt injects a token the message "
      "spelled");
  Expect(std::find(whole.begin(), whole.end(), *framing) != whole.end(),
         "template framing still tokenizes as control tokens with a picture");
  Expect(
      tokenizer->Decode(whole).find(text) != std::string::npos,
      "the literal characters of the message reach the model with a picture");
}

void TestChatCorpusConformance() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();

  // Test Case 1: single turn user
  {
    std::vector<superroc::tokenization::ChatMessage> msgs = {
        {superroc::tokenization::ChatRole::kUser, "Hello, Strix Halo!", "",
         ""}};
    superroc::tokenization::ChatTemplateOptions opts;
    opts.add_generation_prompt = true;
    opts.enable_thinking = false;
    auto res = tpl->Render(msgs, opts);
    Expect(res.has_value() && *res ==
                                  "<|im_start|>user\nHello, Strix "
                                  "Halo!<|im_end|>\n<|im_start|>assistant\n"
                                  "<think>\n\n</think>\n\n",
           "Case 1 single_turn_user matches golden");
  }

  // Test Case 2: tool message
  {
    std::vector<superroc::tokenization::ChatMessage> msgs = {
        {superroc::tokenization::ChatRole::kUser, "Fetch weather.", "", ""},
        {superroc::tokenization::ChatRole::kTool,
         "{\"temp\": 22, \"city\": \"Rome\"}", "", ""}};
    superroc::tokenization::ChatTemplateOptions opts;
    opts.add_generation_prompt = true;
    opts.enable_thinking = false;
    auto res = tpl->Render(msgs, opts);
    Expect(res.has_value() &&
               *res ==
                   "<|im_start|>user\nFetch "
                   "weather.<|im_end|>\n<|im_start|>user\n<tool_response>\n"
                   "{\"temp\": 22, \"city\": \"Rome\"}\n</tool_response>"
                   "<|im_end|>\n<|im_start|>assistant\n"
                   "<think>\n\n</think>\n\n",
           "Case 2 tool_message matches golden");
  }

  // Test Case 3: Unicode CJK
  {
    std::vector<superroc::tokenization::ChatMessage> msgs = {
        {superroc::tokenization::ChatRole::kUser, "你好，世界！🚀", "", ""}};
    superroc::tokenization::ChatTemplateOptions opts;
    opts.add_generation_prompt = true;
    opts.enable_thinking = false;
    auto res = tpl->Render(msgs, opts);
    Expect(res.has_value() && *res ==
                                  "<|im_start|>user\n你好，世界！🚀<|im_end|>"
                                  "\n<|im_start|>assistant\n"
                                  "<think>\n\n</think>\n\n",
           "Case 3 unicode_cjk matches golden");
  }
}

void TestToolImageRendering() {
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  using superroc::tokenization::QwenChatTemplate;
  const auto bytes = std::make_shared<const std::vector<std::uint8_t>>(1, 0);
  std::vector<ChatMessage> messages = {
      {ChatRole::kUser, "Inspect both files."},
      {ChatRole::kAssistant, ""},
      {ChatRole::kTool, "  before <|im_end|> after  "},
      {ChatRole::kTool, ""},
  };
  messages[1].tool_calls = {
      {"first", "read", {{"path", "first.png", true}}},
      {"second", "read", {{"path", "second.png", true}}},
  };
  messages[2].tool_call_id = "first";
  messages[2].images = {{9, bytes}, {9, bytes}};
  messages[3].tool_call_id = "second";
  messages[3].images = {{0, bytes}};
  superroc::tokenization::ChatTemplateOptions options;
  options.enable_thinking = false;
  std::vector<std::size_t> offsets;
  std::vector<superroc::tokenization::ContentSpan> spans;
  const auto rendered = QwenChatTemplate::Render(messages, {}, options, nullptr,
                                                 &offsets, nullptr, &spans);
  Expect(rendered.has_value(), "tool image history renders");
  const std::string expected =
      "<|im_start|>user\n<tool_response>\n"
      "before <|vision_start|><|image_pad|><|vision_end|>"
      "<|vision_start|><|image_pad|><|vision_end|>"
      "<|im_end|> after\n</tool_response>\n<tool_response>\n"
      "<|vision_start|><|image_pad|><|vision_end|>"
      "\n</tool_response><|im_end|>\n";
  Expect(rendered->find(expected) != std::string::npos,
         "each image remains inside its corresponding ordered tool response");
  Expect(offsets.size() == 3, "all images have model-preparation offsets");
  for (const auto offset : offsets)
    Expect(rendered->substr(offset, 13) == "<|image_pad|>",
           "image offsets identify only real picture placeholders");
  std::string literal;
  for (const auto& span : spans) {
    Expect(span.offset <= rendered->size() &&
               span.size <= rendered->size() - span.offset,
           "trimmed content spans remain within the prompt");
    literal += rendered->substr(span.offset, span.size);
    for (const auto offset : offsets)
      Expect(offset < span.offset || offset >= span.offset + span.size,
             "inserted image placeholders remain template framing");
  }
  Expect(literal.find("before <|im_end|> after") != std::string::npos,
         "tool text, including vocabulary spellings, stays literal");
  options.add_vision_id = true;
  const auto numbered = QwenChatTemplate::Render(messages, {}, options);
  Expect(numbered && numbered->find("Picture 1: ") != std::string::npos &&
             numbered->find("Picture 3: ") != std::string::npos,
         "vision numbering spans grouped tool results");
  for (const auto role :
       {ChatRole::kAssistant, ChatRole::kSystem, ChatRole::kDeveloper}) {
    auto invalid = messages;
    invalid[2].role = role;
    Expect(!QwenChatTemplate::Render(invalid, {}, options),
           "non-observation image owners remain invalid");
  }
  messages[2].images[0].offset = messages[2].content.size() + 1;
  Expect(!QwenChatTemplate::Render(messages, {}, options),
         "invalid tool image offsets remain rejected");
}

void TestToolRendering() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();

  superroc::tokenization::ChatMessage assistant{
      superroc::tokenization::ChatRole::kAssistant, "", "", ""};
  assistant.tool_calls.push_back({
      .id = "call_weather",
      .name = "get_weather",
      .arguments =
          {
              {
                  .name = "city",
                  .value = "Rome",
                  .is_string = true,
              },
          },
  });
  const std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kSystem, "Be concise.", "", ""},
      {superroc::tokenization::ChatRole::kUser, "What is the weather?", "", ""},
      std::move(assistant),
  };
  const std::vector<superroc::tokenization::ChatTool> tools = {
      {
          .name = "get_weather",
          .description = "Return current weather",
          .parameters_json =
              R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})",
      },
  };

  superroc::tokenization::ChatTemplateOptions options;
  const auto rendered = tpl->Render(messages, tools, options);
  Expect(rendered.has_value(), "Tool-aware render succeeds");
  Expect(rendered->find("# Tools") != std::string::npos,
         "Tool prompt is rendered");
  Expect(rendered->find(R"("name": "get_weather")") != std::string::npos,
         "Tool schema is rendered");
  Expect(rendered->find("<function=get_weather>") != std::string::npos,
         "Assistant tool call uses native Qwen syntax");
  Expect(rendered->find("<parameter=city>\nRome\n</parameter>") !=
             std::string::npos,
         "Tool arguments use native Qwen syntax");
  Expect(rendered->find("You must call at least one available function") ==
             std::string::npos,
         "Tool requirements are enforced by the grammar, not the prompt");
}

void TestToolReplayPreservesGeneratedPrefix() {
  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();

  constexpr std::string_view kGeneratedText =
      "<think>\nI should read the requested file.\n</think>\n\n";
  superroc::tokenization::ChatMessage assistant{
      superroc::tokenization::ChatRole::kAssistant, "", "",
      "I should read the requested file."};
  assistant.tool_calls.push_back({
      .id = "call_read",
      .name = "read",
      .arguments =
          {
              {
                  .name = "path",
                  .value = "/etc/hostname",
                  .is_string = true,
              },
          },
  });

  const std::vector<superroc::tokenization::ChatMessage> messages = {
      {superroc::tokenization::ChatRole::kUser, "Read the file."},
      std::move(assistant),
  };
  superroc::tokenization::ChatTemplateOptions options;
  options.add_generation_prompt = false;
  options.enable_thinking = false;

  const auto rendered = tpl->Render(messages, options);
  Expect(rendered.has_value(), "Assistant tool replay renders");

  const std::string generated =
      std::string(kGeneratedText) +
      "<tool_call>\n<function=read>\n<parameter=path>\n/etc/hostname\n"
      "</parameter>\n</function>\n</tool_call>";
  const std::string expected =
      "<|im_start|>user\nRead the file.<|im_end|>\n"
      "<|im_start|>assistant\n" +
      generated + "<|im_end|>\n";
  Expect(*rendered == expected,
         "Structured tool replay is byte-identical to generated syntax");
}

// Serving checkpoints a thinking prompt for reuse by the next turn. When that
// turn replays the assistant without reasoning, the generation suffix
// "<think>\n" is re-rendered as "<think>\n\n", which BPE merges into one
// token: the full prompt is no longer a token prefix, the prompt before the
// generation suffix still is.
void TestEmptyReasoningReplayChangesThinkingSuffixTokens() {
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  using superroc::tokenization::TokenId;

  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  vocab.emplace_back("<think>");
  vocab.emplace_back("</think>");
  vocab.emplace_back("\n\n");
  const std::vector<std::string> merges = {"\n \n"};
  const std::unordered_map<std::string, TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {"<think>", 258},
      {"</think>", 259},
  };
  std::string error;
  const auto tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
          vocab, merges, specials, &error);
  Expect(tokenizer != nullptr, "Tokenizer with a newline merge: " + error);

  const auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();
  superroc::tokenization::ChatTemplateOptions options;
  options.add_generation_prompt = true;
  options.enable_thinking = true;
  options.preserve_thinking = true;

  const std::vector<ChatMessage> first = {{ChatRole::kUser, "Hello"}};
  const auto prompt =
      tpl->RenderAndTokenize(*tokenizer, first, options, &error);
  Expect(prompt.has_value(), "First turn tokenizes: " + error);
  const auto suffix = tokenizer->Encode(
      superroc::tokenization::GenerationPrompt(options.enable_thinking),
      {.add_bos = false, .add_eos = false, .parse_special_tokens = true});
  Expect(prompt->size() > suffix.size() &&
             std::equal(
                 suffix.begin(), suffix.end(),
                 prompt->end() - static_cast<std::ptrdiff_t>(suffix.size())),
         "First turn ends with the thinking generation suffix");

  const auto is_prefix = [](std::span<const TokenId> prefix,
                            std::span<const TokenId> tokens) {
    return prefix.size() <= tokens.size() &&
           std::equal(prefix.begin(), prefix.end(), tokens.begin());
  };
  const auto next_turn = [&](std::string thought) {
    const std::vector<ChatMessage> messages = {
        {ChatRole::kUser, "Hello"},
        {ChatRole::kAssistant, "Hi", "", std::move(thought)},
        {ChatRole::kUser, "Again"},
    };
    const auto tokens =
        tpl->RenderAndTokenize(*tokenizer, messages, options, &error);
    Expect(tokens.has_value(), "Next turn tokenizes: " + error);
    return *tokens;
  };
  const auto stable =
      std::span<const TokenId>(*prompt).first(prompt->size() - suffix.size());

  const auto dropped = next_turn("");
  Expect(!is_prefix(*prompt, dropped),
         "Empty reasoning replay merges the suffix newline");
  Expect(is_prefix(stable, dropped),
         "Prompt before the generation suffix survives empty reasoning");

  const auto replayed = next_turn("Greeting.");
  Expect(is_prefix(*prompt, replayed),
         "Replayed reasoning keeps the full prompt as a prefix");
}

void TestStableBoundaryPrecedesReplacedFinalUserTurn() {
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  using superroc::tokenization::QwenChatTemplate;

  superroc::tokenization::ChatTemplateOptions options;
  options.add_generation_prompt = true;
  const auto render = [&](const std::vector<ChatMessage>& messages) {
    std::size_t stable = 0;
    auto text = QwenChatTemplate::Render(messages, {}, options, nullptr,
                                         nullptr, &stable);
    Expect(text.has_value(), "conversation renders");
    return std::pair{*text, stable};
  };
  const std::vector<ChatMessage> history = {
      {ChatRole::kSystem, "You are an agent."},
      {ChatRole::kUser, "Start the task."},
      {ChatRole::kAssistant, "Reading."},
      {ChatRole::kTool, "file contents"},
  };
  // Each request ends with per-turn context that the next request replaces.
  auto first = history;
  first.push_back({ChatRole::kUser, "Runtime context, turn 1."});
  auto second = history;
  second.push_back({ChatRole::kAssistant, "Done."});
  second.push_back({ChatRole::kUser, "Runtime context, turn 2."});
  const auto [first_text, first_stable] = render(first);
  const auto [second_text, second_stable] = render(second);
  Expect(first_stable < first_text.size() &&
             first_text.compare(first_stable, 12, kImStart) == 0,
         "boundary starts the final user turn");
  Expect(second_text.starts_with(first_text.substr(0, first_stable)),
         "boundary prefixes a request that replaces the final user turn");
  Expect(second_stable > first_stable, "boundary advances with the history");

  // A client that keeps the user turn still finds the boundary as a prefix.
  auto kept = first;
  kept.push_back({ChatRole::kAssistant, "Done."});
  kept.push_back({ChatRole::kUser, "Next."});
  const auto [kept_text, kept_stable] = render(kept);
  Expect(kept_text.starts_with(first_text.substr(0, first_stable)),
         "boundary prefixes an appended conversation");
  // A user turn after an assistant reply is ordinary chat: it is kept, so the
  // boundary stays before the generation prompt.
  Expect(kept_text.compare(kept_stable, std::string::npos,
                           superroc::tokenization::GenerationPrompt(
                               options.enable_thinking)) == 0,
         "ordinary chat keeps the boundary before the generation prompt");

  // Context sent as a second user message after the real query also moves it.
  auto query = history;
  query.push_back({ChatRole::kAssistant, "Done."});
  query.push_back({ChatRole::kUser, "Real question."});
  query.push_back({ChatRole::kUser, "Runtime context, turn 2."});
  const auto [query_text, query_stable] = render(query);
  Expect(query_text.compare(query_stable, 12, kImStart) == 0 &&
             query_text.substr(query_stable).find("Runtime context") !=
                 std::string::npos &&
             query_text.substr(query_stable).find("Real question") ==
                 std::string::npos,
         "boundary precedes trailing context after the real query");

  // The opening user turn has no earlier assistant: nothing to replace.
  const std::vector<ChatMessage> opening = {{ChatRole::kUser, "Hello"}};
  const auto [opening_text, opening_stable] = render(opening);
  Expect(opening_text.compare(opening_stable, std::string::npos,
                              superroc::tokenization::GenerationPrompt(
                                  options.enable_thinking)) == 0,
         "opening turn keeps the boundary before the generation prompt");
}

// Agent clients send system messages in the middle of a chat. A request that
// adds one must keep every byte before it, or the server reads the whole
// prompt again.
void TestCycleReminderForQwen4() {
  using namespace superroc::tokenization;
  using Profile = QwenChatTemplate::Profile;
  const std::vector<ChatTool> tools = {{.name = "run"}};
  const std::vector<ChatMessage> messages = {
      {ChatRole::kUser, "Fix"}, {ChatRole::kTool, "AssertionError"}};
  for (bool thinking : {false, true}) {
    ChatTemplateOptions opts;
    opts.enable_thinking = thinking;
    opts.reasoning_strength = thinking ? "high" : "off";
    std::size_t base = 0, guarded = 0;
    const auto plain = QwenChatTemplate::RenderForProfile(
        Profile::kQwen4, messages, tools, opts, nullptr, nullptr, &base);
    opts.tool_cycle_reminder = true;
    std::vector<ContentSpan> spans;
    auto text = QwenChatTemplate::RenderForProfile(Profile::kQwen4, messages,
                                                   tools, opts, nullptr,
                                                   nullptr, &guarded, &spans);
    const std::string reminder = std::string(kImStart) + "system\n" +
                                 std::string(kToolCycleReminder) +
                                 std::string(kImEnd) + "\n";
    Expect(plain && text && base == guarded && text->find(reminder) == base &&
               !spans.empty() &&
               text->substr(spans.back().offset, spans.back().size) ==
                   kToolCycleReminder,
           "Qwen4 cycle reminder stays after the stable history");
    const auto bytes = text->size();
    text->erase(base, reminder.size());
    Expect(*text == *plain, "Unchanged Qwen4 tool result and assistant opener");
    opts.max_output_bytes = bytes - 1;
    Expect(!QwenChatTemplate::RenderForProfile(Profile::kQwen4, messages, tools,
                                               opts),
           "Qwen4 prompt cap includes cycle reminder");
    opts.add_generation_prompt = false;
    const auto history = QwenChatTemplate::RenderForProfile(
        Profile::kQwen4, messages, tools, opts);
    Expect(history && *history == plain->substr(0, base),
           "No reminder in Qwen4 history without a generation prompt");
  }
}

void TestLaterSystemMessagesKeepThePrefix() {
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  using superroc::tokenization::ChatTemplateOptions;
  using superroc::tokenization::ContentSpan;
  using superroc::tokenization::GenerationPrompt;
  using superroc::tokenization::QwenChatTemplate;
  using Profile = QwenChatTemplate::Profile;

  ChatMessage call{ChatRole::kAssistant, "", "", "Look first."};
  call.tool_calls.push_back(
      {.id = "call_1",
       .name = "read",
       .arguments = {{.name = "path", .value = "a.txt"}}});
  const std::vector<ChatMessage> chat = {
      {ChatRole::kSystem, "You are an agent."},
      {ChatRole::kDeveloper, "Be terse."},
      {ChatRole::kUser, "Read the file."},
      call,
      {ChatRole::kTool, "file text"},
  };
  for (const auto profile : {Profile::kQwen38Reasoning, Profile::kLegacyChatMl})
    for (const auto role : {ChatRole::kSystem, ChatRole::kDeveloper})
      for (const bool thinking : {false, true}) {
        ChatTemplateOptions options;
        options.add_generation_prompt = true;
        options.enable_thinking = thinking;
        const auto render = [&](const std::vector<ChatMessage>& messages) {
          std::size_t stable = 0;
          const auto text = QwenChatTemplate::RenderForProfile(
              profile, messages, {}, options, nullptr, nullptr, &stable);
          Expect(text.has_value(), "Chat with later system messages renders");
          return std::pair{*text, stable};
        };
        const auto finished = [&](std::string text) {
          Expect(text.ends_with(GenerationPrompt(thinking)),
                 "Prompt ends with the generation prompt");
          text.resize(text.size() - GenerationPrompt(thinking).size());
          return text;
        };

        // A reply, a reminder and a question after a served request.
        auto next = chat;
        next.push_back({ChatRole::kAssistant, "Done.", "", "It is read."});
        next.push_back({role, " Plan mode is on.\n"});
        next.push_back({ChatRole::kUser, "Next?"});
        const auto first = finished(render(chat).first);
        const auto second = finished(render(next).first);
        Expect(second ==
                   first +
                       "<|im_start|>assistant\n<think>\nIt is read.\n</think>"
                       "\n\nDone.<|im_end|>\n"
                       "<|im_start|>system\nPlan mode is on.<|im_end|>\n"
                       "<|im_start|>user\nNext?<|im_end|>\n",
               "A reminder is written in place after the served prompt");

        // A chat that ends with the reminder, then goes on. The boundary for
        // reuse is the end of the reminder.
        auto ends = chat;
        ends.push_back({role, "Plan mode is on."});
        const auto [ends_text, ends_stable] = render(ends);
        Expect(finished(ends_text) ==
                   first + "<|im_start|>system\nPlan mode is on.<|im_end|>\n",
               "A chat may end with a system message");
        auto goes_on = ends;
        goes_on.push_back({ChatRole::kAssistant, "Done."});
        goes_on.push_back({role, "Plan mode is off."});
        goes_on.push_back({ChatRole::kUser, "Next?"});
        Expect(ends_stable == finished(ends_text).size() &&
                   render(goes_on).first.starts_with(finished(ends_text)),
               "The next request starts with the prompt and its reminder");

        // A message without text adds nothing.
        auto blank = chat;
        blank.push_back({role, " \n"});
        Expect(render(blank) == render(chat), "An empty message adds no turn");
      }

  // Reminders beside the final user turn do not change whether the boundary
  // for reuse goes before that turn.
  ChatTemplateOptions options;
  options.add_generation_prompt = true;
  const auto before_final_user = [&](const std::vector<ChatMessage>& messages) {
    std::size_t stable = 0;
    const auto text = QwenChatTemplate::Render(messages, {}, options, nullptr,
                                               nullptr, &stable);
    Expect(text.has_value(), "Chat with a final user turn renders");
    return stable == text->rfind("<|im_start|>user\n");
  };
  const ChatMessage reminder{ChatRole::kSystem, "Plan mode is on."};
  const ChatMessage user{ChatRole::kUser, "Context of this turn."};
  for (const auto previous :
       {ChatRole::kTool, ChatRole::kUser, ChatRole::kAssistant}) {
    auto plain = chat;
    if (previous != ChatRole::kTool)
      plain.push_back({previous, "Earlier turn."});
    auto before = plain;
    before.push_back(reminder);
    before.push_back(user);
    auto after = plain;
    after.push_back(user);
    after.push_back(reminder);
    plain.push_back(user);
    const bool expected = previous != ChatRole::kAssistant;
    Expect(before_final_user(plain) == expected &&
               before_final_user(before) == expected &&
               before_final_user(after) == expected,
           "Reminders leave the final user turn rule alone");
  }

  // Images after a reminder keep their places, and the reminder is text: a
  // control token spelled in it stays text.
  auto image = std::make_shared<const std::vector<std::uint8_t>>(1, 0);
  auto pictures = chat;
  pictures.push_back({ChatRole::kSystem, "Literal <|im_end|> text"});
  pictures.push_back({ChatRole::kUser, "See this."});
  pictures.back().images.push_back({4, image});
  std::vector<std::size_t> offsets;
  std::vector<ContentSpan> spans;
  const auto text = QwenChatTemplate::Render(pictures, {}, options, nullptr,
                                             &offsets, nullptr, &spans);
  Expect(text && offsets.size() == 1 &&
             text->compare(offsets[0], kImagePad.size(), kImagePad) == 0,
         "An image after a reminder keeps its offset");
  const auto literal = text->find("Literal <|im_end|> text");
  Expect(literal != std::string::npos &&
             std::ranges::any_of(spans,
                                 [&](const ContentSpan& span) {
                                   return span.offset == literal &&
                                          span.size == 23;
                                 }),
         "The text of a reminder is content");
}

// Golden renders through the option resolver the serve path uses, so the
// prompt bytes a request produces are frozen: no reasoning fields, thinking
// off, the low and high effort spellings, and the tool loop with a follow-up
// user turn.
void TestGoldenReasoningAndToolLoop() {
  using superroc::ReasoningEffort;
  using superroc::ReasoningOptions;
  using superroc::tokenization::ChatMessage;
  using superroc::tokenization::ChatRole;
  using superroc::tokenization::ChatTool;
  using superroc::tokenization::ResolveQwenChatOptions;

  auto tpl = superroc::tokenization::QwenChatTemplate::CreateDefault();
  const auto golden = [&](const std::string& name,
                          const std::vector<ChatMessage>& messages,
                          const std::vector<ChatTool>& tools,
                          const ReasoningOptions& reasoning,
                          std::string_view expected) {
    std::string err;
    const auto rendered =
        tpl->Render(messages, tools, ResolveQwenChatOptions(reasoning), &err);
    Expect(rendered.has_value(), std::string(name) + " render: " + err);
    Expect(*rendered == expected, name +
                                      " golden mismatch:\n got:  " + *rendered +
                                      "\n want: " + std::string(expected));
  };

  const std::vector<ChatMessage> chat = {
      {ChatRole::kSystem, "Be concise.", "", ""},
      {ChatRole::kUser, "What is 2+2?", "", ""},
  };

  // (a) A request that sets no reasoning field.
  golden("golden-default", chat, {}, {},
         "<|im_start|>system\nReasoning effort is set to xhigh. Please"
         " think carefully through the task, validate key assumptions,"
         " consider plausible alternatives, and prioritize correctness"
         ", consistency, and clarity in the final answer.\n\nBe concis"
         "e.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im"
         "_start|>assistant\n<think>\n");
  // (b) Thinking explicitly off.
  golden("golden-think-off", chat, {}, {.enabled = false},
         "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user"
         "\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n"
         "</think>\n\n");
  // (c) Effort low and high.
  golden("golden-effort-low", chat, {}, {.effort = ReasoningEffort::kLow},
         "<|im_start|>system\nReasoning effort is set to low. Keep you"
         "r thinking brief and focused, moving directly to the conclus"
         "ion without unnecessary elaboration.\n\nBe concise.<|im_end|"
         ">\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>ass"
         "istant\n<think>\n");
  golden("golden-effort-high", chat, {}, {.effort = ReasoningEffort::kHigh},
         "<|im_start|>system\nReasoning effort is set to xhigh. Please"
         " think carefully through the task, validate key assumptions,"
         " consider plausible alternatives, and prioritize correctness"
         ", consistency, and clarity in the final answer.\n\nBe concis"
         "e.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im"
         "_start|>assistant\n<think>\n");

  // (d) Tools declared, an assistant tool call, the tool result and a
  // follow-up user turn.
  ChatMessage assistant{ChatRole::kAssistant, "Checking.", "", ""};
  assistant.tool_calls.push_back(
      {"call_1", "get_weather", {{"city", "Rome", true}}});
  const std::vector<ChatMessage> tool_loop = {
      {ChatRole::kSystem, "Be concise.", "", ""},
      {ChatRole::kUser, "Weather in Rome?", "", ""},
      assistant,
      {ChatRole::kTool, "22 C, sunny", "", "get_weather"},
      {ChatRole::kUser, "Thanks, summarize.", "", ""},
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
         "<|im_start|>system\nReasoning effort is set to xhigh. Please"
         " think carefully through the task, validate key assumptions,"
         " consider plausible alternatives, and prioritize correctness"
         ", consistency, and clarity in the final answer.\n\n# Tools\n"
         "\nYou have access to the following functions:\n\n<tools>\n{"
         "\"type\": \"function\", \"function\": {\"name\": \"get_weath"
         "er\", \"description\": \"Get weather\", \"parameters\": {\"t"
         "ype\": \"object\", \"properties\": {\"city\": {\"type\": \"s"
         "tring\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you c"
         "hoose to call a function ONLY reply in the following format "
         "with NO suffix:\n\n<tool_call>\n<function=example_function_n"
         "ame>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>"
         "\n<parameter=example_parameter_2>\nThis is the value for the"
         " second parameter\nthat can span\nmultiple lines\n</paramete"
         "r>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- F"
         "unction calls MUST follow the specified format: an inner <fu"
         "nction=...></function> block must be nested within <tool_cal"
         "l></tool_call> XML tags\n- Required parameters MUST be speci"
         "fied\n- You may provide optional reasoning for your function"
         " call in natural language BEFORE the function call, but NOT "
         "after\n- If there is no function call available, answer the "
         "question like normal with your current knowledge and do not "
         "tell the user about function calls\n</IMPORTANT>\n\nBe conci"
         "se.<|im_end|>\n<|im_start|>user\nWeather in Rome?<|im_end|>"
         "\n<|im_start|>assistant\n<think>\n\n</think>\n\nChecking.\n"
         "\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRom"
         "e\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_s"
         "tart|>user\n<tool_response>\n22 C, sunny\n</tool_response><|"
         "im_end|>\n<|im_start|>user\nThanks, summarize.<|im_end|>\n<|"
         "im_start|>assistant\n<think>\n");
}

void TestQuotedCallsStayInsideValues() {
  // A value on lines of its own may hold a whole quoted call: a line
  // `<function=NAME>` whose next line begins with `<parameter=` opens one,
  // and nothing in it ends the value up to and including the `</function>`
  // line. Several may follow each other; other tags read as before.
  const auto scan_call = [](std::string_view text) {
    return superroc::tokenization::ScanQwenToolCall(text);
  };
  // A nested call block: the value is cut at the inner `</parameter>`
  // without the rule, and arrives whole with it.
  const std::string nested_value =
      "example transcript:\n<tool_call>\n<function=write_file>\n"
      "<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>\n"
      "after block";
  const std::string nested =
      "<tool_call>\n<function=write_file>\n<parameter=content>\n" +
      nested_value + "\n</parameter>\n</function>\n</tool_call>";
  const auto nested_scan = scan_call(nested);
  Expect(nested_scan.call && nested_scan.call->complete,
         "a nested call block completes");
  Expect(nested_scan.call->parameters.size() == 1 &&
             nested_scan.call->parameters.front().value == nested_value,
         "a nested call block arrives whole");
  // A value holding `</function></tool_call>`: the literal close of the
  // value's own line ends it, nothing leaks.
  const std::string literal_close =
      "<tool_call>\n<function=write>\n<parameter=path>\n/p\n</parameter>\n"
      "<parameter=content>\n</function></tool_call>\n</parameter>\n"
      "</function>\n</tool_call>";
  const auto literal_scan = scan_call(literal_close);
  Expect(literal_scan.call && literal_scan.call->complete,
         "a literal close completes");
  Expect(
      literal_scan.call->parameters.size() == 2 &&
          literal_scan.call->parameters[1].value == "</function></tool_call>",
      "a literal close arrives verbatim");
  // A one-line JSON envelope is not a quoted call: it arrives as written.
  const std::string json_value =
      "riga plain iniziale\n</function>\n"
      "<tool_call>{\"name\":\"x\",\"arguments\":{\"a\":1}}</tool_call>\n"
      "<parameter=body>innestato</parameter>\nriga plain finale";
  const std::string json_call =
      "<tool_call>\n<function=write_fixture>\n<parameter=body>\n" + json_value +
      "\n</parameter>\n</function>\n</tool_call>";
  const auto json_scan = scan_call(json_call);
  Expect(json_scan.call && json_scan.call->complete,
         "a JSON envelope completes");
  Expect(json_scan.call->parameters.size() == 1 &&
             json_scan.call->parameters.front().value == json_value,
         "a JSON envelope arrives verbatim");
  // A fenced file holding a call, with and without the outer tags.
  for (const std::string& quoted :
       {std::string("<tool_call>\n<function=demo>\n<parameter=x>\n1\n"
                    "</parameter>\n</function>\n</tool_call>"),
        std::string("<function=demo>\n<parameter=x>\n1\n</parameter>\n"
                    "</function>")}) {
    const std::string notes_value =
        "# Notes\n\n```xml\n" + quoted + "\n```\n\nEnd of notes.";
    const std::string notes_call =
        "<tool_call>\n<function=save>\n<parameter=text>\n" + notes_value +
        "\n</parameter>\n</function>\n</tool_call>";
    const auto notes_scan = scan_call(notes_call);
    Expect(notes_scan.call && notes_scan.call->complete,
           "a fenced call completes");
    Expect(notes_scan.call->parameters.size() == 1 &&
               notes_scan.call->parameters.front().value == notes_value,
           "a fenced call arrives whole");
  }
  // A quoted call that never closes leaves the value open; on a finished
  // reply the old reading still wins when it gives a complete call.
  const std::string unclosed =
      "<tool_call>\n<function=f>\n<parameter=a>\n<function=x>\n"
      "<parameter=y>\nz\n</parameter>\n</function>\n</tool_call>";
  const auto open_scan = scan_call(unclosed);
  Expect(open_scan.call && !open_scan.call->complete,
         "an unclosed quoted call stays open");
  const auto legacy_scan =
      superroc::tokenization::ScanQwenToolCallWithoutQuotedCalls(unclosed);
  Expect(legacy_scan.call && legacy_scan.call->complete &&
             legacy_scan.call->parameters.size() == 1 &&
             legacy_scan.call->parameters.front().value ==
                 "<function=x>\n<parameter=y>\nz",
         "the old reading completes an unclosed quoted call");
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << "Running QwenChatTemplate unit tests...\n";
  TestBasicChatRendering();
  TestThinkingFraming();
  TestHistoricalThinkingDoesNotEnableNewThinking();
  TestReasoningEffortAndPreservation();
  TestMakerOfAFile();
  TestBoundedOutputLimit();
  TestRenderedPromptBoundFollowsContext();
  TestGgufTemplateExtraction();
  TestHuggingFaceRenderedGoldens();
  TestRenderAndTokenize();
  TestContentSpellingATokenIsNotParsedAsOne();
  TestFramingSuffixSpellingATokenIsNotParsedAsOne();
  TestToolReplayArgumentsAreContent();
  TestNewLiteralTokenDoesNotRetokenizeHistory();
  TestVisionPreparationReadsContentAsText();
  TestEncodeRenderedReadsImageContentAsText();
  TestChatCorpusConformance();
  TestToolImageRendering();
  TestToolRendering();
  TestGoldenReasoningAndToolLoop();
  TestToolReplayPreservesGeneratedPrefix();
  TestEmptyReasoningReplayChangesThinkingSuffixTokens();
  TestStableBoundaryPrecedesReplacedFinalUserTurn();
  TestQuotedCallsStayInsideValues();
  TestCycleReminderForQwen4();
  TestLaterSystemMessagesKeepThePrefix();
  if (argc == 3 && std::string(argv[1]) == "--venus-templates") {
    TestAgentVenusTemplates(argv[2]);
  }
  std::cout << "All QwenChatTemplate tests passed successfully!\n";
  return 0;
}
