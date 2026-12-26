#include "src/models/deepseek_v4_flash/chat_template.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "tests/models/chat_template_golden_helpers.hpp"
#include "tests/models/effort_levels_check.hpp"

namespace {

using superroc::ReasoningEffort;
using superroc::models::deepseek_v4_flash::ChatMessage;
using superroc::models::deepseek_v4_flash::ChatTemplateOptions;
using superroc::models::deepseek_v4_flash::ChatTool;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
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

  void AddString(std::string_view key, std::string_view value) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    AppendString(value);
    ++metadata_count_;
  }

  std::vector<std::uint8_t> Build() {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    if (const std::size_t remainder = buffer_.size() % 32; remainder != 0) {
      buffer_.resize(buffer_.size() + 32 - remainder, 0);
    }
    return buffer_;
  }

private:
  void AppendBytes(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    buffer_.insert(buffer_.end(), bytes, bytes + size);
  }

  template<typename T>
  void AppendPod(T value) {
    AppendBytes(&value, sizeof(value));
  }

  void AppendString(std::string_view value) {
    AppendPod(static_cast<std::uint64_t>(value.size()));
    AppendBytes(value.data(), value.size());
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
};

void TestChatAndThinkingPrefixes() {
  const std::vector<ChatMessage> messages = {
      {.role = "system", .content = "Be concise.", .reasoning_content = {}},
      {.role = "user", .content = "Answer.", .reasoning_content = {}},
  };

  const std::string chat =
      superroc::models::deepseek_v4_flash::RenderChat(messages);
  Expect(chat ==
             "<｜begin▁of▁sentence｜>Be concise.<｜User｜>Answer."
             "<｜Assistant｜></think>",
         "Chat mode uses the no-thinking assistant prefix");

  ChatTemplateOptions options;
  options.enable_thinking = true;
  options.reasoning_effort = ReasoningEffort::kHigh;
  const std::string thinking =
      superroc::models::deepseek_v4_flash::RenderChat(messages, options);
  Expect(
      thinking.find("Reasoning Effort: Absolute maximum") != std::string::npos,
      "High effort uses the pinned DeepSeek instruction");
  Expect(thinking.ends_with("<｜Assistant｜><think>"),
         "Thinking mode starts inside a reasoning block");

  using superroc::models::deepseek_v4_flash::ResolveDeepSeekChatOptions;
  const auto defaults = ResolveDeepSeekChatOptions({});
  Expect(defaults.enable_thinking &&
             defaults.reasoning_effort == ReasoningEffort::kHigh,
         "User-facing DeepSeek defaults match the API's thinking/high");
  Expect(superroc::models::deepseek_v4_flash::RenderChat(messages, defaults) ==
             thinking,
         "Default serving prompt matches the official high-effort encoding");
  Expect(superroc::models::deepseek_v4_flash::RenderChat(
             messages, ResolveDeepSeekChatOptions({.enabled = false})) == chat,
         "Explicit thinking off overrides the serving default");
  const auto low = ResolveDeepSeekChatOptions(
      {.effort = ReasoningEffort::kLow, .preserve_thinking = true});
  Expect(low.enable_thinking && low.reasoning_effort == ReasoningEffort::kLow &&
             low.preserve_thinking,
         "Explicit effort and history policy override serving defaults");
}

void TestHistoricalThinkingPolicy() {
  const std::vector<ChatMessage> messages = {
      {.role = "user", .content = "First.", .reasoning_content = {}},
      {.role = "assistant",
       .content = "Visible answer.",
       .reasoning_content = "Private reasoning."},
      {.role = "user", .content = "Second.", .reasoning_content = {}},
  };

  ChatTemplateOptions options;
  options.enable_thinking = true;
  options.reasoning_effort = ReasoningEffort::kLow;
  const std::string dropped =
      superroc::models::deepseek_v4_flash::RenderChat(messages, options);
  Expect(dropped.find("Private reasoning.") == std::string::npos,
         "DeepSeek drops old thinking by default");
  Expect(dropped.find("<｜Assistant｜></think>Visible answer.") !=
             std::string::npos,
         "Dropping thought preserves visible assistant content");

  options.preserve_thinking = true;
  const std::string preserved =
      superroc::models::deepseek_v4_flash::RenderChat(messages, options);
  Expect(
      preserved.find(
          "<｜Assistant｜><think>Private reasoning.</think>Visible answer.") !=
          std::string::npos,
      "Explicit preservation replays historical reasoning");

  options.enable_thinking = false;
  const std::string chat_mode =
      superroc::models::deepseek_v4_flash::RenderChat(messages, options);
  Expect(chat_mode.find("Private reasoning.") == std::string::npos,
         "Standard DeepSeek chat mode never replays reasoning history");
  Expect(chat_mode.find("<｜Assistant｜></think>Visible answer.") !=
             std::string::npos,
         "Chat mode reconstructs assistant history into visible content");

  options.enable_thinking = true;
  options.preserve_thinking = false;
  options.tools_present = true;
  const std::string tool_loop =
      superroc::models::deepseek_v4_flash::RenderChat(messages, options);
  Expect(tool_loop.find("Private reasoning.") != std::string::npos,
         "Tool conversations force reasoning preservation");
}

void TestEffortMappingAndToolResults() {
  using superroc::models::deepseek_v4_flash::DeepSeekReasoningEffortName;
  Expect(DeepSeekReasoningEffortName(ReasoningEffort::kMinimal) == "low",
         "minimal maps to DeepSeek low");
  Expect(DeepSeekReasoningEffortName(ReasoningEffort::kMedium) == "high",
         "medium maps to DeepSeek high");
  Expect(DeepSeekReasoningEffortName(ReasoningEffort::kXHigh) == "high",
         "xhigh maps to DeepSeek high like the API");
  Expect(DeepSeekReasoningEffortName(ReasoningEffort::kMax) == "max",
         "max selects DeepSeek's highest effort");
  const std::string wrong = superroc::testing::CheckEffortLevels(
      superroc::models::deepseek_v4_flash::ReasoningEffortLevels(),
      [](ReasoningEffort effort) -> std::optional<std::string> {
        const std::vector<ChatMessage> hello = {
            {.role = "user", .content = "Hello", .reasoning_content = {}}};
        return superroc::models::deepseek_v4_flash::RenderChat(
            hello,
            superroc::models::deepseek_v4_flash::ResolveDeepSeekChatOptions(
                {.effort = effort}));
      });
  Expect(wrong.empty(), "Listed effort levels: " + wrong);

  const std::vector<ChatMessage> messages = {
      {.role = "tool", .content = "one", .reasoning_content = {}},
      {.role = "tool", .content = "two", .reasoning_content = {}},
  };
  const std::string rendered =
      superroc::models::deepseek_v4_flash::RenderChat(messages);
  Expect(rendered.find("<｜User｜><tool_result>one</tool_result>\n\n"
                       "<tool_result>two</tool_result>") != std::string::npos,
         "Consecutive tool results share one user turn");
}

void TestOfficialDsmlToolLoop() {
  ChatMessage assistant{
      .role = "assistant",
      .content = "",
      .reasoning_content = "Use the tool.",
  };
  assistant.tool_calls.push_back({
      .name = "get_weather",
      .arguments = {{.name = "city", .value = "Rome", .is_string = true}},
  });
  const std::vector<ChatMessage> messages = {
      {.role = "system", .content = "Be concise.", .reasoning_content = {}},
      {.role = "user", .content = "Weather in Rome?", .reasoning_content = {}},
      assistant,
      {.role = "tool",
       .content = "{\"temperature\":21}",
       .reasoning_content = {}},
      {.role = "user", .content = "Summarize.", .reasoning_content = {}},
  };
  const std::vector<ChatTool> tools = {{
      .name = "get_weather",
      .description = "Get weather",
      .parameters_json = "{\"type\":\"object\",\"properties\":{\"city\":{"
                         "\"type\":\"string\"}},"
                         "\"required\":[\"city\"]}",
  }};
  ChatTemplateOptions options;
  options.enable_thinking = true;
  const std::string rendered =
      superroc::models::deepseek_v4_flash::RenderChat(messages, tools, options);
  Expect(rendered.find("<｜DSML｜tool_calls>") != std::string::npos,
         "DeepSeek uses the official DSML tool-calls token");
  Expect(rendered.find("<｜DSML｜invoke name=\"get_weather\">") !=
             std::string::npos,
         "DeepSeek uses the official DSML invoke token");
  Expect(rendered.find("<｜DSML｜parameter name=\"city\" string=\"true\">"
                       "Rome</｜DSML｜parameter>") != std::string::npos,
         "DeepSeek uses official typed DSML parameters");
  Expect(rendered.find("<｜DS｜") == std::string::npos,
         "Legacy nonstandard DS tool markers are absent");
  Expect(rendered.find("You MUST invoke at least one available tool") ==
             std::string::npos,
         "Tool requirements are enforced by the grammar, not the prompt");
  Expect(Sha256(rendered) ==
             "cd89794650716ce13bac7ac2392db6a06231ce9927ceb1d712f7c399a0a2fde6",
         "DeepSeek tool loop matches the pinned official encoder golden");
}

void TestParallelToolOrder() {
  ChatMessage assistant{.role = "assistant"};
  assistant.tool_calls = {
      {.name = "read",
       .arguments = {{.name = "path", .value = "A"}},
       .id = "call_A"},
      {.name = "read",
       .arguments = {{.name = "path", .value = "B"}},
       .id = "call_B"},
  };
  std::vector<ChatMessage> messages = {
      {.role = "user", .content = "Read A and B."},
      assistant,
      {.role = "tool", .content = "Result B", .tool_call_id = "call_B"},
      {.role = "user", .content = "Compare them."},
      {.role = "tool", .content = "Result A", .tool_call_id = "call_A"},
  };
  const auto reverse =
      superroc::models::deepseek_v4_flash::RenderChat(messages);
  std::ifstream input(SUPERROC_CHAT_TEMPLATE_HF_GOLDENS);
  Expect(input.good(), "Template fixture opens");
  const auto fixture = superroc::json::parse(std::string{
      std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()});
  Expect(Sha256(reverse) == superroc::testing::chat_goldens::GoldenCase(
                                fixture, "deepseek", "parallel_tools")
                                .member_str("rendered_sha256"),
         "Parallel tool rendering matches the pinned official encoder");
  Expect(
      reverse.find("<tool_result>Result A</tool_result>\n\nCompare them.\n\n"
                   "<tool_result>Result B</tool_result>") != std::string::npos,
      "IDs restore call order without moving interleaved user text");
  std::swap(messages[2], messages[4]);
  Expect(superroc::models::deepseek_v4_flash::RenderChat(messages) == reverse,
         "Parallel result arrival order does not change the prompt");
  messages[2].tool_call_id.clear();
  messages[4].tool_call_id.clear();
  std::swap(messages[2], messages[4]);
  const auto unidentified =
      superroc::models::deepseek_v4_flash::RenderChat(messages);
  Expect(
      unidentified.find(
          "<tool_result>Result B</tool_result>\n\nCompare them.\n\n"
          "<tool_result>Result A</tool_result>") != std::string::npos,
      "Missing IDs retain stable arrival order, as the official encoder does");
}

void TestHuggingFaceRenderedGoldens() {
  const std::vector<ChatMessage> base = {
      {.role = "system", .content = "Be concise.", .reasoning_content = {}},
      {.role = "user", .content = "Name one color.", .reasoning_content = {}},
  };
  const std::vector<ChatMessage> history = {
      {.role = "user", .content = "Name one color.", .reasoning_content = {}},
      {.role = "assistant",
       .content = "Red",
       .reasoning_content = "I should answer with one color."},
      {.role = "user", .content = "Name another.", .reasoning_content = {}},
  };
  const auto check = [](const std::vector<ChatMessage>& messages,
                        const ChatTemplateOptions& options,
                        std::string_view expected) {
    const std::string rendered =
        superroc::models::deepseek_v4_flash::RenderChat(messages, options);
    Expect(Sha256(rendered) == expected,
           "DeepSeek rendered bytes match the pinned Hugging Face golden");
  };
  ChatTemplateOptions options;
  check(base, options,
        "d3953e69808de7acaa73269d1fbd13a930a4ee743b65ec2883b91d206ceb4121");
  options.enable_thinking = true;
  options.reasoning_effort = ReasoningEffort::kLow;
  check(base, options,
        "302d80db67339dedc8489476bde608f250f13f2b7bb89d6c4467538e057e0dba");
  options.reasoning_effort = ReasoningEffort::kHigh;
  check(base, options,
        "4e0a1a55cd4c39b593c49f3ec8384e32cde119bff97416a611d7ab459624aaa9");
  options.reasoning_effort = ReasoningEffort::kMax;
  check(base, options,
        "b61a0552e96f0458cada39d46bd11a15adc206f0cd3a1dfea096687fe3fb4968");
  options.reasoning_effort = ReasoningEffort::kLow;
  options.preserve_thinking = false;
  check(history, options,
        "df3c2370812a2f993fca67aee691ccf730d57f24f9207cb8e5b1be38ba916e88");
  options.preserve_thinking = true;
  check(history, options,
        "2fc631d9339a08cd4fffd643eae2b58426fb0d709e69daaaffb978d55b6906d3");
}

void TestPinnedArtifactTemplateValidation() {
  std::ifstream input(SUPERROC_DEEPSEEK_CHAT_TEMPLATE_REFERENCE,
                      std::ios::binary);
  const std::string reference{std::istreambuf_iterator<char>(input),
                              std::istreambuf_iterator<char>()};
  Expect(!reference.empty(), "Pinned DeepSeek artifact template is readable");
  Expect(Sha256(reference) ==
             superroc::models::deepseek_v4_flash::ArtifactTemplateSha256(),
         "Versioned DeepSeek Jinja has the pinned artifact hash");

  GgufTemplateBuilder builder;
  builder.AddString("general.architecture", "deepseek4");
  builder.AddString("general.name", "DeepSeek V4 Flash");
  builder.AddString("tokenizer.chat_template", reference);
  auto binary = builder.Build();
  std::string error;
  auto reader = superroc::core::GgufReader::OpenMemory(binary.data(),
                                                       binary.size(), &error);
  Expect(reader != nullptr, "DeepSeek template GGUF opens");
  Expect(superroc::models::deepseek_v4_flash::ValidateGgufTemplate(*reader,
                                                                   &error),
         "Pinned DeepSeek artifact template is accepted");

  GgufTemplateBuilder lookalike;
  lookalike.AddString("general.architecture", "deepseek4");
  lookalike.AddString("general.name", "DeepSeek V4 Flash");
  lookalike.AddString("tokenizer.chat_template", reference + " ");
  binary = lookalike.Build();
  reader = superroc::core::GgufReader::OpenMemory(binary.data(), binary.size(),
                                                  &error);
  Expect(reader != nullptr, "DeepSeek look-alike GGUF opens");
  Expect(!superroc::models::deepseek_v4_flash::ValidateGgufTemplate(*reader,
                                                                    &error),
         "DeepSeek look-alike template is rejected by hash");
}

// Golden renders through the option resolver the serve path uses, so the
// prompt bytes a request produces are frozen: no reasoning fields, thinking
// off, the low and high effort spellings, and the tool loop with a follow-up
// user turn.
void TestGoldenReasoningAndToolLoop() {
  using superroc::models::deepseek_v4_flash::RenderChat;
  using superroc::models::deepseek_v4_flash::ResolveDeepSeekChatOptions;
  const auto golden = [&](const std::string& name,
                          const std::vector<ChatMessage>& messages,
                          const std::vector<ChatTool>& tools,
                          const superroc::ReasoningOptions& reasoning,
                          std::string_view expected) {
    const auto options = ResolveDeepSeekChatOptions(reasoning);
    const std::string rendered = tools.empty()
                                     ? RenderChat(messages, options)
                                     : RenderChat(messages, tools, options);
    Expect(rendered == expected, name +
                                     " golden mismatch:\n got:  " + rendered +
                                     "\n want: " + std::string(expected));
  };

  const std::vector<ChatMessage> chat = {
      {.role = "system", .content = "Be concise.", .reasoning_content = {}},
      {.role = "user", .content = "What is 2+2?", .reasoning_content = {}}};

  // (a) A request that sets no reasoning field: DeepSeek's serving default
  // (thinking on, high effort) applies.
  golden("a-default", chat, {}, {},
         "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum with"
         " no shortcuts permitted.\nYou MUST be very thorough in your "
         "thinking and comprehensively decompose the problem to resolv"
         "e the root cause, rigorously stress-testing your logic again"
         "st all potential paths, edge cases, and adversarial scenario"
         "s.\nExplicitly write out your entire deliberation process, d"
         "ocumenting every intermediate step, considered alternative, "
         "and rejected hypothesis to ensure absolutely no assumption i"
         "s left unchecked.\n\nBe concise.<｜User｜>What is 2+2?<｜Assist"
         "ant｜><think>");
  // (b) Thinking explicitly off.
  golden("b-think-off", chat, {}, {.enabled = false},
         "<｜begin▁of▁sentence｜>Be concise.<｜User｜>What is 2+2?<｜Assist"
         "ant｜></think>");
  // (c) Effort low and high.
  golden("c-effort-low", chat, {}, {.effort = ReasoningEffort::kLow},
         "<｜begin▁of▁sentence｜>Be concise.<｜User｜>What is 2+2?<｜Assist"
         "ant｜><think>");
  golden("c-effort-high", chat, {}, {.effort = ReasoningEffort::kHigh},
         "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum with"
         " no shortcuts permitted.\nYou MUST be very thorough in your "
         "thinking and comprehensively decompose the problem to resolv"
         "e the root cause, rigorously stress-testing your logic again"
         "st all potential paths, edge cases, and adversarial scenario"
         "s.\nExplicitly write out your entire deliberation process, d"
         "ocumenting every intermediate step, considered alternative, "
         "and rejected hypothesis to ensure absolutely no assumption i"
         "s left unchecked.\n\nBe concise.<｜User｜>What is 2+2?<｜Assist"
         "ant｜><think>");

  // (d) Tools declared, an assistant tool call, the tool result and a
  // follow-up user turn.
  ChatMessage assistant{
      .role = "assistant", .content = "Checking.", .reasoning_content = {}};
  assistant.tool_calls.push_back({
      .name = "get_weather",
      .arguments = {{.name = "city", .value = "Rome", .is_string = true}},
  });
  const std::vector<ChatMessage> tool_loop = {
      {.role = "system", .content = "Be concise.", .reasoning_content = {}},
      {.role = "user", .content = "Weather in Rome?", .reasoning_content = {}},
      assistant,
      {.role = "tool",
       .content = "{\"temperature\":22}",
       .reasoning_content = {}},
      {.role = "user",
       .content = "Thanks, summarize.",
       .reasoning_content = {}},
  };
  const std::vector<ChatTool> tools = {{
      .name = "get_weather",
      .description = "Get weather",
      .parameters_json = "{\"type\":\"object\",\"properties\":{\"city\":{"
                         "\"type\":\"string\"}},"
                         "\"required\":[\"city\"]}",
  }};
  golden("d-tool-loop", tool_loop, tools, {},
         "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum with"
         " no shortcuts permitted.\nYou MUST be very thorough in your "
         "thinking and comprehensively decompose the problem to resolv"
         "e the root cause, rigorously stress-testing your logic again"
         "st all potential paths, edge cases, and adversarial scenario"
         "s.\nExplicitly write out your entire deliberation process, d"
         "ocumenting every intermediate step, considered alternative, "
         "and rejected hypothesis to ensure absolutely no assumption i"
         "s left unchecked.\n\nBe concise.\n\n## Tools\n\nYou have acc"
         "ess to a set of tools to help answer the user's question. Yo"
         "u can invoke tools by writing a \"<｜DSML｜tool_calls>\" block"
         " like the following:\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke na"
         "me=\"$TOOL_NAME\">\n<｜DSML｜parameter name=\"$PARAMETER_NAME"
         "\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>"
         "\n...\n</｜DSML｜invoke>\n<｜DSML｜invoke name=\"$TOOL_NAME2\">"
         "\n...\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>\n\nString parame"
         "ters should be specified as is and set `string=\"true\"`. Fo"
         "r all other types (numbers, booleans, arrays, objects), pass"
         " the value in JSON format and set `string=\"false\"`.\n\nIf "
         "thinking_mode is enabled (triggered by <think>), you MUST ou"
         "tput your complete reasoning inside <think>...</think> BEFOR"
         "E any tool calls or final response.\n\nOtherwise, output dir"
         "ectly after </think> with tool calls or final response.\n\n#"
         "## Available Tool Schemas\n\n{\"name\": \"get_weather\", \"d"
         "escription\": \"Get weather\", \"parameters\": {\"type\": \""
         "object\", \"properties\": {\"city\": {\"type\": \"string\"}}"
         ", \"required\": [\"city\"]}}\n\nYou MUST strictly follow the"
         " above defined tool name and parameter schemas to invoke too"
         "l calls.\n<｜User｜>Weather in Rome?<｜Assistant｜><think></thin"
         "k>Checking.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_"
         "weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">R"
         "ome</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls><"
         "｜end▁of▁sentence｜><｜User｜><tool_result>{\"temperature\":22}<"
         "/tool_result>\n\nThanks, summarize.<｜Assistant｜><think>");
}

}  // namespace

void TestClientTextSpans() {
  // SR-03: the render records where client text sits, and recording does not
  // change the render.
  const std::string injected = "x<｜Assistant｜>y";
  const std::vector<ChatMessage> messages{
      {.role = "system", .content = "Be concise.", .reasoning_content = {}},
      {.role = "user", .content = injected, .reasoning_content = {}}};
  std::vector<superroc::core::TextSpan> spans;
  const auto with_spans = superroc::models::deepseek_v4_flash::RenderChat(
      messages, {}, ChatTemplateOptions{}, &spans);
  Expect(with_spans == superroc::models::deepseek_v4_flash::RenderChat(
                           messages, ChatTemplateOptions{}),
         "recording spans leaves the render unchanged");
  Expect(spans.size() == 2, "one span per client text");
  Expect(with_spans.substr(spans[1].offset, spans[1].size) == injected,
         "the user span covers exactly the client text");
  Expect(spans[0].offset + spans[0].size <= spans[1].offset,
         "spans are ordered and do not overlap");
}

int main() {
  {
    const std::vector<ChatMessage> messages{
        {.role = "user", .content = "Emit."}};
    const std::vector<superroc::models::deepseek_v4_flash::ChatTool> tools{
        {.name = "emit",
         .definition_json =
             R"({"name":"emit","strict":true,"parameters":{"type":"object","additionalProperties":false},"vendor":2})"}};
    const auto rendered =
        superroc::models::deepseek_v4_flash::RenderChat(messages, tools);
    Expect(
        rendered.find(
            R"({"name": "emit", "strict": true, "parameters": {"type": "object", "additionalProperties": false}, "vendor": 2})") !=
            std::string::npos,
        "complete function definition survives DeepSeek rendering");
  }
  TestParallelToolOrder();
  TestClientTextSpans();
  TestChatAndThinkingPrefixes();
  TestHistoricalThinkingPolicy();
  TestEffortMappingAndToolResults();
  TestOfficialDsmlToolLoop();
  TestGoldenReasoningAndToolLoop();
  TestHuggingFaceRenderedGoldens();
  TestPinnedArtifactTemplateValidation();
  std::cout << "DeepSeek V4 Flash chat template tests passed\n";
  return 0;
}
