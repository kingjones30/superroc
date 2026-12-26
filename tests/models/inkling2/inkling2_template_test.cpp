// Inkling 2: chat render against the official template's own output. The two
// golden prompts are the bytes llama.cpp encoded for the two golden cases; the
// rest are the template's tool, reasoning and effort cases spelled out by hand
// from the jinja. Template checks run without a GGUF; the tokenize leg needs
// one.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/models/effort_levels_check.hpp"

namespace {

namespace fs = std::filesystem;
using superroc::ReasoningEffort;
using superroc::ReasoningOptions;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::ChatTool;
using superroc::tokenization::ResolveQwenChatOptions;

using superroc::tokenization::TokenId;

int g_failures = 0;

void ExpectRender(const std::string& label, const std::string& expected,
                  const std::optional<std::string>& actual) {
  if (actual.has_value() && *actual == expected) {
    std::cout << "PASS " << label << " (" << expected.size() << " bytes)\n";
    return;
  }
  ++g_failures;
  if (!actual.has_value()) {
    std::cout << "FAIL " << label << ": render failed\n";
    return;
  }
  std::size_t first = 0;
  while (first < actual->size() && first < expected.size() &&
         (*actual)[first] == expected[first]) {
    ++first;
  }
  std::cout << "FAIL " << label << ": first difference at byte " << first
            << " (actual " << actual->size() << " bytes, expected "
            << expected.size() << " bytes)\n"
            << "  actual:   " << *actual << "\n"
            << "  expected: " << expected << "\n";
}

ChatTemplateOptions Options(std::string effort) {
  ChatTemplateOptions options;
  options.reasoning_strength = std::move(effort);
  // The official Inkling template opens no assistant turn; the render must
  // ignore the Qwen-style flag rather than append one.
  options.add_generation_prompt = true;
  return options;
}

// The option path the serve layer takes: resolve the request's reasoning
// fields the Qwen way, then let the Inkling mapping translate them into the
// template's effort spellings.
ChatTemplateOptions ServeOptions(const ReasoningOptions& reasoning) {
  ChatTemplateOptions options = ResolveQwenChatOptions(reasoning);
  options.add_generation_prompt = true;
  superroc::tokenization::Inkling2ApplyReasoning(reasoning, &options);
  return options;
}

// Golden renders through ServeOptions, so the prompt bytes a request produces
// are frozen: no reasoning fields, thinking off, the low and high effort
// spellings, and the tool loop with a follow-up user turn.
void TestGoldenReasoningAndToolLoop() {
  const auto golden =
      [&](const std::string& label, const std::vector<ChatMessage>& messages,
          const std::vector<ChatTool>& tools, const ReasoningOptions& reasoning,
          const std::string& expected) {
        ExpectRender(label, expected,
                     superroc::tokenization::Inkling2Render(
                         messages, tools, ServeOptions(reasoning)));
      };

  const std::vector<ChatMessage> chat = {
      {ChatRole::kSystem, "Be concise."},
      {ChatRole::kUser, "What is 2+2?"},
  };

  // (a) A request that sets no reasoning field: the template's own default
  // effort line stands.
  golden("golden-default", chat, {}, ReasoningOptions{},
         "<|message_system|><|content_text|>Be concise.<|end_message|>"
         "<|message_system|><|content_text|>Thinking effort level: 0.9"
         "<|end_message|><|message_user|><|content_text|>What is 2+2?<"
         "|end_message|>");
  // (b) Thinking explicitly off.
  golden("golden-think-off", chat, {}, ReasoningOptions{.enabled = false},
         "<|message_system|><|content_text|>Be concise.<|end_message|>"
         "<|message_system|><|content_text|>Thinking effort level: 0<|"
         "end_message|><|message_user|><|content_text|>What is 2+2?<|e"
         "nd_message|>");
  // (c) Effort low and high.
  golden("golden-effort-low", chat, {},
         ReasoningOptions{.effort = ReasoningEffort::kLow},
         "<|message_system|><|content_text|>Be concise.<|end_message|>"
         "<|message_system|><|content_text|>Thinking effort level: 0.2"
         "<|end_message|><|message_user|><|content_text|>What is 2+2?<"
         "|end_message|>");
  golden("golden-effort-high", chat, {},
         ReasoningOptions{.effort = ReasoningEffort::kHigh},
         "<|message_system|><|content_text|>Be concise.<|end_message|>"
         "<|message_system|><|content_text|>Thinking effort level: 0.9"
         "<|end_message|><|message_user|><|content_text|>What is 2+2?<"
         "|end_message|>");

  // (d) Tools declared, an assistant tool call, the tool result and a
  // follow-up user turn.
  ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Get weather";
  tool.parameters_json =
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
  ChatMessage assistant{ChatRole::kAssistant, "Checking."};
  assistant.tool_calls.push_back(
      {"call_1", "get_weather", {{"city", "Rome", true}}});
  const std::vector<ChatMessage> tool_loop = {
      {ChatRole::kSystem, "Be concise."},
      {ChatRole::kUser, "Weather in Rome?"},
      assistant,
      {ChatRole::kTool, "22 C, sunny"},
      {ChatRole::kUser, "Thanks, summarize."},
  };
  golden("golden-tool-loop", tool_loop, {tool}, ReasoningOptions{},
         "<|message_system|>tool_declare<|content_xml|>[{\"description"
         "\":\"Get weather\",\"name\":\"get_weather\",\"parameters\":{"
         "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\""
         ":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]<|en"
         "d_message|><|message_system|><|content_text|>Be concise.<|en"
         "d_message|><|message_system|><|content_text|>Thinking effort"
         " level: 0.9<|end_message|><|message_user|><|content_text|>We"
         "ather in Rome?<|end_message|><|message_model|><|content_text"
         "|>Checking.<|end_message|><|message_model|>get_weather<|cont"
         "ent_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\""
         "city\":\"Rome\"}}<|end_message|><|content_model_end_sampling"
         "|><|message_tool|><|content_text|>22 C, sunny<|end_message|>"
         "<|message_user|><|content_text|>Thanks, summarize.<|end_mess"
         "age|>");

  // (e) Thinking off with tools: a closed thought behind the last message. A
  // budget of nothing is off as well; without tools nothing is added.
  const auto rendered = [&](const std::vector<ChatTool>& tools,
                            const ReasoningOptions& reasoning) {
    return *superroc::tokenization::Inkling2Render(tool_loop, tools,
                                                   ServeOptions(reasoning));
  };
  const std::string closed(superroc::tokenization::kInkling2ClosedThought);
  const std::string off = rendered({tool}, {.enabled = false});
  if (!off.ends_with("Thanks, summarize.<|end_message|>" + closed) ||
      off != rendered({tool}, {.budget_tokens = 0}) ||
      rendered({}, {.enabled = false}).find("<|content_thinking|>") !=
          std::string::npos ||
      rendered({tool}, {.effort = ReasoningEffort::kMinimal})
              .find("<|content_thinking|>") != std::string::npos) {
    std::cout << "FAIL thinking off with tools\n" << off << "\n";
    ++g_failures;
  }
}

void TestClosedThoughtHistory() {
  ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Get weather";
  tool.parameters_json =
      R"({"type":"object","properties":{"city":{"type":"string"}}})";
  const std::vector<ChatTool> tools{tool};
  const std::vector<ChatMessage> p1_messages{{ChatRole::kUser, "A"}};
  const std::vector<ChatMessage> p2_messages{
      {ChatRole::kUser, "A"},
      {ChatRole::kAssistant, "text"},
      {ChatRole::kUser, "B"},
  };
  const std::string closed(superroc::tokenization::kInkling2ClosedThought);
  const std::string opening(superroc::tokenization::kInkling2AnswerOpening);
  const std::string empty_thought =
      "<|message_model|><|content_thinking|><|end_message|>";
  const std::string remainder = opening.substr(empty_thought.size());
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "1", 1);
  const auto p1 = superroc::tokenization::Inkling2Render(p1_messages, tools,
                                                         Options("none"));
  const auto p2 = superroc::tokenization::Inkling2Render(p2_messages, tools,
                                                         Options("none"));
  if (!p1.has_value() || !p2.has_value() || !p1->ends_with(closed) ||
      p2->rfind(*p1 + remainder + "text", 0) != 0) {
    std::cout << "FAIL inkling2 closed history with tools\n";
    ++g_failures;
  } else {
    std::cout << "PASS inkling2 closed history with tools\n";
  }
  const auto p1_plain =
      superroc::tokenization::Inkling2Render(p1_messages, {}, Options("none"));
  const auto p2_plain =
      superroc::tokenization::Inkling2Render(p2_messages, {}, Options("none"));
  if (!p1_plain.has_value() || !p2_plain.has_value() ||
      p2_plain->rfind(*p1_plain + opening + "text", 0) != 0) {
    std::cout << "FAIL inkling2 closed history without tools\n";
    ++g_failures;
  } else {
    std::cout << "PASS inkling2 closed history without tools\n";
  }
  auto formatted = Options("none");
  formatted.json_schema_json = R"({"type":"object"})";
  const auto p1_json =
      superroc::tokenization::Inkling2Render(p1_messages, {}, formatted);
  const auto p2_json =
      superroc::tokenization::Inkling2Render(p2_messages, {}, formatted);
  if (!p1_json.has_value() || !p2_json.has_value() ||
      p2_json->rfind(*p1_json + "<|message_model|><|content_text|>text", 0) !=
          0) {
    std::cout << "FAIL inkling2 closed history with a response format\n";
    ++g_failures;
  } else {
    std::cout << "PASS inkling2 closed history with a response format\n";
  }
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
  const auto p2_off = superroc::tokenization::Inkling2Render(p2_messages, tools,
                                                             Options("none"));
  if (!p2_off.has_value() || p2_off->rfind(*p1 + remainder + "text", 0) == 0) {
    std::cout << "FAIL inkling2 switch off: closed thought in earlier turn\n";
    ++g_failures;
  } else {
    std::cout
        << "PASS inkling2 switch off: no closed thought in earlier turn\n";
  }
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
  const auto on0 =
      superroc::tokenization::Inkling2Render(p2_messages, tools, Options(""));
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "1", 1);
  const auto on1 =
      superroc::tokenization::Inkling2Render(p2_messages, tools, Options(""));
  if (!on0.has_value() || !on1.has_value() || *on0 != *on1) {
    std::cout << "FAIL inkling2 thinking on: switch changes output\n";
    ++g_failures;
  } else {
    std::cout << "PASS inkling2 thinking on: switch changes nothing\n";
  }
}

}  // namespace

int main() {
  // Fixtures stay as the maker's template: no closed thought in earlier turns.
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
  TestGoldenReasoningAndToolLoop();
  TestClosedThoughtHistory();

  // -- golden: one user message, default effort -----------------------
  {
    const std::vector<ChatMessage> messages{
        {ChatRole::kUser,
         "What is the capital of France? Answer in one word."}};
    ExpectRender(
        "golden-p1",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_user|><|content_text|>What is the capital of "
        "France? Answer in one word.<|end_message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("")));
  }
  // -- golden g2: system message first, then the effort message -------
  {
    const std::vector<ChatMessage> messages{
        {ChatRole::kSystem, "You are a helpful coding assistant."},
        {ChatRole::kUser,
         "Explain how a hash map handles collisions in three sentences."}};
    ExpectRender(
        "golden-g2",
        "<|message_system|><|content_text|>You are a helpful coding "
        "assistant.<|end_message|><|message_system|><|content_text|>Thinking "
        "effort level: 0.9<|end_message|><|message_user|><|content_text|>"
        "Explain how a hash map handles collisions in three sentences.<|end_"
        "message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("")));
  }
  // -- effort names and numbers --------------------------------------------
  {
    const std::vector<ChatMessage> messages{{ChatRole::kUser, "hi"}};
    ExpectRender(
        "effort-none",
        "<|message_system|><|content_text|>Thinking effort level: 0<|"
        "end_message|><|message_user|><|content_text|>hi<|end_"
        "message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("none")));
    ExpectRender(
        "effort-low",
        "<|message_system|><|content_text|>Thinking effort level: "
        "0.2<|end_message|><|message_user|><|content_text|>hi<|end_"
        "message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("low")));
    ExpectRender(
        "effort-xhigh",
        "<|message_system|><|content_text|>Thinking effort level: "
        "0.99<|end_message|><|message_user|><|content_text|>hi<|end_"
        "message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("xhigh")));
    ExpectRender(
        "effort-number",
        "<|message_system|><|content_text|>Thinking effort level: "
        "0.35<|end_message|><|message_user|><|content_text|>hi<|end_"
        "message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("0.35")));
    std::string error;
    const auto refused = superroc::tokenization::Inkling2Render(
        messages, {}, Options("1.5"), &error);
    if (!refused.has_value() && !error.empty()) {
      std::cout << "PASS effort-out-of-range refused: " << error << "\n";
    } else {
      ++g_failures;
      std::cout << "FAIL effort-out-of-range: expected a refusal\n";
    }
  }
  // -- thinking switches: request strength > think/effort > serve default --
  {
    const auto effort_case = [](const std::string& label,
                                const std::string& expected_level,
                                ReasoningOptions reasoning) {
      const std::vector<ChatMessage> messages{{ChatRole::kUser, "hi"}};
      auto options =
          superroc::tokenization::ResolveQwenChatOptions(reasoning, false);
      superroc::tokenization::Inkling2ApplyReasoning(reasoning, &options);
      ExpectRender(
          label,
          "<|message_system|><|content_text|>Thinking effort level: " +
              expected_level +
              "<|end_message|><|message_user|><|content_text|>hi<|end_"
              "message|>",
          superroc::tokenization::Inkling2Render(messages, {}, options));
    };
    // (a) nothing set: the template default.
    effort_case("switch-default", "0.9", ReasoningOptions{});
    // (b) thinking off.
    {
      ReasoningOptions reasoning;
      reasoning.enabled = false;
      effort_case("switch-disabled", "0", reasoning);
      // Only the zero level is thinking off; the engine keeps it off.
      const auto level = [](const std::string& strength) {
        ChatTemplateOptions options;
        options.reasoning_strength = strength;
        return std::optional<std::string>(
            superroc::tokenization::Inkling2ThinkingOff(options) ? "off"
                                                                 : "on");
      };
      for (const char* zero : {"none", "0", "0.0"}) {
        ExpectRender(std::string("off-") + zero, "off", level(zero));
      }
      for (const char* more : {"", "minimal", "0.01", "high", "nonsense"}) {
        ExpectRender(std::string("on-") + more, "on", level(more));
      }
    }
    // (c) low effort.
    {
      ReasoningOptions reasoning;
      reasoning.effort = ReasoningEffort::kLow;
      effort_case("switch-low", "0.2", reasoning);
    }
    // (d) off is off, whatever level stands beside it.
    {
      ReasoningOptions reasoning;
      reasoning.reasoning_strength = "medium";
      reasoning.enabled = false;
      effort_case("switch-off-beats-strength", "0", reasoning);
    }
    // (e) a strength beats an effort.
    {
      ReasoningOptions reasoning;
      reasoning.reasoning_strength = "medium";
      reasoning.effort = ReasoningEffort::kLow;
      effort_case("switch-strength-beats-effort", "0.7", reasoning);
    }
    // (f) What a request makes of the server's own strength.
    const auto merged = [](std::string_view server_kwargs,
                           const ReasoningOptions& request) {
      std::string flag_error;
      std::vector<std::string> notes;
      const auto defaults = superroc::ResolveReasoningFlags(
          {.template_kwargs = server_kwargs}, &notes, &flag_error);
      ReasoningOptions options = request;
      superroc::ApplyReasoningDefaults(defaults.value_or(ReasoningOptions{}),
                                       &options);
      return options;
    };
    constexpr std::string_view kServerNone = R"({"reasoning_strength":"none"})";
    constexpr std::string_view kServerLow = R"({"reasoning_strength":"low"})";
    effort_case("server-none", "0", merged(kServerNone, {}));
    effort_case("server-none-request-on", "0.9",
                merged(kServerNone, {.enabled = true}));
    effort_case("server-none-request-effort", "0.7",
                merged(kServerNone,
                       {.enabled = true, .effort = ReasoningEffort::kMedium}));
    effort_case("server-low", "0.2", merged(kServerLow, {}));
    effort_case("server-low-request-off", "0",
                merged(kServerLow, {.enabled = false}));
    effort_case("server-low-request-on", "0.2",
                merged(kServerLow, {.enabled = true}));
    effort_case("server-low-request-effort", "0.7",
                merged(kServerLow,
                       {.enabled = true, .effort = ReasoningEffort::kMedium}));
  }
  // -- no messages: the template still emits the effort message -------------
  {
    ExpectRender(
        "empty-conversation",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|>",
        superroc::tokenization::Inkling2Render({}, {}, Options("")));
  }
  // -- system-only conversation: the effort message trails ------------------
  {
    const std::vector<ChatMessage> messages{
        {ChatRole::kSystem, "You are helpful."}};
    ExpectRender(
        "system-only",
        "<|message_system|><|content_text|>You are helpful.<|end_message|><|"
        "message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("")));
  }
  // -- tools: the tool_declare block precedes everything --------------------
  {
    ChatTool tool;
    tool.name = "get_weather";
    tool.description = "Get the weather.";
    tool.parameters_json = R"({"location":{"type":"string"}})";
    const std::vector<ChatMessage> messages{{ChatRole::kUser, "hi"}};
    const std::vector<ChatTool> tools{tool};
    ExpectRender(
        "tool-declare",
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Get "
        "the weather.\",\"name\":\"get_weather\",\"parameters\":{\"location\":"
        "{\"type\":\"string\"}},\"type\":\"function\"}]<|end_message|><|"
        "message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_user|><|content_text|>hi<|end_message|>",
        superroc::tokenization::Inkling2Render(messages, tools, Options("")));
  }
  // -- an assistant turn with a tool call, and the tool reply ---------------
  {
    ChatMessage user{ChatRole::kUser, "What is the weather in Paris?"};
    ChatMessage assistant{ChatRole::kAssistant, ""};
    assistant.tool_calls.push_back(
        {"call_1", "get_weather", {{"location", "Paris", true}}});
    ChatMessage reply{ChatRole::kTool, "15 degrees"};
    reply.name = "get_weather";
    const std::vector<ChatMessage> messages{user, assistant, reply};
    ExpectRender(
        "tool-call-round-trip",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_user|><|content_text|>What is the weather in "
        "Paris?<|end_message|><|message_model|>get_weather<|content_invoke_"
        "tool_json|>{\"name\":\"get_weather\",\"args\":{\"location\":\"Paris\"}"
        "}<|end_message|><|content_model_end_sampling|><|message_tool|>get_"
        "weather<|content_text|>15 degrees<|end_message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("")));
  }
  // -- a tool reply that names its call through the id ----------------------
  {
    ChatMessage user{ChatRole::kUser, "q"};
    ChatMessage assistant{ChatRole::kAssistant, ""};
    assistant.tool_calls.push_back({"call_1", "lookup", {{"key", "x", true}}});
    ChatMessage reply{ChatRole::kTool, "value"};
    reply.tool_call_id = "call_1";
    const std::vector<ChatMessage> messages{user, assistant, reply};
    ExpectRender(
        "tool-reply-by-id",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_user|><|content_text|>q<|end_message|><|message_"
        "model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\""
        ":{\"key\":\"x\"}}<|end_message|><|content_model_end_sampling|><|"
        "message_tool|>lookup<|content_text|>value<|end_message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("")));
  }
  // -- reasoning content, then the answer ----------------------------------
  {
    ChatMessage assistant{ChatRole::kAssistant, "The answer is 4."};
    assistant.thought = "Adding 2 and 2.";
    const std::vector<ChatMessage> messages{assistant};
    ExpectRender(
        "assistant-reasoning",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_model|><|content_thinking|>Adding 2 and 2.<|end_"
        "message|><|content_text|>The answer is 4.<|end_message|><|content_"
        "model_end_sampling|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("")));
  }
  // -- a non-assistant message with empty content keeps its text channel ----
  {
    const std::vector<ChatMessage> messages{{ChatRole::kUser, ""}};
    ExpectRender(
        "empty-user-content",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_user|><|content_text|><|end_message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options("")));
  }
  // -- an image uses the vision layout; a developer message is a system one --
  {
    std::vector<ChatMessage> messages{{ChatRole::kUser, "look"}};
    ChatMessage::ImagePart image;
    image.bytes = std::make_shared<const std::vector<std::uint8_t>>(
        std::vector<std::uint8_t>{1, 2, 3});
    messages[0].images.push_back(std::move(image));
    std::string error;
    ExpectRender(
        "image-layout",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_user|><__media__><|end_message|><|message_user|>"
        "<|content_text|>look<|end_message|>",
        superroc::tokenization::Inkling2Render(messages, {}, Options(""),
                                               &error));
    const std::vector<ChatMessage> developer{{ChatRole::kDeveloper, "d"}};
    const std::vector<ChatMessage> system{{ChatRole::kSystem, "d"}};
    ExpectRender(
        "developer-is-system",
        *superroc::tokenization::Inkling2Render(system, {}, Options("")),
        superroc::tokenization::Inkling2Render(developer, {}, Options(""),
                                               &error));
  }

  // -- the levels listed for clients are the prompts a request can get -----
  {
    const std::string wrong = superroc::testing::CheckEffortLevels(
        superroc::tokenization::Inkling2ReasoningEffortLevels(),
        [](ReasoningEffort effort) {
          const ReasoningOptions reasoning{.effort = effort};
          auto options = ResolveQwenChatOptions(reasoning);
          superroc::tokenization::Inkling2ApplyReasoning(reasoning, &options);
          return superroc::tokenization::Inkling2Render(
              std::vector<ChatMessage>{{ChatRole::kUser, "Hello"}}, {},
              options);
        });
    if (wrong.empty()) {
      std::cout << "PASS effort levels\n";
    } else {
      ++g_failures;
      std::cout << "FAIL effort levels: " << wrong << "\n";
    }
  }

  // -- the rendered golden tokenizes to the 27 tokens llama.cpp counted -----
  const char* gguf_env = std::getenv("SUPERROC_INK_GGUF");
  fs::path gguf;
  if (gguf_env != nullptr && gguf_env[0] != '\0') {
    gguf = fs::path(gguf_env);
  } else if (const char* home = std::getenv("HOME");
             home != nullptr && home[0] != '\0') {
    gguf = fs::path(home) / "models" / "inkling2-mini" /
           "Inkling-2-Mini-IQ4_NL.gguf";
  }
  if (gguf.empty() || !fs::exists(gguf)) {
    std::cout << "SKIP tokenize leg: GGUF is absent\n";
  } else {
    std::string error;
    const auto reader = superroc::core::GgufReader::OpenFile(gguf, &error);
    if (reader == nullptr) {
      std::cout << "FAIL tokenize leg: " << error << "\n";
      return 1;
    }
    auto tokenizer =
        superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
    if (tokenizer == nullptr) {
      std::cout << "FAIL tokenize leg: " << error << "\n";
      return 1;
    }
    const std::vector<ChatMessage> messages{
        {ChatRole::kUser,
         "What is the capital of France? Answer in one word."}};
    const auto tokens = superroc::tokenization::Inkling2RenderAndTokenize(
        *tokenizer, messages, {}, Options(""));
    if (!tokens.has_value()) {
      std::cout << "FAIL tokenize leg: render failed\n";
      return 1;
    }
    if (tokens->size() != 27) {
      ++g_failures;
      std::cout << "FAIL tokenize leg: " << tokens->size()
                << " tokens, expected 27\n";
    } else {
      std::cout << "PASS tokenize leg: 27 tokens\n";
    }
    // Framing is special tokens, content is text: the first token must be
    // <|message_system|> and the last must be <|end_message|>.
    const auto system_token = tokenizer->FindSpecialToken("<|message_system|>");
    const auto end_token = tokenizer->FindSpecialToken("<|end_message|>");
    if (system_token.has_value() && end_token.has_value() &&
        (*tokens)[0] == *system_token && tokens->back() == *end_token) {
      std::cout << "PASS tokenize leg: framing tokens at both ends\n";
    } else {
      ++g_failures;
      std::cout << "FAIL tokenize leg: framing tokens misplaced\n";
    }
  }

  if (g_failures != 0) {
    std::cout << "FAIL inkling2_template_test: " << g_failures
              << " case(s) differ\n";
    return 1;
  }
  std::cout << "PASS inkling2_template_test\n";
  return 0;
}
