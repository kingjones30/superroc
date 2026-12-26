// NANBEIGE CHAT: the Super ROC renderer must reproduce the model GGUF's own
// chat template byte for byte. The expected prompts below are jinja2 3.1.6
// renders of the exact template extracted from the GGUF
// (tokenizer.chat_template, sha256
// f2b1e2a1be25d277e8c903a2aa4d69ca5fd8a0fcb37d4792088e72426df5b91c), not of a
// hand copy. Any byte difference fails the test.
//
// Detection is also covered: only a llama-architecture GGUF whose template
// opens ChatML assistant turns that reason inside a think block is Nanbeige
// chat. Every other llama model must fall through to the plain concatenation
// path.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/nanbeige_chat.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace {

using superroc::ReasoningEffort;
using superroc::server::IsNanbeigeChat;
using superroc::server::NanbeigeRender;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::ChatTool;
using superroc::tokenization::ResolveQwenChatOptions;

void Fail(const std::string& msg) {
  std::cerr << "FAIL nanbeige_chat_render_test: " << msg << "\n";
  std::exit(1);
}

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    Fail(msg);
  }
}

// Built from code points so no tool rewrites the angle brackets.
constexpr std::string_view kThinkOpen = "\x3Cthink\x3E";

void ExpectRender(std::string_view name,
                  const std::vector<ChatMessage>& messages,
                  const std::vector<ChatTool>& tools,
                  const ChatTemplateOptions& options,
                  std::string_view expected) {
  std::string error;
  const auto got = NanbeigeRender(messages, tools, options, &error);
  Expect(got.has_value(), std::string(name) + ": render refused: " + error);
  if (*got == expected) {
    return;
  }
  std::size_t at = 0;
  while (at < got->size() && at < expected.size() &&
         (*got)[at] == expected[at]) {
    ++at;
  }
  const std::size_t window = 48;
  const std::size_t from = at > window ? at - window : 0;
  Fail(std::string(name) + ": byte mismatch at offset " + std::to_string(at) +
       " (got " + std::to_string(got->size()) + " bytes, want " +
       std::to_string(expected.size()) +
       ")\n  got:  " + got->substr(from, window * 2) +
       "\n  want: " + std::string(expected.substr(from, window * 2)));
}

ChatTemplateOptions ThinkingOn() {
  ChatTemplateOptions options;
  options.add_generation_prompt = true;
  options.enable_thinking = true;
  return options;
}

ChatTool WeatherTool() {
  ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Look up the weather";
  tool.parameters_json =
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
  tool.definition_json =
      R"({"type":"function","function":{"name":"get_weather","description":"Look up the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})";
  return tool;
}

ChatMessage::ToolCall WeatherCall(std::string id, std::string city) {
  ChatMessage::ToolCall call;
  call.id = std::move(id);
  call.name = "get_weather";
  call.arguments.push_back(
      ChatMessage::ToolArgument{std::string("city"), std::move(city), true});
  return call;
}

// 1. Plain chat: no system turn, thinking on.
void TestPlain() {
  const std::vector<ChatMessage> messages = {
      ChatMessage(ChatRole::kUser, "Hello, who are you?")};
  ExpectRender("plain", messages, {}, ThinkingOn(),
               "<|im_start|>"
               "system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模"
               "型。<|im_end|>\n<|im_start|>user\nHello, who are"
               " you?<|im_end|>\n<|im_start|>assistant\n<think>\n");
}

// 2. Explicit system message, thinking on.
void TestSystem() {
  const std::vector<ChatMessage> messages = {
      ChatMessage(ChatRole::kSystem, "You are a concise assistant."),
      ChatMessage(ChatRole::kUser, "Say hi in one word.")};
  ExpectRender("system", messages, {}, ThinkingOn(),
               "<|im_start|>system\nYou are a concise "
               "assistant.<|im_end|>\n<|im_start|>user\nSay hi in one wor"
               "d.<|im_end|>\n<|im_start|>assistant\n<think>\n");
}

// 3. Tools, assistant history with reasoning_content and two tool calls, then
// two grouped tool results and a follow-up user turn.
void TestTools() {
  ChatMessage assistant(ChatRole::kAssistant, "Let me check.");
  assistant.thought = "I should call the weather tool twice.";
  assistant.tool_calls.push_back(WeatherCall("call_1", "Paris"));
  assistant.tool_calls.push_back(WeatherCall("call_2", "Rome"));
  const std::vector<ChatMessage> messages = {
      ChatMessage(ChatRole::kUser, "What is the weather in Paris and Rome?"),
      assistant, ChatMessage(ChatRole::kTool, "18 C, clear"),
      ChatMessage(ChatRole::kTool, "22 C, sunny"),
      ChatMessage(ChatRole::kUser, "Thanks, summarize.")};
  const std::vector<ChatTool> tools = {WeatherTool()};
  ExpectRender(
      "tools", messages, tools, ThinkingOn(),
      "<|im_start|>"
      "system\n你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。"
      "根据问题，你需要进行一个或多个函数/"
      "工具调用以实现目的，请尽量尝试探索通过工具解决问题"
      "。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问"
      "题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n如果"
      "调用结果已经足够回答用户问题，请对历史结"
      "果进行总结，使用自然语言回复用户。# Tools\n\nYou may call one or more "
      "functions to assist with the user query.\n"
      "\nYou are provided with function signatures within <tools></tools> XML "
      "tags:\n<tools>\n{\"funct"
      "ion\": {\"description\": \"Look up the weather\", \"name\": "
      "\"get_weather\", \"parameters\": {"
      "\"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": "
      "[\"city\"], \"type\": \"objec"
      "t\"}}, \"type\": \"function\"}\n</tools>\n\nFor each function call, "
      "output the function name an"
      "d arguments within the following XML "
      "format:\n<tool_call>\n<function=example_function_name>\n<p"
      "arameter=example_parameter_1>\nvalue_1\n</"
      "parameter>\n<parameter=example_parameter_2>\nThis is "
      "the value for the second parameter\nthat can span\nmultiple "
      "lines\n</parameter>\n</function>\n<"
      "/tool_call><|im_end|>\n<|im_start|>user\nWhat is the weather in Paris "
      "and Rome?<|im_end|>\n<|im"
      "_start|>assistant\n<think>\nI should call the weather tool "
      "twice.\n</think>\n\nLet me check.\n"
      "\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</"
      "parameter>\n</function>\n</to"
      "ol_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n<"
      "/parameter>\n</function"
      ">\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n18 C, "
      "clear\n</tool_response>\n<t"
      "ool_response>\n22 C, "
      "sunny\n</tool_response><|im_end|>\n<|im_start|>user\nThanks, "
      "summarize.<|i"
      "m_end|>\n<|im_start|>assistant\n<think>\n");
}

// 4. Thinking off: the generation prompt opens and closes an empty reasoning
// block so the model starts in content.
void TestThinkingOff() {
  const std::vector<ChatMessage> messages = {
      ChatMessage(ChatRole::kUser, "Explain gravity in one sentence.")};
  ChatTemplateOptions options;
  options.add_generation_prompt = true;
  options.enable_thinking = false;
  ExpectRender(
      "nothink", messages, {}, options,
      "<|im_start|>"
      "system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。<|im_"
      "end|>\n<|im_start|>user\nExplain gravit"
      "y in one "
      "sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
}

// Golden renders through the option resolver the serve path uses, so the
// prompt bytes a request produces are frozen: no reasoning fields, thinking
// off, the low and high effort spellings, and the tool loop with a follow-up
// user turn.
void TestGoldenReasoningAndToolLoop() {
  const auto golden =
      [&](std::string_view name, const std::vector<ChatMessage>& messages,
          const std::vector<ChatTool>& tools,
          const ChatTemplateOptions& options, std::string_view expected) {
        ExpectRender(name, messages, tools, options, expected);
      };

  const std::vector<ChatMessage> chat = {
      ChatMessage(ChatRole::kSystem, "Be concise."),
      ChatMessage(ChatRole::kUser, "What is 2+2?")};

  // (a) A request that sets no reasoning field: the resolver keeps the
  // template's thinking-on default.
  golden("golden-default", chat, {}, ResolveQwenChatOptions({}),
         "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user"
         "\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n");

  // (b) Thinking explicitly off.
  golden("golden-think-off", chat, {},
         ResolveQwenChatOptions({.enabled = false}),
         "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user"
         "\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n"
         "</think>\n\n");

  // (c) Effort low and high.
  golden("golden-effort-low", chat, {},
         ResolveQwenChatOptions({.effort = ReasoningEffort::kLow}),
         "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user"
         "\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n");
  golden("golden-effort-high", chat, {},
         ResolveQwenChatOptions({.effort = ReasoningEffort::kHigh}),
         "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user"
         "\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n");

  // (d) Tools declared, an assistant tool call, the tool result and a
  // follow-up user turn.
  ChatMessage assistant(ChatRole::kAssistant, "Checking.");
  assistant.tool_calls.push_back(WeatherCall("call_1", "Rome"));
  const std::vector<ChatMessage> tool_loop = {
      ChatMessage(ChatRole::kSystem, "Be concise."),
      ChatMessage(ChatRole::kUser, "Weather in Rome?"), assistant,
      ChatMessage(ChatRole::kTool, "22 C, sunny"),
      ChatMessage(ChatRole::kUser, "Thanks, summarize.")};
  golden("golden-tool-loop", tool_loop, {WeatherTool()},
         ResolveQwenChatOptions({}),
         "<|im_start|>system\nBe concise.\n\n# Tools\n\nYou may call o"
         "ne or more functions to assist with the user query.\n\nYou a"
         "re provided with function signatures within <tools></tools> "
         "XML tags:\n<tools>\n{\"function\": {\"description\": \"Look "
         "up the weather\", \"name\": \"get_weather\", \"parameters\":"
         " {\"properties\": {\"city\": {\"type\": \"string\"}}, \"requ"
         "ired\": [\"city\"], \"type\": \"object\"}}, \"type\": \"func"
         "tion\"}\n</tools>\n\nFor each function call, output the func"
         "tion name and arguments within the following XML format:\n<t"
         "ool_call>\n<function=example_function_name>\n<parameter=exam"
         "ple_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_"
         "parameter_2>\nThis is the value for the second parameter\nth"
         "at can span\nmultiple lines\n</parameter>\n</function>\n</to"
         "ol_call><|im_end|>\n<|im_start|>user\nWeather in Rome?<|im_e"
         "nd|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nChecking"
         ".\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n"
         "Rome\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|i"
         "m_start|>user\n<tool_response>\n22 C, sunny\n</tool_response"
         "><|im_end|>\n<|im_start|>user\nThanks, summarize.<|im_end|>"
         "\n<|im_start|>assistant\n<think>\n");
}

// The template refuses a system turn that is not first. Agent clients send
// them, so each becomes a system turn where it was sent.
void TestLateSystemStaysInPlace() {
  const std::vector<ChatMessage> messages = {
      ChatMessage(ChatRole::kUser, "hi"),
      ChatMessage(ChatRole::kSystem, "late")};
  std::string error;
  const auto got = NanbeigeRender(messages, {}, ThinkingOn(), &error);
  Expect(got.has_value(), "late system message: " + error);
  Expect(got && got->ends_with("<|im_start|>user\nhi<|im_end|>\n"
                               "<|im_start|>system\nlate<|im_end|>\n"
                               "<|im_start|>assistant\n<think>\n"),
         "late system message is a turn in place");
}

// --- Detection -------------------------------------------------------------

void AppendPod(std::vector<std::uint8_t>& buffer, std::uint64_t value,
               std::size_t size) {
  for (std::size_t index = 0; index < size; ++index) {
    buffer.push_back(static_cast<std::uint8_t>(value >> (8 * index)));
  }
}

void AppendString(std::vector<std::uint8_t>& buffer, std::string_view text) {
  AppendPod(buffer, text.size(), 8);
  buffer.insert(buffer.end(), text.begin(), text.end());
}

void AppendStringValue(std::vector<std::uint8_t>& buffer, std::string_view key,
                       std::string_view value) {
  AppendString(buffer, key);
  AppendPod(buffer, 8, 4);  // kString
  AppendString(buffer, value);
}

// A header-only GGUF carrying string metadata; no tensors.
std::vector<std::uint8_t> BuildMetadataGguf(
    const std::vector<std::pair<std::string, std::string>>& entries) {
  std::vector<std::uint8_t> buffer;
  buffer.insert(buffer.end(), {'G', 'G', 'U', 'F'});
  AppendPod(buffer, 3, 4);  // version
  AppendPod(buffer, 0, 8);  // tensor count
  AppendPod(buffer, entries.size(), 8);
  for (const auto& [key, value] : entries) {
    AppendStringValue(buffer, key, value);
  }
  while (buffer.size() % 32 != 0) {
    buffer.push_back(0);
  }
  return buffer;
}

bool Detection(const std::vector<std::pair<std::string, std::string>>& entries,
               std::string* error) {
  const auto file = BuildMetadataGguf(entries);
  const auto reader =
      superroc::core::GgufReader::OpenMemory(file.data(), file.size(), error);
  Expect(reader != nullptr, "open synthetic GGUF: " + *error);
  return IsNanbeigeChat(*reader);
}

// The state behind a prompt is stored whole, so it serves the next turn only
// when that turn begins with all of the prompt. The prompt ends in the start
// of a thought. The reply behind it may come back with its thought, without
// it, or have it dropped by the template. The vocabulary has no token for more
// than one line break, so the same text is the same tokens.
void TestNextTurnRepeatsThePrompt() {
  for (const bool thinking : {true, false})
    for (const bool preserve : {true, false})
      for (const std::string thought : {"", "I look it up."})
        for (const bool tool : {true, false}) {
          ChatTemplateOptions options;
          options.enable_thinking = thinking;
          options.preserve_thinking = preserve;
          std::vector<ChatMessage> messages{ChatMessage(ChatRole::kUser, "?")};
          for (int turn = 0; turn < 3; ++turn) {
            const auto prompt = NanbeigeRender(messages, {}, options);
            ChatMessage reply(ChatRole::kAssistant, "Two.");
            if (thinking)
              reply.thought = thought;
            messages.push_back(reply);
            messages.emplace_back(tool ? ChatRole::kTool : ChatRole::kUser,
                                  "Three?");
            const auto next = NanbeigeRender(messages, {}, options);
            Expect(prompt && next, "both turns render");
            Expect(next->starts_with(*prompt),
                   "turn " + std::to_string(turn) + " with thinking " +
                       (thinking ? "on" : "off") +
                       " stands at the beginning of the next one");
          }
        }
}

void TestDetection() {
  std::string error;
  std::string nanbeige_template =
      "<|im_start|>system\n...\n<|im_start|>assistant\n";
  nanbeige_template += kThinkOpen;
  nanbeige_template += "\n";
  Expect(Detection({{"general.architecture", "llama"},
                    {"tokenizer.chat_template", nanbeige_template}},
                   &error),
         "llama GGUF with ChatML + reasoning template must be Nanbeige chat");
  Expect(!Detection({{"general.architecture", "llama"},
                     {"tokenizer.chat_template",
                      "<|im_start|>user\nplain<|im_end|>\n"}},
                    &error),
         "llama GGUF without an assistant reasoning template is not Nanbeige");
  Expect(!Detection({{"general.architecture", "qwen2"},
                     {"tokenizer.chat_template", nanbeige_template}},
                    &error),
         "a non-llama GGUF is never Nanbeige chat");
  Expect(!Detection({{"general.architecture", "llama"}}, &error),
         "a llama GGUF without a chat template is not Nanbeige chat");
}

}  // namespace

int main() {
  TestPlain();
  TestNextTurnRepeatsThePrompt();
  TestSystem();
  TestTools();
  TestThinkingOff();
  TestGoldenReasoningAndToolLoop();
  TestLateSystemStaysInPlace();
  TestDetection();
  std::cout << "PASS nanbeige_chat_render_test\n";
  return 0;
}
