// Flint: chat render equality against fixtures/render.json (jinja2 reference).

#include "src/models/flint/flint_chat.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/core/json.hpp"

namespace {

namespace json = superroc::json;
using superroc::ReasoningEffort;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::ChatTool;
using superroc::tokenization::ResolveQwenChatOptions;

std::string ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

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
    arg.value = value.dump();
  }
  return arg;
}

bool BuildMessage(const json::Value& node, ChatMessage* out,
                  std::string* error) {
  if (!RoleFromString(node.member_str("role"), &out->role)) {
    *error = std::string("unknown role: ") + node.member_str("role");
    return false;
  }
  out->content = node.member_str("content");
  out->thought = node.member_str("reasoning_content");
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
      out->tool_calls.push_back(std::move(call));
    }
  }
  return true;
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
  std::cout << "  first diff at byte " << offset << " (expected "
            << expected.size() << " bytes, actual " << actual.size()
            << " bytes)\n";
  std::cout << "  expected[" << first << "..]: " << expected.substr(first, 120)
            << "\n";
  std::cout << "  actual  [" << first << "..]: " << actual.substr(first, 120)
            << "\n";
}

// Golden renders through the option resolver the serve path uses, so the
// prompt bytes a request produces are frozen: no reasoning fields, thinking
// off, the low and high effort spellings, and the tool loop with a follow-up
// user turn. Returns the number of failed cases.
int GoldenReasoningCases() {
  int failures = 0;
  const auto golden = [&](const std::string& name,
                          const std::vector<ChatMessage>& messages,
                          const std::vector<ChatTool>& tools,
                          const superroc::ReasoningOptions& reasoning,
                          std::string_view expected) {
    ChatTemplateOptions options = ResolveQwenChatOptions(reasoning);
    options.add_generation_prompt = true;
    options.open_thinking = reasoning.enabled.value_or(false);
    std::string error;
    const auto rendered = superroc::tokenization::FlintRender(
        std::span<const ChatMessage>(messages.data(), messages.size()),
        std::span<const ChatTool>(tools.data(), tools.size()), options, &error);
    if (!rendered.has_value()) {
      std::cout << "FAIL " << name << ": render failed: " << error << "\n";
      ++failures;
      return;
    }
    if (*rendered == expected) {
      std::cout << "PASS " << name << "\n";
      return;
    }
    ++failures;
    std::cout << "FAIL " << name << "\n  got:  [" << *rendered << "]\n  want: ["
              << expected << "]\n";
  };

  const std::vector<ChatMessage> chat = {
      {ChatRole::kSystem, "Be concise."},
      {ChatRole::kUser, "What is 2+2?"},
  };

  // (a) A request that sets no reasoning field.
  golden("golden-default", chat, {}, {},
         "<|system|>Be concise.<|user|>What is 2+2?<|assistant|>");
  // (b) Thinking explicitly off: the reply starts behind a closed thought.
  const auto words = superroc::tokenization::kClosedThought;
  golden("golden-think-off", chat, {}, {.enabled = false},
         "<|system|>Be concise.<|user|>What is 2+2?<|assistant|><think>" +
             std::string(words) + "</think>");
  if (words.size() < 4) {
    ++failures;
    std::cout << "FAIL the closed thought has to say something\n";
  }
  // Thinking asked for by name: the prompt opens the thought. Left to itself
  // the model skips the tag before many math problems.
  golden("golden-think-on", chat, {}, {.enabled = true},
         "<|system|>Be concise.<|user|>What is 2+2?<|assistant|><think>");
  // (c) Effort low and high.
  golden("golden-effort-low", chat, {}, {.effort = ReasoningEffort::kLow},
         "<|system|>Be concise.<|user|>What is 2+2?<|assistant|>");
  golden("golden-effort-high", chat, {}, {.effort = ReasoningEffort::kHigh},
         "<|system|>Be concise.<|user|>What is 2+2?<|assistant|>");

  // (d) Tools declared, an assistant tool call, the tool result and a
  // follow-up user turn.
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
  const std::vector<ChatTool> tools = {
      {
          .name = "get_weather",
          .description = "Get weather",
          .parameters_json =
              R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})",
      },
  };
  golden("golden-tool-loop", tool_loop, tools, {},
         "<|system|>Be concise.<|system|>\n# Tools\n\nYou may call one"
         " or more functions to assist with the user query.\n\nYou are"
         " provided with function signatures within <tools></tools> XM"
         "L tags:\n<tools>{\"name\": \"get_weather\", \"description"
         "\": \"Get weather\", \"parameters\": {\"type\": \"object\", "
         "\"properties\": {\"city\": {\"type\": \"string\"}}, \"requir"
         "ed\": [\"city\"]}}</tools>\n\nFor each function call, outp"
         "ut the function name and arguments within the following XML "
         "format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg"
         "_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n<|"
         "user|>Weather in Rome?<|assistant|>Checking.<tool_call>get_w"
         "eather<arg_key>city</arg_key><arg_value>Rome</arg_value></to"
         "ol_call><|observation|><tool_response>22 C, sunny</tool_resp"
         "onse><|user|>Thanks, summarize.<|assistant|>");
  return failures;
}

int TestClosedThoughtHistory() {
  int failures = 0;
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
  setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
  ChatTemplateOptions off;
  off.add_generation_prompt = true;
  off.enable_thinking = false;
  std::string error;
  const auto p1 = superroc::tokenization::FlintRender(
      std::span<const ChatMessage>(p1_messages.data(), p1_messages.size()),
      std::span<const ChatTool>(tools.data(), tools.size()), off, &error);
  const auto p2 = superroc::tokenization::FlintRender(
      std::span<const ChatMessage>(p2_messages.data(), p2_messages.size()),
      std::span<const ChatTool>(tools.data(), tools.size()), off, &error);
  if (!p1.has_value() || !p2.has_value() || p2->rfind(*p1 + "text", 0) != 0) {
    std::cout << "FAIL flint closed history: P2 does not start with P1+text\n";
    ++failures;
  } else {
    std::cout << "PASS flint closed history: P2 starts with P1+text\n";
  }
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  const auto p2_off = superroc::tokenization::FlintRender(
      std::span<const ChatMessage>(p2_messages.data(), p2_messages.size()),
      std::span<const ChatTool>(tools.data(), tools.size()), off, &error);
  const std::string closed =
      "<think>" + std::string(superroc::tokenization::kClosedThought) +
      "</think>text";
  if (!p2_off.has_value() || p2_off->find(closed) != std::string::npos) {
    std::cout << "FAIL flint switch off: closed thought in earlier turn\n";
    ++failures;
  } else {
    std::cout << "PASS flint switch off: no closed thought in earlier turn\n";
  }
  ChatTemplateOptions on;
  on.add_generation_prompt = true;
  on.enable_thinking = true;
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
  const auto on0 = superroc::tokenization::FlintRender(
      std::span<const ChatMessage>(p2_messages.data(), p2_messages.size()),
      std::span<const ChatTool>(tools.data(), tools.size()), on, &error);
  setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
  const auto on1 = superroc::tokenization::FlintRender(
      std::span<const ChatMessage>(p2_messages.data(), p2_messages.size()),
      std::span<const ChatTool>(tools.data(), tools.size()), on, &error);
  if (!on0.has_value() || !on1.has_value() || *on0 != *on1) {
    std::cout << "FAIL flint thinking on: switch changes output\n";
    ++failures;
  } else {
    std::cout << "PASS flint thinking on: switch changes nothing\n";
  }
  return failures;
}

int CycleReminderCases() {
  using namespace superroc::tokenization;
  const std::vector<ChatTool> tools = {{.name = "run"}};
  for (bool thinking : {false, true}) {
    std::vector<ChatMessage> messages = {{ChatRole::kUser, "Fix"},
                                         {ChatRole::kTool, "AssertionError"}};
    ChatTemplateOptions opts;
    opts.enable_thinking = thinking;
    opts.open_thinking = thinking;
    const auto plain = FlintRender(messages, tools, opts);
    opts.tool_cycle_reminder = true;
    std::vector<ContentSpan> spans;
    auto text = FlintRender(messages, tools, opts, nullptr, &spans);
    const auto reminder = "<|developer|>" + std::string(kToolCycleReminder);
    if (!plain || !text || text->find(reminder) == std::string::npos ||
        spans.empty() ||
        text->substr(spans.back().offset, spans.back().size) !=
            kToolCycleReminder ||
        text->erase(text->find(reminder), reminder.size()) != *plain)
      return 1;
    // The extra system message probes where the next turn diverges.
    messages.push_back({ChatRole::kSystem, "probe"});
    const auto probe = FlintRender(messages, tools, opts);
    if (!probe || probe->find(kToolCycleReminder) != std::string::npos)
      return 1;
  }
  return 0;
}

}  // namespace

int main() {
  // Fixtures stay as the maker's template: no closed thought in earlier turns.
  setenv("SUPERROC_FORCE_THINK_OFF", "0", 1);
#ifndef FLINT_RENDER
  std::cout << "FAIL flint_chat_test: FLINT_RENDER is unset\n";
  return 1;
#else
  json::Value cases;
  try {
    cases = json::parse(ReadFile(FLINT_RENDER));
  } catch (const std::exception& e) {
    std::cout << "FAIL flint_chat_test: cannot parse render.json: " << e.what()
              << "\n";
    return 1;
  }
  if (!cases.is_array() || cases.items().size() != 6) {
    std::cout << "FAIL flint_chat_test: expected 6 cases\n";
    return 1;
  }

  int failures = 0;
  int count = 0;
  failures += CycleReminderCases();
  failures += GoldenReasoningCases();
  failures += TestClosedThoughtHistory();
  for (const json::Value& entry : cases.items()) {
    ++count;
    const json::Value* messages_node = entry.find("messages");
    if (messages_node == nullptr || !messages_node->is_array()) {
      std::cout << "FAIL case " << count << ": no messages array\n";
      ++failures;
      continue;
    }
    std::vector<ChatMessage> messages;
    std::string error;
    bool bad = false;
    for (const json::Value& node : messages_node->items()) {
      ChatMessage message;
      if (!BuildMessage(node, &message, &error)) {
        std::cout << "FAIL case " << count << ": " << error << "\n";
        bad = true;
        break;
      }
      messages.push_back(std::move(message));
    }
    if (bad) {
      ++failures;
      continue;
    }
    std::vector<ChatTool> tools;
    const json::Value* tools_node = entry.find("tools");
    if (tools_node != nullptr && tools_node->is_array()) {
      for (const json::Value& node : tools_node->items()) {
        tools.push_back(BuildTool(node));
      }
    }
    ChatTemplateOptions options;
    options.add_generation_prompt = true;
    const auto rendered = superroc::tokenization::FlintRender(
        std::span<const ChatMessage>(messages.data(), messages.size()),
        std::span<const ChatTool>(tools.data(), tools.size()), options, &error);
    if (!rendered.has_value()) {
      std::cout << "FAIL case " << count << ": render failed: " << error
                << "\n";
      ++failures;
      continue;
    }
    const std::string expected = entry.member_str("text");
    if (*rendered != expected) {
      std::size_t offset = 0;
      while (offset < rendered->size() && offset < expected.size() &&
             (*rendered)[offset] == expected[offset]) {
        ++offset;
      }
      std::cout << "FAIL case " << count << ": render differs\n";
      PrintDiffContext(expected, *rendered, offset);
      ++failures;
      continue;
    }
    std::cout << "PASS case " << count << ": " << rendered->size()
              << " bytes match\n";
  }

  if (failures != 0) {
    std::cout << "FAIL flint_chat_test: " << failures << " of " << count
              << " cases differ\n";
    return 1;
  }
  std::cout << "PASS flint_chat_test: all " << count << " cases match\n";
  return 0;
#endif
}
