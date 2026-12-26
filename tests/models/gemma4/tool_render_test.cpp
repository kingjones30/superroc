// GEMMA 4 TOOL DECLARATIONS: the Super ROC renderer must reproduce the
// model's own chat template byte for byte when a request declares tools.
// The expected prompts below are jinja2 3.1.2 renders of the official
// template (work/g4pf/gemma4-31b-chat-template.jinja, the artifact's
// tokenizer.chat_template) made by work/g4pf/t2_ref_render.py with
// bos_token = "" (the tokenizer prepends it), add_generation_prompt = true
// and the arguments passed as mappings (the template's exact-DSL path, the
// one the server produces by parsing the client's arguments string). Any
// byte difference fails the test.
//
// Fixtures:
//   A  tools only, no messages
//   B  user -> assistant tool call -> tool result -> assistant
//   C  two tools, an assistant turn with two calls and two results

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/gemma4/chat_template.hpp"

namespace {

using superroc::json::Value;
using superroc::models::gemma4::chat::Message;
using superroc::models::gemma4::chat::RenderChat;
using superroc::models::gemma4::chat::RenderOptions;
using superroc::models::gemma4::chat::ToolCall;

constexpr std::string_view kShellJson =
    R"g4({"type":"function","function":{"name":"shell","description":"Run a shell command","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Run a shell command"}},"required":["command"]}}})g4";
constexpr std::string_view kWriteJson =
    R"g4({"type":"function","function":{"name":"write_file","description":"Write a file","parameters":{"type":"object","properties":{"zz_default":{"default":3,"type":"integer"},"path":{"description":"Target path","type":"string","nullable":true},"mode":{"type":"string","enum":["write","append"]},"rows":{"type":"array","items":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},"options":{"type":"object","properties":{"create_parents":{"type":"boolean"},"encoding":{"type":"string"}},"required":["encoding"]}},"required":["path","rows"]}}})g4";

constexpr std::string_view kGoldenA = R"g4(<|turn>system
<|tool>declaration:shell{description:<|"|>Run a shell command<|"|>,parameters:{properties:{command:{description:<|"|>Run a shell command<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>command<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>
<|turn>model
<|channel>thought
<channel|>)g4";

constexpr std::string_view kGoldenB = R"g4(<|turn>system
<|tool>declaration:shell{description:<|"|>Run a shell command<|"|>,parameters:{properties:{command:{description:<|"|>Run a shell command<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>command<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>
<|turn>user
Create the directory /work using the shell tool. Use the tool.<turn|>
<|turn>model
<|tool_call>call:shell{command:<|"|>mkdir -p /work<|"|>}<tool_call|><|tool_response>response:shell{value:<|"|><|"|>}<tool_response|>The directory /work is ready.<turn|>
<|turn>model
<|channel>thought
<channel|>)g4";

constexpr std::string_view kGoldenC = R"g4(<|turn>system
You may use the tools.<|tool>declaration:shell{description:<|"|>Run a shell command<|"|>,parameters:{properties:{command:{description:<|"|>Run a shell command<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>command<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><|tool>declaration:write_file{description:<|"|>Write a file<|"|>,parameters:{properties:{mode:{enum:[<|"|>write<|"|>,<|"|>append<|"|>],type:<|"|>STRING<|"|>},options:{properties:{create_parents:{type:<|"|>BOOLEAN<|"|>},encoding:{type:<|"|>STRING<|"|>}},required:[<|"|>encoding<|"|>],type:<|"|>OBJECT<|"|>},path:{description:<|"|>Target path<|"|>,nullable:true,type:<|"|>STRING<|"|>},rows:{items:{properties:{text:{type:<|"|>STRING<|"|>}},required:[<|"|>text<|"|>],type:<|"|>OBJECT<|"|>},type:<|"|>ARRAY<|"|>},zz_default:{type:<|"|>INTEGER<|"|>}},required:[<|"|>path<|"|>,<|"|>rows<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>
<|turn>user
first partsecond part<turn|>
<|turn>model
<|tool_call>call:shell{command:<|"|>mkdir -p /work<|"|>}<tool_call|><|tool_call>call:write_file{mode:<|"|>write<|"|>,options:{create_parents:true,encoding:<|"|>utf-8<|"|>},path:<|"|>/work/notes.txt<|"|>,rows:[{text:<|"|>first<|"|>},{text:<|"|>second<|"|>}],zz_default:3}<tool_call|><|tool_response>response:write_file{value:<|"|>{"written": 2}<|"|>}<tool_response|><|tool_response>response:shell{value:<|"|>done<|"|>}<tool_response|>Calling both tools.Both tools finished.<turn|>
<|turn>model
<|channel>thought
<channel|>)g4";

void Fail(const std::string& msg) {
  std::cerr << "FAIL gemma4_tool_render_test: " << msg << "\n";
  std::exit(1);
}

Value Parse(std::string_view text) {
  return superroc::json::parse(text);
}

Message TextMessage(const std::string& role, const std::string& content) {
  Message message;
  message.role = role;
  message.content = Value(content);
  return message;
}

void ExpectRender(std::string_view name, const std::vector<Message>& messages,
                  const RenderOptions& options, std::string_view expected) {
  std::string error;
  const auto got = RenderChat(messages, options, &error);
  if (!got.has_value()) {
    Fail(std::string(name) + ": render refused: " + error);
  }
  if (*got == expected) {
    return;
  }
  std::size_t at = 0;
  while (at < got->size() && at < expected.size() &&
         (*got)[at] == expected[at]) {
    ++at;
  }
  constexpr std::size_t kWindow = 48;
  const std::size_t from = at > kWindow ? at - kWindow : 0;
  Fail(std::string(name) + ": byte mismatch at offset " + std::to_string(at) +
       " (got " + std::to_string(got->size()) + " bytes, want " +
       std::to_string(expected.size()) +
       ")\n  got:  " + got->substr(from, kWindow * 2) +
       "\n  want: " + std::string(expected.substr(from, kWindow * 2)));
}

RenderOptions OptionsWith(const std::vector<std::string_view>& tools,
                          bool enable_thinking = false) {
  RenderOptions options;
  options.add_generation_prompt = true;
  options.enable_thinking = enable_thinking;
  for (const std::string_view tool : tools) {
    options.tools.push_back(Parse(tool));
  }
  return options;
}

/// The server's mapping of a history tool call: the client's arguments
/// string parsed into an object (one member per argument).
Message AssistantWithCalls(const std::string& content,
                           const std::vector<ToolCall>& calls) {
  Message message;
  message.role = "assistant";
  message.content = Value(content);
  message.tool_calls = calls;
  return message;
}

Message ToolResult(const std::string& call_id, const std::string& name,
                   const std::string& content) {
  Message message;
  message.role = "tool";
  message.name = name;
  message.tool_call_id = call_id;
  message.content = Value(content);
  return message;
}

void TestClosedThoughtHistory() {
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "1", 1);
  RenderOptions off = OptionsWith({kShellJson}, false);
  const std::vector<Message> p1_messages = {TextMessage("user", "A")};
  const std::vector<Message> p2_messages = {TextMessage("user", "A"),
                                            TextMessage("assistant", "text"),
                                            TextMessage("user", "B")};
  std::string error;
  const auto p1 = RenderChat(p1_messages, off, &error);
  const auto p2 = RenderChat(p2_messages, off, &error);
  if (!p1.has_value() || !p2.has_value() || p2->rfind(*p1 + "text", 0) != 0) {
    Fail("closed history: P2 does not start with P1+text");
  }
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
  const auto p2_off = RenderChat(p2_messages, off, &error);
  if (!p2_off.has_value() || p2_off->rfind(*p1 + "text", 0) == 0) {
    Fail("switch off: closed thought in earlier turn");
  }
  RenderOptions on = OptionsWith({kShellJson}, true);
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
  const auto on0 = RenderChat(p2_messages, on, &error);
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "1", 1);
  const auto on1 = RenderChat(p2_messages, on, &error);
  if (!on0.has_value() || !on1.has_value() || *on0 != *on1) {
    Fail("thinking on: switch changes output");
  }
  std::printf("PASS gemma4 closed history\n");
}

void FixtureA() {
  ExpectRender("A tools-only", {}, OptionsWith({kShellJson}), kGoldenA);
}

void FixtureB() {
  ToolCall mkdir;
  mkdir.name = "shell";
  mkdir.id = "call_1";
  mkdir.arguments = Parse(R"({"command":"mkdir -p /work"})");
  const std::vector<Message> messages = {
      TextMessage("user",
                  "Create the directory /work using the shell tool. "
                  "Use the tool."),
      AssistantWithCalls("", {mkdir}),
      ToolResult("call_1", "shell", ""),
      TextMessage("assistant", "The directory /work is ready."),
  };
  ExpectRender("B one call", messages, OptionsWith({kShellJson}), kGoldenB);
}

void FixtureC() {
  ToolCall mkdir;
  mkdir.name = "shell";
  mkdir.id = "call_a";
  mkdir.arguments = Parse(R"({"command":"mkdir -p /work"})");
  ToolCall write;
  write.name = "write_file";
  write.id = "call_b";
  write.arguments = Parse(
      R"({"mode":"write","path":"/work/notes.txt","rows":[{"text":"first"},{"text":"second"}],"options":{"encoding":"utf-8","create_parents":true},"zz_default":3})");
  Message user = TextMessage("user", "");
  user.content = Value::array();
  Value part = Value::object();
  part["type"] = Value("text");
  part["text"] = Value("first part ");
  user.content.push_back(part);
  Value second = Value::object();
  second["type"] = Value("text");
  second["text"] = Value("second part");
  user.content.push_back(second);
  const std::vector<Message> messages = {
      TextMessage("system", "You may use the tools."),
      std::move(user),
      AssistantWithCalls("Calling both tools.", {mkdir, write}),
      ToolResult("call_b", "write_file", R"({"written": 2})"),
      ToolResult("call_a", "shell", "done"),
      TextMessage("assistant", "Both tools finished."),
  };
  ExpectRender("C two calls", messages, OptionsWith({kShellJson, kWriteJson}),
               kGoldenC);
}

}  // namespace

int main() {
  // Fixtures stay as the maker's template: no closed thought in earlier turns.
  setenv("SUPERROC_KEEP_CLOSED_THOUGHT", "0", 1);
  FixtureA();
  FixtureB();
  FixtureC();
  TestClosedThoughtHistory();
  std::printf(
      "gemma4 tool render: 3/3 byte-identical to the official "
      "template\n");
  return 0;
}
