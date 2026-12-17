// LING-3 CHAT RENDER: goldens for the Bailing-V3 renderer. RenderChat is a
// pure function, so these run without an artifact. The expected prompts are
// frozen byte for byte so a template change fails here instead of silently
// changing served prompts. The thinking-off render is the prompt the server
// sends for a request that sets no reasoning field (the serve default keeps
// thinking off), and the thinking-on render is what a request that turns
// thinking on gets.

#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "src/models/ling3/chat_template.hpp"

namespace {

namespace chat = superroc::models::ling3::chat;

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

// Renders one case and holds it to its frozen bytes.
void Golden(const std::string& label,
            const std::vector<chat::Message>& messages,
            const std::vector<chat::Tool>& tools, bool enable_thinking,
            const std::string& expected) {
  std::string error;
  const auto rendered =
      chat::RenderChat(messages, tools, enable_thinking, true, &error);
  ExpectRender(label, expected, rendered);
}

chat::Message Message(std::string role, std::string content) {
  chat::Message out;
  out.role = std::move(role);
  out.content = std::move(content);
  return out;
}

}  // namespace

int main() {
  const std::vector<chat::Message> chat = {
      Message("system", "Be concise."),
      Message("user", "What is 2+2?"),
  };

  // (a) A request that sets no reasoning field: the serve default keeps
  // thinking off, and the generation prompt closes the empty reasoning block
  // so the model starts in content.
  Golden("golden-default", chat, {}, false,
         "<role>SYSTEM</role>Be concise.\ndetailed thinking off<|role_"
         "end|><role>HUMAN</role>What is 2+2?<|role_end|><role>ASSISTA"
         "NT</role>\n<think></think>");
  // (b) Thinking explicitly off: the same bytes as the default.
  Golden("golden-think-off", chat, {}, false,
         "<role>SYSTEM</role>Be concise.\ndetailed thinking off<|role_"
         "end|><role>HUMAN</role>What is 2+2?<|role_end|><role>ASSISTA"
         "NT</role>\n<think></think>");

  // (d) Tools declared, an assistant tool call, the tool result and a
  // follow-up user turn.
  chat::Tool weather;
  weather.name = "get_weather";
  weather.description = "Get the weather";
  weather.parameters_json =
      R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
  chat::Message assistant = Message("assistant", "Checking.");
  assistant.tool_calls.push_back(
      {.name = "get_weather", .arguments = {{.key = "city", .value = "Rome"}}});
  const std::vector<chat::Message> tool_loop = {
      Message("system", "Be concise."),
      Message("user", "Weather in Rome?"),
      assistant,
      Message("tool", "22 C, sunny"),
      Message("user", "Thanks, summarize."),
  };
  Golden("golden-tool-loop", tool_loop, {weather}, false,
         "<role>SYSTEM</role>Be concise.\n# Tools\n\nYou may call one "
         "or more functions to assist with the user query.\n\nYou are "
         "provided with function signatures within <tools></tools> XML"
         " tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"n"
         "ame\": \"get_weather\", \"description\": \"Get the weather\""
         ", \"parameters\": {\"type\":\"object\",\"properties\":{\"cit"
         "y\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}\n</too"
         "ls>\n\nIf none of the functions can be used, point it out. I"
         "f the given question lacks the parameters required by the fu"
         "nction, also point it out.\nIf you need to use a function, f"
         "or each function call, output the function name and argument"
         "s within the following XML format:\n<\xE2\x80\x8Btool_call>{"
         "function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{"
         "arg-value-1}</arg_value>\n...\n</\xE2\x80\x8Btool_call>\ndet"
         "ailed thinking off<|role_end|><role>HUMAN</role>Weather in R"
         "ome?<|role_end|><role>ASSISTANT</role>\n<think></think>Check"
         "ing.\n<\xE2\x80\x8Btool_call>get_weather<arg_key>city</arg_k"
         "ey>\n<arg_value>Rome</arg_value>\n</\xE2\x80\x8Btool_call><|"
         "role_end|><role>OBSERVATION</role>\n<tool_response>\n22 C, s"
         "unny\n</tool_response><|role_end|><role>HUMAN</role>Thanks, "
         "summarize.<|role_end|><role>ASSISTANT</role>\n<think></think"
         ">");

  // (e) Thinking on: the system turn says `detailed thinking on` and the
  // generation prompt opens <think>, so the reply starts in reasoning.
  Golden("golden-think-on", chat, {}, true,
         "<role>SYSTEM</role>Be concise.\ndetailed thinking on<|role_e"
         "nd|><role>HUMAN</role>What is 2+2?<|role_end|><role>ASSISTAN"
         "T</role>\n<think>");

  if (g_failures != 0) {
    std::cout << "FAIL ling3_chat_render_test: " << g_failures
              << " golden render case(s) differ\n";
    return 1;
  }
  std::cout << "PASS ling3_chat_render_test\n";
  return 0;
}
