// GLIMTOOL T3: GlimmerRender tool history matches the pinned template.
// CPU only. Opens GLIMMER_GGUF (tokenizer only). Exit 0 pass, 1 fail,
// 77 skipped (GLIMMER_GGUF unset or unreadable).
// Expected string: python3 + jinja2 3.1.6 render of
// lanes/glimtool/glimmer-template.jinja with the same messages (arguments as
// a dict), bos_token '<|begin_of_text|>' (tokenizer.ggml.bos_token_id 200000
// of the halo FAST file), current_date 2026-11-12, add_generation_prompt
// true. Byte-identical or fail. NOTE: rendered with the tojson filter pinned
// to plain json.dumps (sort_keys=True). Stock jinja2 tojson returns Markup,
// so 'literal' + (x|tojson) concats HTML-escape the literal's quotes to
// &#34;; production (llama.cpp, no Markup) concatenates plain strings, which
// is what the C++ renderer emits.
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

namespace tok = superroc::tokenization;

// Jinja2 render described above, stored verbatim.
const char* kExpected =
    R"GLIMTOOL(<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.
Knowledge cutoff: 2026-01-04.
Current date: 2026-11-12.

Reasoning strength: high.

In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "get_weather", "description": ""}
// Function schemas
{"name": "get_weather", "description": "Get the weather for a city", "parameters": {"properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "type": "object"}}

Here's an example of how to call a function in the tool set:
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)

to=example_tool_name.example_function_name

<atem:function_calls>
<atem:invoke name="example_tool_name.example_function_name">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>

# Valid recipients: "self", "get_weather.*", "user".<|eot|><|start|>user<|message|>What is the weather in Paris?<|eot|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Paris</atem:parameter>
<atem:parameter name="unit">celsius</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name="get_weather">
{"temp": 18}
</tool_output><|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant)GLIMTOOL";

// Same render with thinking off: the strength line drops to low and the
// generation prompt stops after to= (tools offered: the model chooses the
// recipient; the server bans the reasoning self and commentary recipient
// prefixes for one token).
const char* kExpectedThinkingOff =
    R"GLIMTOOL(<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.
Knowledge cutoff: 2026-01-04.
Current date: 2026-11-12.

Reasoning strength: low.

In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "get_weather", "description": ""}
// Function schemas
{"name": "get_weather", "description": "Get the weather for a city", "parameters": {"properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "type": "object"}}

Here's an example of how to call a function in the tool set:
(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)

to=example_tool_name.example_function_name

<atem:function_calls>
<atem:invoke name="example_tool_name.example_function_name">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
</atem:invoke>
</atem:function_calls>

# Valid recipients: "self", "get_weather.*", "user".<|eot|><|start|>user<|message|>What is the weather in Paris?<|eot|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Paris</atem:parameter>
<atem:parameter name="unit">celsius</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name="get_weather">
{"temp": 18}
</tool_output><|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant to=)GLIMTOOL";

}  // namespace

int main() {
  const char* env = std::getenv("GLIMMER_GGUF");
  if (env == nullptr) {
    std::cerr << "SKIP glimmer_tool_render_test: GLIMMER_GGUF is not set\n";
    return 77;
  }
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(env, &error);
  if (reader == nullptr) {
    std::cerr << "SKIP glimmer_tool_render_test: " << env
              << " unreadable: " << error << "\n";
    return 77;
  }
  auto tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cerr << "FAIL glimmer_tool_render_test: tokenizer: " << error << "\n";
    return 1;
  }
  const std::string bos(tokenizer->DecodeToken(tokenizer->GetBosTokenId()));
  if (bos != "<|begin_of_text|>") {
    std::cerr << "FAIL glimmer_tool_render_test: bos text is '" << bos
              << "', expected '<|begin_of_text|>'\n";
    return 1;
  }

  tok::ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Get the weather for a city";
  tool.parameters_json =
      "{\"properties\": {\"city\": {\"type\": \"string\"}, \"unit\": "
      "{\"type\": \"string\"}}, \"type\": \"object\"}";
  const std::vector<tok::ChatTool> tools{tool};

  tok::ChatMessage user1(tok::ChatRole::kUser, "What is the weather in Paris?");
  tok::ChatMessage assistant(tok::ChatRole::kAssistant, "");
  tok::ChatMessage::ToolCall call;
  call.id = "call_1";
  call.name = "get_weather";
  call.arguments.push_back({"city", "Paris", true});
  call.arguments.push_back({"unit", "celsius", true});
  assistant.tool_calls.push_back(call);
  tok::ChatMessage tool_msg(tok::ChatRole::kTool, "{\"temp\": 18}");
  tool_msg.tool_call_id = "call_1";
  tok::ChatMessage user2(tok::ChatRole::kUser, "Thanks");
  const std::vector<tok::ChatMessage> messages{user1, assistant, tool_msg,
                                               user2};
  const std::span<const tok::ChatMessage> msgs(messages.data(),
                                               messages.size());

  tok::ChatTemplateOptions options;
  options.current_date = "2026-11-12";
  const auto rendered =
      tok::GlimmerRender(*tokenizer, msgs, tools, options, &error);
  if (!rendered.has_value()) {
    std::cerr << "FAIL glimmer_tool_render_test: render: " << error << "\n";
    return 1;
  }
  const std::string expected(kExpected);
  if (*rendered != expected) {
    std::size_t at = 0;
    while (at < rendered->size() && at < expected.size() &&
           (*rendered)[at] == expected[at]) {
      ++at;
    }
    std::cerr << "FAIL glimmer_tool_render_test: byte-identical render "
              << "(got " << rendered->size() << " bytes, want "
              << expected.size() << " bytes, first diff at " << at << ")\n";
    std::cerr << "got : '" << rendered->substr(at, 120) << "'\n";
    std::cerr << "want: '" << expected.substr(at, 120) << "'\n";
    return 1;
  }
  tok::ChatTemplateOptions off_options = options;
  off_options.enable_thinking = false;
  const auto off_rendered =
      tok::GlimmerRender(*tokenizer, msgs, tools, off_options, &error);
  if (!off_rendered.has_value()) {
    std::cerr << "FAIL glimmer_tool_render_test: off render: " << error << "\n";
    return 1;
  }
  const std::string expected_off(kExpectedThinkingOff);
  if (*off_rendered != expected_off) {
    std::size_t at = 0;
    while (at < off_rendered->size() && at < expected_off.size() &&
           (*off_rendered)[at] == expected_off[at]) {
      ++at;
    }
    std::cerr << "FAIL glimmer_tool_render_test: thinking-off render "
              << "(got " << off_rendered->size() << " bytes, want "
              << expected_off.size() << " bytes, first diff at " << at
              << ")\n";
    std::cerr << "got : '" << off_rendered->substr(at, 120) << "'\n";
    std::cerr << "want: '" << expected_off.substr(at, 120) << "'\n";
    return 1;
  }
  std::cout << "PASS glimmer_tool_render_test: byte-identical ("
            << rendered->size() << " bytes)\n";
  return 0;
}
