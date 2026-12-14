// MiniCPM5 tool-call scan. Eight model outputs, each
// compared to the OpenAI tool_calls JSON MiniCpm5ToolCallsJson emits.

#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minicpm5/minicpm5_chat.hpp"

namespace {

int fails = 0;

void Expect(bool ok, std::string_view name, std::string_view detail) {
  if (ok) {
    return;
  }
  ++fails;
  std::cerr << name << ": " << detail << "\n";
}

superroc::tokenization::ChatTool Tool(std::string name, std::string schema) {
  superroc::tokenization::ChatTool tool;
  tool.name = std::move(name);
  tool.parameters_json = std::move(schema);
  return tool;
}

void Check(std::string_view name, std::string_view text,
           std::vector<superroc::tokenization::ChatTool> tools,
           std::string_view expected, bool scan_from_start, bool matched,
           bool complete) {
  const std::string got =
      superroc::tokenization::MiniCpm5ToolCallsJson(text, tools);
  if (got != expected) {
    Expect(false, name, std::string("json ") + got);
  }
  if (!scan_from_start) {
    return;
  }
  const auto scan = superroc::tokenization::ScanMiniCpm5ToolCall(text);
  Expect(scan.matched == matched, name, "matched");
  Expect(scan.complete == complete, name, "complete");
}

}  // namespace

int main() {
  using superroc::tokenization::ChatTool;
  const std::string echo_string =
      R"([{"id":"call_0","type":"function","function":{"name":"echo","arguments":"{\"text\":\"hello\"}"}}])";
  const std::string two =
      R"([{"id":"call_0","type":"function","function":{"name":"echo","arguments":"{\"text\":\"a\"}"}},{"id":"call_1","type":"function","function":{"name":"echo","arguments":"{\"text\":\"b\"}"}}])";
  const std::string cdata =
      R"([{"id":"call_0","type":"function","function":{"name":"echo","arguments":"{\"s\":\"a<b\"}"}}])";
  const std::string number =
      R"([{"id":"call_0","type":"function","function":{"name":"add","arguments":"{\"x\":1}"}}])";
  const std::string object =
      R"([{"id":"call_0","type":"function","function":{"name":"pack","arguments":"{\"o\":{\"k\":\"v\"}}"}}])";
  const std::string after_text =
      R"([{"id":"call_0","type":"function","function":{"name":"echo","arguments":"{\"text\":\"hi\"}"}}])";

  Check("no call", "hello", {}, "[]", true, false, false);
  Check("one call",
        R"(<function name="echo"><param name="text">hello</param></function>)",
        {}, echo_string, true, true, true);
  Check("two calls",
        R"(<function name="echo"><param name="text">a</param></function>)"
        R"(<function name="echo"><param name="text">b</param></function>)",
        {}, two, true, true, true);
  Check(
      "cdata",
      R"(<function name="echo"><param name="s"><![CDATA[a<b]]></param></function>)",
      {}, cdata, true, true, true);
  Check("number",
        R"(<function name="add"><param name="x">1</param></function>)",
        {Tool("add",
              R"({"type":"object","properties":{"x":{"type":"integer"}}})")},
        number, true, true, true);
  Check("object",
        R"(<function name="pack"><param name="o">{"k":"v"}</param></function>)",
        {Tool("pack",
              R"({"type":"object","properties":{"o":{"type":"object"}}})")},
        object, true, true, true);
  Check("text before",
        "The answer is ready.\n"
        R"(<function name="echo"><param name="text">hi</param></function>)",
        {}, after_text, false, false, false);
  Check("truncated", R"(<function name="echo"><param name="text">hi)", {}, "[]",
        true, true, false);

  if (fails != 0) {
    std::cerr << fails << " failed\n";
    return 1;
  }
  std::cout << "8/8\n";
  return 0;
}
