// North Mini Code tool-call scan. Model outputs, each compared to the
// OpenAI tool_calls JSON NorthToolCallsJson emits.

#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/north/north_chat.hpp"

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
           std::string_view expected, bool matched, bool complete) {
  const std::string got =
      superroc::tokenization::NorthToolCallsJson(text, tools);
  if (got != expected) {
    Expect(false, name, std::string("json ") + got);
  }
  const auto scans = superroc::tokenization::ScanNorthToolCalls(text);
  Expect(!scans.empty() == matched, name, "matched");
  if (!scans.empty()) {
    Expect(scans.front().complete == complete, name, "complete");
  }
}

}  // namespace

int main() {
  using superroc::tokenization::ChatTool;
  const std::string one =
      R"([{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}])";
  const std::string two =
      R"([{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},{"id":"call_1","type":"function","function":{"name":"add","arguments":"{\"x\":1,\"y\":2}"}}])";
  const std::string typed =
      R"([{"id":"call_0","type":"function","function":{"name":"add","arguments":"{\"x\":1,\"y\":2.5}"}}])";

  Check("no call", "hello", {}, "[]", false, false);
  Check("one call",
        "<|START_THINKING|>look<|END_THINKING|><|START_ACTION|>[\n"
        "    {\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", "
        "\"parameters\": {\"city\": \"Paris\"}}\n]<|END_ACTION|>",
        {Tool("get_weather", "{}")}, one, true, true);
  Check("two calls",
        "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
        "\"get_weather\", \"parameters\": {\"city\": \"Paris\"}}, "
        "{\"tool_call_id\": \"1\", \"tool_name\": \"add\", \"parameters\": "
        "{\"x\": 1, \"y\": 2}}]<|END_ACTION|>",
        {Tool("get_weather", "{}"), Tool("add", "{}")}, two, true, true);
  Check("typed args",
        "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"add\", "
        "\"parameters\": {\"x\": 1, \"y\": 2.5}}]<|END_ACTION|>",
        {Tool("add", "{}")}, typed, true, true);
  Check("truncated",
        "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"add\", "
        "\"parameters\": {\"x\": 1",
        {Tool("add", "{}")}, "[]", true, false);
  Check("bad json", "<|START_ACTION|>[not json]<|END_ACTION|>", {}, "[]", true,
        false);
  Check("text answer",
        "<|START_THINKING|>think<|END_THINKING|><|START_TEXT|>The answer."
        "<|END_TEXT|>",
        {}, "[]", false, false);

  if (fails != 0) {
    std::cerr << fails << " failed\n";
    return 1;
  }
  std::cout << "7/7\n";
  return 0;
}
