// GEMMA 4 TOOL-CALL PARSE: the server must lift the template's
// `<|tool_call>call:NAME{ARGS}<tool_call|>` blocks out of a gemma4 reply and
// report them as OpenAI tool_calls, with content = the text outside the
// calls and finish_reason "tool_calls". The inputs are recorded and
// handwritten Gemma outputs (including the stray response framing a greedy
// decode writes after its call); streaming cases split the same bytes
// inside the markers and must fold to the buffered reply.
//
// Drives HandleOpenAiChat with a fake backend that replays fixed pieces,
// exactly as tests/cli/openai_chat_test.cpp does for the other families.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"

namespace {

using superroc::server::ChatRequest;
using superroc::server::HttpRequest;
using superroc::server::HttpResponse;
using superroc::server::TextGenerationBackend;
using Backend = TextGenerationBackend;
using Finish = TextGenerationBackend::FinishReason;

void Fail(const std::string& message) {
  std::cerr << "FAIL gemma4_tool_parse_test: " << message << "\n";
  std::exit(1);
}

void Expect(bool ok, const std::string& message) {
  if (!ok) {
    Fail(message);
  }
}

/// The tool declaration the recorded replies answer to.
constexpr std::string_view kShellTools = R"([
  {"type":"function","function":{"name":"shell","description":"Run a shell command",
   "parameters":{"type":"object","properties":{"command":{"type":"string"}},
                 "required":["command"]}}}
])";

std::string RequestBody(std::string_view reply_pieces_hint, bool stream,
                        bool thinking) {
  (void)reply_pieces_hint;
  std::string body = R"({
    "model":"test-model",
    "temperature":0,
    "max_tokens":300,
    "messages":[{"role":"user","content":"Create the directory /work."}])";
  if (thinking) {
    body += R"(, "chat_template_kwargs":{"enable_thinking":true})";
  }
  if (stream) {
    body += R"(, "stream":true)";
  }
  body += ", \"tools\":";
  body += kShellTools;
  body += "}";
  return body;
}

/// Replays fixed reply pieces; the family flags select the gemma4 parse.
class FakeBackend final : public Backend {
public:
  [[nodiscard]] std::string model_id() const override { return "test-model"; }
  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] SamplingDefaults sampling_defaults() const override {
    return defaults;
  }
  [[nodiscard]] superroc::ReasoningOptions reasoning_defaults() const override {
    return {};
  }
  [[nodiscard]] InitialOutputState initial_output_state(
      const ChatRequest& request) const override {
    return request.reasoning.enabled.value_or(false)
               ? InitialOutputState::kReasoning
               : InitialOutputState::kContent;
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }
  Result chat(const ChatRequest& request, std::size_t max_tokens,
              const superroc::sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled,
              const TokenCallback& on_token) override {
    (void)request;
    (void)max_tokens;
    (void)sampling;
    Result result;
    result.prompt_tokens = 80;
    for (const std::string& piece : pieces) {
      if ((is_cancelled && is_cancelled()) || (on_token && !on_token(piece))) {
        result.cancelled = true;
        result.finish_reason = Finish::kCancelled;
        return result;
      }
      result.text += piece;
      result.tokens.push_back(static_cast<
                              superroc::tokenization::TokenId>(
          result.tokens.size()));
    }
    result.completion_tokens = result.tokens.size();
    result.finish_reason = finish;
    return result;
  }
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  [[nodiscard]] bool supports_images() const override { return false; }
  [[nodiscard]] bool unconstrained_native_tools() const override {
    return true;
  }
  [[nodiscard]] bool gemma4_channel_parse() const override { return true; }
  [[nodiscard]] bool inkling_block_parse() const override { return false; }
  [[nodiscard]] bool lfm2_pythonic_tools() const override { return false; }
  [[nodiscard]] bool muse_channel_parse() const override { return false; }

  std::vector<std::string> pieces;
  Finish finish{Finish::kStop};
  SamplingDefaults defaults;
};

HttpRequest Post(std::string body) {
  return {.method = "POST",
          .path = "/v1/chat/completions",
          .query = {},
          .body = std::move(body),
          .headers = {},
          .is_cancelled = {}};
}

const superroc::json::Value& Choice(const superroc::json::Value& body) {
  static const superroc::json::Value empty =
      superroc::json::Value::object();
  if (!body.is_object() || body.find("choices") == nullptr ||
      !body.find("choices")->is_array() ||
      body.find("choices")->items().empty()) {
    Fail("reply has no choices");
  }
  return body.find("choices")->items()[0];
}

/// One expected call: the tool name and the arguments object (parsed from
/// the wire's JSON string).
struct ExpectedCall {
  std::string name;
  std::string arguments_json;
};

void CheckCalls(const superroc::json::Value& message,
                const std::vector<ExpectedCall>& expected,
                const std::string& tag) {
  const superroc::json::Value* calls = message.find("tool_calls");
  if (expected.empty()) {
    Expect(calls == nullptr, tag + ": no tool_calls member");
    return;
  }
  Expect(calls != nullptr && calls->is_array() &&
             calls->items().size() == expected.size(),
         tag + ": tool_calls count");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const superroc::json::Value& call = calls->items()[i];
    Expect(call.member_str("type") == "function", tag + ": call type");
    Expect(!call.member_str("id").empty(), tag + ": call id present");
    const superroc::json::Value* function = call.find("function");
    Expect(function != nullptr && function->is_object(),
           tag + ": call function object");
    Expect(function->member_str("name") == expected[i].name,
           tag + ": call name");
    const superroc::json::Value arguments =
        superroc::json::parse(function->member_str("arguments"));
    const superroc::json::Value wanted =
        superroc::json::parse(expected[i].arguments_json);
    Expect(arguments.dump() == wanted.dump(),
           tag + ": call arguments (got " + arguments.dump() + ", want " +
               wanted.dump() + ")");
  }
}

void CheckBuffered(std::string_view reply,
                   const std::vector<ExpectedCall>& expected_calls,
                   std::string_view expected_content,
                   std::string_view expected_reasoning, const std::string& tag,
                   bool thinking = false) {
  FakeBackend backend;
  backend.pieces = {std::string(reply)};
  backend.finish = Finish::kStop;
  const HttpResponse response =
      superroc::server::HandleOpenAiChat(Post(RequestBody(reply, false,
                                                       thinking)),
                                         backend);
  Expect(response.status == 200, tag + ": accepted");
  const superroc::json::Value body = superroc::json::parse(response.body);
  const superroc::json::Value& choice = Choice(body);
  Expect(choice.member_str("finish_reason") ==
             (expected_calls.empty() ? "stop" : "tool_calls"),
         tag + ": finish_reason (got " + choice.member_str("finish_reason") +
             ")");
  const superroc::json::Value& message = *choice.find("message");
  CheckCalls(message, expected_calls, tag);
  const superroc::json::Value* content = message.find("content");
  const std::string content_text =
      content != nullptr && content->is_string() ? content->str() : "";
  Expect(content_text == expected_content,
         tag + ": content (got '" + content_text + "')");
  const superroc::json::Value* reasoning = message.find("reasoning_content");
  const std::string reasoning_text =
      reasoning != nullptr && reasoning->is_string() ? reasoning->str() : "";
  Expect(reasoning_text == expected_reasoning,
         tag + ": reasoning (got '" + reasoning_text + "')");
}

/// Folds one streaming response's deltas into (finish, content, calls).
struct Streamed {
  std::string finish;
  std::string content;
  std::string reasoning;
  std::vector<superroc::json::Value> calls;
};

Streamed CheckStreaming(std::string_view reply, std::size_t piece_bytes,
                        const std::string& tag, bool thinking = false,
                        std::string_view expected_finish = "tool_calls") {
  FakeBackend backend;
  backend.finish = Finish::kStop;
  for (std::size_t at = 0; at < reply.size(); at += piece_bytes) {
    backend.pieces.push_back(std::string(
        reply.substr(at, std::min(piece_bytes, reply.size() - at))));
  }
  HttpResponse response =
      superroc::server::HandleOpenAiChat(Post(RequestBody(reply, true,
                                                       thinking)),
                                         backend);
  Expect(response.status == 200, tag + ": accepted");
  Expect(static_cast<bool>(response.streaming_body),
         tag + ": streaming body");
  Streamed out;
  response.streaming_body([&](std::string_view part) {
    if (part == "data: [DONE]\n\n") {
      return true;
    }
    const superroc::json::Value chunk = superroc::json::parse(part.substr(6));
    if (chunk.find("choices") == nullptr ||
        chunk.find("choices")->items().empty()) {
      return true;
    }
    const superroc::json::Value& choice = chunk.find("choices")->items()[0];
    const superroc::json::Value* delta = choice.find("delta");
    if (delta != nullptr) {
      if (const superroc::json::Value* content = delta->find("content")) {
        out.content += content->str();
      }
      if (const superroc::json::Value* reasoning =
              delta->find("reasoning_content")) {
        out.reasoning += reasoning->str();
      }
      if (const superroc::json::Value* calls = delta->find("tool_calls")) {
        for (const superroc::json::Value& delta_call : calls->items()) {
          const std::size_t index = delta_call.member_size("index");
          Expect(index <= out.calls.size(), tag + ": call indexes have no gaps");
          if (index == out.calls.size()) {
            out.calls.push_back(superroc::json::Value::object());
          }
          superroc::json::Value& call = out.calls[index];
          if (!delta_call.member_str("id").empty()) {
            call["id"] = delta_call.member_str("id");
            call["type"] = delta_call.member_str("type");
          }
          if (const superroc::json::Value* function =
                  delta_call.find("function")) {
            for (const char* key : {"name", "arguments"}) {
              call["function"][key] =
                  call["function"].member_str(key) + function->member_str(key);
            }
          }
        }
      }
    }
    if (const superroc::json::Value* finish = choice.find("finish_reason");
        finish != nullptr && finish->is_string()) {
      out.finish = finish->str();
    }
    return true;
  });
  Expect(out.finish == expected_finish, tag + ": streamed finish_reason (got " +
                                         out.finish + ")");
  return out;
}

/// The recorded reply of the first tool gate run (ticket tt, greedy):
/// one call with the response framing the model wrote after it.
constexpr std::string_view kRecordedReply =
    "<|tool_call>call:shell{command:<|\"|>mkdir /work<|\"|>}<tool_call|>"
    "<|tool_response><|tool_response>";

void TestRecordedSingleCall() {
  // The reply ends at `<|tool_response>`: the model's own framing of the tool
  // result it expects next is never content (Step T6).
  CheckBuffered(kRecordedReply,
                {{"shell", R"({"command":"mkdir /work"})"}},
                "", "", "recorded single");
  // The streaming reply of the same run, split inside the markers and the
  // arguments: same call, same content, same finish.
  const Streamed streamed = CheckStreaming(kRecordedReply, 3, "recorded split");
  Expect(streamed.calls.size() == 1, "recorded split: one folded call");
  const superroc::json::Value* function = streamed.calls[0].find("function");
  Expect(function != nullptr &&
             function->dump() ==
                 superroc::json::parse(
                     R"({"name":"shell","arguments":"{\"command\":\"mkdir /work\"}"})")
                     .dump(),
         "recorded split: folded call (got " +
             (function != nullptr ? function->dump() : std::string("null")) +
             ")");
  Expect(streamed.content.empty(),
         "recorded split: streamed content (got '" + streamed.content + "')");
  Expect(streamed.reasoning.empty(),
         "recorded split: streamed reasoning (got '" + streamed.reasoning +
             "')");
}

void TestTwoCallsWithProse() {
  const std::string_view reply =
      "Checking the directory.<|tool_call>call:shell{command:<|\"|>mkdir -p "
      "/work<|\"|>}<tool_call|><|tool_call>call:shell{command:<|\"|>ls "
      "/work<|\"|>}<tool_call|>";
  CheckBuffered(reply,
                {{"shell", R"({"command":"mkdir -p /work"})"},
                 {"shell", R"({"command":"ls /work"})"}},
                "Checking the directory.", "", "two calls");
  CheckStreaming(reply, 5, "two calls split");
}

void TestNestedArguments() {
  // The declared tool is shell, so the call names shell; only the DSL
  // arguments are nested.
  const std::string_view reply =
      "<|tool_call>call:shell{path:<|\"|>/notes.txt<|\"|>,rows:[{text:<|\"|>"
      "first<|\"|>},{text:<|\"|>second<|\"|>}],opts:{enc:<|\"|>utf-8<|\"|>,"
      "create_parents:true},n:3}<tool_call|>";
  CheckBuffered(reply,
                {{"shell",
                  R"({"path":"/notes.txt","rows":[{"text":"first"},{"text":"second"}],)"
                  R"("opts":{"enc":"utf-8","create_parents":true},"n":3})"}},
                "", "", "nested args");
  CheckStreaming(reply, 4, "nested args split");
}

void TestThoughtChannelThenCall() {
  const std::string_view reply =
      "<|channel>thought\nI will create the directory.\n<channel|>"
      "<|tool_call>call:shell{command:<|\"|>mkdir -p /work<|\"|>}<tool_call|>";
  CheckBuffered(reply, {{"shell", R"({"command":"mkdir -p /work"})"}}, "",
                "I will create the directory.", "thought then call",
                /*thinking=*/true);
  const Streamed streamed = CheckStreaming(reply, 7, "thought then call split",
                                           /*thinking=*/true);
  // The buffered parse trims the channel bodies; the stream emits them as
  // they are classified, so the comparison trims too.
  std::string streamed_reasoning =
      streamed.reasoning.substr(streamed.reasoning.find_first_not_of(" \t\r\n"));
  while (!streamed_reasoning.empty() &&
         (streamed_reasoning.back() == '\n' ||
          streamed_reasoning.back() == '\r' ||
          streamed_reasoning.back() == ' ' ||
          streamed_reasoning.back() == '\t')) {
    streamed_reasoning.pop_back();
  }
  Expect(streamed_reasoning == "I will create the directory.",
         "thought split: streamed reasoning (got '" + streamed.reasoning +
             "')");
  Expect(streamed.content.empty(), "thought split: streamed content empty");
}

void TestMalformedFailsClosedToContent() {
  // Framing complete, arguments not DSL: the block is not a call and no call
  // is reported; its control markers never reach the content (Step T6), so
  // what is left is the framing-free text.
  const std::string_view reply = "<|tool_call>call:shell{command}<tool_call|>";
  CheckBuffered(reply, {}, "call:shell{command}", "", "malformed args");
  // Unterminated string inside the arguments: the block never closes, so it
  // is content as well (markers stripped).
  const std::string_view unterminated =
      "<|tool_call>call:shell{command:<|\"|>mkdir -p /work<tool_call|>";
  CheckBuffered(unterminated, {}, "call:shell{command:mkdir -p /work", "",
                "unterminated args");
}

/// Step T6: `<|tool_response>` ends the reply and no control marker ever
/// reaches content or reasoning, buffered or streamed (the live seat's reply
/// carried `<|tool_response><|tool_response>` as content after its call).
void TestToolResponseEndsReply() {
  // A call, then the marker, then whatever the model wrote after it: the call
  // stands, the content is empty and nothing after the marker is reported.
  const std::string_view reply =
      "<|tool_call>call:shell{command:<|\"|>mkdir -p /work<|\"|>}<tool_call|>"
      "<|tool_response>response:shell{value:<|\"|>exit 0<|\"|>}"
      "<tool_response|>The directory is ready.<turn|>";
  CheckBuffered(reply, {{"shell", R"({"command":"mkdir -p /work"})"}}, "", "",
                "tool response ends reply");
  for (const std::size_t piece : {1u, 2u, 5u, 11u}) {
    const Streamed streamed =
        CheckStreaming(reply, piece,
                       "tool response ends reply split " +
                           std::to_string(piece));
    Expect(streamed.calls.size() == 1,
           "tool response split: one folded call (piece " +
               std::to_string(piece) + ")");
    Expect(streamed.content.empty(),
           "tool response split: no content (got '" + streamed.content + "')");
    Expect(streamed.reasoning.empty(),
           "tool response split: no reasoning (got '" + streamed.reasoning +
               "')");
  }
  // The marker inside the thought channel ends the reply too: the reasoning
  // keeps what precedes it and neither channel carries a marker.
  const std::string_view in_thought =
      "<|channel>thought\nI will run the tool.<|tool_response>exit 0"
      "<channel|>Done.";
  CheckBuffered(in_thought, {}, "", "I will run the tool.",
                "tool response in thought", /*thinking=*/true);
  const Streamed thought_stream =
      CheckStreaming(in_thought, 4, "tool response in thought split",
                     /*thinking=*/true, /*expected_finish=*/"stop");
  Expect(thought_stream.content.empty(),
         "tool response in thought split: no content (got '" +
             thought_stream.content + "')");
  Expect(thought_stream.reasoning.find("<|") == std::string::npos,
         "tool response in thought split: no marker in reasoning (got '" +
             thought_stream.reasoning + "')");
  // No call at all: the marker still ends the reply and the content is empty.
  CheckBuffered("Answer.<|tool_response>", {}, "Answer.", "",
                "tool response without call", /*thinking=*/false);
}

/// Step T6: the template's control markers (`<|...>` openers and `<...|>`
/// closers) are framing; whatever is left of them after the channel split and
/// the call scan leaves the reply, in both channels and both transports.
void TestControlMarkersNeverLeak() {
  const std::string_view reply =
      "<|channel>thought\nPlan <|channel> then act.<channel|>"
      "Result <|turn|>ok<turn|> and <|tool>no<tool|>.";
  CheckBuffered(reply, {}, "Result ok and no.", "Plan  then act.",
                "control markers", /*thinking=*/false);
  const Streamed streamed =
      CheckStreaming(reply, 3, "control markers split", /*thinking=*/false,
                     /*expected_finish=*/"stop");
  Expect(streamed.content.find("<|") == std::string::npos &&
             streamed.content.find("|>") == std::string::npos,
         "control markers split: streamed content clean (got '" +
             streamed.content + "')");
  Expect(streamed.reasoning.find("<|") == std::string::npos &&
             streamed.reasoning.find("|>") == std::string::npos,
         "control markers split: streamed reasoning clean (got '" +
             streamed.reasoning + "')");
  // Prose that only looks like the start of a marker stays prose.
  CheckBuffered("a < b and c > d", {}, "a < b and c > d", "",
                "angle brackets are prose");
  const Streamed prose = CheckStreaming("a < b and c > d", 2,
                                        "angle brackets split",
                                        /*thinking=*/false,
                                        /*expected_finish=*/"stop");
  Expect(prose.content == "a < b and c > d",
         "angle brackets split: streamed content (got '" + prose.content + "')");
}

void TestPlainTextStillPlain() {
  const std::string_view reply =
      "<|channel>thought\n9 * 6 = 54.\n<channel|>54";
  CheckBuffered(reply, {}, "54", "9 * 6 = 54.", "plain thinking reply",
                /*thinking=*/true);
}

/// Thinking on after a tool response: the prompt opened the channel and the
/// model closes it immediately (the recorded tt3 reply). The close is
/// reasoning-phase framing, never content; the answer is content. The same
/// reply WITH the model re-emitting its own opener must read identically.
void TestPromptOpenedChannel() {
  const std::string_view reply =
      "<channel|>The directory `/work` has been successfully created.";
  CheckBuffered(reply, {},
                "The directory `/work` has been successfully created.", "",
                "prompt-opened channel", /*thinking=*/true);
  const Streamed streamed =
      CheckStreaming(reply, 3, "prompt-opened split", /*thinking=*/true,
                     /*expected_finish=*/"stop");
  Expect(streamed.content ==
             "The directory `/work` has been successfully created.",
         "prompt-opened split: streamed content (got '" + streamed.content +
             "')");
  Expect(streamed.reasoning.empty(),
         "prompt-opened split: no reasoning (got '" + streamed.reasoning +
             "')");
  const std::string_view with_opener =
      "<|channel>thought\nWorking on it.\n<channel|>The directory `/work` has "
      "been successfully created.";
  CheckBuffered(with_opener, {},
                "The directory `/work` has been successfully created.",
                "Working on it.", "prompt-opened with re-emitted opener",
                /*thinking=*/true);
}

}  // namespace

int main() {
  TestRecordedSingleCall();
  TestTwoCallsWithProse();
  TestNestedArguments();
  TestThoughtChannelThenCall();
  TestMalformedFailsClosedToContent();
  TestPlainTextStillPlain();
  TestPromptOpenedChannel();
  TestToolResponseEndsReply();
  TestControlMarkersNeverLeak();
  std::printf("gemma4 tool parse: 9 cases (recorded, two calls, nested args, "
              "thought channel, malformed, plain, prompt-opened channel, "
              "tool_response ends reply, control markers) "
              "buffered + streaming pass\n");
  return 0;
}
