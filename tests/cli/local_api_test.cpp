#include "src/cli/serve/local_api.hpp"

#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"

namespace {

using superroc::server::HttpRequest;
using superroc::server::HttpResponse;
using Backend = superroc::server::TextGenerationBackend;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

/// CPU fake backend: answers with the last message and records what it got.
class FakeBackend final : public Backend {
public:
  std::string model_id() const override { return "test-model"; }
  bool ready() const override { return ready_; }
  std::uint32_t max_context() const override { return 4096; }
  SamplingDefaults sampling_defaults() const override { return defaults; }
  bool has_thinking_switch() const override { return thinks_; }
  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }
  Result chat(const superroc::server::ChatRequest& request,
              std::size_t max_tokens,
              const superroc::sampling::SamplingConfig& sampling,
              const CancellationCheck&,
              const TokenCallback& on_token) override {
    {
      const std::lock_guard lock(mutex_);
      roles_.clear();
      for (const auto& message : request.messages) {
        roles_.push_back(static_cast<int>(message.role));
      }
      max_tokens_ = max_tokens;
      temperature_ = sampling.temperature;
      seed_ = static_cast<long long>(sampling.seed);
      tools_ = request.tools.size();
      reasoning_ = request.reasoning;
      messages_ = request.messages;
    }
    Result result;
    const std::string last =
        request.messages.empty() ? "" : request.messages.back().content;
    result.text = "answer:" + last;
    if (on_token) {
      on_token("answer:");
      on_token(last);
    }
    result.prompt_tokens = 11;
    result.completion_tokens = 5;
    result.finish_reason = FinishReason::kStop;
    return result;
  }

  SamplingDefaults defaults;
  bool ready_{true};
  std::mutex mutex_;
  std::vector<int> roles_;
  std::size_t max_tokens_{0};
  float temperature_{-1};
  long long seed_{-2};
  std::size_t tools_{0};
  bool thinks_{true};
  superroc::ReasoningOptions reasoning_;
  std::vector<superroc::tokenization::ChatMessage> messages_;
};

HttpRequest Request(std::string path, std::string body,
                    std::string method = "POST") {
  HttpRequest request;
  request.method = std::move(method);
  request.path = std::move(path);
  request.body = std::move(body);
  request.client_id = "test-client";
  request.request_id = "req-test";
  return request;
}

std::vector<superroc::json::Value> Lines(const std::string& text) {
  std::vector<superroc::json::Value> lines;
  std::size_t at = 0;
  while (at < text.size()) {
    std::size_t end = text.find('\n', at);
    if (end == std::string::npos) {
      end = text.size();
    }
    if (end > at) {
      lines.push_back(superroc::json::parse(text.substr(at, end - at)));
    }
    at = end + 1;
  }
  return lines;
}

void TestDiscovery() {
  FakeBackend backend;
  const auto version =
      superroc::json::parse(superroc::server::HandleLocalApiVersion(
                                Request("/api/version", "", "GET"), backend)
                                .body);
  Expect(!version.member_str("version").empty(), "version string");
  const auto tags =
      superroc::json::parse(superroc::server::HandleLocalApiTags(
                                Request("/api/tags", "", "GET"), backend)
                                .body);
  const auto* models = tags.find("models");
  Expect(models != nullptr && models->size() == 1 &&
             models->items()[0].member_str("name") == "test-model",
         "tags lists the served model");
  const auto running = superroc::json::parse(
      superroc::server::HandleLocalApiPs(Request("/api/ps", "", "GET"), backend)
          .body);
  Expect(
      running.find("models")->size() == 1 &&
          running.find("models")->items()[0].member_str("name") == "test-model",
      "ps lists the model while it is ready");
  backend.ready_ = false;
  Expect(superroc::json::parse(superroc::server::HandleLocalApiPs(
                                   Request("/api/ps", "", "GET"), backend)
                                   .body)
                 .find("models")
                 ->size() == 0,
         "ps lists nothing while the model is not ready");
  backend.ready_ = true;
  const HttpResponse show = superroc::server::HandleLocalApiShow(
      Request("/api/show", R"({"model":"test-model:latest"})"), backend);
  Expect(show.status == 200, "show accepts the :latest spelling");
  const auto shown = superroc::json::parse(show.body);
  Expect(
      shown.find("model_info")->find("general.context_length")->as_double() ==
          4096,
      "show reports the context length");
  Expect(superroc::server::HandleLocalApiShow(
             Request("/api/show", R"({"model":"other"})"), backend)
                 .status == 404,
         "show refuses a model that is not served");
}

void TestChatBuffered() {
  FakeBackend backend;
  const HttpResponse response = superroc::server::HandleLocalApiChat(
      Request("/api/chat", R"({"model":"test-model:latest","stream":false,
        "options":{"temperature":0.25,"num_predict":77,"seed":9},
        "messages":[{"role":"system","content":"be brief"},
                    {"role":"user","content":"hello"}]})"),
      backend);
  Expect(response.status == 200, "chat status: " + response.body);
  const auto body = superroc::json::parse(response.body);
  Expect(body.member_str("model") == "test-model",
         "model name without :latest");
  Expect(body.find("message")->member_str("role") == "assistant" &&
             body.find("message")->member_str("content") == "answer:hello",
         "message content");
  Expect(
      body.find("done")->as_bool() && body.member_str("done_reason") == "stop",
      "done and its reason");
  Expect(body.find("prompt_eval_count")->as_double() == 11 &&
             body.find("eval_count")->as_double() == 5,
         "token counts");
  Expect(!body.member_str("created_at").empty(), "created_at");
  Expect(backend.roles_.size() == 2 && backend.roles_[0] != backend.roles_[1],
         "roles kept");
  Expect(backend.max_tokens_ == 77, "num_predict is the token limit");
  Expect(backend.temperature_ > 0.24F && backend.temperature_ < 0.26F,
         "temperature from options");
  Expect(backend.seed_ == 9, "seed from options");
}

void TestChatStream() {
  FakeBackend backend;
  HttpResponse response = superroc::server::HandleLocalApiChat(
      Request("/api/chat", R"({"model":"test-model",
        "messages":[{"role":"user","content":"hi"}]})"),
      backend);
  Expect(response.streaming_body.operator bool(), "streams unless told not to");
  bool ndjson = false;
  for (const auto& header : response.headers) {
    ndjson = ndjson || header.second == "application/x-ndjson";
  }
  Expect(ndjson, "newline-delimited JSON content type");
  std::string all;
  response.streaming_body([&](std::string_view piece) {
    all.append(piece);
    return true;
  });
  Expect(all.find("data: ") == std::string::npos, "no event-stream framing");
  const auto lines = Lines(all);
  Expect(lines.size() >= 2, "pieces and a last line");
  std::string text;
  for (std::size_t i = 0; i + 1 < lines.size(); ++i) {
    Expect(!lines[i].find("done")->as_bool(), "pieces are not done");
    text += lines[i].find("message")->member_str("content");
  }
  Expect(text == "answer:hi", "pieces add up to the reply: " + text);
  const auto& last = lines.back();
  Expect(
      last.find("done")->as_bool() && last.member_str("done_reason") == "stop",
      "last line is done");
  Expect(last.find("eval_count")->as_double() == 5, "counts on the last line");
}

void TestGenerate() {
  FakeBackend backend;
  const HttpResponse response = superroc::server::HandleLocalApiGenerate(
      Request("/api/generate", R"({"model":"test-model","stream":false,
        "system":"sys","prompt":"why"})"),
      backend);
  Expect(response.status == 200, "generate status: " + response.body);
  const auto body = superroc::json::parse(response.body);
  Expect(body.member_str("response") == "answer:why", "response text");
  Expect(!body.contains("message"), "generate has no message object");
  Expect(backend.roles_.size() == 2 && backend.roles_[0] != backend.roles_[1],
         "system and prompt become two messages");
  Expect(superroc::server::HandleLocalApiGenerate(
             Request("/api/generate",
                     R"({"model":"test-model","raw":true,"prompt":"x"})"),
             backend)
                 .status == 400,
         "raw prompts are refused");
}

void TestRefusals() {
  FakeBackend backend;
  const auto chat = [&](const std::string& body) {
    return superroc::server::HandleLocalApiChat(Request("/api/chat", body),
                                                backend);
  };
  Expect(chat("{").status == 400, "broken JSON");
  Expect(chat(R"({"messages":[]})").status == 400, "model is required");
  Expect(chat(R"({"model":"test-model","messages":"x"})").status == 400,
         "messages must be an array");
  Expect(
      chat(R"({"model":"test-model","format":"xml","messages":[]})").status ==
          400,
      "unknown format");
  const HttpResponse other = chat(R"({"model":"other","stream":false,
    "messages":[{"role":"user","content":"x"}]})");
  Expect(other.status == 404, "a model that is not served");
  Expect(superroc::json::parse(other.body).find("error")->is_string(),
         "errors are one string in this dialect");
}

void TestTools() {
  FakeBackend backend;
  const HttpResponse response = superroc::server::HandleLocalApiChat(
      Request("/api/chat", R"({"model":"test-model","stream":false,
        "tools":[{"type":"function","function":{"name":"add","description":"adds",
          "parameters":{"type":"object","properties":{"a":{"type":"number"}}}}}],
        "messages":[{"role":"user","content":"use it"},
          {"role":"assistant","content":"","tool_calls":[{"function":{"name":"add","arguments":{"a":1}}}]},
          {"role":"tool","content":"2","tool_name":"add"},
          {"role":"user","content":"thanks"}]})"),
      backend);
  Expect(response.status == 200,
         "tool conversation accepted: " + response.body);
  Expect(backend.tools_ == 1, "the tool reaches the chat pipeline");
  Expect(backend.roles_.size() == 4, "all four messages reach the model");
}

void TestThinking() {
  FakeBackend backend;
  const auto ask = [&](const std::string& fields,
                       const std::string& messages =
                           R"([{"role":"user","content":"hi"}])") {
    return superroc::server::HandleLocalApiChat(
        Request("/api/chat", R"({"model":"test-model","stream":false,)" +
                                 fields + R"("messages":)" + messages + "}"),
        backend);
  };
  Expect(ask("").status == 200 && !backend.reasoning_.enabled.has_value(),
         "no wish keeps the model's own default");
  Expect(ask(R"("think":false,)").status == 200 &&
             backend.reasoning_.enabled == false,
         "think false");
  Expect(ask(R"("think":"low",)").status == 200 &&
             backend.reasoning_.enabled == true &&
             backend.reasoning_.effort == superroc::ReasoningEffort::kLow,
         "think names an effort");
  // The names of the chat endpoint work here too; they were ignored.
  Expect(ask(R"("reasoning_effort":"none",)").status == 200 &&
             backend.reasoning_.enabled == false,
         "reasoning_effort none");
  Expect(ask(R"("think":true,"thinking_budget":64,)").status == 200 &&
             backend.reasoning_.budget_tokens == 64,
         "a thinking budget");
  Expect(ask(R"("think":7,)").status == 400, "think must be a wish");
  Expect(ask(R"("think":"low","reasoning_effort":"high",)").status == 200 &&
             backend.reasoning_.effort == superroc::ReasoningEffort::kLow,
         "think is this dialect's own field");
  Expect(ask(R"("think":true,"enable_thinking":false,)").status == 200 &&
             backend.reasoning_.enabled == false,
         "off wins");
  // These were ignored whatever stood in them.
  Expect(ask(R"("reasoning_effort":"loud","thinking":"x",)").status == 200 &&
             !backend.reasoning_.enabled.has_value(),
         "a wrong value under another name is ignored");

  // The thought of an earlier reply comes back under the name it was sent
  // with.
  Expect(ask(R"("think":true,)",
             R"([{"role":"user","content":"What is 17*23?"},
                 {"role":"assistant","content":"391","thinking":"340+51"},
                 {"role":"user","content":"And plus 9?","thinking":"x"}])")
                     .status == 200 &&
             backend.messages_.size() == 3 &&
             backend.messages_[1].thought == "340+51" &&
             backend.messages_[1].content == "391" &&
             backend.messages_[2].thought.empty(),
         "an earlier thought reaches the model");

  const auto capabilities = [&] {
    return superroc::server::HandleLocalApiShow(
               Request("/api/show", R"({"model":"test-model"})"), backend)
        .body;
  };
  Expect(capabilities().find("\"thinking\"") != std::string::npos,
         "show lists thinking for a model that has a switch");
  backend.thinks_ = false;
  Expect(capabilities().find("\"thinking\"") == std::string::npos,
         "show does not list thinking for a model without one");
}

}  // namespace

int main() {
  TestDiscovery();
  TestChatBuffered();
  TestChatStream();
  TestGenerate();
  TestRefusals();
  TestTools();
  TestThinking();
  std::cout << "local_api_test: ok\n";
  return 0;
}
