#include "src/cli/serve/local_api.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

/// Reports each piece's log probability in front of it, as the scheduler does.
class LoggedRequest final : public Backend::GenerationRequest {
public:
  explicit LoggedRequest(std::shared_ptr<GenerationRequest> inner)
      : inner_(std::move(inner)) {}
  Backend::Result Wait(const Backend::TokenCallback& on_token,
                       const Backend::ProgressCallback& on_progress,
                       const Backend::StartCallback& on_start) override {
    superroc::sampling::TokenId token = 0;
    const auto logged = [&](std::string_view piece) {
      if (on_meta_) {
        Backend::TokenMeta meta;
        meta.token = token;
        meta.piece = std::string(piece);
        meta.logprobs.token = token;
        meta.logprobs.logprob = -0.5;
        meta.logprobs.text = std::string(piece);
        if (top_)
          meta.logprobs.top = {{token, -0.5, meta.piece}, {99, -1.5, "other"}};
        if (!on_meta_(meta))
          return false;
      }
      ++token;
      return !on_token || on_token(piece);
    };
    return inner_->Wait(logged, on_progress, on_start);
  }
  void SetTokenMetaCallback(
      const Backend::TokenMetaCallback& callback) override {
    on_meta_ = callback;
  }
  void Cancel() noexcept override { inner_->Cancel(); }
  bool top_{false};

private:
  std::shared_ptr<GenerationRequest> inner_;
  Backend::TokenMetaCallback on_meta_;
};

/// CPU fake backend: answers with the last message and records what it got.
class FakeBackend final : public Backend {
public:
  std::string model_id() const override { return "test-model"; }
  std::string model_path() const override { return path_; }
  std::string path_;
  bool ready() const override { return ready_; }
  std::uint32_t max_context() const override { return 4096; }
  SamplingDefaults sampling_defaults() const override { return defaults; }
  superroc::ReasoningOptions reasoning_defaults() const override {
    superroc::ReasoningOptions reasoning;
    reasoning.maker = maker;
    if (recover)
      reasoning.think_when_stuck = superroc::ReasoningEffort::kHigh;
    return reasoning;
  }
  bool recover{false};
  const superroc::MakerProfile* maker{nullptr};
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
    ++calls_;
    Result result;
    if (sampling.logprobs) {
      top_logprobs_ = sampling.logprobs_top_n;
      std::size_t token = 0;
      for (const std::string text : {"answer:", "hi"}) {
        superroc::sampling::CapturedTokenLogprobs logged;
        logged.token = static_cast<superroc::sampling::TokenId>(token++);
        logged.logprob = -0.5;
        logged.text = text;
        if (sampling.logprobs_top_n > 0)
          logged.top = {{logged.token, -0.5, text}, {99, -1.5, "other"}};
        result.token_logprobs.push_back(std::move(logged));
      }
    }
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

  std::shared_ptr<GenerationRequest> start_chat(
      const superroc::server::ChatRequest& request, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, bool stream_output) override {
    auto logged = std::make_shared<LoggedRequest>(Backend::start_chat(
        request, max_tokens, sampling, is_cancelled, stream_output));
    logged->top_ = sampling.logprobs_top_n > 0;
    return logged;
  }

  SamplingDefaults defaults;
  bool ready_{true};
  std::mutex mutex_;
  std::vector<int> roles_;
  std::size_t max_tokens_{0};
  float temperature_{-1};
  long long seed_{-2};
  std::size_t tools_{0};
  std::size_t calls_{0};
  std::size_t top_logprobs_{0};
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
  Expect(models->items()[0].member_str("digest").size() == 64 &&
             !models->items()[0].member_str("modified_at").empty(),
         "tags has the digest and the time that clients cut and print");
  Expect(!models->items()[0].contains("size"),
         "no size is told when the file is not known");
  const auto folder =
      std::filesystem::temp_directory_path() /
      ("local-api-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directory(folder);
  const auto part = folder / "m-00001-of-00002.gguf";
  std::ofstream(part) << std::string(70, 'a');
  std::ofstream(folder / "m-00002-of-00002.gguf") << std::string(30, 'b');
  backend.path_ = part.string();
  const auto both = superroc::json::parse(
      superroc::server::HandleLocalApiPs(Request("/api/ps", "", "GET"), backend)
          .body);
  const auto& split = both.find("models")->items()[0];
  Expect(split.find("size")->as_double() == 100 &&
             split.find("size_vram")->as_double() == 100,
         "a model in two files counts with both");
  backend.path_.clear();
  std::filesystem::remove_all(folder);
  const auto running = superroc::json::parse(
      superroc::server::HandleLocalApiPs(Request("/api/ps", "", "GET"), backend)
          .body);
  Expect(
      running.find("models")->size() == 1 &&
          running.find("models")->items()[0].member_str("name") == "test-model",
      "ps lists the model while it is ready");
  Expect(running.find("models")->items()[0].member_str("digest").size() == 64 &&
             running.find("models")->items()[0].member_str("expires_at") ==
                 "2318-01-01T00:00:00Z",
         "ps says that the model stays");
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

  backend.maker = &superroc::MakerProfileOf(superroc::MakerModel::kFlint);
  Expect(ask(R"("think":false,"thinking_budget":64,)").status == 200 &&
             backend.reasoning_.budget_tokens == 64 &&
             !backend.reasoning_.budget_from_server,
         "local chat preserves a budget when off cannot apply");
  backend.maker = &superroc::MakerProfileOf(superroc::MakerModel::kNemoChonk);
  const auto generated = superroc::server::HandleLocalApiGenerate(
      Request(
          "/api/generate",
          R"({"model":"test-model","stream":false,"think":false,"thinking_budget":32,"prompt":"hi"})"),
      backend);
  Expect(generated.status == 200 && backend.reasoning_.budget_tokens == 32 &&
             !backend.reasoning_.budget_from_server,
         "local generate preserves a budget when off cannot apply");

  backend.maker = &superroc::MakerProfileOf(superroc::MakerModel::kQwen38);
  backend.recover = true;
  Expect(ask(R"("think":false,"thinking_budget":48,)").status == 200 &&
             backend.reasoning_.enabled == false &&
             backend.reasoning_.budget_tokens == 48 &&
             !backend.reasoning_.budget_from_server,
         "local chat keeps the cap when recovery is possible");
  backend.recover = false;
  backend.maker = &superroc::MakerProfileOf(superroc::MakerModel::kNemoChonk);

  const auto capabilities = [&] {
    return superroc::server::HandleLocalApiShow(
               Request("/api/show", R"({"model":"test-model"})"), backend)
        .body;
  };
  backend.maker = &superroc::MakerProfileOf(superroc::MakerModel::kGlimmer15);
  Expect(
      capabilities().find("\"thinking\"") != std::string::npos &&
          capabilities().find(
              R"("reasoning":{"levels":["low","medium","high","xhigh"],"default":"xhigh","can_turn_off":false})") !=
              std::string::npos,
      "show says how a model thinks: " + capabilities());
  backend.maker = &superroc::MakerProfileOf(superroc::MakerModel::kNeverThinks);
  Expect(capabilities().find("\"thinking\"") == std::string::npos &&
             capabilities().find("\"reasoning\"") == std::string::npos,
         "show lists no thinking for a model without it");
}

// A request that asks for nothing loads the model: one line, no text written.
void TestLoad() {
  for (const bool generate : {false, true}) {
    FakeBackend backend;
    const auto send = [&](const std::string& body) {
      const auto request =
          Request(generate ? "/api/generate" : "/api/chat", body);
      return generate
                 ? superroc::server::HandleLocalApiGenerate(request, backend)
                 : superroc::server::HandleLocalApiChat(request, backend);
    };
    for (const char* body :
         {R"({"model":"test-model"})",
          R"({"model":"test-model:latest","messages":[],"prompt":""})",
          R"({"model":"test-model","messages":null,"prompt":null,
              "stream":false,"keep_alive":0})"}) {
      const HttpResponse response = send(body);
      Expect(response.status == 200 && !response.streaming_body,
             "a load is answered: " + response.body);
      const auto line = superroc::json::parse(response.body);
      Expect(line.find("done")->as_bool() &&
                 line.member_str("done_reason") == "load" &&
                 line.member_str("model") == "test-model",
             "it says that the model is loaded: " + response.body);
      Expect(generate
                 ? line.member_str("response", "none").empty()
                 : line.find("message")->member_str("content", "none").empty(),
             "it holds no text: " + response.body);
    }
    Expect(send(R"({"model":"other"})").status == 404,
           "a model that is not served cannot be loaded");
    backend.ready_ = false;
    Expect(send(R"({"model":"test-model"})").status == 503,
           "a model that is not ready is not loaded");
    Expect(backend.calls_ == 0, "a load writes nothing");
    Expect(send(generate ? R"({"model":"test-model","prompt":7})"
                         : R"({"model":"test-model","messages":7})")
                   .status == 400,
           "a prompt of another type is no load");
  }
}

void TestLogprobs() {
  for (const bool generate : {false, true}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      const auto send = [&](const std::string& fields) {
        const auto request =
            Request(generate ? "/api/generate" : "/api/chat",
                    R"({"model":"test-model","prompt":"hi",
                "messages":[{"role":"user","content":"hi"}],"stream":)" +
                        std::string(stream ? "true" : "false") + fields + "}");
        return generate
                   ? superroc::server::HandleLocalApiGenerate(request, backend)
                   : superroc::server::HandleLocalApiChat(request, backend);
      };
      const auto read = [&](const HttpResponse& response) {
        std::string all = response.body;
        if (response.streaming_body)
          response.streaming_body([&](std::string_view piece) {
            all.append(piece);
            return true;
          });
        std::vector<superroc::json::Value> entries;
        for (const auto& line : Lines(all)) {
          if (const auto* found = line.find("logprobs"))
            entries.insert(entries.end(), found->items().begin(),
                           found->items().end());
        }
        return entries;
      };
      const auto with = read(send(R"(,"logprobs":true,"top_logprobs":2)"));
      Expect(backend.top_logprobs_ == 2, "top_logprobs reaches the sampler");
      Expect(
          with.size() == 2 && with[0].member_str("token") == "answer:" &&
              with[1].member_str("token") == "hi" &&
              with[0].find("logprob")->as_double() == -0.5 &&
              with[0].find("bytes")->size() == 7 &&
              with[0].find("top_logprobs")->size() == 2 &&
              with[0].find("top_logprobs")->items()[1].member_str("token") ==
                  "other",
          "each token has its log probability: " + std::to_string(with.size()));
      const auto plain = read(send(R"(,"logprobs":true)"));
      Expect(plain.size() == 2 && !plain[0].contains("top_logprobs"),
             "no other tokens unless asked for");
      Expect(read(send("")).empty() &&
                 read(send(R"(,"logprobs":false,"top_logprobs":2)")).empty(),
             "none unless asked for");
      Expect(send(R"(,"logprobs":"yes")").status == 400 &&
                 send(R"(,"logprobs":true,"top_logprobs":21)").status == 400,
             "values that cannot be honoured are refused");
    }
  }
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
  TestLoad();
  TestLogprobs();
  std::cout << "local_api_test: ok\n";
  return 0;
}
