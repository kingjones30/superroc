#include "src/cli/serve/chat_duplicates.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"

namespace {

using superroc::server::HandleChatDuplicates;
using superroc::server::HttpRequest;
using superroc::server::HttpResponse;
using superroc::server::SubagentOptions;
using superroc::server::WantsChatDuplicates;
using Backend = superroc::server::TextGenerationBackend;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

/// CPU fake backend: the reply names the last user message and the seed, so a
/// test can tell which duplicate a generation served.
class FakeBackend final : public Backend {
public:
  std::string model_id() const override { return "test-model"; }
  bool ready() const override { return true; }
  std::uint32_t max_context() const override { return 65536; }
  SamplingDefaults sampling_defaults() const override { return defaults; }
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
              const CancellationCheck& is_cancelled,
              const TokenCallback& on_token) override {
    {
      const std::lock_guard lock(mutex_);
      message_counts_.push_back(request.messages.size());
      max_tokens_.push_back(max_tokens);
      seeds_.insert(static_cast<long long>(sampling.seed));
    }
    Result result;
    const std::string last =
        request.messages.empty() ? "" : request.messages.back().content;
    if (last == "FAIL") {
      throw std::runtime_error("backend failure");
    }
    if (last == "ONLY_THINK") {
      result.text = "<think>why";
      result.completion_tokens = max_tokens;
      result.finish_reason = FinishReason::kLength;
      if (on_token)
        on_token(result.text);
      return result;
    }
    for (const std::string& piece :
         {std::string("<think>why</think>"), std::string("answer:"), last}) {
      if (is_cancelled && is_cancelled()) {
        result.cancelled = true;
        return result;
      }
      result.text += piece;
      if (on_token) {
        on_token(piece);
      }
      ++pieces_;
      // Holds each copy after its first text until all have written theirs.
      if (piece == "answer:")
        for (int i = 0; i < 5000 && pieces_ < hold_until_pieces_; ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (const auto& message : request.messages) {
      result.prompt_tokens += message.content.size();
    }
    result.completion_tokens = result.text.size();
    result.reasoning_tokens = 4;
    result.finish_reason = FinishReason::kStop;
    return result;
  }

  SamplingDefaults defaults;
  std::mutex mutex_;
  std::vector<std::size_t> message_counts_;
  std::vector<std::size_t> max_tokens_;
  std::set<long long> seeds_;
  std::atomic<int> pieces_{0};
  int hold_until_pieces_{0};
};

SubagentOptions Options() {
  SubagentOptions options;
  options.enabled = true;
  options.max_tasks = 8;
  options.max_concurrency = 4;
  options.max_completion_tokens_per_task = 100;
  options.max_total_completion_tokens = 1000;
  options.max_task_prompt_bytes = 65536;
  options.max_shared_messages = 256;
  return options;
}

HttpRequest Request(std::string body) {
  HttpRequest request;
  request.method = "POST";
  request.path = "/v1/chat/completions";
  request.body = std::move(body);
  request.client_id = "test-client";
  request.request_id = "req-test";
  return request;
}

std::string Code(const HttpResponse& response) {
  const auto body = superroc::json::parse(response.body);
  const auto* error = body.find("error");
  return error == nullptr ? "" : error->member_str("code");
}

void TestDetection() {
  Expect(!WantsChatDuplicates(R"({"model":"m","messages":[]})"), "no n");
  Expect(!WantsChatDuplicates(R"({"model":"m","n":1})"),
         "n=1 is the plain path");
  Expect(!WantsChatDuplicates(R"({"model":"m","n":null})"), "null n");
  Expect(WantsChatDuplicates(R"({"model":"m","n":3})"), "n=3");
  Expect(!WantsChatDuplicates("{not json \"n\""),
         "broken body is the chat handler's");
  Expect(!WantsChatDuplicates(
             R"({"messages":[{"role":"user","content":"\"n\" 3"}]})"),
         "n inside a message is not the field");
}

void TestBuffered() {
  FakeBackend backend;
  const HttpResponse response = HandleChatDuplicates(
      Request(R"({"model":"test-model","n":3,"seed":40,"max_tokens":50,
        "messages":[{"role":"system","content":"ctx"},
                    {"role":"user","content":"hello"}]})"),
      backend, Options());
  Expect(response.status == 200, "buffered status 200: " + response.body);
  const auto body = superroc::json::parse(response.body);
  Expect(body.member_str("object") == "chat.completion", "object");
  Expect(body.member_str("id").rfind("chatcmpl-", 0) == 0, "chat id");
  const auto* choices = body.find("choices");
  Expect(choices != nullptr && choices->size() == 3, "three choices");
  for (std::size_t i = 0; i < 3; ++i) {
    const auto& choice = choices->items()[i];
    Expect(choice.find("index")->as_double() == static_cast<double>(i),
           "choice index in order");
    Expect(choice.find("message")->member_str("content") == "answer:hello",
           "each duplicate answers the last message");
    Expect(choice.find("message")->member_str("reasoning_content") == "why",
           "each duplicate has its thought");
    Expect(choice.member_str("finish_reason") == "stop", "finish reason");
  }
  const auto* usage = body.find("usage");
  Expect(usage != nullptr &&
             usage->find("completion_tokens")->as_double() ==
                 3.0 * std::string("<think>why</think>answer:hello").size(),
         "completion tokens summed over duplicates");
  Expect(usage->contains("duplicates") &&
             usage->find("prompt_tokens_details") != nullptr,
         "usage says how the duplicates ran");
  Expect(usage->find("completion_tokens_details")
                 ->member_size("reasoning_tokens") == 3 * 4,
         "thinking tokens summed over duplicates");
  Expect(backend.message_counts_.size() == 3, "three generations");
  for (const std::size_t count : backend.message_counts_) {
    Expect(count == 2,
           "each duplicate sees the shared context and the last message");
  }
  for (const std::size_t max_tokens : backend.max_tokens_) {
    Expect(max_tokens == 50, "max_tokens applies to each duplicate");
  }
  Expect(backend.seeds_ == std::set<long long>({40, 41, 42}),
         "duplicate i runs on seed + i");
}

void TestRandomSeed() {
  FakeBackend backend;
  backend.defaults.sampling.seed = 40;  // -1 must override a fixed default.
  const HttpResponse response = HandleChatDuplicates(
      Request(R"({"model":"test-model","n":3,"seed":-1,"max_tokens":50,
        "messages":[{"role":"user","content":"hello"}]})"),
      backend, Options());
  Expect(response.status == 200, "random seed: " + response.body);
  Expect(backend.message_counts_.size() == 3, "three generations");
  Expect(backend.seeds_ == std::set<long long>({-1}),
         "every duplicate keeps the random seed -1");
}

void TestSingleMessageAndCompletionTokensName() {
  FakeBackend backend;
  const HttpResponse response = HandleChatDuplicates(
      Request(R"({"model":"test-model","n":2,"max_completion_tokens":7,
        "messages":[{"role":"user","content":"solo"}]})"),
      backend, Options());
  Expect(response.status == 200, "one message works: " + response.body);
  Expect(backend.message_counts_ == std::vector<std::size_t>({1, 1}),
         "no shared context when there is one message");
  Expect(backend.max_tokens_ == std::vector<std::size_t>({7, 7}),
         "max_completion_tokens is honoured");
}

void TestRefusals() {
  FakeBackend backend;
  const auto run = [&](const std::string& body) {
    return HandleChatDuplicates(Request(body), backend, Options());
  };
  Expect(Code(run(R"({"model":"test-model","n":5,
    "messages":[{"role":"user","content":"x"}]})")) == "invalid_n",
         "n above the server's worker cap");
  Expect(Code(run(R"({"model":"test-model","n":0,
    "messages":[{"role":"user","content":"x"}]})")) == "invalid_n",
         "n=0");
  Expect(Code(run(R"({"model":"test-model","n":2.5,
    "messages":[{"role":"user","content":"x"}]})")) == "invalid_n",
         "fraction");
  Expect(Code(run(R"({"model":"test-model","n":2,"tools":[],
    "messages":[{"role":"user","content":"x"}]})")) == "unsupported_field",
         "tools with n > 1");
  Expect(Code(run(R"({"model":"test-model:team","n":2,
    "messages":[{"role":"user","content":"x"}]})")) == "unsupported_field",
         ":team with n > 1");
  Expect(Code(run(R"({"model":"test-model","n":2,"messages":[]})")) ==
             "invalid_messages",
         "empty messages");
  Expect(Code(run(R"({"model":"other","n":2,
    "messages":[{"role":"user","content":"x"}]})")) == "model_not_found",
         "the executor's own refusal passes through");
  Expect(backend.message_counts_.empty(), "nothing ran for a refused request");
}

void TestOneDuplicateFails() {
  FakeBackend backend;
  // Both duplicates fail: each keeps its place with an error.
  const HttpResponse response =
      HandleChatDuplicates(Request(R"({"model":"test-model","n":2,
        "messages":[{"role":"user","content":"FAIL"}]})"),
                           backend, Options());
  Expect(response.status == 200, "a failed duplicate is not a failed request");
  const auto body = superroc::json::parse(response.body);
  const auto* choices = body.find("choices");
  Expect(choices != nullptr && choices->size() == 2, "both places kept");
  Expect(choices->items()[0].contains("error"), "the failure is reported");
}

void TestStream() {
  FakeBackend backend;
  HttpResponse response =
      HandleChatDuplicates(Request(R"({"model":"test-model","n":3,"stream":true,
        "stream_options":{"include_usage":true},
        "messages":[{"role":"system","content":"ctx"},
                    {"role":"user","content":"hi"}]})"),
                           backend, Options());
  Expect(response.streaming_body.operator bool(), "a stream comes back");
  std::string all;
  response.streaming_body([&](std::string_view piece) {
    all.append(piece);
    return true;
  });
  Expect(all.find("event: ") == std::string::npos,
         "no executor event names reach a chat client");
  std::vector<std::string> text(3);
  std::vector<std::string> thought(3);
  std::vector<int> finished(3, 0);
  bool usage_seen = false;
  bool done = false;
  std::size_t at = 0;
  while (at < all.size()) {
    const std::size_t end = all.find("\n\n", at);
    const std::string line =
        all.substr(at, end == std::string::npos ? std::string::npos : end - at);
    at = end == std::string::npos ? all.size() : end + 2;
    if (line.rfind("data: ", 0) != 0) {
      continue;
    }
    const std::string payload = line.substr(6);
    if (payload == "[DONE]") {
      done = true;
      continue;
    }
    const auto chunk = superroc::json::parse(payload);
    Expect(chunk.member_str("object") == "chat.completion.chunk",
           "chunk object");
    if (chunk.contains("usage")) {
      usage_seen = true;
    }
    const auto* choices = chunk.find("choices");
    Expect(choices != nullptr && choices->is_array(), "choices array");
    for (const auto& choice : choices->items()) {
      const std::size_t index =
          static_cast<std::size_t>(choice.find("index")->as_double());
      Expect(index < 3, "index in range");
      if (const auto* delta = choice.find("delta");
          delta != nullptr && delta->contains("content")) {
        text[index] += delta->member_str("content");
      }
      if (const auto* delta = choice.find("delta");
          delta != nullptr && delta->contains("reasoning_content")) {
        Expect(text[index].empty(), "the thought comes before the answer");
        thought[index] += delta->member_str("reasoning_content");
      }
      if (const auto* finish = choice.find("finish_reason");
          finish != nullptr && finish->is_string()) {
        ++finished[index];
      }
    }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    Expect(text[i] == "answer:hi", "stream " + std::to_string(i) +
                                       " carries its whole reply: " + text[i]);
    Expect(thought[i] == "why",
           "stream " + std::to_string(i) + " carries its thought");
    Expect(finished[i] == 1, "each stream finishes once");
  }
  Expect(usage_seen, "usage chunk when asked");
  Expect(done, "[DONE] at the end");
}

struct Choice {
  std::string text;
  std::string thought;
  std::string finish;
  std::string error;

  bool operator==(const Choice&) const = default;
};

// The choices of a reply, buffered or put together from its stream.
std::vector<Choice> ChoicesOf(const HttpResponse& response, std::size_t count) {
  std::vector<Choice> out(count);
  const auto read = [&](const superroc::json::Value& choice,
                        const char* field) {
    Choice& to = out.at(choice.member_size("index"));
    if (const auto* message = choice.find(field)) {
      to.text += message->member_str("content");
      to.thought += message->member_str("reasoning_content");
    }
    to.finish += choice.member_str("finish_reason");
    if (const auto* error = choice.find("error"))
      to.error += error->member_str("code");
  };
  Expect(response.status == 200, "runs: " + response.body);
  if (!response.streaming_body) {
    const auto body = superroc::json::parse(response.body);
    Expect(body.member_size("created") > 0, "the reply has its time");
    for (const auto& choice : body.find("choices")->items())
      read(choice, "message");
    return out;
  }
  response.streaming_body([&](std::string_view piece) {
    if (piece.starts_with("data: {")) {
      const auto chunk = superroc::json::parse(std::string(piece.substr(6)));
      Expect(chunk.member_size("created") > 0,
             "each chunk has its time: " + std::string(piece));
      for (const auto& choice : chunk.find("choices")->items())
        read(choice, "delta");
    }
    return true;
  });
  return out;
}

// n > 1 with `fields`, buffered and streamed: the same choices.
std::vector<Choice> BothWays(const std::string& fields,
                             int cancel_after_pieces = 0) {
  std::vector<Choice> replies[2];
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    HttpRequest request =
        Request(R"({"model":"test-model","n":2,)" +
                std::string(stream ? R"("stream":true,)" : "") + fields + "}");
    if (cancel_after_pieces > 0)
      request.is_cancelled = [&] {
        return backend.pieces_ >= cancel_after_pieces;
      };
    replies[stream ? 1 : 0] =
        ChoicesOf(HandleChatDuplicates(request, backend, Options()), 2);
  }
  Expect(replies[0] == replies[1],
         "stream and buffered reply agree: '" + replies[0][0].text + "' '" +
             replies[0][0].error + "' and '" + replies[1][0].text + "' '" +
             replies[1][0].error + "'");
  return replies[0];
}

// Braces in a client's own text are text, as they are for n = 1.
void TestBracesAreText() {
  for (const char* text :
       {"Hello {{name}}", "{{c0}}", "{{c1.field}}", "{{", "{{}}", "a {{b}"}) {
    const std::string own(text);
    for (const auto& choice :
         BothWays(R"("messages":[{"role":"system","content":"{{x}}"},)"
                  R"({"role":"user","content":")" +
                  own + R"("}])"))
      Expect(choice.text == "answer:" + own && choice.error.empty(),
             own + " stays as written: " + choice.text);
    for (
        const auto& choice : BothWays(
            R"("messages":[{"role":"user","content":[{"type":"text","text":")" +
            own + R"("}]}])"))
      Expect(choice.text == "answer:" + own, own + " in a part");
  }
}

void TestStreamSaysWhatTheReplySays() {
  const std::string hello = R"("messages":[{"role":"user","content":"hello"}])";
  const auto whole = BothWays(hello);
  Expect(whole[1] == Choice{"answer:hello", "why", "stop", ""},
         "a whole reply: " + whole[1].text);
  const auto failed =
      BothWays(R"("messages":[{"role":"user","content":"FAIL"}])");
  Expect(failed[0].error == "generation_failed", "a failure is named");
  // The chat route calls this a reply that reached its limit, not a failure.
  const auto thought =
      BothWays(R"("messages":[{"role":"user","content":"ONLY_THINK"}])");
  for (const auto& choice : thought)
    Expect(choice == Choice{"", "why", "length", ""},
           "a thought up to the limit: " + choice.finish + choice.error);
}

// A copy that was cut off says so in a stream too.
void TestCancelledStreamIsNotWhole() {
  FakeBackend backend;
  HttpRequest request =
      Request(R"({"model":"test-model","n":2,"stream":true,)"
              R"("messages":[{"role":"user","content":"hello"}]})");
  // Both copies have written their thought and their first text by then.
  backend.hold_until_pieces_ = 4;
  request.is_cancelled = [&] { return backend.pieces_ >= 4; };
  const auto choices =
      ChoicesOf(HandleChatDuplicates(request, backend, Options()), 2);
  for (const auto& choice : choices)
    Expect(choice.error == "cancelled" && choice.text == "answer:",
           "cut text carries an error: '" + choice.text + "' '" + choice.error +
               "'");
}

}  // namespace

int main() {
  TestDetection();
  TestBuffered();
  TestRandomSeed();
  TestSingleMessageAndCompletionTokensName();
  TestRefusals();
  TestOneDuplicateFails();
  TestStream();
  TestBracesAreText();
  TestStreamSaysWhatTheReplySays();
  TestCancelledStreamIsNotWhole();
  std::cout << "chat_duplicates_test: ok\n";
  return 0;
}
