#include "src/cli/serve/subagent_api.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"

namespace {

using superroc::server::HandleSubagents;
using superroc::server::HttpRequest;
using superroc::server::HttpResponse;
using superroc::server::SubagentOptions;
using Backend = superroc::server::TextGenerationBackend;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

/// CPU fake backend. The reply is derived from the final user message,
/// so a test can tell exactly which task a generation served, and every
/// call is recorded so shared-context isolation can be checked.
class FakeBackend final : public Backend {
public:
  struct Call {
    superroc::server::ChatRequest request;
    std::size_t max_tokens{0};
  };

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
              std::size_t max_tokens, const superroc::sampling::SamplingConfig&,
              const CancellationCheck& is_cancelled,
              const TokenCallback&) override {
    {
      const std::lock_guard lock(mutex_);
      calls_.push_back({request, max_tokens});
    }
    Result result;
    if (is_cancelled && is_cancelled()) {
      result.cancelled = true;
      return result;
    }
    const std::string last =
        request.messages.empty() ? "" : request.messages.back().content;
    if (last.find("FAIL_QUEUE") != std::string::npos) {
      throw superroc::server::TextGenerationError(
          superroc::server::TextGenerationErrorCode::kQueueFull,
          "queue is full");
    }
    if (last.find("FAIL_LONG") != std::string::npos) {
      throw std::length_error("prompt exceeds context");
    }
    if (last.find("FAIL_RUNTIME") != std::string::npos) {
      throw std::runtime_error("secret internal path /tmp/x.cpp:12");
    }
    if (last == "SLOW") {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    result.text = "answer:" + last;
    for (const auto& message : request.messages) {
      result.prompt_tokens += message.content.size();
    }
    result.completion_tokens = result.text.size();
    result.reasoning_tokens = 3;
    result.finish_reason = FinishReason::kStop;
    completed_.fetch_add(1, std::memory_order_relaxed);
    return result;
  }

  std::vector<Call> Calls() {
    const std::lock_guard lock(mutex_);
    return calls_;
  }
  int Completed() const { return completed_.load(std::memory_order_relaxed); }

  SamplingDefaults defaults;

private:
  std::mutex mutex_;
  std::vector<Call> calls_;
  std::atomic<int> completed_{0};
};

SubagentOptions EnabledOptions() {
  return SubagentOptions{
      .enabled = true,
      .max_tasks = 4,
      .max_concurrency = 2,
      .max_completion_tokens_per_task = 100,
      .max_total_completion_tokens = 250,
      .max_task_prompt_bytes = 64,
      .max_shared_messages = 8,
  };
}

HttpRequest MakeRequest(std::string body) {
  HttpRequest request;
  request.method = "POST";
  request.path = "/v1/subagents";
  request.body = std::move(body);
  request.client_id = "test-client";
  request.request_id = "req-test";
  return request;
}

superroc::json::Value ParseBody(const HttpResponse& response) {
  return superroc::json::parse(response.body);
}

std::string ErrorCode(const HttpResponse& response) {
  const auto body = ParseBody(response);
  const auto* error = body.find("error");
  return error == nullptr ? "" : error->member_str("code");
}

const superroc::json::Value& ResultAt(const superroc::json::Value& body,
                                      std::size_t index) {
  const auto* results = body.find("results");
  Expect(results != nullptr && results->is_array(), "results array present");
  Expect(index < results->size(), "result index in range");
  return results->items()[index];
}

void TestDisabled() {
  FakeBackend backend;
  SubagentOptions options;
  options.enabled = false;  // serve llm --no-orchestrator
  const auto response = HandleSubagents(
      MakeRequest(
          R"({"model":"test-model","tasks":[{"id":"a","prompt":"hi"}]})"),
      backend, options);
  Expect(response.status == 404, "disabled endpoint answers 404");
  Expect(ErrorCode(response) == "not_found", "disabled code is not_found");
  Expect(backend.Calls().empty(), "disabled endpoint never dispatches");
}

// Tasks without a limit share what the others leave of the request's total.
void TestTasksWithoutALimitShareTheTotal() {
  auto options = EnabledOptions();
  options.max_tasks = 16;
  options.max_completion_tokens_per_task = 4096;
  options.max_total_completion_tokens = 16384;
  FakeBackend backend;
  std::string tasks;
  for (int i = 0; i < 16; ++i)
    tasks += (i ? "," : "") + std::string(R"({"id":"t)") + std::to_string(i) +
             R"(","prompt":"x"})";
  const auto response = HandleSubagents(
      MakeRequest(R"({"model":"test-model","tasks":[)" + tasks + "]}"), backend,
      options);
  Expect(response.status == 200, "sixteen tasks run: " + response.body);
  Expect(backend.Calls().size() == 16, "all of them");
  for (const auto& call : backend.Calls())
    Expect(call.max_tokens == 1024, "a sixteenth of the total each");
}

void TestMultiTaskIsolationAndOrder() {
  FakeBackend backend;
  const auto response = HandleSubagents(
      MakeRequest(R"({"model":"test-model",)"
                  R"("messages":[{"role":"system","content":"S"},)"
                  R"({"role":"user","content":"shared-ctx"}],)"
                  R"("tasks":[{"id":"slow","prompt":"SLOW"},)"
                  R"({"id":"fast","prompt":"B"}]})"),
      backend, EnabledOptions());
  Expect(response.status == 200, "batch succeeds: " + response.body);
  const auto body = ParseBody(response);
  Expect(body.member_str("object") == "subagents.batch", "object kind");
  Expect(body.member_str("model") == "test-model", "model echoed");
  Expect(body.member_str("id").starts_with("subagents-"), "batch id");

  // Input order is kept even though "fast" finishes first.
  Expect(ResultAt(body, 0).member_str("id") == "slow", "first result id");
  Expect(ResultAt(body, 1).member_str("id") == "fast", "second result id");
  Expect(ResultAt(body, 0).member_str("status") == "completed", "slow done");
  Expect(ResultAt(body, 0).member_str("content") == "answer:SLOW",
         "slow content");
  Expect(ResultAt(body, 1).member_str("content") == "answer:B", "fast content");
  Expect(ResultAt(body, 0).member_str("finish_reason") == "stop",
         "finish reason");

  // Usage aggregates the per-task usage the backend reported.
  const std::size_t slow_prompt = 1 + 10 + 4;  // "S"+"shared-ctx"+"SLOW"
  const std::size_t fast_prompt = 1 + 10 + 1;
  const auto* usage = body.find("usage");
  Expect(usage != nullptr, "aggregate usage present");
  Expect(usage->member_size("prompt_tokens") == slow_prompt + fast_prompt,
         "aggregate prompt tokens");
  Expect(usage->member_size("completion_tokens") ==
             std::string("answer:SLOW").size() + std::string("answer:B").size(),
         "aggregate completion tokens");
  Expect(usage->find("completion_tokens_details")
                 ->member_size("reasoning_tokens") == 2 * 3,
         "aggregate thinking tokens");
  Expect(usage->member_size("total_tokens") ==
             usage->member_size("prompt_tokens") +
                 usage->member_size("completion_tokens"),
         "aggregate total tokens");
  const auto* counts = body.find("counts");
  Expect(counts->member_size("total") == 2, "count total");
  Expect(counts->member_size("completed") == 2, "count completed");
  Expect(counts->member_size("failed") == 0, "count failed");

  // Each backend call saw the shared prefix plus only its own prompt.
  const auto calls = backend.Calls();
  Expect(calls.size() == 2, "two backend calls");
  bool saw_slow = false;
  bool saw_fast = false;
  for (const auto& call : calls) {
    Expect(call.request.client_id == "test-client", "client propagated");
    Expect(call.request.subagent,
           "only internally dispatched tasks are marked");
    Expect(call.request.messages.size() == 3, "shared prefix plus prompt");
    Expect(call.request.messages[0].content == "S", "shared system kept");
    Expect(call.request.messages[1].content == "shared-ctx",
           "shared user kept");
    const std::string& own = call.request.messages[2].content;
    if (own == "SLOW") {
      saw_slow = true;
    } else if (own == "B") {
      saw_fast = true;
    } else {
      Expect(false, "unexpected task prompt: " + own);
    }
    for (const auto& message : call.request.messages) {
      Expect(message.content != "answer:SLOW" && message.content != "answer:B",
             "no sibling output in a task history");
    }
  }
  Expect(saw_slow && saw_fast, "both tasks dispatched");
}

void TestSharedContextImmutableAcrossRequests() {
  FakeBackend backend;
  const std::string body =
      R"({"model":"test-model",)"
      R"("messages":[{"role":"system","content":"S"}],)"
      R"("tasks":[{"id":"a","prompt":"one"},{"id":"b","prompt":"two"}]})";
  Expect(HandleSubagents(MakeRequest(body), backend, EnabledOptions()).status ==
             200,
         "first batch");
  Expect(HandleSubagents(MakeRequest(body), backend, EnabledOptions()).status ==
             200,
         "second batch");
  const auto calls = backend.Calls();
  Expect(calls.size() == 4, "four backend calls");
  for (const auto& call : calls) {
    Expect(call.request.messages.size() == 2,
           "shared context never grows a reply or sibling prompt");
    Expect(call.request.messages[0].content == "S", "shared prefix intact");
  }
}

void TestMaxTokensResolution() {
  FakeBackend backend;  // defaults.max_tokens == 0 (unbounded).
  auto options = EnabledOptions();
  const auto run = [&](const std::string& body) {
    const auto response = HandleSubagents(MakeRequest(body), backend, options);
    Expect(response.status == 200, "run succeeds: " + response.body);
    return backend.Calls().back().max_tokens;
  };
  Expect(
      run(R"({"model":"test-model","tasks":[{"id":"a","prompt":"x"}]})") == 100,
      "unbounded default falls back to the per-task cap");
  Expect(run(R"({"model":"test-model","max_tokens":40,)"
             R"("tasks":[{"id":"a","prompt":"x"}]})") == 40,
         "request max_tokens applies");
  Expect(run(R"({"model":"test-model","max_tokens":40,)"
             R"("tasks":[{"id":"a","prompt":"x","max_tokens":30}]})") == 30,
         "task max_tokens wins over the request value");
  backend.defaults.max_tokens = 25;
  Expect(
      run(R"({"model":"test-model","tasks":[{"id":"a","prompt":"x"}]})") == 25,
      "server default applies when the request omits a limit");
}

void TestValidation() {
  FakeBackend backend;
  const auto options = EnabledOptions();
  struct Case {
    std::string body;
    int status;
    std::string code;
    std::string name;
  };
  const std::string task = R"({"id":"a","prompt":"x"})";
  const std::vector<Case> cases = {
      {"not json", 400, "parse_error", "malformed JSON"},
      {"[]", 400, "invalid_body", "non-object body"},
      {R"({"tasks":[)" + task + "]}", 400, "missing_model", "missing model"},
      {R"({"model":"other","tasks":[)" + task + "]}", 404, "model_not_found",
       "wrong model"},
      {R"({"model":"test-model","url":"http://x","tasks":[)" + task + "]}", 400,
       "unsupported_field", "unknown field"},
      {R"({"model":"test-model","stream":true,"tasks":[)" + task + "]}", 400,
       "unsupported_field", "streaming refused"},
      {R"({"model":"test-model","tools":[],"tasks":[)" + task + "]}", 400,
       "unsupported_field", "tools refused"},
      {R"({"model":"test-model"})", 400, "missing_tasks", "missing tasks"},
      {R"({"model":"test-model","tasks":[]})", 400, "missing_tasks",
       "empty tasks"},
      {R"({"model":"test-model","tasks":[)" + task + "," + task + "," + task +
           "," + task + "," + task + "]}",
       400, "too_many_tasks", "task count bound"},
      {R"({"model":"test-model","tasks":["x"]})", 400, "invalid_tasks",
       "task not object"},
      {R"({"model":"test-model","tasks":[{"id":"a","prompt":"x","url":"y"}]})",
       400, "unsupported_field", "task unknown field"},
      {R"({"model":"test-model","tasks":[{"id":"","prompt":"x"}]})", 400,
       "invalid_task_id", "empty id"},
      {R"({"model":"test-model","tasks":[{"id":"a","prompt":""}]})", 400,
       "invalid_task_prompt", "empty prompt"},
      {R"({"model":"test-model","tasks":[{"id":"a","prompt":")" +
           std::string(65, 'x') + R"("}]})",
       400, "invalid_task_prompt", "prompt byte bound"},
      {R"({"model":"test-model","tasks":[{"id":"a","prompt":"x"},)"
       R"({"id":"a","prompt":"y"}]})",
       400, "duplicate_task_id", "duplicate ids"},
      {R"({"model":"test-model","tasks":[{"id":"a","prompt":"x",)"
       R"("max_tokens":101}]})",
       400, "invalid_max_tokens", "per-task cap"},
      {R"({"model":"test-model","max_tokens":100,"tasks":[)" + task + "," +
           R"({"id":"b","prompt":"y"})" + "," + R"({"id":"c","prompt":"z"})" +
           "]}",
       400, "token_budget_exceeded", "aggregate budget"},
      {R"({"model":"test-model","max_total_completion_tokens":251,"tasks":[)" +
           task + "]}",
       400, "invalid_max_tokens", "request total above server cap"},
      {R"({"model":"test-model","max_tokens":0,"tasks":[)" + task + "]}", 400,
       "invalid_max_tokens", "zero max_tokens"},
      {R"({"model":"test-model","temperature":3,"tasks":[)" + task + "]}", 400,
       "invalid_temperature", "sampling range"},
      {R"({"model":"test-model","cache_prompt":"yes","tasks":[)" + task + "]}",
       400, "invalid_cache_prompt", "cache_prompt type"},
      {R"({"model":"test-model","messages":[{"role":"boss","content":"x"}],)"
       R"("tasks":[)" +
           task + "]}",
       400, "invalid_messages", "shared role"},
      {R"({"model":"test-model","messages":[{"role":"user","content":)"
       R"([{"type":"image_url","image_url":{"url":"data:,"}}]}],"tasks":[)" +
           task + "]}",
       400, "invalid_messages", "shared image refused"},
  };
  for (const auto& test_case : cases) {
    const std::size_t before = backend.Calls().size();
    const auto response =
        HandleSubagents(MakeRequest(test_case.body), backend, options);
    Expect(response.status == test_case.status,
           test_case.name + " status: " + response.body);
    Expect(ErrorCode(response) == test_case.code,
           test_case.name + " code: " + response.body);
    Expect(backend.Calls().size() == before,
           test_case.name + " must not dispatch");
  }

  // The shared-message count bound needs more messages than the cases
  // above carry.
  std::string many = R"({"model":"test-model","messages":[)";
  for (int i = 0; i < 9; ++i) {
    many += (i ? "," : "") + std::string(R"({"role":"user","content":"x"})");
  }
  many += R"(],"tasks":[)" + task + "]}";
  const auto response = HandleSubagents(MakeRequest(many), backend, options);
  Expect(response.status == 400 && ErrorCode(response) == "too_many_messages",
         "shared message bound: " + response.body);
}

void TestPerTaskErrors() {
  FakeBackend backend;
  auto options = EnabledOptions();
  options.max_total_completion_tokens = 400;
  const auto response =
      HandleSubagents(MakeRequest(R"({"model":"test-model","tasks":[)"
                                  R"({"id":"ok","prompt":"fine"},)"
                                  R"({"id":"queue","prompt":"FAIL_QUEUE"},)"
                                  R"({"id":"boom","prompt":"FAIL_RUNTIME"},)"
                                  R"({"id":"long","prompt":"FAIL_LONG"}]})"),
                      backend, options);
  Expect(response.status == 200, "partial failure still answers 200");
  const auto body = ParseBody(response);
  Expect(ResultAt(body, 0).member_str("status") == "completed", "ok task");
  Expect(ResultAt(body, 1).member_str("status") == "failed", "queue task");
  Expect(ResultAt(body, 1).find("error")->member_str("code") == "queue_full",
         "scheduler code passes through");
  const auto* boom_error = ResultAt(body, 2).find("error");
  Expect(boom_error->member_str("code") == "generation_failed",
         "generic failure code");
  Expect(boom_error->member_str("message") == "generation failed",
         "internal detail stays out of the reply");
  Expect(ResultAt(body, 3).find("error")->member_str("code") ==
             "context_length_exceeded",
         "context code");
  const auto* counts = body.find("counts");
  Expect(counts->member_size("completed") == 1, "one completed");
  Expect(counts->member_size("failed") == 3, "three failed");
  Expect(body.find("usage")->member_size("completion_tokens") ==
             std::string("answer:fine").size(),
         "usage counts completed work only");
}

void TestCancellationBeforeDispatch() {
  FakeBackend backend;
  auto request =
      MakeRequest(R"({"model":"test-model","tasks":[{"id":"a","prompt":"x"},)"
                  R"({"id":"b","prompt":"y"}]})");
  request.is_cancelled = [] { return true; };
  const auto response = HandleSubagents(request, backend, EnabledOptions());
  Expect(response.status == 200, "cancelled batch still structured");
  const auto body = ParseBody(response);
  Expect(ResultAt(body, 0).member_str("status") == "cancelled", "a cancelled");
  Expect(ResultAt(body, 1).member_str("status") == "cancelled", "b cancelled");
  Expect(ResultAt(body, 0).find("error")->member_str("code") == "cancelled",
         "cancelled code");
  Expect(backend.Calls().empty(), "nothing dispatched after cancellation");
}

void TestCancellationMidway() {
  FakeBackend backend;
  auto options = EnabledOptions();
  options.max_concurrency = 1;
  auto request = MakeRequest(
      R"({"model":"test-model","max_tokens":50,"tasks":[{"id":"a","prompt":"x"},)"
      R"({"id":"b","prompt":"y"},{"id":"c","prompt":"z"}]})");
  request.is_cancelled = [&backend] { return backend.Completed() > 0; };
  const auto response = HandleSubagents(request, backend, options);
  Expect(response.status == 200, "midway batch answers");
  const auto body = ParseBody(response);
  Expect(ResultAt(body, 0).member_str("status") == "completed",
         "first task completed");
  Expect(ResultAt(body, 1).member_str("status") == "cancelled",
         "second task cancelled");
  Expect(ResultAt(body, 2).member_str("status") == "cancelled",
         "third task cancelled");
  Expect(backend.Calls().size() == 1, "dispatch stopped at cancellation");
}

void TestNoSharedContextAndStreamFalse() {
  FakeBackend backend;
  const auto response = HandleSubagents(
      MakeRequest(R"({"model":"test-model","stream":false,)"
                  R"("tasks":[{"id":"only","prompt":"hello"}]})"),
      backend, EnabledOptions());
  Expect(response.status == 200, "single task without shared context");
  Expect(
      ResultAt(ParseBody(response), 0).member_str("content") == "answer:hello",
      "content");
  Expect(backend.Calls().front().request.messages.size() == 1,
         "only the task prompt is sent");

  auto direct =
      MakeRequest(R"({"model":"test-model","stream":false,"max_tokens":50,)"
                  R"("messages":[{"role":"user","content":"hello"}]})");
  direct.path = "/v1/chat/completions";
  direct.headers.emplace_back("X-Superroc-Subagent", "1");
  const auto chat = superroc::server::HandleOpenAiChat(direct, backend);
  const auto calls = backend.Calls();
  Expect(chat.status == 200 && calls.size() == 2,
         "same client can issue ordinary buffered chat after a child");
  Expect(calls[0].request.subagent && !calls[1].request.subagent,
         "dispatch hint is neither sticky nor read from headers");
}

}  // namespace

int main() {
  TestDisabled();
  TestTasksWithoutALimitShareTheTotal();
  TestMultiTaskIsolationAndOrder();
  TestSharedContextImmutableAcrossRequests();
  TestMaxTokensResolution();
  TestValidation();
  TestPerTaskErrors();
  TestCancellationBeforeDispatch();
  TestCancellationMidway();
  TestNoSharedContextAndStreamFalse();
  std::cout << "subagent_api_test: ok\n";
  return 0;
}
