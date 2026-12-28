#include "src/cli/serve/orchestration.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/subagent_api.hpp"
#include "src/core/json.hpp"

namespace {

using superroc::json::Value;
using superroc::server::orchestration::ChatFn;
using superroc::server::orchestration::Event;
using superroc::server::orchestration::Plan;
using superroc::server::orchestration::Result;
using superroc::server::orchestration::Task;
namespace orch = superroc::server::orchestration;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

Value ChatCompletion(const std::string& text, std::size_t prompt = 10,
                     std::size_t completion = 5, std::size_t cached = 2,
                     std::size_t thinking = 0,
                     const std::string& thought = "") {
  Value response = Value::object();
  response["id"] = "chatcmpl-test";
  response["object"] = "chat.completion";
  response["created"] = 1;
  response["model"] = "test-model";
  Value choices = Value::array();
  Value choice = Value::object();
  choice["index"] = 0;
  Value message = Value::object();
  message["role"] = "assistant";
  message["content"] = text;
  if (!thought.empty())
    message["reasoning_content"] = thought;
  choice["message"] = std::move(message);
  choice["finish_reason"] = "stop";
  choices.push_back(std::move(choice));
  response["choices"] = std::move(choices);
  Value usage = Value::object();
  usage["prompt_tokens"] = prompt;
  usage["completion_tokens"] = completion;
  usage["total_tokens"] = prompt + completion;
  Value details = Value::object();
  details["cached_tokens"] = cached;
  usage["prompt_tokens_details"] = std::move(details);
  if (thinking > 0)
    orch::SetThinkingTokens(&usage, thinking);
  response["usage"] = std::move(usage);
  return response;
}

Value ChatError(const std::string& code, const std::string& message = "fail") {
  Value error = Value::object();
  error["message"] = message;
  error["type"] = "server_error";
  error["code"] = code;
  Value out = Value::object();
  out["error"] = std::move(error);
  return out;
}

Task MakeTask(const std::string& id, const std::string& prompt_text,
              std::size_t max_tokens = 10) {
  Task task;
  task.id = id;
  task.body = Value::object();
  task.body["model"] = "test-model";
  Value messages = Value::array();
  Value user = Value::object();
  user["role"] = "user";
  user["content"] = prompt_text;
  messages.push_back(std::move(user));
  task.body["messages"] = std::move(messages);
  task.max_tokens = max_tokens;
  task.best_of = 1;
  return task;
}

std::string ContentOf(const Value& result) {
  return result.member_str("content");
}

void TestChain() {
  Plan plan;
  plan.max_concurrency = 2;
  Task a = MakeTask("a", "prompt-a");
  Task b = MakeTask("b", "use {{a}}");
  b.depends_on = {"a"};
  Task c = MakeTask("c", "use {{b}}");
  c.depends_on = {"b"};
  plan.tasks = {a, b, c};
  std::vector<std::string> order;
  std::mutex order_mutex;
  ChatFn chat = [&](const Value& body, const orch::DeltaFn& on_delta,
                    const std::function<bool()>& cancelled) {
    (void)cancelled;
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      const Value& message = messages->items().back();
      last = message.member_str("content");
    }
    {
      const std::lock_guard<std::mutex> lock(order_mutex);
      order.push_back(last);
    }
    if (on_delta) {
      (void)on_delta("piece", false);
    }
    if (last.find("prompt-a") != std::string::npos) {
      return ChatCompletion("content-a");
    }
    if (last.find("content-a") != std::string::npos) {
      return ChatCompletion("content-b");
    }
    return ChatCompletion("content-c");
  };
  std::vector<Event> events;
  std::mutex events_mutex;
  Result result = orch::Run(
      plan, chat,
      [&](const Event& event) {
        const std::lock_guard<std::mutex> lock(events_mutex);
        events.push_back(event);
      },
      nullptr);
  Expect(result.results.size() == 3, "chain has three results");
  Expect(ContentOf(result.results[0]) == "content-a", "chain a content");
  Expect(ContentOf(result.results[1]) == "content-b", "chain b sees a");
  Expect(ContentOf(result.results[2]) == "content-c", "chain c sees b");
  Expect(result.counts.member_size("completed") == 3, "chain all completed");
}

void TestDiamond() {
  Plan plan;
  plan.max_concurrency = 4;
  Task a = MakeTask("a", "prompt-a");
  Task b = MakeTask("b", "use {{a}}");
  b.depends_on = {"a"};
  Task c = MakeTask("c", "use {{a}}");
  c.depends_on = {"a"};
  Task d = MakeTask("d", "use {{b}} and {{c}}");
  d.depends_on = {"b", "c"};
  plan.tasks = {a, b, c, d};
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last.find("prompt-a") != std::string::npos) {
      return ChatCompletion("A");
    }
    if (last == "use A") {
      return ChatCompletion("B-or-C");
    }
    return ChatCompletion("D");
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.counts.member_size("completed") == 4, "diamond completed");
  Expect(ContentOf(result.results[3]) == "D", "diamond sink");
  const long long a_end = result.results[0].member_size("finished_ms");
  const long long b_start = result.results[1].member_size("started_ms");
  const long long c_start = result.results[2].member_size("started_ms");
  const long long d_start = result.results[3].member_size("started_ms");
  const long long b_end = result.results[1].member_size("finished_ms");
  const long long c_end = result.results[2].member_size("finished_ms");
  Expect(a_end <= b_start && a_end <= c_start, "diamond order a first");
  Expect(b_end <= d_start && c_end <= d_start, "diamond order d last");
}

void TestReferenceNoRescan() {
  Plan plan;
  plan.max_concurrency = 2;
  Task a = MakeTask("a", "prompt-a");
  Task b = MakeTask("b", "got {{a}}");
  b.depends_on = {"a"};
  plan.tasks = {a, b};
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last == "prompt-a") {
      return ChatCompletion("hello {{x}}");
    }
    return ChatCompletion("seen:" + last);
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(ContentOf(result.results[1]) == "seen:got hello {{x}}",
         "replacement text is never rescanned");
}

void TestFieldReference() {
  Plan plan;
  plan.max_concurrency = 2;
  Task a = MakeTask("a", "prompt-a");
  Task b = MakeTask("b", "name is {{a.name}}");
  b.depends_on = {"a"};
  Task c = MakeTask("c", "missing {{a.nope}}");
  c.depends_on = {"a"};
  plan.tasks = {a, b, c};
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last == "prompt-a") {
      return ChatCompletion("{\"name\":\"alice\",\"age\":\"30\"}");
    }
    return ChatCompletion("out:" + last);
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.results[0].member_str("status") == "completed",
         "field ref producer done");
  Expect(ContentOf(result.results[1]) == "out:name is alice",
         "field reference substituted");
  Expect(result.results[2].member_str("status") == "failed",
         "missing field fails the task");
  Expect(result.results[2].find("error")->member_str("code") == "bad_reference",
         "missing field code");
}

void TestFailureSkipsDependant() {
  Plan plan;
  plan.max_concurrency = 3;
  Task fail = MakeTask("fail", "prompt-fail");
  Task child = MakeTask("child", "use {{fail}}");
  child.depends_on = {"fail"};
  Task sibling = MakeTask("sibling", "prompt-sibling");
  plan.tasks = {fail, child, sibling};
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last == "prompt-fail") {
      return ChatError("queue_full", "queue is full");
    }
    return ChatCompletion("ok:" + last);
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.results[0].member_str("status") == "failed", "failer failed");
  Expect(result.results[1].member_str("status") == "skipped",
         "dependant skipped");
  Expect(result.results[1].find("error")->member_str("code") ==
             "dependency_failed",
         "skipped code");
  Expect(result.results[2].member_str("status") == "completed",
         "sibling completes");
  Expect(result.counts.member_size("failed") == 1, "one failed");
  Expect(result.counts.member_size("skipped") == 1, "one skipped");
  Expect(result.counts.member_size("completed") == 1, "one completed");
}

void TestCriticalPathOrder() {
  Plan plan;
  plan.max_concurrency = 1;
  Task small = MakeTask("small", "id-small", 10);
  Task big = MakeTask("big", "id-big", 100);
  Task big_child = MakeTask("big_child", "use {{big}}", 10);
  big_child.depends_on = {"big"};
  plan.tasks = {small, big, big_child};
  std::vector<std::string> started;
  std::mutex started_mutex;
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    {
      const std::lock_guard<std::mutex> lock(started_mutex);
      started.push_back(last);
    }
    if (last == "use content-big") {
      return ChatCompletion("child-done");
    }
    if (last == "id-big") {
      return ChatCompletion("content-big");
    }
    return ChatCompletion("content-small");
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.counts.member_size("completed") == 3, "critical path done");
  Expect(started.size() == 3, "three starts");
  Expect(started[0] == "id-big", "longest chain first: " + started[0]);
}

void TestMaxParallel() {
  Plan plan;
  plan.max_concurrency = 3;
  for (int i = 0; i < 3; ++i) {
    plan.tasks.push_back(
        MakeTask("t" + std::to_string(i), "prompt-" + std::to_string(i), 10));
  }
  ChatFn chat = [&](const Value&, const orch::DeltaFn&,
                    const std::function<bool()>& cancelled) {
    for (int i = 0; i < 10; ++i) {
      if (cancelled && cancelled()) {
        return ChatError("cancelled");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return ChatCompletion("done");
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.counts.member_size("completed") == 3, "parallel done");
  Expect(result.usage.find("orchestration")->member_size("max_parallel") == 3,
         "max_parallel is 3");
}

void TestDeadline() {
  Plan plan;
  plan.max_concurrency = 2;
  plan.deadline = std::chrono::milliseconds(80);
  for (int i = 0; i < 3; ++i) {
    plan.tasks.push_back(
        MakeTask("t" + std::to_string(i), "prompt-" + std::to_string(i), 10));
  }
  ChatFn chat = [&](const Value&, const orch::DeltaFn&,
                    const std::function<bool()>& cancelled) {
    for (int i = 0; i < 40; ++i) {
      if (cancelled && cancelled()) {
        return ChatError("deadline_exceeded", "deadline exceeded");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return ChatCompletion("done");
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.counts.member_size("completed") == 0, "deadline: none done");
  Expect(result.counts.member_size("cancelled") ==
             result.counts.member_size("total"),
         "deadline: all cancelled");
}

void TestCancelMidRun() {
  Plan plan;
  plan.max_concurrency = 1;
  for (int i = 0; i < 3; ++i) {
    plan.tasks.push_back(
        MakeTask("t" + std::to_string(i), "prompt-" + std::to_string(i), 10));
  }
  std::atomic<int> finished{0};
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    finished.fetch_add(1);
    return ChatCompletion("done:" + last);
  };
  auto cancelled = [&] { return finished.load() > 0; };
  Result result = orch::Run(plan, chat, nullptr, cancelled);
  Expect(result.results[0].member_str("status") == "completed",
         "first completes");
  Expect(result.results[1].member_str("status") == "cancelled",
         "second cancelled");
  Expect(result.results[2].member_str("status") == "cancelled",
         "third cancelled");
}

void TestDeadlineSingleRunningTask() {
  // Deadline passes while one task runs and none is waiting: the running
  // generation must observe cancellation and Run must return within 1 s.
  Plan plan;
  plan.max_concurrency = 2;
  plan.deadline = std::chrono::milliseconds(100);
  plan.tasks.push_back(MakeTask("solo", "prompt-solo", 10));
  std::atomic<bool> saw_cancel{false};
  ChatFn chat = [&](const Value&, const orch::DeltaFn&,
                    const std::function<bool()>& cancelled) {
    for (int i = 0; i < 600; ++i) {
      if (cancelled && cancelled()) {
        saw_cancel.store(true);
        return ChatError("deadline_exceeded", "deadline exceeded");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return ChatCompletion("too-late");
  };
  const auto start = std::chrono::steady_clock::now();
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  const auto wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  Expect(wall_ms < 1000, "deadline with one running task returns within 1 s");
  Expect(saw_cancel.load(), "running task observed the deadline");
  Expect(result.results[0].member_str("status") == "cancelled",
         "solo task cancelled");
  Expect(result.results[0].find("error")->member_str("code") ==
             "deadline_exceeded",
         "solo cancel code");
  Expect(result.counts.member_size("cancelled") == 1, "one cancelled");
}

void TestCancelSingleRunningTask() {
  // Models a disconnect: external cancellation arrives while one task runs
  // and none is waiting. Run must return within 1 s.
  Plan plan;
  plan.max_concurrency = 2;
  plan.tasks.push_back(MakeTask("solo", "prompt-solo", 10));
  std::atomic<bool> started{false};
  std::atomic<bool> stop{false};
  ChatFn chat = [&](const Value&, const orch::DeltaFn&,
                    const std::function<bool()>& cancelled) {
    started.store(true);
    for (int i = 0; i < 600; ++i) {
      if (cancelled && cancelled()) {
        return ChatError("cancelled", "request cancelled");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return ChatCompletion("too-late");
  };
  std::thread stopper([&] {
    for (int i = 0; i < 200 && !started.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    stop.store(true);
  });
  auto cancelled = [&] { return stop.load(); };
  const auto start = std::chrono::steady_clock::now();
  Result result = orch::Run(plan, chat, nullptr, cancelled);
  const auto wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  stopper.join();
  Expect(wall_ms < 1000, "cancel with one running task returns within 1 s");
  Expect(result.results[0].member_str("status") == "cancelled",
         "solo task cancelled");
  Expect(result.counts.member_size("cancelled") == 1, "one cancelled");
}

void TestExceptionInChatFn() {
  Plan plan;
  plan.max_concurrency = 2;
  plan.tasks.push_back(MakeTask("bad", "prompt-bad"));
  plan.tasks.push_back(MakeTask("good", "prompt-good"));
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) -> Value {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last == "prompt-bad") {
      throw std::runtime_error("boom");
    }
    return ChatCompletion("fine");
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.results[0].member_str("status") == "failed",
         "exception fails only that task");
  Expect(result.results[0].find("error")->member_str("code") ==
             "generation_failed",
         "exception code");
  Expect(result.results[1].member_str("status") == "completed",
         "sibling still completes");
}

void TestBestOfChoosesSecond() {
  Plan plan;
  plan.max_concurrency = 2;
  Task task = MakeTask("b", "write a word", 10);
  task.best_of = 2;
  plan.tasks = {task};
  std::vector<std::size_t> seeds;
  std::mutex seeds_mutex;
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last.find("Candidate 1:") != std::string::npos) {
      return ChatCompletion("2", 2, 1, 0);
    }
    std::size_t seed = body.member_size("seed");
    {
      const std::lock_guard<std::mutex> lock(seeds_mutex);
      seeds.push_back(seed);
    }
    if (seed == 0) {
      return ChatCompletion("alpha", 10, 5, 1);
    }
    return ChatCompletion("beta", 10, 7, 1);
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(result.results[0].member_str("status") == "completed",
         "best_of completes");
  Expect(ContentOf(result.results[0]) == "beta", "judge reply 2 wins");
  const Value* best = result.results[0].find("best_of");
  Expect(best != nullptr && best->is_object(), "best_of carried");
  Expect(best->member_size("n") == 2, "best_of n");
  Expect(best->member_size("chosen") == 2, "best_of chosen");
  // The judge call returns before a seed is recorded.
  Expect(seeds.size() == 2 && std::ranges::count(seeds, std::size_t{0}) == 1 &&
             std::ranges::count(seeds, std::size_t{1}) == 1,
         "two candidates with seeds 0 and 1");
  Expect(result.usage.member_size("completion_tokens") == 5 + 7 + 1,
         "budget math includes candidates and judge");
}

void TestJudgeDoesNotThink() {
  // The judge names a number. A thinking wish, a budget, a schema or a stop
  // string of the task would leave it no answer, and candidate 1 would win.
  Plan plan;
  Task task = MakeTask("b", "write a word", 10);
  task.best_of = 2;
  task.body["reasoning_effort"] = "high";
  task.body["thinking"]["type"] = "enabled";
  task.body["reasoning_budget_tokens"] = 500;
  task.body["thinking_budget_tokens"] = 500;
  task.body["chat_template_kwargs"]["enable_thinking"] = true;
  task.body["chat_template_kwargs"]["preserve_thinking"] = true;
  task.body["response_format"]["type"] = "json_object";
  task.body["stop"] = "\n";
  task.body["top_p"] = 0.5;
  plan.tasks = {task};
  std::vector<std::pair<std::string, bool>> pieces;
  const auto emit = [&](const Event& event) {
    if (event.kind == Event::kTaskDelta ||
        event.kind == Event::kTaskReasoningDelta)
      pieces.emplace_back(event.data.member_str("delta"),
                          event.kind == Event::kTaskReasoningDelta);
  };
  Value judge;
  std::mutex judge_mutex;
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const std::string last =
        body.find("messages")->items().back().member_str("content");
    if (last.find("Candidate 1:") != std::string::npos) {
      const std::lock_guard<std::mutex> lock(judge_mutex);
      judge = body;
      return ChatCompletion("2");
    }
    Expect(body.member_str("reasoning_effort") == "high" &&
               body.contains("response_format") && body.contains("stop"),
           "a candidate keeps what the task asks for");
    return ChatCompletion("word " + std::to_string(body.member_size("seed")),
                          10, 5, 2, 0,
                          "why " + std::to_string(body.member_size("seed")));
  };
  const Result result = orch::Run(plan, chat, emit, nullptr);
  Expect(ContentOf(result.results[0]) == "word 1" &&
             result.results[0].member_str("reasoning_content") == "why 1",
         "the judge picks candidate 2");
  Expect(judge.member_str("reasoning_effort") == "none", "thinking is off");
  for (const char* field :
       {"thinking", "reasoning_budget_tokens", "thinking_budget_tokens",
        "response_format", "stop"})
    Expect(!judge.contains(field),
           std::string("the judge runs without ") + field);
  Expect(judge.find("chat_template_kwargs")->dump() ==
             R"({"preserve_thinking":true})",
         "only the rendering of earlier turns stays");
  Expect(judge.member_size("max_tokens") == orch::kJudgeMaxTokens &&
             judge.find("temperature")->as_double() == 0.0 &&
             judge.find("top_p")->as_double() == 0.5,
         "the judge's own limits, the rest as the task sent it");
  const std::vector<std::pair<std::string, bool>> expected = {
      {"why 1", true}, {"word 1", false}};
  Expect(pieces == expected,
         "a stream gets the winner's thought, then its text");
}

// A model that always thinks gets room for its thought in front of the number,
// at its weakest level; every other judge runs without a thought.
void TestJudgeOfAModelThatAlwaysThinks() {
  using superroc::MakerModel;
  const auto of = [](MakerModel model) {
    return orch::JudgeOf(&superroc::MakerProfileOf(model));
  };
  for (const MakerModel model :
       {MakerModel::kQwen4, MakerModel::kGemma4, MakerModel::kNeverThinks,
        MakerModel::kUnspecified})
    Expect(of(model).max_tokens == orch::kJudgeMaxTokens &&
               of(model).thought == 0 && of(model).effort.empty(),
           "a judge without a thought");
  Expect(orch::JudgeOf(nullptr).max_tokens == orch::kJudgeMaxTokens,
         "so has a model without a row");
  Expect(of(MakerModel::kGlimmer15).effort == "low" &&
             of(MakerModel::kNemoChonk).effort == "low" &&
             of(MakerModel::kInkling2).effort == "minimal" &&
             of(MakerModel::kFlint).effort.empty(),
         "the weakest level, where the model has levels");
  for (const MakerModel model : {MakerModel::kGlimmer15, MakerModel::kFlint}) {
    Plan plan;
    plan.judge = of(model);
    auto task = MakeTask("pick", "choose");
    task.best_of = 2;
    plan.tasks = {task};
    Value judge;
    ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                      const std::function<bool()>&) {
      if (body.member_size("max_tokens") != orch::kThinkingJudgeMaxTokens)
        return ChatCompletion("one of two");
      judge = body;
      return ChatCompletion("2");
    };
    const auto result = orch::Run(plan, chat, nullptr, nullptr);
    Expect(result.results[0].find("best_of")->find("judged")->as_bool(),
           "the judge has its say");
    Expect(judge.member_size("reasoning_budget_tokens") ==
                   orch::kThinkingJudgeThought &&
               judge.member_str("reasoning_effort") == plan.judge.effort,
           "a limit for its thought, and never off");
  }
  std::vector<std::size_t> limits{400};
  const std::vector<int> runs{2};
  Expect(!orch::ShareTokenBudget(1000, 400, runs, &limits,
                                 orch::kThinkingJudgeMaxTokens) &&
             orch::ShareTokenBudget(1000, 400, runs, &limits),
         "its tokens count");
}

// A backend can finish its last token after its last cancellation poll.
void TestJudgeLateVerdict() {
  for (const bool disconnect : {false, true}) {
    Plan plan;
    plan.max_concurrency = 1;
    if (!disconnect)
      plan.deadline = std::chrono::milliseconds(100);
    auto task = MakeTask("pick", "choose");
    task.best_of = 2;
    plan.tasks = {task};
    std::atomic<bool> gone{false};
    ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                      const std::function<bool()>& cancelled) {
      if (body.member_size("max_tokens") != orch::kJudgeMaxTokens)
        return ChatCompletion(body.member_size("seed") ? "second" : "first");
      if (disconnect)
        gone = true;
      else
        for (int i = 0; i < 2000 && !cancelled(); ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
      return ChatCompletion("2");
    };
    std::string emitted;
    const auto result = orch::Run(
        plan, chat,
        [&](const Event& event) {
          if (event.kind == Event::kTaskDelta)
            emitted += event.data.member_str("delta");
        },
        [&] { return gone.load(); });
    const auto& reply = result.results[0];
    if (disconnect) {
      Expect(reply.member_str("status") == "cancelled" &&
                 reply.find("error")->member_str("code") == "cancelled" &&
                 !reply.contains("best_of") && emitted.empty(),
             "A late verdict cannot publish content after disconnect");
    } else {
      Expect(reply.member_str("status") == "completed" &&
                 ContentOf(reply) == "first" && emitted == "first" &&
                 !reply.find("best_of")->find("judged")->as_bool(),
             "A late verdict must leave the first candidate unjudged");
      Expect(result.usage.member_size("completion_tokens") == 15,
             "Usage includes all three completed calls");
    }
  }
}

void TestBestOfGarbageJudge() {
  Plan plan;
  plan.max_concurrency = 1;
  Task task = MakeTask("b", "write a word", 10);
  task.best_of = 3;
  plan.tasks = {task};
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last.find("Candidate 1:") != std::string::npos) {
      return ChatCompletion("no number here");
    }
    std::size_t seed = body.member_size("seed");
    return ChatCompletion("cand" + std::to_string(seed));
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  Expect(ContentOf(result.results[0]) == "cand0", "garbage judge picks 1");
  Expect(result.results[0].find("best_of")->member_size("chosen") == 1,
         "chosen is 1");
}

void TestBudgetMath() {
  Plan plan;
  plan.max_concurrency = 2;
  Task a = MakeTask("a", "prompt-a", 10);
  a.best_of = 2;
  Task b = MakeTask("b", "prompt-b", 5);
  plan.tasks = {a, b};
  ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                    const std::function<bool()>&) {
    const Value* messages = body.find("messages");
    std::string last;
    if (messages != nullptr && messages->is_array() && !messages->empty()) {
      last = messages->items().back().member_str("content");
    }
    if (last.find("Candidate 1:") != std::string::npos) {
      return ChatCompletion("1", 1, 1, 0);
    }
    return ChatCompletion("x", 4, 6, 3, 2);
  };
  Result result = orch::Run(plan, chat, nullptr, nullptr);
  // a: 2 candidates (4 prompt, 6 completion each) + judge (1,1);
  // b: single (4 prompt, 6 completion). Cached: a 3+3, judge 0, b 3.
  Expect(result.usage.member_size("prompt_tokens") == 4 + 4 + 1 + 4,
         "prompt sum");
  Expect(result.usage.member_size("completion_tokens") == 6 + 6 + 1 + 6,
         "completion sum");
  Expect(orch::ThinkingTokens(result.usage) == 2 + 2 + 0 + 2, "thinking sum");
  Expect(orch::ThinkingTokens(*result.results[0].find("usage")) == 2 + 2,
         "thinking tokens of one task, its candidates included");
  Expect(result.usage.member_size("total_tokens") ==
             result.usage.member_size("prompt_tokens") +
                 result.usage.member_size("completion_tokens"),
         "total sum");
  Expect(
      result.usage.find("orchestration")->member_size("cached_prompt_tokens") ==
          3 + 3 + 0 + 3,
      "cached sum");
  Expect(result.usage.find("orchestration")->member_size("max_parallel") >= 1,
         "max_parallel present");
}

using Backend = superroc::server::TextGenerationBackend;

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
              std::size_t max_tokens, const superroc::sampling::SamplingConfig&,
              const CancellationCheck& is_cancelled,
              const TokenCallback& on_token) override {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      max_tokens_seen_.push_back(max_tokens);
      std::string shown;
      for (const auto& message : request.messages)
        shown += "[" + message.content + "]";
      for (const auto& tool : request.tools)
        shown += "<" + tool.name + ">";
      prompts_.push_back(std::move(shown));
    }
    if (is_cancelled && is_cancelled()) {
      Result result;
      result.cancelled = true;
      return result;
    }
    const std::string last =
        request.messages.empty() ? "" : request.messages.back().content;
    if (before_reply_)
      before_reply_(last);
    if (last.find("ONLY_THINK") != std::string::npos) {
      Result result;
      result.text = "<think>All of it goes into the thought";
      result.prompt_tokens = 4;
      result.completion_tokens = max_tokens;
      result.finish_reason = FinishReason::kLength;
      if (on_token)
        (void)on_token(result.text);
      return result;
    }
    const auto fails = [&](const char* word) {
      return last.find(word) != std::string::npos;
    };
    if (fails("FAIL_QUEUE")) {
      throw superroc::server::TextGenerationError(
          superroc::server::TextGenerationErrorCode::kQueueFull,
          "queue is full");
    }
    if (fails("FAIL_LENGTH"))
      throw std::length_error("prompt is too long");
    if (fails("FAIL_ARGUMENT"))
      throw std::invalid_argument("prompt is not valid");
    if (fails("FAIL_OTHER"))
      throw std::runtime_error("internal detail");
    if (judge_reply_.has_value() &&
        last.find("Candidate 1:") != std::string::npos) {
      Result result;
      if (on_judge_)
        on_judge_(is_cancelled);
      if (is_cancelled && is_cancelled()) {
        result.cancelled = true;
        return result;
      }
      result.text = *judge_reply_;
      result.prompt_tokens = 3;
      result.completion_tokens = 1;
      result.finish_reason = FinishReason::kStop;
      if (on_token) {
        (void)on_token(result.text);
      }
      return result;
    }
    Result result;
    const std::string reply = thought_ + "answer:" + last;
    for (const auto& message : request.messages) {
      result.prompt_tokens += message.content.size();
    }
    result.cached_prompt_tokens = 1;
    result.finish_reason = FinishReason::kStop;
    // The reply is written in pieces of three bytes, and a cancellation is
    // seen between two of them, as the scheduler sees it.
    for (std::size_t at = 0; at < reply.size(); at += 3) {
      if (piece_delay_.count() > 0)
        std::this_thread::sleep_for(piece_delay_);
      if (is_cancelled && is_cancelled()) {
        result.cancelled = true;
        return result;
      }
      const std::string piece = reply.substr(at, 3);
      result.text += piece;
      result.completion_tokens += piece.size();
      if (on_token && !on_token(piece)) {
        result.cancelled = true;
        return result;
      }
      ++pieces_;
      if (fails("FAIL_LATER") && at >= 12) {
        throw superroc::server::TextGenerationError(
            superroc::server::TextGenerationErrorCode::kDeviceLost,
            superroc::server::kDeviceLostMessage);
      }
    }
    return result;
  }
  SamplingDefaults defaults;
  std::optional<std::string> judge_reply_;
  // Runs before each reply, with the last message; it may wait.
  std::function<void(const std::string&)> before_reply_;
  // Runs when a judge starts; it may wait or throw.
  std::function<void(const CancellationCheck&)> on_judge_;
  std::string thought_;
  std::chrono::milliseconds piece_delay_{0};
  std::atomic<int> pieces_{0};
  std::vector<std::size_t> max_tokens_seen() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return max_tokens_seen_;
  }
  // The messages and tools of each generation, as "[one][two]<tool>".
  std::vector<std::string> prompts() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return prompts_;
  }

private:
  std::mutex mutex_;
  std::vector<std::size_t> max_tokens_seen_;
  std::vector<std::string> prompts_;
};

superroc::server::SubagentOptions EnabledOptions() {
  superroc::server::SubagentOptions options;
  options.enabled = true;
  options.max_tasks = 8;
  options.max_concurrency = 4;
  options.max_completion_tokens_per_task = 100;
  options.max_total_completion_tokens = 1000;
  options.max_task_prompt_bytes = 65536;
  options.max_shared_messages = 256;
  options.timeout = std::chrono::seconds(600);
  options.max_best_of = 4;
  return options;
}

superroc::server::HttpRequest MakeRequest(std::string body) {
  superroc::server::HttpRequest request;
  request.method = "POST";
  request.path = "/v1/orchestrations";
  request.body = std::move(body);
  request.client_id = "test-client";
  request.request_id = "req-test";
  return request;
}

Value ParseBody(const superroc::server::HttpResponse& response) {
  return superroc::json::parse(response.body);
}

std::string ErrorCode(const superroc::server::HttpResponse& response) {
  const auto body = ParseBody(response);
  const auto* error = body.find("error");
  return error == nullptr ? "" : error->member_str("code");
}

void TestHttpCycle() {
  FakeBackend backend;
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","tasks":[)"
                  R"({"id":"a","prompt":"x","depends_on":["b"]},)"
                  R"({"id":"b","prompt":"y","depends_on":["a"]}]})"),
      backend, EnabledOptions());
  Expect(response.status == 400, "cycle is 400");
  Expect(ErrorCode(response) == "dependency_cycle", "cycle code");
}

void TestHttpUnknownDependency() {
  FakeBackend backend;
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","tasks":[)"
                  R"({"id":"a","prompt":"x","depends_on":["ghost"]}]})"),
      backend, EnabledOptions());
  Expect(response.status == 400, "unknown dep is 400");
  Expect(ErrorCode(response) == "unknown_dependency", "unknown dep code");
}

void TestHttpBadReference() {
  FakeBackend backend;
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","tasks":[)"
                  R"({"id":"a","prompt":"x"},)"
                  R"({"id":"b","prompt":"use {{ghost}}"}]})"),
      backend, EnabledOptions());
  Expect(response.status == 400, "bad reference is 400");
  Expect(ErrorCode(response) == "bad_reference", "bad reference code");
  Expect(backend.prompts().empty(), "nothing ran");
}

// Naming a task is enough to wait for it, over several steps and in `final`.
void TestHttpNamingATaskWaitsForIt() {
  FakeBackend backend;
  const auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","tasks":[)"
                  R"({"id":"c","prompt":"C {{a}} {{b}}","depends_on":["b"]},)"
                  R"({"id":"b","prompt":"B {{a}} {{a}}"},)"
                  R"({"id":"a","prompt":"A"},{"id":"d","prompt":"D"}],)"
                  R"("final":{"prompt":"F {{a}} {{c}}"}})"),
      backend, EnabledOptions());
  Expect(response.status == 200, "the plan runs: " + response.body);
  const auto body = superroc::json::parse(response.body);
  const auto deps = [&](std::size_t i) {
    return body.find("results")->items().at(i).find("depends_on")->dump();
  };
  Expect(deps(0) == R"(["b","a"])", "named tasks join the listed ones");
  Expect(deps(1) == R"(["a"])", "a task is waited for once");
  Expect(deps(4) == R"(["c","d","a"])",
         "final waits for the open ends and for what it names");
  Expect(body.member_str("output") ==
             "answer:F answer:A answer:C answer:A answer:B answer:A answer:A",
         "every text is in its place: " + body.member_str("output"));
  const auto circle = HandleOrchestrations(
      MakeRequest(
          R"({"model":"test-model","tasks":[)"
          R"({"id":"a","prompt":"{{b}}"},{"id":"b","prompt":"{{a}}"}]})"),
      backend, EnabledOptions());
  Expect(ErrorCode(circle) == "dependency_cycle",
         "a circle of names is refused");
}

void TestHttpToolsRefused() {
  FakeBackend backend;
  auto response =
      HandleOrchestrations(MakeRequest(R"({"model":"test-model","tools":[],)"
                                       R"("tasks":[{"id":"a","prompt":"x"}]})"),
                           backend, EnabledOptions());
  Expect(response.status == 400, "top-level tools refused");
  Expect(ErrorCode(response) == "unsupported_field", "tools code");
  response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","tasks":[)"
                  R"({"id":"a","prompt":"x","tools":[]}]})"),
      backend, EnabledOptions());
  Expect(response.status == 400, "task tools refused");
  Expect(ErrorCode(response) == "unsupported_field", "task tools code");
}

void TestHttpTokenBudget() {
  FakeBackend backend;
  auto options = EnabledOptions();
  options.max_total_completion_tokens = 20;
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","max_tokens":15,)"
                  R"("tasks":[{"id":"a","prompt":"x"},)"
                  R"({"id":"b","prompt":"y"}]})"),
      backend, options);
  Expect(response.status == 400, "budget over cap is 400");
  Expect(ErrorCode(response) == "token_budget_exceeded", "budget code");
}

// Tasks without a limit share what the others leave of the request's total.
// Each of them used to count with the whole limit of one task, so a plan of
// five tasks was refused by the default limits.
void TestHttpTasksWithoutALimitShareTheTotal() {
  auto options = EnabledOptions();
  options.max_completion_tokens_per_task = 4096;
  options.max_total_completion_tokens = 16384;
  struct Case {
    const char* name;
    const char* fields;  // of the request
    std::vector<std::string> tasks;
    std::vector<std::size_t> limits;  // empty: refused
  };
  const std::string plain = R"("prompt":"x")";
  const Case cases[] = {
      {"four fit whole",
       "",
       {plain, plain, plain, plain},
       {4096, 4096, 4096, 4096}},
      {"five share",
       "",
       {plain, plain, plain, plain, plain},
       {3276, 3276, 3276, 3276, 3276}},
      {"a named limit stays",
       "",
       {R"("prompt":"x","max_tokens":4000)", plain, plain, plain, plain},
       {4000, 3096, 3096, 3096, 3096}},
      {"candidates and a judge",
       "",
       {R"("prompt":"x","best_of":4)", plain},
       {3270, 3270, 3270, 3270, 32, 3270}},
      {"the limit of the request is one of each task",
       R"("max_tokens":4096,)",
       {plain, plain, plain, plain, plain},
       {}},
      {"no room worth a reply",
       R"("max_total_completion_tokens":4500,)",
       {R"("prompt":"x","max_tokens":4000)", plain, plain},
       {}},
  };
  for (const Case& entry : cases) {
    FakeBackend backend;
    std::string tasks;
    for (std::size_t i = 0; i < entry.tasks.size(); ++i)
      tasks += (i ? "," : "") + std::string(R"({"id":"t)") + std::to_string(i) +
               "\"," + entry.tasks[i] + "}";
    const auto response = HandleOrchestrations(
        MakeRequest(R"({"model":"test-model",)" + std::string(entry.fields) +
                    R"("max_concurrency":1,"tasks":[)" + tasks + "]}"),
        backend, options);
    const std::string name(entry.name);
    if (entry.limits.empty()) {
      Expect(response.status == 400 &&
                 ErrorCode(response) == "token_budget_exceeded",
             name + ": refused: " + response.body);
      Expect(response.body.find("max_tokens") != std::string::npos,
             name + ": the message says what to change");
      Expect(backend.max_tokens_seen().empty(), name + ": nothing ran");
      continue;
    }
    Expect(response.status == 200, name + ": " + response.body);
    auto seen = backend.max_tokens_seen();
    auto want = entry.limits;
    std::ranges::sort(seen);
    std::ranges::sort(want);
    Expect(seen == want, name + ": limits of the runs");
  }
  // A default of the server above the limit of one task is not the client's
  // fault.
  FakeBackend backend;
  backend.defaults.max_tokens = 50000;
  const auto response = HandleOrchestrations(
      MakeRequest(
          R"({"model":"test-model","tasks":[{"id":"a","prompt":"x"}]})"),
      backend, options);
  Expect(response.status == 200 &&
             backend.max_tokens_seen() == std::vector<std::size_t>{4096},
         "a high server default is cut to the limit of one task: " +
             response.body);
}

// A task that carries somebody else's text (a template, a workflow file) says
// so, and its braces are text.
void TestHttpTaskTextWithBraces() {
  const std::string file = "on: ${{ github.ref }} {{a}} {{ user.name }}";
  const std::string plan =
      R"({"model":"test-model","max_concurrency":1,"tasks":[)"
      R"({"id":"a","prompt":"x"},{"id":"b","depends_on":["a"],"prompt":")" +
      file + "\"";
  {
    FakeBackend backend;
    const auto response = HandleOrchestrations(MakeRequest(plan + "}]}"),
                                               backend, EnabledOptions());
    Expect(response.status == 400 && ErrorCode(response) == "bad_reference",
           "braces are a reference unless the task says otherwise");
    Expect(response.body.find("\\\"references\\\": false") != std::string::npos,
           "the message names the way out: " + response.body);
  }
  {
    FakeBackend backend;
    const auto response =
        HandleOrchestrations(MakeRequest(plan + R"(,"references":false}]})"),
                             backend, EnabledOptions());
    Expect(response.status == 200, "text with braces runs: " + response.body);
    Expect(backend.prompts() ==
               std::vector<std::string>({"[x]", "[" + file + "]"}),
           "the text reaches the model as it is, after the task it waits for");
  }
  {
    FakeBackend backend;
    const auto response =
        HandleOrchestrations(MakeRequest(plan + R"(,"references":"no"}]})"),
                             backend, EnabledOptions());
    Expect(response.status == 400 && ErrorCode(response) == "invalid_tasks",
           "references is true or false");
  }
}

void TestHttpBestOfValidation() {
  FakeBackend backend;
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","tasks":[)"
                  R"({"id":"a","prompt":"x","best_of":5}]})"),
      backend, EnabledOptions());
  Expect(response.status == 400, "best_of 5 refused");
}

void TestHttpFinalOutput() {
  FakeBackend backend;
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model",)"
                  R"("tasks":[{"id":"a","prompt":"hello"}],)"
                  R"("final":{"prompt":"wrap {{a}}"}})"),
      backend, EnabledOptions());
  Expect(response.status == 200, "final runs: " + response.body);
  const auto body = ParseBody(response);
  Expect(body.member_str("status") == "completed", "orch completed");
  Expect(!body.find("output")->is_null(), "output present");
  const std::string output = body.find("output")->str();
  Expect(output.find("answer:wrap answer:hello") != std::string::npos,
         "final sees task content: " + output);
}

void TestHttpSingleSinkOutput() {
  FakeBackend backend;
  auto response =
      HandleOrchestrations(MakeRequest(R"({"model":"test-model","tasks":[)"
                                       R"({"id":"a","prompt":"solo"}]})"),
                           backend, EnabledOptions());
  Expect(response.status == 200, "single sink runs");
  const auto body = ParseBody(response);
  Expect(body.find("output")->str() == "answer:solo", "sink output");
}

void TestHttpMultiSinkNullOutput() {
  FakeBackend backend;
  auto response =
      HandleOrchestrations(MakeRequest(R"({"model":"test-model","tasks":[)"
                                       R"({"id":"a","prompt":"one"},)"
                                       R"({"id":"b","prompt":"two"}]})"),
                           backend, EnabledOptions());
  Expect(response.status == 200, "multi sink runs");
  const auto body = ParseBody(response);
  Expect(body.find("output")->is_null(), "multi sink output is null");
}

void TestHttpBestOfJudge() {
  FakeBackend backend;
  backend.judge_reply_ = "2";
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","tasks":[)"
                  R"({"id":"a","prompt":"pick","best_of":2}]})"),
      backend, EnabledOptions());
  Expect(response.status == 200, "best_of runs: " + response.body);
  const auto body = ParseBody(response);
  const auto* results = body.find("results");
  Expect(results != nullptr && results->size() == 1, "one result");
  const auto& result = results->items().front();
  Expect(result.member_str("content") == "answer:pick", "judge path completes");
  Expect(result.find("best_of")->member_size("chosen") == 2, "chosen is 2");
}

void TestHttpStreamingEvents() {
  FakeBackend backend;
  auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","stream":true,)"
                  R"("tasks":[{"id":"a","prompt":"hi"},)"
                  R"({"id":"b","prompt":"yo {{a}}","depends_on":["a"]}]})"),
      backend, EnabledOptions());
  Expect(response.status == 200, "stream starts");
  Expect(response.streaming_body.operator bool(), "has streaming body");
  std::vector<std::string> events;
  std::vector<std::string> payloads;
  response.streaming_body([&](std::string_view piece) {
    std::string chunk(piece);
    std::size_t pos = 0;
    while (pos < chunk.size()) {
      const std::size_t event_at = chunk.find("event: ", pos);
      const std::size_t data_at = chunk.find("data: ", pos);
      if (data_at == std::string::npos) {
        break;
      }
      std::size_t end = chunk.find("\n\n", data_at);
      std::string payload = chunk.substr(
          data_at + 6,
          end == std::string::npos ? std::string::npos : end - (data_at + 6));
      payloads.push_back(payload);
      if (event_at != std::string::npos && event_at < data_at) {
        std::size_t event_end = chunk.find('\n', event_at);
        events.push_back(
            chunk.substr(event_at + 7, event_end - (event_at + 7)));
      } else if (payload == "[DONE]") {
        events.push_back("[DONE]");
      }
      pos = end == std::string::npos ? chunk.size() : end + 2;
    }
    return true;
  });
  Expect(!events.empty() && events.front() == "orchestration.created",
         "first is created");
  Expect(events.back() == "[DONE]", "last is DONE");
  Expect(events[events.size() - 2] == "orchestration.completed",
         "second last is completed");
  std::size_t expected_sequence = 0;
  for (const auto& payload : payloads) {
    if (payload == "[DONE]") {
      continue;
    }
    Value data = superroc::json::parse(payload);
    Expect(data.member_size("sequence") == expected_sequence,
           "sequence numbers increment");
    Expect(!data.member_str("id").empty(), "every data has id");
    ++expected_sequence;
  }
  bool saw_started = false;
  bool saw_delta = false;
  bool saw_completed = false;
  for (const auto& name : events) {
    saw_started = saw_started || name == "task.started";
    saw_delta = saw_delta || name == "task.delta";
    saw_completed = saw_completed || name == "task.completed";
  }
  Expect(saw_started && saw_delta && saw_completed, "task lifecycle events");
}

// Every event of a stream, as (name, data).
std::vector<std::pair<std::string, Value>> EventsOf(
    const superroc::server::HttpResponse& response,
    const std::function<void(const std::string&, const Value&)>& on_event =
        {}) {
  std::vector<std::pair<std::string, Value>> events;
  response.streaming_body([&](std::string_view chunk) {
    constexpr std::string_view kEvent = "event: ";
    constexpr std::string_view kData = "\ndata: ";
    if (!chunk.starts_with(kEvent))
      return true;
    const std::size_t at = chunk.find(kData);
    std::string name(chunk.substr(kEvent.size(), at - kEvent.size()));
    Value data = superroc::json::parse(chunk.substr(at + kData.size()));
    if (on_event)
      on_event(name, data);
    events.emplace_back(std::move(name), std::move(data));
    return true;
  });
  return events;
}

// The end of a task is told when it ends: while others still write, and before
// anything that is made from its result.
void TestHttpResultsComeAsTheyAreThere() {
  FakeBackend backend;
  std::mutex mutex;
  std::condition_variable told;
  bool first_is_out = false;
  bool in_time = true;
  backend.before_reply_ = [&](const std::string& last) {
    if (last != "slow")
      return;
    // This task writes only when the client holds the result of the other.
    std::unique_lock<std::mutex> lock(mutex);
    in_time = told.wait_for(lock, std::chrono::seconds(20),
                            [&] { return first_is_out; });
  };
  const auto response = HandleOrchestrations(
      MakeRequest(R"({"model":"test-model","stream":true,"tasks":[)"
                  R"({"id":"slow","prompt":"slow"},)"
                  R"({"id":"quick","prompt":"quick"},)"
                  R"({"id":"bad","prompt":"FAIL_QUEUE"},)"
                  R"({"id":"after bad","prompt":"x {{bad}}"}],)"
                  R"("final":{"prompt":"both {{slow}} {{quick}}",)"
                  R"("depends_on":["slow","quick"]}})"),
      backend, EnabledOptions());
  Expect(response.status == 200, "runs: " + response.body);
  const auto events =
      EventsOf(response, [&](const std::string& name, const Value& data) {
        if (name == "task.completed" && data.member_str("task") == "quick") {
          const std::lock_guard<std::mutex> lock(mutex);
          first_is_out = true;
          told.notify_all();
        }
      });
  Expect(in_time, "a finished task is told while another one still writes");
  const auto place = [&](const std::string& name, const std::string& task) {
    std::size_t found = events.size();
    for (std::size_t i = 0; i < events.size(); ++i) {
      if (events[i].first == name &&
          events[i].second.member_str("task") == task) {
        Expect(found == events.size(), name + " comes once for " + task);
        found = i;
      }
    }
    Expect(found < events.size(), name + " comes for " + task);
    return found;
  };
  const std::size_t final_starts = place("task.started", "final");
  Expect(place("task.completed", "quick") < place("task.completed", "slow") &&
             place("task.completed", "slow") < final_starts &&
             final_starts < place("task.completed", "final"),
         "a result is told before the task that waits for it starts");
  Expect(place("task.failed", "bad") < place("task.skipped", "after bad"),
         "a failure is told before what it skips");
  std::size_t first_output = events.size();
  while (first_output > 0 && events[first_output - 1].first != "output.delta")
    --first_output;
  Expect(first_output > final_starts, "the output follows the results");
  // Each event holds what the whole reply holds for the task.
  Expect(events.back().first == "orchestration.completed", "the reply is last");
  for (const auto& result : events.back().second.find("results")->items()) {
    const std::string status = result.member_str("status");
    const Value& data =
        events[place("task." + status, result.member_str("id"))].second;
    if (status == "completed")
      Expect(data.find("result")->dump() == result.dump() &&
                 data.find("error") == nullptr,
             "the event has the result: " + data.dump());
    else
      Expect(data.find("error")->dump() == result.find("error")->dump() &&
                 data.find("result") == nullptr,
             "the event has the error: " + data.dump());
  }
}

// A thought that uses up the limit leaves nothing to work with.
void TestHttpNoTextIsNoSuccess() {
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    const auto response = HandleOrchestrations(
        MakeRequest(std::string(R"({"model":"test-model","max_tokens":50,)") +
                    (stream ? R"("stream":true,)" : "") +
                    R"("tasks":[{"id":"a","prompt":"ONLY_THINK"},)"
                    R"({"id":"b","prompt":"fine"},)"
                    R"({"id":"c","prompt":"use {{a}}"}]})"),
        backend, EnabledOptions());
    Expect(response.status == 200, "runs: " + response.body);
    const Value body =
        stream
            ? EventsOf(
                  response,
                  [&](const std::string& name, const Value& data) {
                    if (name == "task.failed")
                      Expect(data.find("result")->member_str("finish_reason") ==
                                 "length",
                             "the event says what there is: " + data.dump());
                  })
                  .back()
                  .second
            : ParseBody(response);
    Expect(body.member_str("status") == "partial", "not a whole success");
    const auto& results = body.find("results")->items();
    const Value& a = results[0];
    Expect(a.member_str("status") == "failed" &&
               a.find("error")->member_str("code") == "no_text" &&
               a.find("error")->member_str("message").find(
                   "limit of 50 tokens") != std::string::npos,
           "the task says why it has no text: " + a.dump());
    Expect(a.member_str("content").empty() &&
               a.member_str("finish_reason") == "length" &&
               !a.member_str("reasoning_content").empty() &&
               a.find("usage")->member_size("completion_tokens") == 50,
           "and still what it holds: " + a.dump());
    Expect(results[1].member_str("status") == "completed", "others go on");
    Expect(results[2].member_str("status") == "skipped",
           "nobody works with an empty text");
    Expect(body.find("usage")->member_size("completion_tokens") >= 50 + 11,
           "its tokens count: " + body.dump());
  }
}

// References stand in what is written for a task. The shared messages keep
// their braces, for the task that waits for a result as for every other.
void TestHttpSharedTextKeepsItsBraces() {
  const std::string braces = "Dear {{a}}, {{a.text}} {{other}}";
  const auto plan = [&](const std::string& shared, const std::string& system) {
    return R"({"model":"test-model","messages":[)" + shared +
           R"(],"tasks":[{"id":"a","prompt":"one"},{"id":"b",)" + system +
           R"("prompt":"say {{a}}"}]})";
  };
  const std::string user = R"({"role":"user","content":")" + braces + R"("})";
  const std::string text = R"({"role":"system","content":")" + braces + R"("})";
  const std::string parts =
      R"({"role":"system","content":[{"type":"text","text":")" + braces +
      R"("}]})";
  const std::string own = R"("system":"be {{a}}",)";
  const struct {
    std::string body;
    std::string first;
    std::string second;
  } cases[] = {
      {plan(user, ""), "[" + braces + "][one]",
       "[" + braces + "][say answer:one]"},
      {plan(user, own), "[" + braces + "][one]",
       "[be answer:one][" + braces + "][say answer:one]"},
      {plan(text + "," + user, own), "[" + braces + "][" + braces + "][one]",
       "[" + braces + "\n\nbe answer:one][" + braces + "][say answer:one]"},
      {plan(parts, own), "[" + braces + "][one]",
       "[" + braces + "\n\nbe answer:one][say answer:one]"},
  };
  for (const auto& entry : cases) {
    FakeBackend backend;
    const auto response = HandleOrchestrations(MakeRequest(entry.body), backend,
                                               EnabledOptions());
    Expect(response.status == 200 &&
               ParseBody(response).member_str("status") == "completed",
           "runs: " + response.body);
    const auto prompts = backend.prompts();
    Expect(
        prompts == std::vector<std::string>{entry.first, entry.second},
        "the shared text stays: " + prompts.front() + " / " + prompts.back());
  }
}

void TestHttpDisconnectCancels() {
  FakeBackend backend;
  auto response =
      HandleOrchestrations(MakeRequest(R"({"model":"test-model","stream":true,)"
                                       R"("tasks":[{"id":"a","prompt":"one"},)"
                                       R"({"id":"b","prompt":"two"},)"
                                       R"({"id":"c","prompt":"three"}]})"),
                           backend, EnabledOptions());
  Expect(response.streaming_body.operator bool(), "streaming body");
  int calls = 0;
  response.streaming_body([&](std::string_view) {
    ++calls;
    return calls < 2;
  });
  Expect(calls == 2, "disconnect stops the stream");
}

void TestHttpBufferedVsStream() {
  const std::string tasks =
      R"("tasks":[{"id":"a","prompt":"alpha"},)"
      R"({"id":"b","prompt":"beta {{a}}","depends_on":["a"]}],)"
      R"("final":{"prompt":"wrap {{b}}"})";
  FakeBackend buffered_backend;
  buffered_backend.thought_ = "<think>why</think>";
  auto buffered = HandleOrchestrations(
      MakeRequest("{\"model\":\"test-model\"," + tasks + "}"), buffered_backend,
      EnabledOptions());
  Expect(buffered.status == 200, "buffered runs");
  const auto buffered_body = ParseBody(buffered);
  FakeBackend stream_backend;
  stream_backend.thought_ = "<think>why</think>";
  auto streamed = HandleOrchestrations(
      MakeRequest("{\"model\":\"test-model\",\"stream\":true," + tasks + "}"),
      stream_backend, EnabledOptions());
  Expect(streamed.streaming_body.operator bool(), "stream runs");
  Value completed;
  std::string thought_of_a;
  streamed.streaming_body([&](std::string_view piece) {
    std::string chunk(piece);
    std::size_t pos = 0;
    while (pos < chunk.size()) {
      const std::size_t data_at = chunk.find("data: ", pos);
      if (data_at == std::string::npos) {
        break;
      }
      std::size_t end = chunk.find("\n\n", data_at);
      std::string payload = chunk.substr(
          data_at + 6,
          end == std::string::npos ? std::string::npos : end - (data_at + 6));
      pos = end == std::string::npos ? chunk.size() : end + 2;
      if (payload == "[DONE]") {
        continue;
      }
      Value data = superroc::json::parse(payload);
      if (chunk.starts_with("event: task.reasoning_delta\n") &&
          data.member_str("task") == "a") {
        thought_of_a += data.member_str("delta");
      }
      // The completed reply is the orchestration.completed payload.
      // Detect it by the presence of the results array and status.
      if (data.contains("results") && data.contains("status")) {
        completed = data;
      }
    }
    return true;
  });
  Expect(completed.contains("results"), "stream yields final object");
  Expect(completed.member_str("status") == buffered_body.member_str("status"),
         "same status");
  Expect(
      completed.find("output")->dump() == buffered_body.find("output")->dump(),
      "same output");
  Expect(thought_of_a == "why", "the thought is streamed as it is written");
  const auto* stream_results = completed.find("results");
  const auto* buffered_results = buffered_body.find("results");
  Expect(stream_results->size() == buffered_results->size(), "same count");
  for (std::size_t i = 0; i < stream_results->size(); ++i) {
    Expect(stream_results->items()[i].member_str("content") ==
               buffered_results->items()[i].member_str("content"),
           "same content");
    Expect(
        stream_results->items()[i].member_str("reasoning_content") ==
                buffered_results->items()[i].member_str("reasoning_content") &&
            stream_results->items()[i].member_str("reasoning_content") == "why",
        "same thought");
    Expect(stream_results->items()[i].member_str("status") ==
               buffered_results->items()[i].member_str("status"),
           "same status");
  }
}

// The final object without what differs from run to run.
Value WithoutTimes(const Value& value) {
  if (value.is_array()) {
    Value out = Value::array();
    for (const auto& item : value.items())
      out.push_back(WithoutTimes(item));
    return out;
  }
  if (!value.is_object())
    return value;
  Value out = Value::object();
  for (const auto& [key, item] : value.members()) {
    if (key == "created" || key == "sequence" || key == "started_ms" ||
        key == "finished_ms" || key == "wall_ms" || key == "task_ms_sum" ||
        (key == "id" && item.is_string() && item.str().starts_with("orch-")))
      continue;
    out[key] = WithoutTimes(item);
  }
  return out;
}

struct Streamed {
  Value completed;
  // Pieces of content of each task, joined.
  std::unordered_map<std::string, std::string> text;
};

// Reads an orchestration stream to its end.
Streamed ReadStream(const superroc::server::HttpResponse& response) {
  Expect(response.streaming_body.operator bool(),
         "a stream comes back: " + response.body);
  Streamed out;
  response.streaming_body([&](std::string_view piece) {
    const std::string chunk(piece);
    const std::size_t data_at = chunk.find("data: ");
    if (data_at == std::string::npos || chunk.starts_with("data: [DONE]"))
      return true;
    const Value data = superroc::json::parse(
        chunk.substr(data_at + 6, chunk.find("\n\n", data_at) - data_at - 6));
    if (chunk.starts_with("event: task.delta\n"))
      out.text[data.member_str("task")] += data.member_str("delta");
    if (chunk.starts_with("event: orchestration.completed\n"))
      out.completed = data;
    return true;
  });
  Expect(out.completed.contains("results"), "the stream ends with the reply");
  return out;
}

// Runs one request both ways, each on a backend `prepare` set up, and returns
// the buffered reply after checking that the streamed one is the same.
Value RunBothWays(
    const std::string& fields, const std::string& what,
    const std::function<void(FakeBackend&, superroc::server::HttpRequest&)>&
        prepare = nullptr) {
  Value replies[2];
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.thought_ = "<think>why</think>";
    auto request = MakeRequest(
        std::string(R"({"model":"test-model","max_concurrency":1,)") +
        (stream ? R"("stream":true,)" : "") + fields + "}");
    if (prepare)
      prepare(backend, request);
    const auto response =
        HandleOrchestrations(request, backend, EnabledOptions());
    Expect(response.status == 200, what + ": runs: " + response.body);
    replies[stream ? 1 : 0] = WithoutTimes(
        stream ? ReadStream(response).completed : ParseBody(response));
  }
  Expect(replies[1].dump() == replies[0].dump(),
         what + ": streamed " + replies[1].dump() + " buffered " +
             replies[0].dump());
  return replies[0];
}

const Value& ResultOf(const Value& reply, std::size_t index) {
  return reply.find("results")->items().at(index);
}

std::string ResultCode(const Value& reply, std::size_t index) {
  const Value* error = ResultOf(reply, index).find("error");
  return error == nullptr ? "" : error->member_str("code");
}

constexpr const char* kChainOfTwo =
    R"("tasks":[{"id":"a","prompt":"a long answer is asked for here"},)"
    R"({"id":"b","prompt":"use {{a}}","depends_on":["a"]}])";

void TestHttpCancelAfterFirstText() {
  const Value reply = RunBothWays(
      kChainOfTwo, "cancelled after the first text",
      [](FakeBackend& backend, superroc::server::HttpRequest& request) {
        request.is_cancelled = [&backend] { return backend.pieces_ >= 9; };
      });
  Expect(reply.member_str("status") == "cancelled",
         "cut text is not a completed run: " + reply.dump());
  Expect(ResultCode(reply, 0) == "cancelled" &&
             !ResultOf(reply, 0).contains("content"),
         "the cut task says it was cancelled");
  Expect(ResultOf(reply, 1).member_str("status") != "completed",
         "nothing runs on cut text");
}

void TestHttpDeadlineAfterFirstText() {
  int pieces = 0;
  const Value reply = RunBothWays(
      std::string(R"("timeout_ms":80,)") + kChainOfTwo,
      "deadline after the first text",
      [&](FakeBackend& backend, superroc::server::HttpRequest& request) {
        backend.piece_delay_ = std::chrono::milliseconds(8);
        request.is_cancelled = [&backend, &pieces] {
          pieces = std::max(pieces, backend.pieces_.load());
          return false;
        };
      });
  Expect(pieces > 6, "text was written before the deadline");
  Expect(reply.member_str("status") == "cancelled",
         "cut text is not a completed run: " + reply.dump());
  Expect(ResultCode(reply, 0) == "deadline_exceeded",
         "the cut task names the deadline: " + ResultCode(reply, 0));
  Expect(ResultOf(reply, 0).find("error")->member_str("message") ==
             "deadline exceeded",
         "and does not say that the client cancelled");
  Expect(ResultOf(reply, 1).member_str("status") != "completed",
         "nothing runs on cut text");
}

void TestHttpSameFinalObject() {
  const struct {
    const char* prompt;
    const char* code;
    const char* type;
    const char* message;
  } failures[] = {
      {"FAIL_QUEUE", "queue_full", "server_error", "queue is full"},
      {"FAIL_LATER", "device_lost", "server_error",
       superroc::server::kDeviceLostMessage},
      {"FAIL_LENGTH", "context_length_exceeded", "invalid_request_error",
       "prompt is too long"},
      {"FAIL_ARGUMENT", "invalid_prompt", "invalid_request_error",
       "prompt is not valid"},
      {"FAIL_OTHER", "generation_failed", "server_error", "generation failed"},
  };
  for (const auto& failure : failures) {
    const Value reply = RunBothWays(
        std::string(R"("tasks":[{"id":"bad","prompt":")") + failure.prompt +
            R"( please"},{"id":"good","prompt":"fine"},)"
            R"({"id":"after","prompt":"on {{bad}}","depends_on":["bad"]}])",
        failure.prompt);
    Expect(reply.member_str("status") == "partial", "one task runs");
    const Value* error = ResultOf(reply, 0).find("error");
    Expect(error != nullptr && error->member_str("code") == failure.code &&
               error->member_str("type") == failure.type &&
               error->member_str("message") == failure.message,
           std::string(failure.prompt) + ": " + ResultOf(reply, 0).dump());
    Expect(ResultCode(reply, 2) == "dependency_failed", "its dependant skips");
  }
  const Value reply = RunBothWays(
      R"("messages":[{"role":"system","content":"S"}],"max_tokens":20,)"
      R"("tasks":[{"id":"a","prompt":"one","system":"T"},)"
      R"({"id":"b","best_of":2,"seed":7,"messages":[)"
      R"({"role":"user","content":[{"type":"text","text":"two {{a}}"}]}],)"
      R"("depends_on":["a"]},)"
      R"({"id":"c","prompt":"three","response_format":)"
      R"({"type":"json_object"}}],"final":{"prompt":"all {{b}} {{c}}"})",
      "a plan with every kind of task");
  Expect(reply.member_str("status") == "completed", reply.dump());
  Expect(ResultOf(reply, 0).member_str("content") == "answer:one" &&
             ResultOf(reply, 0).member_str("reasoning_content") == "why",
         "the thought is apart from the text");
}

constexpr const char* kJudgedThenUsed =
    R"("tasks":[{"id":"a","prompt":"pick","best_of":4},)"
    R"({"id":"b","prompt":"use {{a}}","depends_on":["a"]}])";

void ExpectNotJudged(const Value& reply, const std::string& what) {
  const Value& result = ResultOf(reply, 0);
  Expect(result.member_str("status") == "completed" &&
             result.member_str("content") == "answer:pick",
         what + ": the finished candidate is kept: " + result.dump());
  Expect(
      result.find("best_of")->dump() == R"({"n":4,"chosen":1,"judged":false})",
      what + ": and says that nobody judged it: " + result.dump());
}

void TestHttpJudgeSaysWhetherItJudged() {
  const struct {
    const char* reply;
    int chosen;  // 0: the text names no candidate
  } texts[] = {{"2", 2},
               {"Candidate 3.", 3},
               {"none of them", 0},
               {"10", 0},
               {"5", 0},
               {"", 0},
               {"Of 10 points 2 gets most", 2}};
  for (const auto& text : texts) {
    const Value reply =
        RunBothWays(kJudgedThenUsed, text.reply,
                    [&](FakeBackend& backend, superroc::server::HttpRequest&) {
                      backend.judge_reply_ = text.reply;
                    });
    if (text.chosen == 0) {
      ExpectNotJudged(reply, text.reply);
      continue;
    }
    Expect(ResultOf(reply, 0).find("best_of")->dump() ==
               R"({"n":4,"chosen":)" + std::to_string(text.chosen) +
                   R"(,"judged":true})",
           std::string(text.reply) + ": " + ResultOf(reply, 0).dump());
  }
}

void TestHttpFailedJudgeKeepsTheCandidate() {
  const Value reply =
      RunBothWays(kJudgedThenUsed, "judge refused",
                  [](FakeBackend& backend, superroc::server::HttpRequest&) {
                    backend.judge_reply_ = "2";
                    backend.on_judge_ = [](const auto&) {
                      throw superroc::server::TextGenerationError(
                          superroc::server::TextGenerationErrorCode::kQueueFull,
                          "queue is full");
                    };
                  });
  ExpectNotJudged(reply, "judge refused");
  Expect(ResultOf(reply, 1).member_str("status") == "completed",
         "the next task uses it: " + reply.dump());
}

void TestHttpDeadlineInTheJudge() {
  const Value reply = RunBothWays(
      std::string(R"("timeout_ms":300,)") + kJudgedThenUsed,
      "deadline in the judge",
      [](FakeBackend& backend, superroc::server::HttpRequest&) {
        backend.judge_reply_ = "2";
        backend.on_judge_ = [](const auto& is_cancelled) {
          for (int i = 0; i < 5000 && !is_cancelled(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
      });
  ExpectNotJudged(reply, "deadline in the judge");
  Expect(ResultCode(reply, 1) == "deadline_exceeded",
         "the next task does not start: " + reply.dump());
}

void TestHttpClientLeavesInTheJudge() {
  std::atomic<bool> gone{false};
  const Value reply = RunBothWays(
      kJudgedThenUsed, "client gone in the judge",
      [&](FakeBackend& backend, superroc::server::HttpRequest& request) {
        gone = false;
        backend.judge_reply_ = "2";
        backend.on_judge_ = [&](const auto&) { gone = true; };
        request.is_cancelled = [&] { return gone.load(); };
      });
  Expect(reply.member_str("status") == "cancelled" &&
             ResultCode(reply, 0) == "cancelled" &&
             !ResultOf(reply, 0).contains("content") &&
             !ResultOf(reply, 0).contains("best_of"),
         "a client that left cancels the task: " + reply.dump());
}

// With any model name accepted, NAME:team is a name like any other on the
// batch routes: one plain generation per task, no lead and no workers.
void TestHttpTeamNameIsAPlainTask() {
  superroc::server::SetAcceptAnyModelName(true);
  const auto options = EnabledOptions();
  superroc::server::SetTeamSubagentOptions(&options);
  for (const char* fields :
       {R"("tasks":[{"id":"a","prompt":"ask"}])",
        R"("stream":true,"tasks":[{"id":"a","prompt":"ask"}])"}) {
    for (const bool subagents : {false, true}) {
      if (subagents && std::string_view(fields).starts_with("\"stream"))
        continue;
      FakeBackend backend;
      const auto request = MakeRequest(
          std::string(R"({"model":"test-model:team",)") + fields + "}");
      const auto response =
          subagents
              ? superroc::server::HandleSubagents(request, backend, options)
              : HandleOrchestrations(request, backend, options);
      const Value reply = response.streaming_body
                              ? ReadStream(response).completed
                              : ParseBody(response);
      Expect(ResultOf(reply, 0).member_str("content") == "answer:ask" &&
                 backend.prompts() == std::vector<std::string>{"[ask]"},
             "one plain reply: " + reply.dump());
    }
  }
  superroc::server::ClearTeamSubagentOptions(&options);
  superroc::server::SetAcceptAnyModelName(false);
}

// The pieces a stream sent are the text its final object reports.
void TestHttpDeltasAreTheContent() {
  FakeBackend backend;
  backend.thought_ = "<think>why</think>";
  const auto response = HandleOrchestrations(
      MakeRequest(std::string(R"({"model":"test-model","stream":true,)") +
                  kChainOfTwo + "}"),
      backend, EnabledOptions());
  const Streamed streamed = ReadStream(response);
  for (std::size_t i = 0; i < 2; ++i) {
    const Value& result = ResultOf(streamed.completed, i);
    Expect(streamed.text.at(result.member_str("id")) ==
               result.member_str("content"),
           "pieces and final content agree");
  }
}

void TestHttpTaskSystemKeepsSharedParts() {
  const struct {
    const char* shared;
    const char* prompt;
  } cases[] = {
      {R"({"role":"system","content":"shared"})", "[shared\n\nown][ask]"},
      {R"({"role":"system","content":[{"type":"text","text":"sha"},)"
       R"({"type":"text","text":"red"}]})",
       "[shared\n\nown][ask]"},
      {R"({"role":"system","content":[{"type":"input_text","text":"shared"}]})",
       "[shared\n\nown][ask]"},
      {R"({"role":"developer","content":"shared"})", "[shared\n\nown][ask]"},
      {R"({"role":"user","content":"shared"})", "[own][shared][ask]"},
  };
  for (const auto& entry : cases) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      const auto response = HandleOrchestrations(
          MakeRequest(std::string(R"({"model":"test-model","messages":[)") +
                      entry.shared + "]," +
                      (stream ? R"("stream":true,)" : "") +
                      R"("tasks":[{"id":"a","prompt":"ask","system":"own"}]})"),
          backend, EnabledOptions());
      Expect(response.status == 200, "runs: " + response.body);
      if (stream)
        (void)ReadStream(response);
      Expect(backend.prompts() == std::vector<std::string>{entry.prompt},
             std::string(entry.shared) + " gives " +
                 (backend.prompts().empty() ? "" : backend.prompts()[0]));
    }
  }
}

// A candidate without a text is never the best one, and without any text there
// is nothing to judge.
void TestBestOfNeedsAText() {
  for (const std::size_t texts : {std::size_t{0}, std::size_t{1}}) {
    Plan plan;
    plan.max_concurrency = 1;
    Task task = MakeTask("a", "pick", 60);
    task.best_of = 3;
    plan.tasks = {task};
    int judges = 0;
    ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                      const std::function<bool()>&) {
      if (body.member_size("max_tokens") == orch::kJudgeMaxTokens) {
        ++judges;
        return ChatCompletion("1");
      }
      const std::size_t seed = body.member_size("seed");
      if (texts == 1 && seed == 2)
        return ChatCompletion("the only text");
      Value reply = ChatCompletion("", 10, 40, 0, 40, "hm");
      Value choice = reply.find("choices")->items().front();
      choice["finish_reason"] = "length";
      reply["choices"] = Value::array();
      reply["choices"].push_back(std::move(choice));
      return reply;
    };
    const Result result = orch::Run(plan, chat, nullptr, nullptr);
    const Value& got = result.results[0];
    if (texts == 0) {
      Expect(judges == 0 && got.member_str("status") == "failed" &&
                 got.find("error")->member_str("code") == "no_text",
             "no text, no judge: " + got.dump());
      // Each of the three wrote 40 of 60 tokens: the context was full.
      Expect(got.find("error")->member_str("message").find(
                 "(40 tokens behind the prompt)") != std::string::npos,
             "the count of one generation decides: " + got.dump());
      Expect(result.usage.member_size("completion_tokens") == 120,
             "all candidates count: " + result.usage.dump());
    } else {
      Expect(judges == 1 && ContentOf(got) == "the only text" &&
                 got.find("best_of")->member_size("chosen") == 3 &&
                 !got.find("best_of")->find("judged")->as_bool(),
             "the candidate with a text is taken: " + got.dump());
    }
  }
}

// Candidates and the judge are generations like any other.
void TestConcurrencyCountsEveryGeneration() {
  for (const std::size_t limit : {1, 2, 3, 4, 6}) {
    for (const int best_of : {1, 2, 3, 4}) {
      Plan plan;
      plan.max_concurrency = limit;
      for (int i = 0; i < 4; ++i) {
        Task task = MakeTask("t" + std::to_string(i), "word", 10);
        task.best_of = best_of;
        plan.tasks.push_back(std::move(task));
      }
      const std::size_t expected =
          std::min<std::size_t>(limit, 4 * static_cast<std::size_t>(best_of));
      std::atomic<std::size_t> running{0};
      std::atomic<std::size_t> most{0};
      std::atomic<std::size_t> calls{0};
      ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                        const std::function<bool()>&) {
        const std::size_t now = ++running;
        ++calls;
        for (std::size_t seen = most.load();
             now > seen && !most.compare_exchange_weak(seen, now);) {
        }
        // Stays until as many run at once as may, or long enough to see that
        // they never will.
        for (int i = 0; i < 400 && most < expected; ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        --running;
        const std::string last =
            body.find("messages")->items().back().member_str("content");
        return last.find("Candidate 1:") != std::string::npos
                   ? ChatCompletion("2")
                   : ChatCompletion("seed" +
                                    std::to_string(body.member_size("seed")));
      };
      const Result result = orch::Run(plan, chat, nullptr, nullptr);
      const std::string what = "limit " + std::to_string(limit) + ", best_of " +
                               std::to_string(best_of) + ": ";
      Expect(most <= limit, what + std::to_string(most) + " at once");
      Expect(most == expected,
             what + "the limit is used: " + std::to_string(most));
      Expect(result.usage.find("orchestration")->member_size("max_parallel") ==
                 most,
             what + "max_parallel says how many ran at once");
      Expect(
          calls == 4 * static_cast<std::size_t>(best_of > 1 ? best_of + 1 : 1),
          what + "every candidate and judge ran once");
      for (const auto& entry : result.results)
        Expect(ContentOf(entry) == (best_of > 1 ? "seed1" : "seed0"),
               what + "the same reply at every limit: " + entry.dump());
    }
  }
}

// A candidate that fails fails the task, whatever ran beside it.
void TestBestOfReportsTheFirstFailure() {
  for (const std::size_t limit : {1, 2, 4}) {
    Plan plan;
    plan.max_concurrency = limit;
    Task task = MakeTask("t", "word", 10);
    task.best_of = 4;
    plan.tasks = {task};
    ChatFn chat = [&](const Value& body, const orch::DeltaFn&,
                      const std::function<bool()>&) {
      const std::size_t seed = body.member_size("seed");
      std::this_thread::sleep_for(std::chrono::milliseconds(seed == 1 ? 8 : 1));
      return seed == 0 ? ChatCompletion("fine")
                       : ChatError("code" + std::to_string(seed));
    };
    const Result result = orch::Run(plan, chat, nullptr, nullptr);
    Expect(result.results[0].member_str("status") == "failed" &&
               result.results[0].find("error")->member_str("code") == "code1",
           "candidate 2 is the first that failed: " + result.results[0].dump());
  }
}

void TestRandomDags() {
  std::mt19937 generator(20261222);
  for (int graph = 0; graph < 200; ++graph) {
    const int count = 3 + static_cast<int>(generator() % 6);
    Plan plan;
    plan.max_concurrency = 4;
    for (int i = 0; i < count; ++i) {
      Task task =
          MakeTask("t" + std::to_string(i), "prompt-" + std::to_string(i), 5);
      plan.tasks.push_back(std::move(task));
    }
    for (int j = 0; j < count; ++j) {
      for (int i = 0; i < j; ++i) {
        if (generator() % 4 == 0) {
          plan.tasks[static_cast<std::size_t>(j)].depends_on.push_back(
              "t" + std::to_string(i));
          // Reference every dependency so substitution runs.
          Value patched = Value::array();
          Value user = Value::object();
          user["role"] = "user";
          user["content"] = "saw {{t" + std::to_string(i) + "}}";
          patched.push_back(std::move(user));
          plan.tasks[static_cast<std::size_t>(j)].body["messages"] =
              std::move(patched);
        }
      }
    }
    ChatFn chat = [](const Value& body, const orch::DeltaFn&,
                     const std::function<bool()>&) {
      const Value* messages = body.find("messages");
      std::string last;
      if (messages != nullptr && messages->is_array() && !messages->empty()) {
        last = messages->items().back().member_str("content");
      }
      return ChatCompletion("done:" + last);
    };
    std::vector<std::size_t> starts(plan.tasks.size());
    std::vector<std::size_t> ends(plan.tasks.size());
    std::vector<std::string> told(plan.tasks.size());
    std::size_t place = 0;
    Result result = orch::Run(
        plan, chat,
        [&](const Event& event) {
          ++place;
          if (event.kind == Event::kTaskStarted) {
            starts[event.task] = place;
          } else if (event.kind == Event::kTaskCompleted) {
            Expect(ends[event.task] == 0, "one end for each task");
            ends[event.task] = place;
            told[event.task] = event.data.dump();
          }
        },
        nullptr);
    Expect(result.counts.member_size("completed") ==
               static_cast<std::size_t>(count),
           "random DAG completes");
    for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
      Expect(told[i] == result.results[i].dump(), "the event has the result");
      for (std::size_t j = 0; j < plan.tasks.size(); ++j)
        if (std::ranges::count(plan.tasks[i].depends_on, plan.tasks[j].id))
          Expect(ends[j] < starts[i], "an end comes before what follows it");
    }
    std::unordered_map<std::string, std::size_t> finished;
    for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
      finished[plan.tasks[i].id] = result.results[i].member_size("finished_ms");
    }
    for (std::size_t i = 0; i < plan.tasks.size(); ++i) {
      for (const auto& dep : plan.tasks[i].depends_on) {
        Expect(finished[dep] <= result.results[i].member_size("started_ms"),
               "dependency finished before dependant started");
      }
    }
  }
}

}  // namespace

int main() {
  TestChain();
  TestDiamond();
  TestReferenceNoRescan();
  TestFieldReference();
  TestFailureSkipsDependant();
  TestCriticalPathOrder();
  TestMaxParallel();
  TestDeadline();
  TestCancelMidRun();
  TestDeadlineSingleRunningTask();
  TestCancelSingleRunningTask();
  TestExceptionInChatFn();
  TestBestOfChoosesSecond();
  TestJudgeDoesNotThink();
  TestBestOfGarbageJudge();
  TestJudgeOfAModelThatAlwaysThinks();
  TestJudgeLateVerdict();
  TestBudgetMath();
  TestHttpCycle();
  TestHttpUnknownDependency();
  TestHttpBadReference();
  TestHttpNamingATaskWaitsForIt();
  TestHttpToolsRefused();
  TestHttpTokenBudget();
  TestHttpTasksWithoutALimitShareTheTotal();
  TestHttpTaskTextWithBraces();
  TestHttpBestOfValidation();
  TestHttpFinalOutput();
  TestHttpSingleSinkOutput();
  TestHttpMultiSinkNullOutput();
  TestHttpBestOfJudge();
  TestHttpStreamingEvents();
  TestHttpResultsComeAsTheyAreThere();
  TestHttpNoTextIsNoSuccess();
  TestHttpSharedTextKeepsItsBraces();
  TestHttpDisconnectCancels();
  TestHttpBufferedVsStream();
  TestHttpCancelAfterFirstText();
  TestHttpDeadlineAfterFirstText();
  TestHttpSameFinalObject();
  TestHttpJudgeSaysWhetherItJudged();
  TestHttpFailedJudgeKeepsTheCandidate();
  TestHttpDeadlineInTheJudge();
  TestHttpClientLeavesInTheJudge();
  TestHttpTeamNameIsAPlainTask();
  TestHttpDeltasAreTheContent();
  TestHttpTaskSystemKeepsSharedParts();
  TestBestOfNeedsAText();
  TestConcurrencyCountsEveryGeneration();
  TestBestOfReportsTheFirstFailure();
  TestRandomDags();
  std::cout << "orchestration_test: ok\n";
  return 0;
}
