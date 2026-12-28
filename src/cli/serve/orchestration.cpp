#include "src/cli/serve/orchestration.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace superroc::server::orchestration {
namespace {

constexpr std::string_view kDefaultJudge =
    "Reply with only the number of the best candidate.";

long long EpochMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

json::Value ErrorObject(std::string message, std::string type,
                        std::string code) {
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = std::move(type);
  error["code"] = std::move(code);
  return error;
}

// Scans input once for {{ID}} / {{ID.field}}. Only IDs in depends_on are
// replaced; anything else is copied verbatim. Replacement text is never
// rescanned. Returns false with fail_code/fail_message when a field
// reference cannot be resolved.
bool Substitute(const std::string& input,
                const std::unordered_map<std::string, std::string>& contents,
                const std::unordered_map<std::string, bool>& is_dependency,
                std::string* output, std::string* fail_code,
                std::string* fail_message) {
  output->clear();
  output->reserve(input.size());
  std::size_t pos = 0;
  while (pos < input.size()) {
    const std::size_t open = input.find("{{", pos);
    if (open == std::string::npos) {
      output->append(input, pos, std::string::npos);
      break;
    }
    output->append(input, pos, open - pos);
    const std::size_t close = input.find("}}", open + 2);
    if (close == std::string::npos) {
      output->append(input, open, std::string::npos);
      break;
    }
    const std::string inner = input.substr(open + 2, close - (open + 2));
    std::string id = inner;
    std::string field;
    if (const std::size_t dot = inner.find('.'); dot != std::string::npos) {
      id = inner.substr(0, dot);
      field = inner.substr(dot + 1);
    }
    const auto dep = is_dependency.find(id);
    if (dep == is_dependency.end() || !dep->second) {
      output->append(input, open, close + 2 - open);
      pos = close + 2;
      continue;
    }
    const auto content = contents.find(id);
    const std::string replacement =
        content == contents.end() ? "" : content->second;
    if (field.empty()) {
      *output += replacement;
      pos = close + 2;
      continue;
    }
    json::Value parsed;
    try {
      parsed = json::parse(replacement);
    } catch (...) {
      *fail_code = "bad_reference";
      *fail_message =
          "reference '" + id + "." + field + "' is not a JSON object";
      return false;
    }
    if (!parsed.is_object()) {
      *fail_code = "bad_reference";
      *fail_message =
          "reference '" + id + "." + field + "' is not a JSON object";
      return false;
    }
    const json::Value* value = parsed.find(field);
    if (value == nullptr || !value->is_string()) {
      *fail_code = "bad_reference";
      *fail_message = "reference '" + id + "." + field + "' is missing";
      return false;
    }
    *output += value->str();
    pos = close + 2;
  }
  return true;
}

struct TaskContent {
  std::string text;
  std::string reasoning;
  std::string finish_reason = "stop";
  std::size_t written = 0;  // tokens of this one generation
  json::Value usage = json::Value::object();
  json::Value error;  // null when the generation completed
};

TaskContent ExtractContent(const json::Value& chat_response) {
  TaskContent out;
  const json::Value* error = chat_response.find("error");
  if (error != nullptr && error->is_object()) {
    out.error = ErrorObject(error->member_str("message", "generation failed"),
                            error->member_str("type", "server_error"),
                            error->member_str("code", "generation_failed"));
    return out;
  }
  const json::Value* choices = chat_response.find("choices");
  if (choices != nullptr && choices->is_array() && !choices->empty()) {
    const json::Value& choice = choices->items().front();
    if (const json::Value* message = choice.find("message")) {
      if (const json::Value* reasoning = message->find("reasoning_content");
          reasoning != nullptr && reasoning->is_string()) {
        out.reasoning = reasoning->str();
      }
      if (const json::Value* content = message->find("content")) {
        if (content->is_string()) {
          out.text = content->str();
        }
      }
    }
    out.finish_reason = choice.member_str("finish_reason", "stop");
  }
  if (const json::Value* usage = chat_response.find("usage");
      usage != nullptr && usage->is_object()) {
    out.usage = *usage;
    out.written = usage->member_size("completion_tokens");
  } else {
    out.usage["prompt_tokens"] = 0;
    out.usage["completion_tokens"] = 0;
    out.usage["total_tokens"] = 0;
  }
  return out;
}

bool HasText(const TaskContent& reply) {
  return reply.text.find_first_not_of(" \t\r\n") != std::string::npos;
}

// What ended a cut reply before its first word, and what helps. The prompt may
// leave less room in the context than the limit allows.
std::string WhyNoText(const TaskContent& reply, std::size_t max_tokens) {
  const bool full = reply.written > 0 && reply.written < max_tokens;
  const std::string limit =
      full ? "room in the context (" + std::to_string(reply.written) +
                 " tokens behind the prompt)"
           : "limit of " + std::to_string(max_tokens) + " tokens";
  return (reply.reasoning.empty()
              ? "the reply reached the end of its " + limit + " before any text"
              : "the thought used the whole " + limit +
                    ", so there is no text") +
         (full ? ": send a shorter prompt, start the server with a larger "
                 "--context, or send \"enable_thinking\": false"
               : ": raise 'max_tokens' or send \"enable_thinking\": false");
}

}  // namespace

Judge JudgeOf(const MakerProfile* maker) {
  if (maker == nullptr || maker->model == MakerModel::kNeverThinks ||
      CanTurnOff(*maker))
    return {};
  const auto levels = maker->Levels();
  return {.max_tokens = kThinkingJudgeMaxTokens,
          .thought = kThinkingJudgeThought,
          .effort = levels.empty() ? std::string()
                                   : std::string(levels.front().word)};
}

bool ShareTokenBudget(std::size_t total, std::size_t per_task,
                      std::span<const int> runs,
                      std::vector<std::size_t>* limits, std::size_t judge) {
  std::size_t left = total;
  const auto take = [&](std::size_t limit, std::size_t count) {
    if (count != 0 && limit > left / count)
      return false;
    left -= limit * count;
    return true;
  };
  std::size_t open_runs = 0;
  for (std::size_t i = 0; i < limits->size(); ++i) {
    const auto count = static_cast<std::size_t>(runs[i]);
    if ((count > 1 && !take(judge, 1)) || !take((*limits)[i], count))
      return false;
    if ((*limits)[i] == 0)
      open_runs += count;
  }
  if (open_runs == 0)
    return true;
  // Less would cut most replies: better to say so than to run.
  constexpr std::size_t kSmallestShare = 256;
  const std::size_t share = std::min(per_task, left / open_runs);
  if (share < std::min(per_task, kSmallestShare))
    return false;
  for (std::size_t& limit : *limits)
    if (limit == 0)
      limit = share;
  return true;
}

std::size_t ThinkingTokens(const json::Value& usage) {
  const json::Value* details = usage.find("completion_tokens_details");
  return details != nullptr && details->is_object()
             ? details->member_size("reasoning_tokens")
             : 0;
}

void SetThinkingTokens(json::Value* usage, std::size_t tokens) {
  auto details = json::Value::object();
  details["reasoning_tokens"] = tokens;
  usage->operator[]("completion_tokens_details") = std::move(details);
}

namespace {

void AddUsage(json::Value* sum, const json::Value& part,
              std::size_t* cached_sum) {
  if (!part.is_object()) {
    return;
  }
  const std::size_t prompt = part.member_size("prompt_tokens");
  const std::size_t completion = part.member_size("completion_tokens");
  const std::size_t total = part.member_size("total_tokens");
  sum->operator[]("prompt_tokens") = sum->member_size("prompt_tokens") + prompt;
  sum->operator[]("completion_tokens") =
      sum->member_size("completion_tokens") + completion;
  sum->operator[]("total_tokens") = sum->member_size("total_tokens") + total;
  SetThinkingTokens(sum, ThinkingTokens(*sum) + ThinkingTokens(part));
  if (const json::Value* details = part.find("prompt_tokens_details");
      details != nullptr && details->is_object()) {
    *cached_sum += details->member_size("cached_tokens");
  }
}

// The judge names a number: it does not think where the model can do without,
// and nothing the task asks of its own reply applies to it.
json::Value JudgeBody(const json::Value& chat_body, const Judge& judge) {
  constexpr std::string_view kNotForTheJudge[] = {"response_format",
                                                  "stop",
                                                  "reasoning_budget_tokens",
                                                  "thinking_budget_tokens",
                                                  "thinking",
                                                  "reasoning_effort",
                                                  "reasoning_budget_message",
                                                  "reasoning_decider",
                                                  "chat_template_kwargs"};
  json::Value body = json::Value::object();
  for (const auto& [key, value] : chat_body.members())
    if (std::ranges::find(kNotForTheJudge, key) == std::end(kNotForTheJudge))
      body[key] = value;
  if (judge.thought == 0)
    body["reasoning_effort"] = "none";
  else
    body["reasoning_budget_tokens"] = judge.thought;
  if (!judge.effort.empty())
    body["reasoning_effort"] = judge.effort;
  // How earlier turns are written stays: the shared part of the prompt is then
  // the one the candidates read.
  if (const auto* kwargs = chat_body.find("chat_template_kwargs");
      kwargs != nullptr && kwargs->is_object())
    if (const auto* preserve = kwargs->find("preserve_thinking"))
      body["chat_template_kwargs"]["preserve_thinking"] = *preserve;
  body["max_tokens"] = judge.max_tokens;
  body["temperature"] = 0;
  return body;
}

// The first whole number 1..best_of in the reply, 0 when there is none.
int ParseChosen(const std::string& reply, int best_of) {
  int value = 0;
  for (const char c : reply) {
    if (c >= '0' && c <= '9') {
      value = std::min(value * 10 + (c - '0'), 1000);
    } else if (value >= 1 && value <= best_of) {
      break;
    } else {
      value = 0;
    }
  }
  return value <= best_of ? value : 0;
}

struct SchedulerState {
  std::vector<int> status;  // 0 pending, 1 running, 2 done
  std::vector<json::Value> results;
  std::vector<long long> steady_start_ms;
  std::vector<long long> steady_end_ms;
  std::vector<std::size_t> rank;
  std::size_t running{0};  // slots taken, see take_slot
  std::size_t max_parallel{0};
  std::size_t completed{0};
  std::size_t failed{0};
  std::size_t cancelled{0};
  std::size_t skipped{0};
  std::size_t prompt_sum{0};
  std::size_t completion_sum{0};
  std::size_t thinking_sum{0};
  std::size_t cached_sum{0};
  long long task_ms_sum{0};
  bool deadline_hit{false};
};

std::size_t EffectiveWeight(const Task& task, const Judge& judge) {
  std::size_t weight = task.max_tokens;
  if (task.best_of > 1) {
    weight = weight * static_cast<std::size_t>(task.best_of) + judge.max_tokens;
  }
  return weight;
}

json::Value SkippedResult(const Task& task, long long now_ms) {
  json::Value result = json::Value::object();
  result["id"] = task.id;
  result["status"] = "skipped";
  result["error"] =
      ErrorObject("a dependency failed", "server_error", "dependency_failed");
  json::Value deps = json::Value::array();
  for (const auto& dep : task.depends_on) {
    deps.push_back(dep);
  }
  result["depends_on"] = std::move(deps);
  result["started_ms"] = now_ms;
  result["finished_ms"] = now_ms;
  return result;
}

json::Value CancelledResult(const Task& task, const std::string& code,
                            long long start_ms, long long end_ms) {
  json::Value result = json::Value::object();
  result["id"] = task.id;
  result["status"] = "cancelled";
  const std::string message =
      code == "deadline_exceeded" ? "deadline exceeded" : "request cancelled";
  result["error"] = ErrorObject(message, "server_error", code);
  json::Value deps = json::Value::array();
  for (const auto& dep : task.depends_on) {
    deps.push_back(dep);
  }
  result["depends_on"] = std::move(deps);
  result["started_ms"] = start_ms;
  result["finished_ms"] = end_ms;
  return result;
}

long long SteadyMs(const std::chrono::steady_clock::time_point& start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

bool DeadlinePassed(const std::chrono::steady_clock::time_point& start,
                    std::chrono::milliseconds deadline) {
  if (deadline.count() <= 0) {
    return false;
  }
  return std::chrono::steady_clock::now() - start >= deadline;
}

}  // namespace

Result Run(const Plan& plan, const ChatFn& chat,
           const std::function<void(const Event&)>& emit,
           const std::function<bool()>& cancelled) {
  const std::size_t count = plan.tasks.size();
  Result output;
  output.results.resize(count);
  output.usage = json::Value::object();
  output.usage["prompt_tokens"] = 0;
  output.usage["completion_tokens"] = 0;
  output.usage["total_tokens"] = 0;
  json::Value orch = json::Value::object();
  orch["wall_ms"] = 0;
  orch["task_ms_sum"] = 0;
  orch["max_parallel"] = 0;
  orch["cached_prompt_tokens"] = 0;
  output.usage["orchestration"] = std::move(orch);
  output.counts = json::Value::object();
  output.counts["total"] = count;
  output.counts["completed"] = 0;
  output.counts["failed"] = 0;
  output.counts["cancelled"] = 0;
  output.counts["skipped"] = 0;
  if (count == 0) {
    return output;
  }
  std::mutex emit_mutex;
  const auto emit_locked = [&](Event event) {
    if (!emit) {
      return;
    }
    const std::lock_guard<std::mutex> lock(emit_mutex);
    emit(event);
  };
  const auto cancelled_top = [&] { return cancelled && cancelled(); };
  const auto run_start = std::chrono::steady_clock::now();

  std::unordered_map<std::string, std::size_t> index_of;
  index_of.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    index_of[plan.tasks[i].id] = i;
  }
  // Successors for critical-path ranks.
  std::vector<std::vector<std::size_t>> successors(count);
  std::vector<bool> has_unknown(count, false);
  for (std::size_t i = 0; i < count; ++i) {
    for (const auto& dep : plan.tasks[i].depends_on) {
      const auto it = index_of.find(dep);
      if (it == index_of.end()) {
        has_unknown[i] = true;
      } else {
        successors[it->second].push_back(i);
      }
    }
  }
  // Longest remaining chain (effective weight to the farthest sink).
  std::vector<std::size_t> rank(count, 0);
  std::vector<int> rank_state(count, 0);  // 0 unvisited, 1 in stack, 2 done
  std::function<std::size_t(std::size_t)> longest = [&](std::size_t i) {
    if (rank_state[i] == 2) {
      return rank[i];
    }
    if (rank_state[i] == 1) {
      return EffectiveWeight(plan.tasks[i], plan.judge);
    }
    rank_state[i] = 1;
    std::size_t best = 0;
    for (const std::size_t next : successors[i]) {
      best = std::max(best, longest(next));
    }
    rank_state[i] = 2;
    rank[i] = EffectiveWeight(plan.tasks[i], plan.judge) + best;
    return rank[i];
  };
  for (std::size_t i = 0; i < count; ++i) {
    (void)longest(i);
  }

  SchedulerState state;
  state.status.assign(count, 0);
  state.results.resize(count);
  state.steady_start_ms.assign(count, 0);
  state.steady_end_ms.assign(count, 0);
  state.rank = rank;
  std::mutex mutex;
  std::condition_variable cv;
  std::size_t remaining = count;
  // Unknown dependencies fail fast without running.
  for (std::size_t i = 0; i < count; ++i) {
    if (!has_unknown[i]) {
      continue;
    }
    json::Value result = json::Value::object();
    result["id"] = plan.tasks[i].id;
    result["status"] = "failed";
    result["error"] = ErrorObject("unknown dependency", "invalid_request_error",
                                  "unknown_dependency");
    json::Value deps = json::Value::array();
    for (const auto& dep : plan.tasks[i].depends_on) {
      deps.push_back(dep);
    }
    result["depends_on"] = std::move(deps);
    const long long now_ms = EpochMs();
    result["started_ms"] = now_ms;
    result["finished_ms"] = now_ms;
    state.results[i] = std::move(result);
    state.status[i] = 2;
    state.failed += 1;
    --remaining;
  }
  const std::size_t effective_concurrency =
      std::max<std::size_t>(1, plan.max_concurrency);
  const std::size_t worker_count = std::min(effective_concurrency, count);

  const auto task_cancelled = [&] {
    return cancelled_top() || DeadlinePassed(run_start, plan.deadline);
  };

  // Every generation holds one of the max_concurrency slots: a task from its
  // start to its end, a helper for its candidates. Called under the mutex.
  const auto take_slot = [&] {
    state.running += 1;
    state.max_parallel = std::max(state.max_parallel, state.running);
  };

  const auto is_ready = [&](std::size_t i) {
    if (state.status[i] != 0) {
      return false;
    }
    for (const auto& dep : plan.tasks[i].depends_on) {
      const auto it = index_of.find(dep);
      if (it == index_of.end()) {
        return false;
      }
      if (state.status[it->second] != 2) {
        return false;
      }
      if (state.results[it->second].member_str("status") != "completed") {
        return false;
      }
    }
    // At least one dependency slot: tasks with no deps are always ready.
    return true;
  };

  // Executes task i outside the scheduler lock. Returns the task result
  // plus usage sums for completed work.
  const auto execute_task = [&](std::size_t i, json::Value* usage_sum,
                                std::size_t* cached_sum) {
    const Task& task = plan.tasks[i];
    usage_sum->operator[]("prompt_tokens") = 0;
    usage_sum->operator[]("completion_tokens") = 0;
    usage_sum->operator[]("total_tokens") = 0;
    *cached_sum = 0;
    // Dependency contents are stable now that all deps completed.
    std::unordered_map<std::string, std::string> contents;
    std::unordered_map<std::string, bool> is_dep;
    for (const auto& dep : task.depends_on) {
      is_dep[dep] = true;
    }
    {
      const std::lock_guard<std::mutex> lock(mutex);
      for (const auto& dep : task.depends_on) {
        const auto it = index_of.find(dep);
        if (it == index_of.end()) {
          continue;
        }
        const json::Value& res = state.results[it->second];
        const json::Value* content = res.find("content");
        contents[dep] =
            (content != nullptr && content->is_string()) ? content->str() : "";
      }
    }
    const auto finish_failed = [&](json::Value error) {
      // A generation knows that it was stopped, not why.
      if (error.member_str("code") == "cancelled" && !cancelled_top() &&
          DeadlinePassed(run_start, plan.deadline)) {
        error = ErrorObject("deadline exceeded", "server_error",
                            "deadline_exceeded");
      }
      const std::string code = error.member_str("code");
      json::Value result = json::Value::object();
      result["id"] = task.id;
      const bool is_cancel = code == "cancelled" || code == "deadline_exceeded";
      result["status"] = is_cancel ? "cancelled" : "failed";
      result["error"] = std::move(error);
      json::Value deps = json::Value::array();
      for (const auto& dep : task.depends_on) {
        deps.push_back(dep);
      }
      result["depends_on"] = std::move(deps);
      // Timing filled in by the scheduler finish path.
      result["started_ms"] = 0;
      result["finished_ms"] = 0;
      return result;
    };
    json::Value chat_body = task.body;
    // Puts results into the task's own text, in every string of its messages.
    if (const json::Value* messages = chat_body.find("messages");
        task.references && messages != nullptr && messages->is_array()) {
      json::Value bad;
      const auto put_in = [&](const json::Value& value, std::size_t from) {
        if (!value.is_string() || !bad.is_null()) {
          return value;
        }
        const std::string text = value.str();
        std::string replaced;
        std::string code;
        std::string message;
        if (!Substitute(text.substr(from), contents, is_dep, &replaced, &code,
                        &message)) {
          bad = ErrorObject(message, "invalid_request_error", code);
        }
        return json::Value(text.substr(0, from) + replaced);
      };
      json::Value substituted = json::Value::array();
      for (const auto& message : messages->items()) {
        const std::size_t at = substituted.size();
        const bool system_part = at == task.own_system;
        if (!message.is_object() || (at < task.own_from && !system_part)) {
          substituted.push_back(message);
          continue;
        }
        json::Value out = json::Value::object();
        for (const auto& [field, value] : message.members()) {
          const std::size_t from =
              system_part && field == "content" ? task.own_system_at : 0;
          if (!value.is_array()) {
            out[field] = put_in(value, from);
            continue;
          }
          json::Value parts = json::Value::array();
          for (const auto& part : value.items()) {
            if (parts.size() < from) {
              parts.push_back(part);
            } else if (part.is_object()) {
              json::Value filled = json::Value::object();
              for (const auto& [name, text] : part.members()) {
                filled[name] = put_in(text, 0);
              }
              parts.push_back(std::move(filled));
            } else {
              parts.push_back(put_in(part, 0));
            }
          }
          out[field] = std::move(parts);
        }
        substituted.push_back(std::move(out));
      }
      if (!bad.is_null()) {
        return finish_failed(std::move(bad));
      }
      chat_body["messages"] = std::move(substituted);
    }
    const int best_of = std::max(1, std::min(4, task.best_of));
    chat_body["max_tokens"] = task.max_tokens;
    DeltaFn delta_emit;  // stays empty when nobody listens
    if (emit) {
      delta_emit = [&](std::string_view delta, bool reasoning) {
        Event event;
        event.kind = reasoning ? Event::kTaskReasoningDelta : Event::kTaskDelta;
        event.task = i;
        event.data = json::Value::object();
        event.data["delta"] = std::string(delta);
        emit_locked(event);
      };
    }
    // One generation. The caller holds a slot for it.
    const auto generate = [&](const json::Value& body, const DeltaFn& on_delta,
                              std::optional<std::size_t> seed = std::nullopt) {
      try {
        if (!seed) {
          return ExtractContent(chat(body, on_delta, task_cancelled));
        }
        json::Value seeded = body;
        seeded["seed"] = *seed;
        return ExtractContent(chat(seeded, on_delta, task_cancelled));
      } catch (...) {
        TaskContent failed;
        failed.error = ErrorObject("generation failed", "server_error",
                                   "generation_failed");
        return failed;
      }
    };
    const auto finish_completed = [&](TaskContent content,
                                      const json::Value& extra_best_of) {
      json::Value result = json::Value::object();
      result["id"] = task.id;
      result["status"] = "completed";
      if (!content.reasoning.empty()) {
        result["reasoning_content"] = content.reasoning;
      }
      result["content"] = content.text;
      result["finish_reason"] = content.finish_reason;
      result["usage"] = content.usage;
      json::Value deps = json::Value::array();
      for (const auto& dep : task.depends_on) {
        deps.push_back(dep);
      }
      result["depends_on"] = std::move(deps);
      // Timing filled in by the scheduler finish path.
      result["started_ms"] = 0;
      result["finished_ms"] = 0;
      if (extra_best_of.is_object() && !extra_best_of.members().empty()) {
        result["best_of"] = extra_best_of;
      }
      // Nobody can use a reply that stops before its first word, and a task
      // that waits for it would read an empty text.
      if (content.finish_reason == "length" && !HasText(content)) {
        result["status"] = "failed";
        result["error"] = ErrorObject(WhyNoText(content, task.max_tokens),
                                      "invalid_request_error", "no_text");
      }
      return result;
    };
    if (best_of <= 1) {
      TaskContent content = generate(chat_body, delta_emit);
      if (!content.error.is_null()) {
        return finish_failed(std::move(content.error));
      }
      AddUsage(usage_sum, content.usage, cached_sum);
      return finish_completed(std::move(content), json::Value::object());
    }
    // best_of: n candidates with seeds seed+0..n-1, then a judge run.
    std::size_t base_seed = 0;
    if (const json::Value* seed = chat_body.find("seed");
        seed != nullptr && seed->is_number()) {
      base_seed = seed->as_size(0);
    }
    std::vector<TaskContent> candidates(static_cast<std::size_t>(best_of));
    // Candidates are handed out in order; a failed one ends that. Both are
    // guarded by the scheduler mutex.
    std::size_t next_candidate = 0;
    bool candidate_failed = false;
    const auto none_left = [&] {
      return candidate_failed || next_candidate == candidates.size();
    };
    const auto run_candidates = [&] {
      for (;;) {
        std::size_t mine = 0;
        {
          const std::lock_guard<std::mutex> lock(mutex);
          if (none_left()) {
            return;
          }
          mine = next_candidate++;
        }
        candidates[mine] = generate(chat_body, {}, base_seed + mine);
        if (!candidates[mine].error.is_null()) {
          const std::lock_guard<std::mutex> lock(mutex);
          candidate_failed = true;
        }
      }
    };
    // The task's own slot runs candidates one after another. Helpers run more
    // of them beside it whenever a slot is free, so the limit holds for all
    // tasks together. The results are the same either way.
    std::vector<std::thread> helpers;
    const std::size_t helper_count =
        std::min(candidates.size(), effective_concurrency) - 1;
    helpers.reserve(helper_count);
    try {
      while (helpers.size() < helper_count) {
        helpers.emplace_back([&] {
          {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] {
              return none_left() || state.running < effective_concurrency;
            });
            if (none_left()) {
              return;
            }
            take_slot();
          }
          run_candidates();
          {
            const std::lock_guard<std::mutex> lock(mutex);
            state.running -= 1;
          }
          cv.notify_all();
        });
      }
    } catch (...) {
      // No thread available: the task's own slot runs the rest.
    }
    run_candidates();
    cv.notify_all();
    for (auto& helper : helpers) {
      helper.join();
    }
    for (auto& candidate : candidates) {
      if (!candidate.error.is_null()) {
        return finish_failed(std::move(candidate.error));
      }
      AddUsage(usage_sum, candidate.usage, cached_sum);
    }
    const auto choose = [&](std::size_t index, bool judged) {
      TaskContent chosen = std::move(candidates[index]);
      // Emit the chosen text once so streaming shows the winner.
      if (delta_emit && !chosen.reasoning.empty())
        delta_emit(chosen.reasoning, true);
      if (delta_emit && !chosen.text.empty())
        delta_emit(chosen.text, false);
      // Fold candidate+judge usage into the winner's usage report.
      chosen.usage = *usage_sum;
      json::Value best = json::Value::object();
      best["n"] = best_of;
      best["chosen"] = index + 1;
      best["judged"] = judged;
      return finish_completed(std::move(chosen), best);
    };
    const auto with_text = std::ranges::find_if(candidates, HasText);
    if (with_text == candidates.end()) {
      return choose(0, false);  // Nothing to judge.
    }
    std::string judge_text =
        task.judge.empty() ? std::string(kDefaultJudge) : task.judge;
    std::string listing;
    for (int attempt = 0; attempt < best_of; ++attempt) {
      if (attempt > 0) {
        listing += "\n\n";
      }
      listing += "Candidate " + std::to_string(attempt + 1) + ":\n";
      listing += candidates[static_cast<std::size_t>(attempt)].text;
    }
    json::Value judge_body = JudgeBody(chat_body, plan.judge);
    if (const json::Value* messages = chat_body.find("messages");
        messages != nullptr && messages->is_array()) {
      json::Value extended = json::Value::array();
      for (const auto& message : messages->items()) {
        extended.push_back(message);
      }
      json::Value prompt = json::Value::object();
      prompt["role"] = "user";
      prompt["content"] = listing + "\n\n" + judge_text;
      extended.push_back(std::move(prompt));
      judge_body["messages"] = std::move(extended);
    }
    TaskContent judged = generate(judge_body, {});
    // A verdict can arrive after the backend's last cancellation poll.
    // A disconnect cancels the task. A timeout keeps the finished candidates.
    if (cancelled_top())
      return CancelledResult(task, "cancelled", 0, 0);
    int picked = 0;
    if (judged.error.is_null()) {
      AddUsage(usage_sum, judged.usage, cached_sum);
      if (!DeadlinePassed(run_start, plan.deadline))
        picked = ParseChosen(judged.text, best_of);
    }
    // Without a verdict the finished work is kept, and the result says so.
    if (picked != 0 &&
        HasText(candidates[static_cast<std::size_t>(picked) - 1])) {
      return choose(static_cast<std::size_t>(picked) - 1, true);
    }
    return choose(static_cast<std::size_t>(with_text - candidates.begin()),
                  false);
  };

  // Tells the end of a task, with its result.
  const auto emit_end = [&](std::size_t i, const json::Value& result) {
    if (!emit) {
      return;
    }
    const std::string status = result.member_str("status");
    Event event;
    event.kind = status == "completed" ? Event::kTaskCompleted
                 : status == "skipped" ? Event::kTaskSkipped
                 : status == "failed"  ? Event::kTaskFailed
                                       : Event::kTaskCancelled;
    event.task = i;
    event.data = result;
    emit_locked(std::move(event));
  };
  for (std::size_t i = 0; i < count; ++i) {
    if (has_unknown[i]) {
      emit_end(i, state.results[i]);
    }
  }

  // Finishes every task that has not started and reports it. False when there
  // was none: the caller must then wait, because the tasks still running need
  // the mutex to record their results.
  const auto close_unstarted = [&](std::unique_lock<std::mutex>* lock,
                                   auto* counter, const auto& make_result) {
    std::vector<std::size_t> closed;
    for (std::size_t i = 0; i < count; ++i) {
      if (state.status[i] != 0) {
        continue;
      }
      state.results[i] = make_result(plan.tasks[i], EpochMs());
      state.status[i] = 2;
      *counter += 1;
      --remaining;
      closed.push_back(i);
    }
    if (closed.empty()) {
      return false;
    }
    lock->unlock();
    for (const std::size_t i : closed) {
      emit_end(i, state.results[i]);
    }
    cv.notify_all();
    lock->lock();
    return true;
  };

  const auto worker = [&] {
    for (;;) {
      std::size_t picked = count;
      long long epoch_start = 0;
      {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
          if (remaining == 0) {
            return;
          }
          if (DeadlinePassed(run_start, plan.deadline)) {
            if (!close_unstarted(&lock, &state.cancelled,
                                 [](const Task& task, long long now_ms) {
                                   return CancelledResult(task,
                                                          "deadline_exceeded",
                                                          now_ms, now_ms);
                                 })) {
              cv.wait_for(lock, std::chrono::milliseconds(20));
            }
            continue;
          }
          if (cancelled_top()) {
            if (!close_unstarted(&lock, &state.cancelled,
                                 [](const Task& task, long long now_ms) {
                                   return CancelledResult(task, "cancelled",
                                                          now_ms, now_ms);
                                 })) {
              cv.wait_for(lock, std::chrono::milliseconds(20));
            }
            continue;
          }
          // Propagate skips for newly failed deps. Marks under the lock,
          // then emits without it, like close_unstarted.
          {
            std::vector<std::size_t> skipped_now;
            bool changed = true;
            while (changed) {
              changed = false;
              for (std::size_t i = 0; i < count; ++i) {
                if (state.status[i] != 0) {
                  continue;
                }
                bool bad_dep = false;
                for (const auto& dep : plan.tasks[i].depends_on) {
                  const auto it = index_of.find(dep);
                  if (it == index_of.end()) {
                    continue;
                  }
                  if (state.status[it->second] != 2) {
                    continue;
                  }
                  if (state.results[it->second].member_str("status") !=
                      "completed") {
                    bad_dep = true;
                    break;
                  }
                }
                if (!bad_dep) {
                  continue;
                }
                const long long now_ms = EpochMs();
                state.results[i] = SkippedResult(plan.tasks[i], now_ms);
                state.status[i] = 2;
                state.skipped += 1;
                --remaining;
                changed = true;
                skipped_now.push_back(i);
              }
            }
            if (!skipped_now.empty()) {
              lock.unlock();
              for (const std::size_t i : skipped_now) {
                emit_end(i, state.results[i]);
              }
              cv.notify_all();
              lock.lock();
            }
          }
          if (remaining == 0) {
            return;
          }
          std::size_t best_idx = count;
          std::size_t best_rank = 0;
          for (std::size_t i = 0; i < count; ++i) {
            if (!is_ready(i)) {
              continue;
            }
            if (best_idx == count || state.rank[i] > best_rank) {
              best_idx = i;
              best_rank = state.rank[i];
            }
          }
          if (best_idx != count && state.running < effective_concurrency) {
            picked = best_idx;
            state.status[picked] = 1;
            take_slot();
            epoch_start = EpochMs();
            state.steady_start_ms[picked] = epoch_start;
            break;
          }
          if (best_idx == count && state.running == 0) {
            // Nothing can start and nothing is running: a cycle the caller did
            // not refuse. Finish the rest instead of hanging.
            (void)close_unstarted(&lock, &state.skipped,
                                  [](const Task& task, long long now_ms) {
                                    return SkippedResult(task, now_ms);
                                  });
            continue;
          }
          cv.wait_for(lock, std::chrono::milliseconds(20));
        }
      }
      const auto steady_start = std::chrono::steady_clock::now();
      {
        Event event;
        event.kind = Event::kTaskStarted;
        event.task = picked;
        event.data = json::Value::object();
        emit_locked(event);
      }
      json::Value usage_sum = json::Value::object();
      usage_sum["prompt_tokens"] = 0;
      usage_sum["completion_tokens"] = 0;
      usage_sum["total_tokens"] = 0;
      std::size_t cached_sum = 0;
      json::Value result = execute_task(picked, &usage_sum, &cached_sum);
      const long long epoch_end = EpochMs();
      const long long steady_end_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - run_start)
              .count();
      const long long steady_start_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(steady_start -
                                                                run_start)
              .count();
      result["started_ms"] = epoch_start;
      result["finished_ms"] = epoch_end;
      const std::string status = result.member_str("status");
      const bool generated = result.find("usage") != nullptr;
      if (generated) {
        // The winner's usage already folds candidates+judge.
        result["usage"] = usage_sum;
      }
      // Before the tasks that wait for it can start: a reader of the events
      // sees every result ahead of what is made from it.
      emit_end(picked, result);
      {
        std::unique_lock<std::mutex> lock(mutex);
        state.results[picked] = std::move(result);
        state.status[picked] = 2;
        state.steady_end_ms[picked] = steady_end_ms;
        if (generated) {
          state.prompt_sum += usage_sum.member_size("prompt_tokens");
          state.completion_sum += usage_sum.member_size("completion_tokens");
          state.thinking_sum += ThinkingTokens(usage_sum);
          state.cached_sum += cached_sum;
          state.task_ms_sum +=
              std::max<long long>(0, steady_end_ms - steady_start_ms);
        }
        if (status == "completed") {
          state.completed += 1;
        } else if (status == "cancelled") {
          state.cancelled += 1;
        } else if (status == "skipped") {
          state.skipped += 1;
        } else {
          state.failed += 1;
        }
        if (state.running > 0) {
          state.running -= 1;
        }
        --remaining;
      }
      cv.notify_all();
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(worker_count > 0 ? worker_count - 1 : 0);
  try {
    for (std::size_t i = 1; i < worker_count; ++i) {
      threads.emplace_back(worker);
    }
  } catch (...) {
    // Fewer workers than planned: the calling thread still drains.
  }
  worker();
  for (auto& thread : threads) {
    thread.join();
  }
  const long long wall_ms = SteadyMs(run_start);
  for (std::size_t i = 0; i < count; ++i) {
    output.results[i] = std::move(state.results[i]);
  }
  output.usage["prompt_tokens"] = state.prompt_sum;
  output.usage["completion_tokens"] = state.completion_sum;
  output.usage["total_tokens"] = state.prompt_sum + state.completion_sum;
  SetThinkingTokens(&output.usage, state.thinking_sum);
  json::Value orch_usage = json::Value::object();
  orch_usage["wall_ms"] = static_cast<long long>(wall_ms);
  orch_usage["task_ms_sum"] = state.task_ms_sum;
  orch_usage["max_parallel"] = state.max_parallel;
  orch_usage["cached_prompt_tokens"] = state.cached_sum;
  output.usage["orchestration"] = std::move(orch_usage);
  output.counts["total"] = count;
  output.counts["completed"] = state.completed;
  output.counts["failed"] = state.failed;
  output.counts["cancelled"] = state.cancelled;
  output.counts["skipped"] = state.skipped;
  return output;
}

}  // namespace superroc::server::orchestration
