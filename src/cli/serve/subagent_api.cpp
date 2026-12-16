#include "src/cli/serve/subagent_api.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <ctime>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/core/json.hpp"

namespace superroc::server {
namespace {

constexpr std::size_t kMaxTaskIdBytes = 128;

// Top-level fields a subagent request may carry beyond the batch
// fields. They are forwarded verbatim to every task's chat completion,
// so sampling and reasoning semantics stay identical to
// /v1/chat/completions instead of growing a second dialect.
constexpr std::string_view kSharedFields[] = {
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "min_keep",
    "seed",
    "repeat_penalty",
    "repeat_last_n",
    "frequency_penalty",
    "presence_penalty",
    "thinking",
    "reasoning_effort",
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "chat_template_kwargs",
    "cache_prompt",
    "stop",
};

long long Now() {
  return static_cast<long long>(std::time(nullptr));
}

std::string RandomId(std::string_view prefix) {
  static constexpr std::string_view kCharacters =
      "abcdefghijklmnopqrstuvwxyz0123456789";
  static thread_local std::mt19937 generator(std::random_device{}());
  std::uniform_int_distribution<std::size_t> distribution{
      0, kCharacters.size() - 1};
  std::string result(prefix);
  result.reserve(prefix.size() + 20);
  for (int index = 0; index < 20; ++index) {
    result.push_back(kCharacters[distribution(generator)]);
  }
  return result;
}

HttpResponse Error(int status, const char* reason, std::string message,
                   const char* code) {
  json::Value response = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = "invalid_request_error";
  error["code"] = code;
  response["error"] = std::move(error);
  return {.status = status, .reason = reason, .body = response.dump()};
}

HttpResponse BadRequest(std::string message, const char* code) {
  return Error(400, "Bad Request", std::move(message), code);
}

// Reads an optional positive-integer field. Null means absent, as on
// the chat endpoint. Returns false and sets *error on a bad value.
bool ReadPositiveSize(const json::Value& owner, const char* field,
                      std::optional<std::size_t>* output, std::string* error) {
  const json::Value* value = owner.find(field);
  if (value == nullptr || value->is_null()) {
    return true;
  }
  const double number = value->is_number() ? value->as_double() : 0.0;
  if (!value->is_number() || !std::isfinite(number) ||
      std::floor(number) != number || number < 1.0 ||
      number > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
    *error = "'" + std::string(field) + "' must be a positive integer";
    return false;
  }
  *output = value->as_size();
  return true;
}

bool IsKnownRole(std::string_view role) {
  return role == "system" || role == "developer" || role == "user" ||
         role == "assistant" || role == "tool";
}

// Structural pre-check of the shared context, so a malformed payload
// is refused before dispatch. The per-task chat parse stays
// authoritative for message details; this pass only rejects shapes
// that could never parse, plus image parts, which this endpoint does
// not accept (a task prompt is text, and the shared context follows).
std::optional<HttpResponse> ValidateSharedMessages(
    const json::Value& messages, const SubagentOptions& options) {
  if (messages.size() > options.max_shared_messages) {
    return BadRequest("'messages' exceeds the shared-context limit of " +
                          std::to_string(options.max_shared_messages),
                      "too_many_messages");
  }
  for (const auto& item : messages.items()) {
    if (!item.is_object() || !IsKnownRole(item.member_str("role"))) {
      return BadRequest(
          "shared messages require a system, developer, user, assistant, "
          "or tool role",
          "invalid_messages");
    }
    const json::Value* content = item.find("content");
    if (content == nullptr || content->is_null() || content->is_string()) {
      continue;
    }
    if (!content->is_array()) {
      return BadRequest(
          "shared message content must be a string, null, or an array of "
          "text parts",
          "invalid_messages");
    }
    for (const auto& part : content->items()) {
      const std::string type =
          part.is_object() ? part.member_str("type", "text") : "";
      if (type != "text" && type != "input_text") {
        return BadRequest(
            "shared message content parts must be text on this endpoint",
            "invalid_messages");
      }
    }
  }
  return std::nullopt;
}

struct TaskPlan {
  std::string id;
  std::string prompt;
  std::size_t max_tokens{0};
};

json::Value TaskErrorResult(const std::string& id, const char* status,
                            std::string message, std::string type,
                            std::string code) {
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = std::move(type);
  error["code"] = std::move(code);
  json::Value result = json::Value::object();
  result["id"] = id;
  result["status"] = status;
  result["error"] = std::move(error);
  return result;
}

// Maps one buffered chat response onto a task result. The chat
// handler already shaped both outcomes; this only re-keys them.
json::Value MapChatResponse(const TaskPlan& task,
                            const HttpResponse& response) {
  json::Value body;
  try {
    body = json::parse(response.body);
  } catch (...) {
    return TaskErrorResult(task.id, "failed", "generation failed",
                           "server_error", "generation_failed");
  }
  if (response.status != 200) {
    const json::Value* error = body.find("error");
    std::string message = "generation failed";
    std::string type = "server_error";
    std::string code = "generation_failed";
    if (error != nullptr && error->is_object()) {
      message = error->member_str("message", message);
      type = error->member_str("type", type);
      code = error->member_str("code", code);
    }
    const char* status = response.status == 499 ? "cancelled" : "failed";
    return TaskErrorResult(task.id, status, std::move(message), std::move(type),
                           std::move(code));
  }
  json::Value result = json::Value::object();
  result["id"] = task.id;
  result["status"] = "completed";
  const json::Value* choices = body.find("choices");
  if (choices != nullptr && choices->is_array() && !choices->empty()) {
    const json::Value& choice = choices->items().front();
    if (const json::Value* message = choice.find("message")) {
      if (const json::Value* reasoning = message->find("reasoning_content");
          reasoning != nullptr && reasoning->is_string()) {
        result["reasoning_content"] = reasoning->str();
      }
      const json::Value* content = message->find("content");
      result["content"] =
          content != nullptr && content->is_string() ? content->str() : "";
    }
    result["finish_reason"] = choice.member_str("finish_reason", "stop");
  } else {
    result["content"] = "";
    result["finish_reason"] = "stop";
  }
  if (const json::Value* usage = body.find("usage");
      usage != nullptr && usage->is_object()) {
    result["usage"] = *usage;
  }
  return result;
}

json::Value RunTask(const TaskPlan& task, const json::Value& shared,
                    const std::string& model, const HttpRequest& request,
                    TextGenerationBackend& backend) {
  json::Value body = shared;
  body["model"] = model;
  body["max_tokens"] = task.max_tokens;
  body["stream"] = false;
  json::Value user = json::Value::object();
  user["role"] = "user";
  user["content"] = task.prompt;
  body["messages"].push_back(std::move(user));

  HttpRequest inner;
  inner.method = "POST";
  inner.path = "/v1/chat/completions";
  inner.body = body.dump();
  inner.is_cancelled = request.is_cancelled;
  inner.client_id = request.client_id;
  inner.subagent = true;
  inner.request_id = request.request_id;
  try {
    return MapChatResponse(task, HandleOpenAiChat(inner, backend));
  } catch (const TextGenerationError& exception) {
    return TaskErrorResult(task.id, "failed", exception.what(), "server_error",
                           exception.stable_code());
  } catch (const std::length_error& exception) {
    return TaskErrorResult(task.id, "failed", exception.what(),
                           "invalid_request_error", "context_length_exceeded");
  } catch (const std::invalid_argument& exception) {
    return TaskErrorResult(task.id, "failed", exception.what(),
                           "invalid_request_error", "invalid_prompt");
  } catch (const std::exception& exception) {
    // Keep internal failure detail in the server log only, as the
    // streaming chat path does.
    Logger::Error("subagents", exception.what());
    return TaskErrorResult(task.id, "failed", "generation failed",
                           "server_error", "generation_failed");
  }
}

}  // namespace

HttpResponse HandleSubagents(const HttpRequest& request,
                             TextGenerationBackend& backend,
                             const SubagentOptions& options) {
  if (!options.enabled) {
    return Error(404, "Not Found", "no route for this path", "not_found");
  }
  json::Value body;
  try {
    body = json::parse(request.body);
  } catch (const std::exception& exception) {
    return BadRequest(exception.what(), "parse_error");
  }
  if (!body.is_object()) {
    return BadRequest("request body must be a JSON object", "invalid_body");
  }

  // Strict field set: anything else (stream:true, tools, response
  // formats, remote targets, ...) is refused before dispatch rather
  // than ignored.
  for (const auto& [field, value] : body.members()) {
    if (field == "model" || field == "messages" || field == "tasks" ||
        field == "max_tokens" || field == "max_total_completion_tokens") {
      continue;
    }
    if (field == "stream") {
      if (value.is_null() || (value.is_bool() && !value.as_bool())) {
        continue;
      }
      return BadRequest("streaming is not supported on this endpoint",
                        "unsupported_field");
    }
    bool shared_field = false;
    for (const std::string_view name : kSharedFields) {
      shared_field = shared_field || field == name;
    }
    if (!shared_field) {
      return BadRequest(
          "request field '" + field + "' is not supported on this endpoint",
          "unsupported_field");
    }
  }

  if (const auto* model = body.find("model");
      model != nullptr && !model->is_null() && !model->is_string()) {
    return BadRequest("'model' must be a string", "invalid_model");
  }
  const std::string model = body.member_str("model");
  if (model.empty()) {
    return BadRequest("'model' is required", "missing_model");
  }
  if (!AcceptAnyModelName() && model != backend.model_id()) {
    return Error(404, "Not Found",
                 "model '" + model + "' is not served by this process",
                 "model_not_found");
  }

  json::Value shared_messages = json::Value::array();
  if (const json::Value* messages = body.find("messages");
      messages != nullptr && !messages->is_null()) {
    if (!messages->is_array()) {
      return BadRequest("'messages' must be an array", "invalid_messages");
    }
    if (auto error = ValidateSharedMessages(*messages, options)) {
      return std::move(*error);
    }
    shared_messages = *messages;
  }

  const json::Value* tasks = body.find("tasks");
  if (tasks == nullptr || !tasks->is_array() || tasks->empty()) {
    return BadRequest("'tasks' must be a non-empty array", "missing_tasks");
  }
  if (tasks->size() > options.max_tasks) {
    return BadRequest("'tasks' exceeds the limit of " +
                          std::to_string(options.max_tasks) + " per request",
                      "too_many_tasks");
  }

  std::optional<std::size_t> request_max_tokens;
  std::optional<std::size_t> request_total;
  std::string number_error;
  if (!ReadPositiveSize(body, "max_tokens", &request_max_tokens,
                        &number_error) ||
      !ReadPositiveSize(body, "max_total_completion_tokens", &request_total,
                        &number_error)) {
    return BadRequest(number_error, "invalid_max_tokens");
  }
  if (request_total.has_value() &&
      *request_total > options.max_total_completion_tokens) {
    return BadRequest(
        "'max_total_completion_tokens' exceeds the server "
        "limit of " +
            std::to_string(options.max_total_completion_tokens),
        "invalid_max_tokens");
  }
  const std::size_t total_cap =
      std::min(request_total.value_or(options.max_total_completion_tokens),
               options.max_total_completion_tokens);

  std::vector<TaskPlan> plans;
  plans.reserve(tasks->size());
  std::unordered_set<std::string> seen_ids;
  std::size_t total_budget = 0;
  for (const auto& item : tasks->items()) {
    if (!item.is_object()) {
      return BadRequest("each task must be an object", "invalid_tasks");
    }
    for (const auto& [field, unused] : item.members()) {
      (void)unused;
      if (field != "id" && field != "prompt" && field != "max_tokens") {
        return BadRequest(
            "task field '" + field + "' is not supported on this endpoint",
            "unsupported_field");
      }
    }
    const json::Value* id = item.find("id");
    if (id == nullptr || !id->is_string() || id->str().empty() ||
        id->str().size() > kMaxTaskIdBytes) {
      return BadRequest("each task requires an 'id' string of 1 to " +
                            std::to_string(kMaxTaskIdBytes) + " bytes",
                        "invalid_task_id");
    }
    for (const unsigned char c : id->str()) {
      if (c < 0x20 || c == 0x7f) {
        return BadRequest("task 'id' must not contain control characters",
                          "invalid_task_id");
      }
    }
    if (!seen_ids.insert(id->str()).second) {
      return BadRequest("duplicate task id '" + id->str() + "'",
                        "duplicate_task_id");
    }
    const json::Value* prompt = item.find("prompt");
    if (prompt == nullptr || !prompt->is_string() || prompt->str().empty()) {
      return BadRequest(
          "task '" + id->str() + "' requires a non-empty 'prompt' string",
          "invalid_task_prompt");
    }
    if (prompt->str().size() > options.max_task_prompt_bytes) {
      return BadRequest("task '" + id->str() +
                            "' prompt exceeds the limit "
                            "of " +
                            std::to_string(options.max_task_prompt_bytes) +
                            " bytes",
                        "invalid_task_prompt");
    }
    std::optional<std::size_t> task_max_tokens;
    if (!ReadPositiveSize(item, "max_tokens", &task_max_tokens,
                          &number_error)) {
      return BadRequest(number_error, "invalid_max_tokens");
    }
    std::size_t effective = task_max_tokens.value_or(
        request_max_tokens.value_or(backend.sampling_defaults().max_tokens));
    if (effective == 0) {
      effective = options.max_completion_tokens_per_task;
    }
    if (effective > options.max_completion_tokens_per_task) {
      return BadRequest(
          "task '" + id->str() + "' exceeds the per-task limit of " +
              std::to_string(options.max_completion_tokens_per_task) +
              " tokens",
          "invalid_max_tokens");
    }
    if (effective > total_cap - std::min(total_budget, total_cap)) {
      return BadRequest(
          "the sum of task token limits exceeds the aggregate limit of " +
              std::to_string(total_cap),
          "token_budget_exceeded");
    }
    total_budget += effective;
    plans.push_back({id->str(), prompt->str(), effective});
  }

  // Fail fast on shared controls every task would reject identically.
  // The per-task chat parse remains authoritative.
  sampling::SamplingConfig validated_sampling;
  if (const auto sampling_error = ParseSamplingConfig(
          body, backend.sampling_defaults().Resolve(std::nullopt),
          &validated_sampling)) {
    return BadRequest(sampling_error->message, sampling_error->code.c_str());
  }
  std::vector<std::string> validated_stop;
  if (const auto stop_error = ParseStopSequences(
          body.find("stop"), StopSequenceFormat::kOpenAi, &validated_stop)) {
    return BadRequest(*stop_error, "invalid_stop");
  }
  if (const auto* cache_prompt = body.find("cache_prompt");
      cache_prompt != nullptr && !cache_prompt->is_null() &&
      !cache_prompt->is_bool()) {
    return BadRequest("'cache_prompt' must be a boolean",
                      "invalid_cache_prompt");
  }

  // The shared part of every task body. Each task copies it before
  // adding its own prompt, so the shared context is never mutated by
  // dispatch and no task history can leak into another.
  json::Value shared = json::Value::object();
  shared["messages"] = shared_messages;
  for (const std::string_view name : kSharedFields) {
    if (const json::Value* value = body.find(std::string(name));
        value != nullptr && !value->is_null()) {
      shared[std::string(name)] = *value;
    }
  }

  const auto cancelled = [&request] {
    return request.is_cancelled && request.is_cancelled();
  };
  std::vector<json::Value> results(plans.size());
  std::atomic<std::size_t> next{0};
  const auto work = [&] {
    for (;;) {
      const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= plans.size()) {
        return;
      }
      if (cancelled()) {
        results[index] =
            TaskErrorResult(plans[index].id, "cancelled", "request cancelled",
                            "server_error", "cancelled");
        continue;
      }
      results[index] = RunTask(plans[index], shared, model, request, backend);
    }
  };
  const std::size_t workers = std::min(options.max_concurrency, plans.size());
  if (workers <= 1) {
    work();
  } else {
    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    try {
      for (std::size_t i = 1; i < workers; ++i) {
        threads.emplace_back(work);
      }
    } catch (...) {
      // Fewer workers than planned: the calling thread still drains
      // the shared index, so every task reaches a result.
    }
    work();
    for (auto& thread : threads) {
      thread.join();
    }
  }

  std::size_t completed = 0;
  std::size_t failed = 0;
  std::size_t cancelled_count = 0;
  std::size_t prompt_tokens = 0;
  std::size_t completion_tokens = 0;
  json::Value results_json = json::Value::array();
  for (auto& result : results) {
    const std::string status = result.member_str("status");
    if (status == "completed") {
      ++completed;
      if (const json::Value* usage = result.find("usage")) {
        prompt_tokens += usage->member_size("prompt_tokens");
        completion_tokens += usage->member_size("completion_tokens");
      }
    } else if (status == "cancelled") {
      ++cancelled_count;
    } else {
      ++failed;
    }
    results_json.push_back(std::move(result));
  }

  json::Value response = json::Value::object();
  response["id"] = RandomId("subagents-");
  response["object"] = "subagents.batch";
  response["created"] = Now();
  response["model"] = backend.model_id();
  response["results"] = std::move(results_json);
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = prompt_tokens;
  usage["completion_tokens"] = completion_tokens;
  usage["total_tokens"] = prompt_tokens + completion_tokens;
  response["usage"] = std::move(usage);
  json::Value counts = json::Value::object();
  counts["total"] = plans.size();
  counts["completed"] = completed;
  counts["failed"] = failed;
  counts["cancelled"] = cancelled_count;
  response["counts"] = std::move(counts);

  return {
      .status = 200,
      .reason = "OK",
      .body = response.dump(),
      .log_details = "subagents tasks=" + std::to_string(plans.size()) +
                     " completed=" + std::to_string(completed) +
                     " failed=" + std::to_string(failed) +
                     " cancelled=" + std::to_string(cancelled_count) +
                     " prompt_tokens=" + std::to_string(prompt_tokens) +
                     " completion_tokens=" + std::to_string(completion_tokens),
  };
}

}  // namespace superroc::server
