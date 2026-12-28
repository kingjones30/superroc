#include "src/cli/serve/subagent_api.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/orchestration.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"

namespace superroc::server {
namespace {

constexpr std::size_t kMaxTaskIdBytes = 128;

// Top-level fields a subagent request may carry beyond the batch
// fields. They are forwarded verbatim to every task's chat completion,
// so sampling semantics stay identical to /v1/chat/completions instead of
// growing a second dialect. The thinking fields of that endpoint
// (ReasoningFieldNames) are accepted too; WriteReasoning puts
// them into the task's body.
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
    "cache_prompt",
    "stop",
};

bool IsReasoningField(std::string_view field) {
  const auto& names = ReasoningFieldNames();
  return std::find(names.begin(), names.end(), field) != names.end();
}

// Puts the thinking settings of a request and one of its tasks into the task's
// chat body.
bool WriteReasoning(const json::Value& request, const json::Value& task,
                    json::Value* chat, const ReasoningOptions& defaults,
                    std::string* error) {
  std::vector<std::string> notes;
  const bool read = WriteMergedReasoningFields(
      request, task, chat, &notes, error, ReasoningFormat::kChat,
      defaults.maker, defaults.think_when_stuck.has_value());
  LogReasoningNotes(notes);
  return read;
}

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

HttpResponse OverBudget(std::size_t total_cap) {
  return BadRequest(
      "the token limits of the tasks do not fit into " +
          std::to_string(total_cap) +
          " tokens together: lower 'max_tokens' of the request or of its tasks,"
          " or start the server with a higher --subagents-max-total-tokens",
      "token_budget_exceeded");
}

// The most a task without a limit of its own gets: the server's default for
// new tokens (0: none), within the limit of one task.
std::size_t DefaultTaskLimit(const TextGenerationBackend& backend,
                             const SubagentOptions& options) {
  const std::size_t server = backend.sampling_defaults().max_tokens;
  return server == 0 ? options.max_completion_tokens_per_task
                     : std::min(server, options.max_completion_tokens_per_task);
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

// Runs each task of a plan as an ordinary chat request of the same client,
// inside the process. The one way for every batch route, streamed or not.
orchestration::ChatFn TaskChat(const HttpRequest& request,
                               TextGenerationBackend& backend) {
  return
      [&backend, client_id = request.client_id,
       request_id = request.request_id](
          const json::Value& chat_body, const orchestration::DeltaFn& on_delta,
          const std::function<bool()>& cancelled) {
        HttpRequest inner;
        inner.method = "POST";
        inner.path = "/v1/chat/completions";
        inner.body = chat_body.dump();
        inner.is_cancelled = cancelled;
        inner.client_id = client_id;
        inner.subagent = true;
        inner.request_id = request_id;
        return RunTaskChat(inner, backend, on_delta);
      };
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
    bool shared_field = IsReasoningField(field);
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
  std::vector<std::size_t> limits;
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
    // 0: shared out below.
    const std::size_t limit =
        task_max_tokens.value_or(request_max_tokens.value_or(0));
    if (limit > options.max_completion_tokens_per_task) {
      return BadRequest(
          "task '" + id->str() + "' exceeds the per-task limit of " +
              std::to_string(options.max_completion_tokens_per_task) +
              " tokens",
          "invalid_max_tokens");
    }
    limits.push_back(limit);
    plans.push_back({id->str(), prompt->str(), 0});
  }
  if (!orchestration::ShareTokenBudget(
          total_cap, DefaultTaskLimit(backend, options),
          std::vector<int>(limits.size(), 1), &limits)) {
    return OverBudget(total_cap);
  }
  for (std::size_t i = 0; i < plans.size(); ++i) {
    plans[i].max_tokens = limits[i];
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
  if (std::string error;
      !WriteReasoning(body, json::Value::object(), &shared,
                      backend.reasoning_defaults(), &error)) {
    return BadRequest(std::move(error), "invalid_reasoning");
  }

  // Same execution as orchestrations: independent tasks over the shared
  // executor. The extras it adds (depends_on, started_ms, finished_ms) are
  // left out of the reply below.
  orchestration::Plan orch_plan;
  orch_plan.tasks.reserve(plans.size());
  orch_plan.max_concurrency = options.max_concurrency;
  orch_plan.max_total_tokens = options.max_total_completion_tokens;
  for (const auto& task : plans) {
    orchestration::Task entry;
    entry.id = task.id;
    entry.body = shared;
    entry.body["model"] = model;
    entry.body["max_tokens"] = task.max_tokens;
    entry.body["stream"] = false;
    json::Value user = json::Value::object();
    user["role"] = "user";
    user["content"] = task.prompt;
    entry.body["messages"].push_back(std::move(user));
    entry.max_tokens = task.max_tokens;
    entry.best_of = 1;
    orch_plan.tasks.push_back(std::move(entry));
  }
  orchestration::Result orch_result = orchestration::Run(
      orch_plan, TaskChat(request, backend), nullptr, request.is_cancelled);
  std::size_t completed = 0;
  std::size_t failed = 0;
  std::size_t cancelled_count = 0;
  std::size_t prompt_tokens = 0;
  std::size_t completion_tokens = 0;
  std::size_t thinking_tokens = 0;
  json::Value results_json = json::Value::array();
  for (auto& full : orch_result.results) {
    json::Value result = json::Value::object();
    const std::string status = full.member_str("status");
    result["id"] = full.member_str("id");
    result["status"] = status;
    if (status == "completed") {
      ++completed;
    } else if (status == "cancelled") {
      ++cancelled_count;
    } else {
      ++failed;
    }
    if (const json::Value* error = full.find("error")) {
      result["error"] = *error;
    }
    // A reply without a text is failed and still says what it holds.
    if (const json::Value* usage = full.find("usage")) {
      if (const json::Value* reasoning = full.find("reasoning_content")) {
        result["reasoning_content"] = *reasoning;
      }
      result["content"] = full.member_str("content");
      result["finish_reason"] = full.member_str("finish_reason", "stop");
      result["usage"] = *usage;
      prompt_tokens += usage->member_size("prompt_tokens");
      completion_tokens += usage->member_size("completion_tokens");
      thinking_tokens += orchestration::ThinkingTokens(*usage);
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
  orchestration::SetThinkingTokens(&usage, thinking_tokens);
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

namespace {

// Orchestration placeholders: {{ID}} or {{ID.field}}. Returns the IDs
// referenced in text (field part stripped).
std::vector<std::string> FindPlaceholders(const std::string& text) {
  std::vector<std::string> ids;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t open = text.find("{{", pos);
    if (open == std::string::npos) {
      break;
    }
    const std::size_t close = text.find("}}", open + 2);
    if (close == std::string::npos) {
      break;
    }
    std::string inner = text.substr(open + 2, close - (open + 2));
    if (!inner.empty()) {
      if (const std::size_t dot = inner.find('.'); dot != std::string::npos) {
        inner = inner.substr(0, dot);
      }
      if (!inner.empty()) {
        ids.push_back(inner);
      }
    }
    pos = close + 2;
  }
  return ids;
}

void CollectTaskText(const json::Value& task, std::vector<std::string>* out) {
  if (const json::Value* prompt = task.find("prompt");
      prompt != nullptr && prompt->is_string()) {
    out->push_back(prompt->str());
  }
  if (const json::Value* system = task.find("system");
      system != nullptr && system->is_string()) {
    out->push_back(system->str());
  }
  if (const json::Value* judge = task.find("judge");
      judge != nullptr && judge->is_string()) {
    // The judge text is appended after candidates, not substituted, but a
    // placeholder there still names a dependency the task reads. Validation
    // covers prompt/messages/system only; judge text stays literal.
    (void)judge;
  }
  if (const json::Value* messages = task.find("messages");
      messages != nullptr && messages->is_array()) {
    for (const auto& message : messages->items()) {
      if (!message.is_object()) {
        continue;
      }
      for (const auto& [field, value] : message.members()) {
        if (value.is_string()) {
          out->push_back(value.str());
        } else if (value.is_array()) {
          for (const auto& part : value.items()) {
            if (part.is_string()) {
              out->push_back(part.str());
            } else if (part.is_object()) {
              for (const auto& [pf, pv] : part.members()) {
                if (pv.is_string()) {
                  out->push_back(pv.str());
                }
              }
            }
          }
        }
      }
    }
  }
}

// "developer" is the other name of the same turn.
bool IsSystemMessage(const json::Value& message) {
  const std::string role =
      message.is_object() ? message.member_str("role") : "";
  return role == "system" || role == "developer";
}

}  // namespace

HttpResponse HandleOrchestrations(const HttpRequest& request,
                                  TextGenerationBackend& backend,
                                  const SubagentOptions& options,
                                  bool literal_text) {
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
  // tools come later: refused anywhere they appear.
  if (body.contains("tools")) {
    return BadRequest("'tools' is not supported on this endpoint",
                      "unsupported_field");
  }
  constexpr std::string_view kTopFields[] = {
      "model",
      "messages",
      "tasks",
      "final",
      "stream",
      "max_concurrency",
      "max_tokens",
      "timeout_ms",
      "max_total_completion_tokens",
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
      "cache_prompt",
      "stop",
  };
  for (const auto& [field, value] : body.members()) {
    (void)value;
    bool known = IsReasoningField(field);
    for (const std::string_view name : kTopFields) {
      known = known || field == name;
    }
    if (!known) {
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
  bool stream = false;
  if (const json::Value* stream_value = body.find("stream");
      stream_value != nullptr && !stream_value->is_null()) {
    if (!stream_value->is_bool()) {
      return BadRequest("'stream' must be a boolean", "invalid_stream");
    }
    stream = stream_value->as_bool();
  }
  std::optional<std::size_t> request_max_tokens;
  std::optional<std::size_t> request_total;
  std::optional<std::size_t> request_concurrency;
  std::optional<std::size_t> request_timeout_ms;
  std::string number_error;
  if (!ReadPositiveSize(body, "max_tokens", &request_max_tokens,
                        &number_error) ||
      !ReadPositiveSize(body, "max_total_completion_tokens", &request_total,
                        &number_error) ||
      !ReadPositiveSize(body, "max_concurrency", &request_concurrency,
                        &number_error) ||
      !ReadPositiveSize(body, "timeout_ms", &request_timeout_ms,
                        &number_error)) {
    return BadRequest(number_error, "invalid_max_tokens");
  }
  if (request_concurrency.has_value() &&
      (*request_concurrency == 0 ||
       *request_concurrency > options.max_concurrency)) {
    return BadRequest("'max_concurrency' exceeds the server limit of " +
                          std::to_string(options.max_concurrency),
                      "invalid_max_concurrency");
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
  const std::size_t effective_concurrency =
      request_concurrency.value_or(options.max_concurrency);
  std::chrono::milliseconds timeout = options.timeout;
  if (request_timeout_ms.has_value()) {
    timeout = std::chrono::milliseconds(*request_timeout_ms);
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
  const json::Value* tasks_value = body.find("tasks");
  if (tasks_value == nullptr || !tasks_value->is_array() ||
      tasks_value->empty()) {
    return BadRequest("'tasks' must be a non-empty array", "missing_tasks");
  }
  const json::Value* final_value = body.find("final");
  const bool has_final = final_value != nullptr && !final_value->is_null();
  if (has_final && !final_value->is_object()) {
    return BadRequest("'final' must be an object", "invalid_tasks");
  }
  if (tasks_value->size() + (has_final ? 1 : 0) > options.max_tasks) {
    return BadRequest("'tasks' exceeds the limit of " +
                          std::to_string(options.max_tasks) + " per request",
                      "too_many_tasks");
  }
  constexpr std::string_view kTaskFields[] = {
      "id",
      "prompt",
      "messages",
      "system",
      "depends_on",
      "max_tokens",
      "best_of",
      "judge",
      "references",
      "response_format",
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
      "cache_prompt",
      "stop",
  };
  struct RawTask {
    json::Value item;
    bool is_final{false};
  };
  std::vector<RawTask> raw;
  raw.reserve(tasks_value->size() + (has_final ? 1 : 0));
  for (const auto& item : tasks_value->items()) {
    RawTask entry;
    entry.item = item;
    entry.is_final = false;
    raw.push_back(std::move(entry));
  }
  if (has_final) {
    RawTask entry;
    entry.item = *final_value;
    entry.is_final = true;
    raw.push_back(std::move(entry));
  }
  std::unordered_set<std::string> seen_ids;
  std::vector<std::string> ordered_ids;
  ordered_ids.reserve(raw.size());
  for (auto& entry : raw) {
    const json::Value& item = entry.item;
    if (!item.is_object()) {
      return BadRequest("each task must be an object", "invalid_tasks");
    }
    if (item.contains("tools")) {
      return BadRequest("'tools' is not supported on this endpoint",
                        "unsupported_field");
    }
    for (const auto& [field, unused] : item.members()) {
      (void)unused;
      bool known = IsReasoningField(field);
      for (const std::string_view name : kTaskFields) {
        known = known || field == name;
      }
      if (!known) {
        return BadRequest(
            "task field '" + field + "' is not supported on this endpoint",
            "unsupported_field");
      }
    }
    std::string id;
    if (const json::Value* id_value = item.find("id");
        id_value != nullptr && !id_value->is_null()) {
      if (!id_value->is_string()) {
        return BadRequest("task 'id' must be a string", "invalid_task_id");
      }
      id = id_value->str();
    } else if (entry.is_final) {
      id = "final";
    } else {
      return BadRequest("each task requires an 'id' string", "invalid_task_id");
    }
    if (id.empty() || id.size() > kMaxTaskIdBytes) {
      return BadRequest("each task requires an 'id' string of 1 to " +
                            std::to_string(kMaxTaskIdBytes) + " bytes",
                        "invalid_task_id");
    }
    for (const unsigned char c : id) {
      if (c < 0x20 || c == 0x7f) {
        return BadRequest("task 'id' must not contain control characters",
                          "invalid_task_id");
      }
    }
    if (!seen_ids.insert(id).second) {
      return BadRequest("duplicate task id '" + id + "'", "duplicate_task_id");
    }
    ordered_ids.push_back(id);
    entry.item["id"] = id;
  }
  std::vector<std::vector<std::string>> all_deps(raw.size());
  std::vector<int> all_best_of(raw.size(), 1);
  std::vector<std::size_t> all_limits(raw.size(), 0);
  std::vector<bool> all_references(raw.size(), !literal_text);
  std::vector<std::string> all_judge(raw.size());
  for (std::size_t t = 0; t < raw.size(); ++t) {
    const json::Value& item = raw[t].item;
    const std::string& id = ordered_ids[t];
    const bool has_prompt = item.contains("prompt");
    const bool has_messages = item.contains("messages");
    if (has_prompt == has_messages) {
      return BadRequest(
          "task '" + id + "' requires exactly one of 'prompt' or 'messages'",
          "invalid_tasks");
    }
    if (has_prompt) {
      const json::Value* prompt = item.find("prompt");
      if (prompt == nullptr || !prompt->is_string() || prompt->str().empty()) {
        return BadRequest(
            "task '" + id + "' requires a non-empty 'prompt' string",
            "invalid_task_prompt");
      }
      if (prompt->str().size() > options.max_task_prompt_bytes) {
        return BadRequest("task '" + id + "' prompt exceeds the limit of " +
                              std::to_string(options.max_task_prompt_bytes) +
                              " bytes",
                          "invalid_task_prompt");
      }
    } else {
      const json::Value* messages = item.find("messages");
      if (messages == nullptr || !messages->is_array() || messages->empty()) {
        return BadRequest(
            "task '" + id + "' requires a non-empty 'messages' array",
            "invalid_tasks");
      }
      if (messages->size() > options.max_shared_messages) {
        return BadRequest("'messages' exceeds the shared-context limit",
                          "too_many_messages");
      }
      std::size_t text_bytes = 0;
      for (const auto& message : messages->items()) {
        if (!message.is_object() || !IsKnownRole(message.member_str("role"))) {
          return BadRequest("task '" + id + "' messages require a known role",
                            "invalid_messages");
        }
        const json::Value* content = message.find("content");
        if (content == nullptr || content->is_null()) {
          continue;
        }
        if (content->is_string()) {
          text_bytes += content->str().size();
          continue;
        }
        if (!content->is_array()) {
          return BadRequest(
              "task '" + id + "' message content must be a string",
              "invalid_messages");
        }
        for (const auto& part : content->items()) {
          if (!part.is_object()) {
            return BadRequest("task '" + id + "' message parts must be text",
                              "invalid_messages");
          }
          const std::string type = part.member_str("type", "text");
          if (type != "text" && type != "input_text") {
            return BadRequest("task '" + id + "' message parts must be text",
                              "invalid_messages");
          }
          if (const json::Value* text = part.find("text");
              text != nullptr && text->is_string()) {
            text_bytes += text->str().size();
          }
        }
      }
      if (text_bytes > options.max_task_prompt_bytes) {
        return BadRequest("task '" + id + "' messages exceed the limit of " +
                              std::to_string(options.max_task_prompt_bytes) +
                              " bytes",
                          "invalid_task_prompt");
      }
    }
    if (const json::Value* system = item.find("system");
        system != nullptr && !system->is_null()) {
      if (!system->is_string() || system->str().empty()) {
        return BadRequest(
            "task '" + id + "' 'system' must be a non-empty string",
            "invalid_tasks");
      }
      if (system->str().size() > options.max_task_prompt_bytes) {
        return BadRequest("task '" + id + "' system exceeds the limit",
                          "invalid_task_prompt");
      }
    }
    if (const json::Value* response_format = item.find("response_format");
        response_format != nullptr && !response_format->is_null()) {
      if (!response_format->is_object()) {
        return BadRequest(
            "task '" + id + "' 'response_format' must be an object",
            "invalid_response_format");
      }
    }
    if (const json::Value* judge = item.find("judge");
        judge != nullptr && !judge->is_null()) {
      if (!judge->is_string() || judge->str().empty()) {
        return BadRequest(
            "task '" + id + "' 'judge' must be a non-empty string",
            "invalid_judge");
      }
      all_judge[t] = judge->str();
    }
    int best_of = 1;
    if (const json::Value* best = item.find("best_of");
        best != nullptr && !best->is_null()) {
      if (!best->is_number()) {
        return BadRequest("task '" + id + "' 'best_of' must be an integer 1..4",
                          "invalid_best_of");
      }
      const double number = best->as_double();
      if (std::floor(number) != number || number < 1.0 || number > 4.0) {
        return BadRequest("task '" + id + "' 'best_of' must be an integer 1..4",
                          "invalid_best_of");
      }
      best_of = static_cast<int>(number);
      if (static_cast<std::size_t>(best_of) > options.max_best_of) {
        return BadRequest("task '" + id + "' 'best_of' exceeds the limit",
                          "invalid_best_of");
      }
    }
    all_best_of[t] = best_of;
    if (const json::Value* references = item.find("references");
        references != nullptr && !references->is_null()) {
      if (!references->is_bool()) {
        return BadRequest("task '" + id + "' 'references' must be a boolean",
                          "invalid_tasks");
      }
      all_references[t] = all_references[t] && references->as_bool();
    }
    std::vector<std::string> deps;
    if (const json::Value* depends = item.find("depends_on");
        depends != nullptr && !depends->is_null()) {
      if (!depends->is_array()) {
        return BadRequest("task '" + id + "' 'depends_on' must be an array",
                          "invalid_tasks");
      }
      for (const auto& dep : depends->items()) {
        if (!dep.is_string() || dep.str().empty()) {
          return BadRequest(
              "task '" + id + "' 'depends_on' entries must be strings",
              "invalid_tasks");
        }
        deps.push_back(dep.str());
      }
    }
    all_deps[t] = std::move(deps);
    std::optional<std::size_t> task_max;
    if (!ReadPositiveSize(item, "max_tokens", &task_max, &number_error)) {
      return BadRequest(number_error, "invalid_max_tokens");
    }
    // 0: shared out below.
    const std::size_t limit = task_max.value_or(request_max_tokens.value_or(0));
    if (limit > options.max_completion_tokens_per_task) {
      return BadRequest(
          "task '" + id + "' exceeds the per-task limit of " +
              std::to_string(options.max_completion_tokens_per_task) +
              " tokens",
          "invalid_max_tokens");
    }
    all_limits[t] = limit;
  }
  // A task whose text names another one waits for it, listed in depends_on or
  // not. Braces that name no task of the plan are a typing mistake, or the task
  // carries somebody else's text and has to say so.
  const std::unordered_set<std::string> known_ids(ordered_ids.begin(),
                                                  ordered_ids.end());
  std::vector<std::vector<std::string>> named(raw.size());
  for (std::size_t t = 0; t < raw.size(); ++t) {
    if (!all_references[t]) {
      continue;
    }
    std::vector<std::string> texts;
    CollectTaskText(raw[t].item, &texts);
    for (const auto& text : texts) {
      for (const auto& ref : FindPlaceholders(text)) {
        if (!known_ids.contains(ref)) {
          return BadRequest(
              "task '" + ordered_ids[t] + "': '{{" + ref +
                  "}}' names no task of this plan (set \"references\": false "
                  "on the task when its text holds braces of its own)",
              "bad_reference");
        }
        if (std::ranges::find(named[t], ref) == named[t].end()) {
          named[t].push_back(ref);
        }
      }
    }
  }
  const auto wait_for_named = [&](std::size_t t) {
    for (const auto& ref : named[t]) {
      if (std::ranges::find(all_deps[t], ref) == all_deps[t].end()) {
        all_deps[t].push_back(ref);
      }
    }
  };
  for (std::size_t t = 0; t + (has_final ? 1 : 0) < raw.size(); ++t) {
    wait_for_named(t);
  }
  // The final task defaults to depending on every sink (tasks nothing else
  // depends on) when depends_on is absent.
  if (has_final) {
    const std::size_t final_index = raw.size() - 1;
    const json::Value* depends = raw[final_index].item.find("depends_on");
    if (depends == nullptr || depends->is_null()) {
      std::unordered_set<std::string> depended;
      for (std::size_t t = 0; t + 1 < raw.size(); ++t) {
        for (const auto& dep : all_deps[t]) {
          depended.insert(dep);
        }
      }
      std::vector<std::string> sinks;
      for (std::size_t t = 0; t + 1 < raw.size(); ++t) {
        if (!depended.contains(ordered_ids[t])) {
          sinks.push_back(ordered_ids[t]);
        }
      }
      all_deps[final_index] = std::move(sinks);
    }
    wait_for_named(final_index);
  }
  std::unordered_map<std::string, std::size_t> id_index;
  for (std::size_t t = 0; t < ordered_ids.size(); ++t) {
    id_index[ordered_ids[t]] = t;
  }
  for (std::size_t t = 0; t < raw.size(); ++t) {
    for (const auto& dep : all_deps[t]) {
      if (!id_index.contains(dep)) {
        return BadRequest("unknown dependency '" + dep + "'",
                          "unknown_dependency");
      }
      if (dep == ordered_ids[t]) {
        return BadRequest("task '" + ordered_ids[t] + "' depends on itself",
                          "dependency_cycle");
      }
    }
  }
  // Cycle detection (iterative DFS). Names the ids on the cycle.
  {
    std::vector<int> color(raw.size(), 0);
    std::vector<std::size_t> stack;
    std::string cycle_names;
    const std::function<bool(std::size_t)> visit = [&](std::size_t node) {
      color[node] = 1;
      stack.push_back(node);
      for (const auto& dep : all_deps[node]) {
        const std::size_t next = id_index[dep];
        if (color[next] == 1) {
          cycle_names.clear();
          bool in_cycle = false;
          for (const std::size_t member : stack) {
            if (member == next) {
              in_cycle = true;
            }
            if (in_cycle) {
              if (!cycle_names.empty()) {
                cycle_names += ",";
              }
              cycle_names += ordered_ids[member];
            }
          }
          if (!cycle_names.empty()) {
            cycle_names += ",";
          }
          cycle_names += ordered_ids[next];
          return true;
        }
        if (color[next] == 0 && visit(next)) {
          return true;
        }
      }
      stack.pop_back();
      color[node] = 2;
      return false;
    };
    for (std::size_t t = 0; t < raw.size(); ++t) {
      if (color[t] == 0 && visit(t)) {
        return BadRequest("dependency cycle: " + cycle_names,
                          "dependency_cycle");
      }
    }
  }
  // Shared controls every task would reject identically are validated per
  // task on the merged body, so a bad per-task value fails the request
  // before any dispatch.
  json::Value shared_base = json::Value::object();
  for (const std::string_view name : kSharedFields) {
    if (const json::Value* value = body.find(std::string(name));
        value != nullptr && !value->is_null()) {
      shared_base[std::string(name)] = *value;
    }
  }
  std::string reasoning_error;
  const auto reasoning = backend.reasoning_defaults();
  if (json::Value checked; !WriteReasoning(
          body, json::Value::object(), &checked, reasoning, &reasoning_error)) {
    return BadRequest(std::move(reasoning_error), "invalid_reasoning");
  }
  for (std::size_t t = 0; t < raw.size(); ++t) {
    if (json::Value checked; !WriteReasoning(body, raw[t].item, &checked,
                                             reasoning, &reasoning_error)) {
      return BadRequest("task '" + ordered_ids[t] + "': " + reasoning_error,
                        "invalid_reasoning");
    }
    json::Value merged = shared_base;
    for (const std::string_view name : kSharedFields) {
      if (const json::Value* value = raw[t].item.find(std::string(name));
          value != nullptr && !value->is_null()) {
        merged[std::string(name)] = *value;
      }
    }
    if (const json::Value* stop = raw[t].item.find("stop");
        stop != nullptr && !stop->is_null()) {
      merged["stop"] = *stop;
    } else if (const json::Value* stop = body.find("stop");
               stop != nullptr && !stop->is_null()) {
      merged["stop"] = *stop;
    }
    sampling::SamplingConfig validated_sampling;
    if (const auto sampling_error = ParseSamplingConfig(
            merged, backend.sampling_defaults().Resolve(std::nullopt),
            &validated_sampling)) {
      return BadRequest(sampling_error->message, sampling_error->code.c_str());
    }
    const json::Value* stop_value = merged.find("stop");
    std::vector<std::string> validated_stop;
    if (const auto stop_error = ParseStopSequences(
            stop_value, StopSequenceFormat::kOpenAi, &validated_stop)) {
      return BadRequest(*stop_error, "invalid_stop");
    }
    if (const json::Value* cache_prompt = raw[t].item.find("cache_prompt");
        cache_prompt != nullptr && !cache_prompt->is_null()) {
      if (!cache_prompt->is_bool()) {
        return BadRequest("'cache_prompt' must be a boolean",
                          "invalid_cache_prompt");
      }
    } else if (const auto* cache_prompt = body.find("cache_prompt");
               cache_prompt != nullptr && !cache_prompt->is_null() &&
               !cache_prompt->is_bool()) {
      return BadRequest("'cache_prompt' must be a boolean",
                        "invalid_cache_prompt");
    }
  }
  const auto judge = orchestration::JudgeOf(reasoning.maker);
  if (!orchestration::ShareTokenBudget(
          total_cap, DefaultTaskLimit(backend, options), all_best_of,
          &all_limits, judge.max_tokens)) {
    return OverBudget(total_cap);
  }
  // Build the executor plan. Task body = shared messages + system handling
  // + task messages/prompt; task values win over request values.
  const bool shared_has_system =
      std::any_of(shared_messages.items().begin(),
                  shared_messages.items().end(), IsSystemMessage);
  orchestration::Plan orch_plan;
  orch_plan.tasks.reserve(raw.size());
  orch_plan.max_concurrency = effective_concurrency;
  orch_plan.max_total_tokens = total_cap;
  orch_plan.judge = judge;
  orch_plan.deadline = timeout;
  for (std::size_t t = 0; t < raw.size(); ++t) {
    const json::Value& item = raw[t].item;
    orchestration::Task task;
    task.id = ordered_ids[t];
    task.depends_on = all_deps[t];
    task.max_tokens = all_limits[t];
    task.references = all_references[t];
    task.best_of = all_best_of[t];
    task.judge = all_judge[t];
    json::Value chat_body = json::Value::object();
    chat_body["model"] = model;
    json::Value messages = json::Value::array();
    for (const auto& message : shared_messages.items()) {
      messages.push_back(message);
    }
    task.own_from = messages.size();
    if (const json::Value* system = item.find("system");
        system != nullptr && !system->is_null()) {
      const std::string system_text = system->str();
      if (!shared_has_system) {
        json::Value first = json::Value::object();
        first["role"] = "system";
        first["content"] = system_text;
        json::Value reordered = json::Value::array();
        reordered.push_back(std::move(first));
        for (const auto& message : messages.items()) {
          reordered.push_back(message);
        }
        messages = std::move(reordered);
        task.own_from += 1;
        task.own_system = 0;
      } else {
        json::Value updated = json::Value::array();
        bool patched = false;
        for (const auto& message : messages.items()) {
          if (!patched && IsSystemMessage(message)) {
            json::Value patched_message = message;
            json::Value& content = patched_message["content"];
            task.own_system = updated.size();
            if (content.is_array()) {
              task.own_system_at = content.size();
              // The parts of a message are joined as they are.
              json::Value part = json::Value::object();
              part["type"] = "text";
              part["text"] = "\n\n" + system_text;
              content.push_back(std::move(part));
            } else {
              const std::string shared_text =
                  content.is_string() ? content.str() : std::string();
              task.own_system_at = shared_text.size();
              content = shared_text + "\n\n" + system_text;
            }
            updated.push_back(std::move(patched_message));
            patched = true;
          } else {
            updated.push_back(message);
          }
        }
        messages = std::move(updated);
      }
    }
    if (const json::Value* prompt = item.find("prompt");
        prompt != nullptr && !prompt->is_null()) {
      json::Value user = json::Value::object();
      user["role"] = "user";
      user["content"] = prompt->str();
      messages.push_back(std::move(user));
    } else if (const json::Value* task_messages = item.find("messages");
               task_messages != nullptr && task_messages->is_array()) {
      for (const auto& message : task_messages->items()) {
        messages.push_back(message);
      }
    }
    chat_body["messages"] = std::move(messages);
    for (const std::string_view name : kSharedFields) {
      const std::string key(name);
      if (const json::Value* value = item.find(key);
          value != nullptr && !value->is_null()) {
        chat_body[key] = *value;
      } else if (const json::Value* value = body.find(key);
                 value != nullptr && !value->is_null()) {
        chat_body[key] = *value;
      }
    }
    // Both were checked above.
    (void)WriteReasoning(body, item, &chat_body, reasoning, &reasoning_error);
    if (const json::Value* stop = item.find("stop");
        stop != nullptr && !stop->is_null()) {
      chat_body["stop"] = *stop;
    } else if (const json::Value* stop = body.find("stop");
               stop != nullptr && !stop->is_null()) {
      chat_body["stop"] = *stop;
    }
    if (const json::Value* response_format = item.find("response_format");
        response_format != nullptr && !response_format->is_null()) {
      chat_body["response_format"] = *response_format;
    }
    chat_body["max_tokens"] = task.max_tokens;
    chat_body["stream"] = false;
    task.body = std::move(chat_body);
    orch_plan.tasks.push_back(std::move(task));
  }
  // Sinks: tasks nothing else depends on. Output is the final task when
  // present, else the only sink, else null.
  std::unordered_set<std::string> depended;
  for (const auto& task : orch_plan.tasks) {
    for (const auto& dep : task.depends_on) {
      depended.insert(dep);
    }
  }
  std::vector<std::string> sinks;
  for (const auto& task : orch_plan.tasks) {
    if (!depended.contains(task.id)) {
      sinks.push_back(task.id);
    }
  }
  std::string output_id;
  if (has_final) {
    output_id = ordered_ids.back();
  } else if (sinks.size() == 1) {
    output_id = sinks.front();
  }
  const orchestration::ChatFn chat = TaskChat(request, backend);
  const std::string reply_id = RandomId("orch-");
  const long long created = Now();
  const auto build_reply = [output_id, reply_id, created,
                            model_id = backend.model_id()](
                               orchestration::Result orch_result) {
    json::Value reply = json::Value::object();
    reply["id"] = reply_id;
    reply["object"] = "orchestration";
    reply["created"] = created;
    reply["model"] = model_id;
    const std::size_t total = orch_result.counts.member_size("total");
    const std::size_t completed = orch_result.counts.member_size("completed");
    const std::size_t failed = orch_result.counts.member_size("failed");
    std::string status;
    if (completed == total) {
      status = "completed";
    } else if (completed == 0 && failed == 0) {
      status = "cancelled";
    } else if (completed == 0) {
      status = "failed";
    } else {
      status = "partial";
    }
    reply["status"] = status;
    json::Value results_json = json::Value::array();
    for (auto& result : orch_result.results) {
      results_json.push_back(std::move(result));
    }
    reply["results"] = std::move(results_json);
    json::Value output_value;
    if (!output_id.empty()) {
      const json::Value* results = reply.find("results");
      if (results != nullptr && results->is_array()) {
        for (const auto& result : results->items()) {
          if (result.member_str("id") == output_id &&
              result.member_str("status") == "completed") {
            if (const json::Value* content = result.find("content");
                content != nullptr && content->is_string()) {
              output_value = content->str();
            }
            break;
          }
        }
      }
    }
    reply["output"] = std::move(output_value);
    reply["usage"] = std::move(orch_result.usage);
    reply["counts"] = std::move(orch_result.counts);
    return reply;
  };
  if (!stream) {
    const json::Value reply = build_reply(
        orchestration::Run(orch_plan, chat, nullptr, request.is_cancelled));
    return {
        .status = 200,
        .reason = "OK",
        .body = reply.dump(),
        .log_details =
            "orchestrations tasks=" + std::to_string(orch_plan.tasks.size()) +
            " status=" + reply.member_str("status"),
    };
  }
  // Streaming: SSE events with sequence numbers around the same run. A write
  // returning false cancels it.
  std::string log_details =
      "orchestrations tasks=" + std::to_string(orch_plan.tasks.size()) +
      " stream=1";
  return {
      .status = 200,
      .reason = "OK",
      .headers =
          {
              {"Content-Type", "text/event-stream"},
              {"Cache-Control", "no-cache"},
              {"X-Accel-Buffering", "no"},
          },
      .streaming_body =
          [plan = std::move(orch_plan), chat, build_reply, reply_id, output_id,
           is_cancelled =
               request.is_cancelled](const HttpResponse::BodyWriter& writer) {
            std::mutex send_mutex;
            std::atomic<bool> write_failed{false};
            std::atomic<std::size_t> sequence{0};
            const auto send_event = [&](const std::string& name,
                                        json::Value data) {
              if (write_failed.load()) {
                return false;
              }
              data["sequence"] =
                  sequence.fetch_add(1, std::memory_order_relaxed);
              data["id"] = reply_id;
              const std::string payload =
                  "event: " + name + "\ndata: " + data.dump() + "\n\n";
              const std::lock_guard<std::mutex> lock(send_mutex);
              const bool ok = writer(payload);
              if (!ok) {
                write_failed.store(true);
              }
              return ok;
            };
            {
              json::Value plan_json = json::Value::array();
              for (const auto& task : plan.tasks) {
                json::Value entry = json::Value::object();
                entry["id"] = task.id;
                json::Value deps = json::Value::array();
                for (const auto& dep : task.depends_on) {
                  deps.push_back(dep);
                }
                entry["depends_on"] = std::move(deps);
                plan_json.push_back(std::move(entry));
              }
              json::Value data = json::Value::object();
              data["plan"] = std::move(plan_json);
              if (!send_event("orchestration.created", std::move(data))) {
                return;
              }
            }
            const auto cancelled = [&] {
              return write_failed.load() || (is_cancelled && is_cancelled());
            };
            const auto emit_event = [&](const orchestration::Event& event) {
              const std::string& task_id = plan.tasks[event.task].id;
              json::Value data = json::Value::object();
              data["task"] = task_id;
              if (const json::Value* delta = event.data.find("delta")) {
                data["delta"] = *delta;
              }
              const auto send_end = [&](const char* name) {
                if (const json::Value* error = event.data.find("error")) {
                  data["error"] = *error;
                }
                // What a failed task still wrote is in its result too.
                if (event.data.find("usage") != nullptr) {
                  data["result"] = event.data;
                }
                send_event(name, std::move(data));
              };
              switch (event.kind) {
                case orchestration::Event::kTaskStarted: {
                  send_event("task.started", std::move(data));
                  break;
                }
                case orchestration::Event::kTaskDelta: {
                  send_event("task.delta", std::move(data));
                  if (!output_id.empty() && task_id == output_id) {
                    send_event("output.delta", event.data);
                  }
                  break;
                }
                case orchestration::Event::kTaskReasoningDelta: {
                  send_event("task.reasoning_delta", std::move(data));
                  break;
                }
                case orchestration::Event::kTaskCompleted: {
                  send_end("task.completed");
                  break;
                }
                case orchestration::Event::kTaskFailed: {
                  send_end("task.failed");
                  break;
                }
                case orchestration::Event::kTaskSkipped: {
                  send_end("task.skipped");
                  break;
                }
                case orchestration::Event::kTaskCancelled: {
                  send_end("task.cancelled");
                  break;
                }
              }
            };
            orchestration::Result orch_result =
                orchestration::Run(plan, chat, emit_event, cancelled);
            send_event("orchestration.completed",
                       build_reply(std::move(orch_result)));
            const std::lock_guard<std::mutex> lock(send_mutex);
            if (!write_failed.load()) {
              (void)writer("data: [DONE]\n\n");
            }
          },
      .log_details = std::move(log_details),
  };
}

}  // namespace superroc::server
