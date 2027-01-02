#include "src/cli/serve/chat_duplicates.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/orchestration.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"

namespace superroc::server {

namespace {

// Duplicates in one request. The server's worker cap applies below this.
constexpr std::size_t kMaxDuplicates = 8;

HttpResponse Refuse(std::string message, const char* code) {
  json::Value response = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = "invalid_request_error";
  error["code"] = code;
  response["error"] = std::move(error);
  return {.status = 400, .reason = "Bad Request", .body = response.dump()};
}

// Sampling fields the batch executor takes as they are, as it does every
// thinking field.
constexpr std::string_view kForwarded[] = {
    "temperature",      "top_k",          "top_p",         "min_p",
    "min_keep",         "repeat_penalty", "repeat_last_n", "frequency_penalty",
    "presence_penalty", "cache_prompt",   "stop",
};

// Fields that change what a reply is and that the batch path cannot honour.
constexpr std::string_view kRefused[] = {
    "tools",    "tool_choice",  "functions",           "function_call",
    "logprobs", "top_logprobs", "logit_bias",          "prediction",
    "audio",    "modalities",   "parallel_tool_calls",
};

bool IsInteger(const json::Value& value, double* out) {
  if (!value.is_number()) {
    return false;
  }
  const double number = value.as_double();
  if (!std::isfinite(number) || std::floor(number) != number) {
    return false;
  }
  *out = number;
  return true;
}

// "c3" -> 3. Returns false for anything else.
bool ChoiceIndex(const json::Value* task, std::size_t count,
                 std::size_t* index) {
  if (task == nullptr) {
    return false;
  }
  if (task->is_number()) {
    const double number = task->as_double();
    if (number < 0 || number >= static_cast<double>(count)) {
      return false;
    }
    *index = static_cast<std::size_t>(number);
    return true;
  }
  if (!task->is_string()) {
    return false;
  }
  const std::string& id = task->str();
  if (id.size() < 2 || id[0] != 'c') {
    return false;
  }
  std::size_t value = 0;
  for (std::size_t i = 1; i < id.size(); ++i) {
    if (id[i] < '0' || id[i] > '9') {
      return false;
    }
    value = value * 10 + static_cast<std::size_t>(id[i] - '0');
  }
  if (value >= count) {
    return false;
  }
  *index = value;
  return true;
}

json::Value UsageFrom(const json::Value& reply) {
  json::Value usage = json::Value::object();
  const json::Value* source = reply.find("usage");
  double prompt = 0;
  double completion = 0;
  double cached = 0;
  std::size_t thinking = 0;
  if (source != nullptr && source->is_object()) {
    if (const auto* value = source->find("prompt_tokens")) {
      prompt = value->as_double();
    }
    if (const auto* value = source->find("completion_tokens")) {
      completion = value->as_double();
    }
    thinking = orchestration::ThinkingTokens(*source);
    if (const auto* orch = source->find("orchestration");
        orch != nullptr && orch->is_object()) {
      if (const auto* value = orch->find("cached_prompt_tokens")) {
        cached = value->as_double();
      }
      // How the duplicates ran: wall time, summed task time, how many at once.
      usage["duplicates"] = *orch;
    }
  }
  usage["prompt_tokens"] = prompt;
  usage["completion_tokens"] = completion;
  usage["total_tokens"] = prompt + completion;
  json::Value details = json::Value::object();
  details["cached_tokens"] = cached;
  usage["prompt_tokens_details"] = std::move(details);
  orchestration::SetThinkingTokens(&usage, thinking);
  return usage;
}

// The error of a copy; null when it is a chat reply like any other. A reply
// that used its limit on the thought is one: its finish reason is `length`.
const json::Value* ChoiceError(const json::Value& ended) {
  const json::Value* error = ended.find("error");
  return error != nullptr && error->member_str("code") == "no_text" ? nullptr
                                                                    : error;
}

json::Value ChoiceFrom(const json::Value& result, std::size_t index) {
  json::Value choice = json::Value::object();
  choice["index"] = static_cast<double>(index);
  json::Value message = json::Value::object();
  message["role"] = "assistant";
  const json::Value* content = result.find("content");
  message["content"] = content != nullptr && content->is_string()
                           ? content->str()
                           : std::string();
  if (const auto* reasoning = result.find("reasoning_content");
      reasoning != nullptr && reasoning->is_string()) {
    message["reasoning_content"] = reasoning->str();
  }
  choice["message"] = std::move(message);
  const json::Value* finish = result.find("finish_reason");
  choice["finish_reason"] = finish != nullptr && finish->is_string()
                                ? finish->str()
                                : std::string("stop");
  if (const auto* error = ChoiceError(result); error != nullptr) {
    // A duplicate that failed keeps its place; the others are unaffected.
    choice["error"] = *error;
  }
  return choice;
}

std::string ChatId(const json::Value& reply) {
  const std::string id = reply.member_str("id");
  const std::string_view prefix = "orch-";
  if (id.rfind(prefix, 0) == 0) {
    return "chatcmpl-" + id.substr(prefix.size());
  }
  return id.empty() ? std::string("chatcmpl-duplicates") : "chatcmpl-" + id;
}

// Turns the executor's event stream into chat.completion.chunk lines, one
// choice index per duplicate.
class ChunkTranslator {
public:
  ChunkTranslator(std::string model, std::size_t count, bool include_usage)
      : model_(std::move(model)),
        count_(count),
        include_usage_(include_usage) {}

  // One executor payload ("event: NAME\ndata: JSON\n\n", "data: [DONE]\n\n" or
  // a keepalive comment) -> what the chat client reads. Empty means nothing.
  std::string Translate(std::string_view payload) {
    if (payload.rfind("data: [DONE]", 0) == 0) {
      return "data: [DONE]\n\n";
    }
    if (payload.rfind("event: ", 0) != 0) {
      return std::string(payload);  // keepalive or comment: as it is
    }
    const std::size_t name_end = payload.find('\n');
    if (name_end == std::string_view::npos) {
      return {};
    }
    const std::string_view name = payload.substr(7, name_end - 7);
    const std::size_t data_at = payload.find("data: ", name_end);
    if (data_at == std::string_view::npos) {
      return {};
    }
    std::string_view text = payload.substr(data_at + 6);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
      text.remove_suffix(1);
    }
    json::Value data;
    try {
      data = json::parse(std::string(text));
    } catch (const std::exception&) {
      return {};
    }
    if (id_.empty()) {
      id_ = ChatId(data);
    }
    std::size_t index = 0;
    if (name == "task.started") {
      if (!ChoiceIndex(data.find("task"), count_, &index)) {
        return {};
      }
      json::Value delta = json::Value::object();
      delta["role"] = "assistant";
      delta["content"] = "";
      return Chunk(index, std::move(delta), nullptr, nullptr);
    }
    if (name == "task.delta" || name == "task.reasoning_delta") {
      const json::Value* piece = data.find("delta");
      if (!ChoiceIndex(data.find("task"), count_, &index) || piece == nullptr ||
          !piece->is_string()) {
        return {};
      }
      json::Value delta = json::Value::object();
      delta[name == "task.delta" ? "content" : "reasoning_content"] =
          piece->str();
      return Chunk(index, std::move(delta), nullptr, nullptr);
    }
    if (name == "task.completed" || name == "task.failed" ||
        name == "task.skipped" || name == "task.cancelled") {
      if (!ChoiceIndex(data.find("task"), count_, &index)) {
        return {};
      }
      std::string finish = "stop";
      if (const auto* result = data.find("result");
          result != nullptr && result->is_object()) {
        const std::string reason = result->member_str("finish_reason");
        if (!reason.empty()) {
          finish = reason;
        }
      }
      return Chunk(index, json::Value::object(), &finish, ChoiceError(data));
    }
    if (name == "orchestration.completed") {
      if (!include_usage_) {
        return {};
      }
      json::Value chunk = Head();
      chunk["choices"] = json::Value::array();
      chunk["usage"] = UsageFrom(data);
      return "data: " + chunk.dump() + "\n\n";
    }
    return {};  // plan and output events have no chat form
  }

private:
  json::Value Head() const {
    json::Value chunk = json::Value::object();
    chunk["id"] = id_;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = created_;
    chunk["model"] = model_;
    return chunk;
  }

  std::string Chunk(std::size_t index, json::Value delta,
                    const std::string* finish, const json::Value* error) const {
    json::Value chunk = Head();
    json::Value choice = json::Value::object();
    choice["index"] = static_cast<double>(index);
    choice["delta"] = std::move(delta);
    if (finish != nullptr) {
      choice["finish_reason"] = *finish;
    } else {
      choice["finish_reason"] = json::Value();
    }
    if (error != nullptr) {
      choice["error"] = *error;
    }
    json::Value choices = json::Value::array();
    choices.push_back(std::move(choice));
    chunk["choices"] = std::move(choices);
    return "data: " + chunk.dump() + "\n\n";
  }

  std::string model_;
  std::string id_;
  long long created_{static_cast<long long>(std::time(nullptr))};
  std::size_t count_;
  bool include_usage_;
};

}  // namespace

bool WantsChatDuplicates(std::string_view body) {
  // Cheap first: most requests carry no "n" at all.
  if (body.find("\"n\"") == std::string_view::npos) {
    return false;
  }
  try {
    const json::Value parsed = json::parse(std::string(body));
    const json::Value* count = parsed.is_object() ? parsed.find("n") : nullptr;
    return count != nullptr && count->is_number() && count->as_double() != 1.0;
  } catch (const std::exception&) {
    return false;  // the chat handler reports the parse error
  }
}

HttpResponse HandleChatDuplicates(const HttpRequest& request,
                                  TextGenerationBackend& backend,
                                  const SubagentOptions& options) {
  json::Value body;
  try {
    body = json::parse(request.body);
  } catch (const std::exception& exception) {
    return Refuse(exception.what(), "parse_error");
  }
  if (!body.is_object()) {
    return Refuse("request body must be a JSON object", "invalid_body");
  }
  const std::size_t cap = std::min(kMaxDuplicates, options.max_concurrency);
  double wanted = 0;
  const json::Value* count_value = body.find("n");
  if (count_value == nullptr || !IsInteger(*count_value, &wanted) ||
      wanted < 1 || wanted > static_cast<double>(cap)) {
    return Refuse("'n' must be an integer from 1 to " + std::to_string(cap) +
                      " on this server (--subagents-max-concurrency raises it, "
                      "up to " +
                      std::to_string(kMaxDuplicates) + ")",
                  "invalid_n");
  }
  const std::size_t count = static_cast<std::size_t>(wanted);
  for (const std::string_view field : kRefused) {
    if (const auto* value = body.find(std::string(field));
        value != nullptr && !value->is_null()) {
      return Refuse("'" + std::string(field) +
                        "' is not supported together with n > 1; an agent "
                        "that needs tools delegates with the ':team' model",
                    "unsupported_field");
    }
  }
  const std::string model = body.member_str("model");
  constexpr std::string_view kTeam = ":team";
  if (model.size() > kTeam.size() &&
      model.compare(model.size() - kTeam.size(), kTeam.size(), kTeam) == 0) {
    return Refuse("n > 1 is not supported with a ':team' model",
                  "unsupported_field");
  }
  const json::Value* messages = body.find("messages");
  if (messages == nullptr || !messages->is_array() || messages->size() == 0) {
    return Refuse("'messages' must be a non-empty array", "invalid_messages");
  }

  // The duplicates share every message but the last: the executor reads that
  // shared part once and each duplicate starts from it.
  json::Value plan = json::Value::object();
  plan["model"] = model;
  json::Value shared = json::Value::array();
  const auto& items = messages->items();
  for (std::size_t i = 0; i + 1 < items.size(); ++i) {
    shared.push_back(items[i]);
  }
  if (shared.size() != 0) {
    plan["messages"] = std::move(shared);
  }
  plan["max_concurrency"] = static_cast<double>(count);
  const auto forward = [&](std::string_view field) {
    if (const auto* value = body.find(std::string(field));
        value != nullptr && !value->is_null()) {
      plan[std::string(field)] = *value;
    }
  };
  for (const std::string_view field : kForwarded) {
    forward(field);
  }
  for (const std::string_view field : ReasoningFieldNames()) {
    forward(field);
  }
  WarnUnreadReasoningFields(body);
  bool stream = false;
  if (const auto* value = body.find("stream");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool()) {
      return Refuse("'stream' must be a boolean", "invalid_stream");
    }
    stream = value->as_bool();
  }
  if (stream) {
    plan["stream"] = true;
  }
  bool include_usage = false;
  if (const auto* stream_options = body.find("stream_options");
      stream_options != nullptr && stream_options->is_object()) {
    if (const auto* value = stream_options->find("include_usage")) {
      include_usage = value->as_bool();
    }
  }
  const json::Value* max_tokens = body.find("max_completion_tokens");
  if (max_tokens == nullptr || max_tokens->is_null()) {
    max_tokens = body.find("max_tokens");
  }
  // Offset fixed seeds only. Each duplicate needs -1 to request a random
  // seed even when the server default is fixed.
  double seed = 0;
  const json::Value* seed_value = body.find("seed");
  const bool seeded = seed_value != nullptr && IsInteger(*seed_value, &seed);
  json::Value tasks = json::Value::array();
  for (std::size_t i = 0; i < count; ++i) {
    json::Value task = json::Value::object();
    task["id"] = "c" + std::to_string(i);
    json::Value own = json::Value::array();
    own.push_back(items.back());
    task["messages"] = std::move(own);
    if (max_tokens != nullptr && !max_tokens->is_null()) {
      task["max_tokens"] = *max_tokens;
    }
    if (seeded) {
      task["seed"] = seed >= 0 ? seed + static_cast<double>(i) : seed;
    }
    if (const auto* format = body.find("response_format");
        format != nullptr && !format->is_null()) {
      task["response_format"] = *format;
    }
    tasks.push_back(std::move(task));
  }
  plan["tasks"] = std::move(tasks);

  HttpRequest inner = request;
  inner.path = "/v1/orchestrations";
  inner.body = plan.dump();
  // The text is the client's own: braces in it name nothing.
  HttpResponse reply =
      HandleOrchestrations(inner, backend, options, /*literal_text=*/true);
  // Every task reads the same settings as this one request.
  ChatRequest one;
  if (!ParseReasoningControls(body, ReasoningFormat::kChat,
                              backend.reasoning_defaults(), &one)) {
    if (const auto* format = body.find("response_format");
        format != nullptr && format->is_object() &&
        format->member_str("type") != "text")
      one.response_format = sampling::JsonConstraint::Object();
    if (reply.status == 200) {
      const auto limit = max_tokens && !max_tokens->is_null()
                             ? max_tokens->as_size()
                             : backend.sampling_defaults().max_tokens;
      LeaveRoomForAnswer(limit, &one.reasoning);
      LeaveRoomForFormat(backend, limit, &one);
      ReportReasoning(backend, one, limit, &reply);
    }
  }

  if (reply.streaming_body) {
    auto translator =
        std::make_shared<ChunkTranslator>(model, count, include_usage);
    auto guard = std::make_shared<std::mutex>();
    HttpResponse::StreamingBody source = std::move(reply.streaming_body);
    reply.streaming_body = [source = std::move(source), translator,
                            guard](const HttpResponse::BodyWriter& writer) {
      source([&](std::string_view payload) {
        std::string out;
        {
          const std::lock_guard<std::mutex> lock(*guard);
          out = translator->Translate(payload);
        }
        return out.empty() ? true : writer(out);
      });
    };
    return reply;
  }
  if (reply.status != 200) {
    return reply;  // the executor's own refusal, already in the error shape
  }
  json::Value result;
  try {
    result = json::parse(reply.body);
  } catch (const std::exception&) {
    return reply;
  }
  json::Value completion = json::Value::object();
  completion["id"] = ChatId(result);
  completion["object"] = "chat.completion";
  if (const auto* created = result.find("created")) {
    completion["created"] = *created;
  }
  completion["model"] = model;
  json::Value choices = json::Value::array();
  if (const auto* results = result.find("results");
      results != nullptr && results->is_array()) {
    std::size_t index = 0;
    for (const auto& item : results->items()) {
      choices.push_back(ChoiceFrom(item, index++));
    }
  }
  completion["choices"] = std::move(choices);
  completion["usage"] = UsageFrom(result);
  reply.body = completion.dump();
  return reply;
}

}  // namespace superroc::server
