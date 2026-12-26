#include "src/cli/serve/local_api.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"

namespace superroc::server {

namespace {

// The API level these routes follow. Clients read it to pick features.
constexpr const char* kApiVersion = "0.12.6";
constexpr const char* kNdjson = "application/x-ndjson";

HttpResponse Json(int status, const char* reason, const json::Value& body) {
  return {.status = status, .reason = reason, .body = body.dump()};
}

HttpResponse Fail(int status, const char* reason, std::string message) {
  json::Value body = json::Value::object();
  body["error"] = std::move(message);
  return Json(status, reason, body);
}

std::string NowIso() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
  const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                          now.time_since_epoch())
                          .count() %
                      1000000;
  std::tm utc{};
  gmtime_r(&seconds, &utc);
  char stamp[32];
  std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%S", &utc);
  char out[48];
  std::snprintf(out, sizeof(out), "%s.%06lldZ", stamp,
                static_cast<long long>(micros));
  return out;
}

// "name:latest" names the served model as "name" does.
std::string BareName(std::string name) {
  constexpr std::string_view kLatest = ":latest";
  if (name.size() > kLatest.size() &&
      name.compare(name.size() - kLatest.size(), kLatest.size(), kLatest) ==
          0) {
    name.resize(name.size() - kLatest.size());
  }
  return name;
}

json::Value ModelEntry(const TextGenerationBackend& backend) {
  json::Value entry = json::Value::object();
  entry["name"] = backend.model_id();
  entry["model"] = backend.model_id();
  json::Value details = json::Value::object();
  details["format"] = "gguf";
  entry["details"] = std::move(details);
  return entry;
}

// Options that have one meaning in both dialects.
void CopyOptions(const json::Value& options, json::Value* chat) {
  static constexpr std::pair<std::string_view, std::string_view> kSame[] = {
      {"temperature", "temperature"},
      {"top_p", "top_p"},
      {"top_k", "top_k"},
      {"min_p", "min_p"},
      {"seed", "seed"},
      {"stop", "stop"},
      {"repeat_penalty", "repeat_penalty"},
      {"repeat_last_n", "repeat_last_n"},
      {"presence_penalty", "presence_penalty"},
      {"frequency_penalty", "frequency_penalty"},
      {"num_predict", "max_tokens"},
  };
  for (const auto& [from, to] : kSame) {
    const json::Value* value = options.find(std::string(from));
    if (value == nullptr || value->is_null()) {
      continue;
    }
    // num_predict -1 and -2 mean "no limit": leave the server default.
    if (from == "num_predict" && value->is_number() && value->as_double() < 0) {
      continue;
    }
    (*chat)[std::string(to)] = *value;
  }
}

// `format`: "json" or a JSON schema.
bool CopyFormat(const json::Value& body, json::Value* chat,
                std::string* error) {
  const json::Value* format = body.find("format");
  if (format == nullptr || format->is_null()) {
    return true;
  }
  json::Value response_format = json::Value::object();
  if (format->is_string()) {
    if (format->str().empty()) {
      return true;
    }
    if (format->str() != "json") {
      *error = "'format' must be \"json\" or a JSON schema";
      return false;
    }
    response_format["type"] = "json_object";
  } else if (format->is_object()) {
    response_format["type"] = "json_schema";
    json::Value schema = json::Value::object();
    schema["name"] = "response";
    schema["schema"] = *format;
    response_format["json_schema"] = std::move(schema);
  } else {
    *error = "'format' must be \"json\" or a JSON schema";
    return false;
  }
  (*chat)["response_format"] = std::move(response_format);
  return true;
}

// `think`: true, false, or an effort word. The other names of a thinking
// setting work too, so a client keeps the one it knows from the chat endpoint.
bool CopyThinking(const json::Value& body, json::Value* chat,
                  std::string* error) {
  std::vector<std::string> notes;
  const bool read =
      WriteMergedReasoningFields(body, json::Value::object(), chat, &notes,
                                 error, ReasoningFormat::kLocal);
  LogReasoningNotes(notes);
  WarnUnreadReasoningFields(body);
  return read;
}

// One message of the other dialect as a chat message.
json::Value ChatMessage(const json::Value& message) {
  json::Value out = json::Value::object();
  out["role"] = message.member_str("role", "user");
  const json::Value* images = message.find("images");
  const std::string text = message.member_str("content");
  if (images != nullptr && images->is_array() && images->size() != 0) {
    json::Value parts = json::Value::array();
    if (!text.empty()) {
      json::Value part = json::Value::object();
      part["type"] = "text";
      part["text"] = text;
      parts.push_back(std::move(part));
    }
    for (const auto& image : images->items()) {
      if (!image.is_string()) {
        continue;
      }
      json::Value part = json::Value::object();
      part["type"] = "image_url";
      json::Value url = json::Value::object();
      url["url"] = "data:image/png;base64," + image.str();
      part["image_url"] = std::move(url);
      parts.push_back(std::move(part));
    }
    out["content"] = std::move(parts);
  } else {
    out["content"] = text;
  }
  if (const auto* name = message.find("tool_name");
      name != nullptr && name->is_string()) {
    out["name"] = name->str();
  }
  if (const auto* thinking = message.find("thinking");
      thinking != nullptr && thinking->is_string() &&
      out.member_str("role") == "assistant") {
    out["reasoning_content"] = thinking->str();
  }
  if (const auto* calls = message.find("tool_calls");
      calls != nullptr && calls->is_array()) {
    json::Value converted = json::Value::array();
    std::size_t index = 0;
    for (const auto& call : calls->items()) {
      const json::Value* function = call.find("function");
      if (function == nullptr || !function->is_object()) {
        continue;
      }
      json::Value entry = json::Value::object();
      entry["id"] = call.member_str("id", "call_" + std::to_string(index));
      entry["type"] = "function";
      json::Value fn = json::Value::object();
      fn["name"] = function->member_str("name");
      const json::Value* arguments = function->find("arguments");
      // Arguments are an object there and a JSON string here.
      fn["arguments"] = arguments == nullptr     ? std::string("{}")
                        : arguments->is_string() ? arguments->str()
                                                 : arguments->dump();
      entry["function"] = std::move(fn);
      converted.push_back(std::move(entry));
      ++index;
    }
    if (converted.size() != 0) {
      out["tool_calls"] = std::move(converted);
    }
  }
  return out;
}

// Tool call arguments back to an object.
json::Value ArgumentsObject(const std::string& text) {
  if (text.empty()) {
    return json::Value::object();
  }
  try {
    json::Value parsed = json::parse(text);
    if (parsed.is_object()) {
      return parsed;
    }
  } catch (const std::exception&) {
  }
  json::Value raw = json::Value::object();
  raw["_raw"] = text;
  return raw;
}

struct Counts {
  double prompt_tokens{0};
  double completion_tokens{0};
};

void ReadUsage(const json::Value& holder, Counts* counts) {
  const json::Value* usage = holder.find("usage");
  if (usage == nullptr || !usage->is_object()) {
    return;
  }
  if (const auto* value = usage->find("prompt_tokens")) {
    counts->prompt_tokens = value->as_double();
  }
  if (const auto* value = usage->find("completion_tokens")) {
    counts->completion_tokens = value->as_double();
  }
}

std::string DoneReason(const std::string& finish) {
  return finish == "length" ? "length" : "stop";
}

// Builds the lines of one reply. `generate` selects the /api/generate shape
// ("response" text) instead of the chat shape ("message").
class Reply {
public:
  Reply(std::string model, bool generate)
      : model_(std::move(model)),
        generate_(generate),
        start_(std::chrono::steady_clock::now()) {}

  json::Value Piece(const std::string& content, const std::string& thinking,
                    const json::Value* tool_calls) const {
    json::Value line = json::Value::object();
    line["model"] = model_;
    line["created_at"] = NowIso();
    if (generate_) {
      line["response"] = content;
      if (!thinking.empty()) {
        line["thinking"] = thinking;
      }
    } else {
      json::Value message = json::Value::object();
      message["role"] = "assistant";
      message["content"] = content;
      if (!thinking.empty()) {
        message["thinking"] = thinking;
      }
      if (tool_calls != nullptr && tool_calls->size() != 0) {
        message["tool_calls"] = *tool_calls;
      }
      line["message"] = std::move(message);
    }
    line["done"] = false;
    return line;
  }

  json::Value Last(json::Value line, const std::string& finish,
                   const Counts& counts) const {
    const double nanos = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start_)
            .count());
    line["done"] = true;
    line["done_reason"] = DoneReason(finish);
    line["total_duration"] = nanos;
    line["prompt_eval_count"] = counts.prompt_tokens;
    line["eval_count"] = counts.completion_tokens;
    return line;
  }

private:
  std::string model_;
  bool generate_;
  std::chrono::steady_clock::time_point start_;
};

// Reads the chat stream (server-sent events) and writes newline-delimited JSON.
class StreamTranslator {
public:
  StreamTranslator(std::string model, bool generate)
      : reply_(std::move(model), generate) {}

  std::string Feed(std::string_view bytes) {
    pending_.append(bytes);
    std::string out;
    std::size_t at = 0;
    while (true) {
      const std::size_t end = pending_.find("\n\n", at);
      if (end == std::string::npos) {
        break;
      }
      Event(std::string_view(pending_).substr(at, end - at), &out);
      at = end + 2;
    }
    pending_.erase(0, at);
    return out;
  }

private:
  void Event(std::string_view event, std::string* out) {
    if (event.rfind("data: ", 0) != 0) {
      return;  // comments and keepalives have no line in this dialect
    }
    const std::string_view payload = event.substr(6);
    if (payload == "[DONE]") {
      if (!finished_) {
        Finish(out);
      }
      return;
    }
    json::Value chunk;
    try {
      chunk = json::parse(std::string(payload));
    } catch (const std::exception&) {
      return;
    }
    if (const auto* error = chunk.find("error"); error != nullptr) {
      json::Value line = json::Value::object();
      line["error"] = error->is_object() ? error->member_str("message")
                                         : error->get_str("generation failed");
      out->append(line.dump()).append("\n");
      finished_ = true;
      return;
    }
    ReadUsage(chunk, &counts_);
    const json::Value* choices = chunk.find("choices");
    if (choices == nullptr || !choices->is_array() || choices->size() == 0) {
      return;
    }
    const json::Value& choice = choices->items()[0];
    if (const auto* delta = choice.find("delta");
        delta != nullptr && delta->is_object()) {
      const std::string content = delta->member_str("content");
      const std::string thinking = delta->member_str("reasoning_content");
      if (const auto* calls = delta->find("tool_calls");
          calls != nullptr && calls->is_array()) {
        for (const auto& call : calls->items()) {
          const json::Value* index_value = call.find("index");
          const int index = index_value == nullptr
                                ? 0
                                : static_cast<int>(index_value->as_double());
          auto& slot = calls_[index];
          if (const auto* function = call.find("function");
              function != nullptr && function->is_object()) {
            const std::string name = function->member_str("name");
            if (!name.empty()) {
              slot.first = name;
            }
            slot.second += function->member_str("arguments");
          }
        }
      }
      if (!content.empty() || !thinking.empty()) {
        out->append(reply_.Piece(content, thinking, nullptr).dump())
            .append("\n");
      }
    }
    if (const auto* finish = choice.find("finish_reason");
        finish != nullptr && finish->is_string()) {
      finish_ = finish->str();
    }
  }

  void Finish(std::string* out) {
    json::Value tool_calls = json::Value::array();
    for (const auto& [index, call] : calls_) {
      (void)index;
      json::Value entry = json::Value::object();
      json::Value function = json::Value::object();
      function["name"] = call.first;
      function["arguments"] = ArgumentsObject(call.second);
      entry["function"] = std::move(function);
      tool_calls.push_back(std::move(entry));
    }
    out->append(reply_.Last(reply_.Piece("", "", &tool_calls), finish_, counts_)
                    .dump())
        .append("\n");
    finished_ = true;
  }

  Reply reply_;
  std::string pending_;
  std::string finish_{"stop"};
  Counts counts_;
  std::map<int, std::pair<std::string, std::string>> calls_;
  bool finished_{false};
};

// Runs a prepared chat body and returns it in the other dialect.
HttpResponse Run(const HttpRequest& request, TextGenerationBackend& backend,
                 json::Value chat, bool stream, bool generate) {
  const std::string model = chat.member_str("model");
  chat["stream"] = stream;
  if (stream) {
    json::Value stream_options = json::Value::object();
    stream_options["include_usage"] = true;
    chat["stream_options"] = std::move(stream_options);
  }
  HttpRequest inner = request;
  inner.method = "POST";
  inner.path = "/v1/chat/completions";
  inner.body = chat.dump();
  HttpResponse reply = HandleOpenAiChat(inner, backend);

  if (reply.streaming_body) {
    auto translator = std::make_shared<StreamTranslator>(model, generate);
    HttpResponse::StreamingBody source = std::move(reply.streaming_body);
    reply.streaming_body = [source = std::move(source), translator](
                               const HttpResponse::BodyWriter& writer) {
      source([&](std::string_view bytes) {
        const std::string out = translator->Feed(bytes);
        return out.empty() ? true : writer(out);
      });
    };
    reply.headers.clear();
    reply.headers.emplace_back("Content-Type", kNdjson);
    reply.sse_heartbeat_payload.clear();
    return reply;
  }
  json::Value result;
  try {
    result = json::parse(reply.body);
  } catch (const std::exception&) {
    return reply;
  }
  if (reply.status != 200) {
    const json::Value* error = result.find("error");
    return Fail(reply.status, reply.reason.c_str(),
                error != nullptr && error->is_object()
                    ? error->member_str("message")
                    : std::string("request failed"));
  }
  const Reply out(model, generate);
  std::string content;
  std::string thinking;
  std::string finish = "stop";
  json::Value tool_calls = json::Value::array();
  if (const auto* choices = result.find("choices");
      choices != nullptr && choices->is_array() && choices->size() != 0) {
    const json::Value& choice = choices->items()[0];
    finish = choice.member_str("finish_reason", "stop");
    if (const auto* message = choice.find("message");
        message != nullptr && message->is_object()) {
      content = message->member_str("content");
      thinking = message->member_str("reasoning_content");
      if (const auto* calls = message->find("tool_calls");
          calls != nullptr && calls->is_array()) {
        for (const auto& call : calls->items()) {
          const json::Value* function = call.find("function");
          if (function == nullptr || !function->is_object()) {
            continue;
          }
          json::Value entry = json::Value::object();
          json::Value fn = json::Value::object();
          fn["name"] = function->member_str("name");
          fn["arguments"] = ArgumentsObject(function->member_str("arguments"));
          entry["function"] = std::move(fn);
          tool_calls.push_back(std::move(entry));
        }
      }
    }
  }
  Counts counts;
  ReadUsage(result, &counts);
  reply.body =
      out.Last(out.Piece(content, thinking, &tool_calls), finish, counts)
          .dump();
  return reply;
}

// Common head of /api/chat and /api/generate. Returns false with *refusal set.
bool Begin(const HttpRequest& request, TextGenerationBackend& backend,
           json::Value* body, json::Value* chat, bool* stream,
           HttpResponse* refusal) {
  try {
    *body = json::parse(request.body);
  } catch (const std::exception& exception) {
    *refusal = Fail(400, "Bad Request", exception.what());
    return false;
  }
  if (!body->is_object()) {
    *refusal = Fail(400, "Bad Request", "request body must be a JSON object");
    return false;
  }
  const std::string model = BareName(body->member_str("model"));
  if (model.empty()) {
    *refusal = Fail(400, "Bad Request", "model is required");
    return false;
  }
  *chat = json::Value::object();
  (*chat)["model"] = model;
  *stream = true;  // this dialect streams unless told not to
  if (const auto* value = body->find("stream");
      value != nullptr && value->is_bool()) {
    *stream = value->as_bool();
  }
  if (const auto* options = body->find("options");
      options != nullptr && options->is_object()) {
    CopyOptions(*options, chat);
  }
  std::string error;
  if (!CopyFormat(*body, chat, &error) || !CopyThinking(*body, chat, &error)) {
    *refusal = Fail(400, "Bad Request", error);
    return false;
  }
  (void)backend;
  return true;
}

}  // namespace

HttpResponse HandleLocalApiVersion(const HttpRequest&, TextGenerationBackend&) {
  json::Value body = json::Value::object();
  body["version"] = kApiVersion;
  return Json(200, "OK", body);
}

HttpResponse HandleLocalApiTags(const HttpRequest&,
                                TextGenerationBackend& backend) {
  json::Value body = json::Value::object();
  json::Value models = json::Value::array();
  models.push_back(ModelEntry(backend));
  body["models"] = std::move(models);
  return Json(200, "OK", body);
}

HttpResponse HandleLocalApiPs(const HttpRequest&,
                              TextGenerationBackend& backend) {
  // One model is served, and it stays loaded: listed only while it is ready.
  json::Value body = json::Value::object();
  json::Value models = json::Value::array();
  if (backend.ready()) {
    models.push_back(ModelEntry(backend));
  }
  body["models"] = std::move(models);
  return Json(200, "OK", body);
}

HttpResponse HandleLocalApiShow(const HttpRequest& request,
                                TextGenerationBackend& backend) {
  json::Value body;
  try {
    body = json::parse(request.body);
  } catch (const std::exception& exception) {
    return Fail(400, "Bad Request", exception.what());
  }
  std::string name = body.is_object() ? body.member_str("model") : "";
  if (name.empty() && body.is_object()) {
    name = body.member_str("name");
  }
  if (BareName(name) != backend.model_id()) {
    return Fail(404, "Not Found", "model '" + name + "' not found");
  }
  json::Value out = json::Value::object();
  json::Value details = json::Value::object();
  details["format"] = "gguf";
  out["details"] = std::move(details);
  json::Value info = json::Value::object();
  info["general.context_length"] = static_cast<double>(backend.max_context());
  out["model_info"] = std::move(info);
  json::Value capabilities = json::Value::array();
  capabilities.push_back("completion");
  capabilities.push_back("tools");
  if (backend.has_thinking_switch())
    capabilities.push_back("thinking");
  out["capabilities"] = std::move(capabilities);
  return Json(200, "OK", out);
}

HttpResponse HandleLocalApiChat(const HttpRequest& request,
                                TextGenerationBackend& backend) {
  json::Value body;
  json::Value chat;
  bool stream = true;
  HttpResponse refusal;
  if (!Begin(request, backend, &body, &chat, &stream, &refusal)) {
    return refusal;
  }
  const json::Value* messages = body.find("messages");
  if (messages == nullptr || !messages->is_array()) {
    return Fail(400, "Bad Request", "messages must be an array");
  }
  json::Value converted = json::Value::array();
  for (const auto& message : messages->items()) {
    if (message.is_object()) {
      converted.push_back(ChatMessage(message));
    }
  }
  chat["messages"] = std::move(converted);
  if (const auto* tools = body.find("tools");
      tools != nullptr && tools->is_array() && tools->size() != 0) {
    chat["tools"] = *tools;
  }
  return Run(request, backend, std::move(chat), stream, false);
}

HttpResponse HandleLocalApiGenerate(const HttpRequest& request,
                                    TextGenerationBackend& backend) {
  json::Value body;
  json::Value chat;
  bool stream = true;
  HttpResponse refusal;
  if (!Begin(request, backend, &body, &chat, &stream, &refusal)) {
    return refusal;
  }
  if (const auto* raw = body.find("raw"); raw != nullptr && raw->as_bool()) {
    return Fail(400, "Bad Request",
                "raw prompts are not supported here; use /v1/completions");
  }
  json::Value messages = json::Value::array();
  const std::string system = body.member_str("system");
  if (!system.empty()) {
    json::Value message = json::Value::object();
    message["role"] = "system";
    message["content"] = system;
    messages.push_back(std::move(message));
  }
  json::Value user = json::Value::object();
  user["role"] = "user";
  user["content"] = body.member_str("prompt");
  if (const auto* images = body.find("images");
      images != nullptr && images->is_array()) {
    user["images"] = *images;
  }
  messages.push_back(ChatMessage(user));
  chat["messages"] = std::move(messages);
  return Run(request, backend, std::move(chat), stream, true);
}

}  // namespace superroc::server
