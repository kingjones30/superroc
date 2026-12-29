#include "src/cli/serve/team.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/orchestration.hpp"
#include "src/core/json.hpp"
#include "src/core/maker_profile.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace {

using superroc::json::Value;
using superroc::server::ChatRequest;
using superroc::server::HttpRequest;
using superroc::server::HttpResponse;
using superroc::server::SubagentOptions;
using superroc::server::TextGenerationBackend;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

SubagentOptions TestOptions() {
  SubagentOptions options;
  options.enabled = true;
  options.max_tasks = 16;
  options.max_concurrency = 4;
  options.max_completion_tokens_per_task = 4096;
  options.max_total_completion_tokens = 16384;
  options.max_task_prompt_bytes = 65536;
  options.max_shared_messages = 256;
  return options;
}

void EnableTeam() {
  static SubagentOptions options = TestOptions();
  superroc::server::SetTeamSubagentOptions(&options);
}

// Scripted fake backend: answers by message content.
class FakeBackend final : public TextGenerationBackend {
public:
  [[nodiscard]] std::string model_id() const override { return "test-model"; }
  [[nodiscard]] bool ready() const override { return true; }

  superroc::ReasoningOptions reasoning_defaults() const override {
    return defaults;
  }

  superroc::ReasoningOptions defaults;

  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }

  Result chat(const ChatRequest& request, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck& is_cancelled,
              const TokenCallback& on_token) override {
    ++chat_calls;
    std::vector<std::string> pieces =
        script ? script(request) : std::vector<std::string>{"ok"};
    if (request.subagent)
      ++worker_calls;
    else
      ++lead_calls;
    Result result;
    result.prompt_tokens = prompt_tokens;
    result.cached_prompt_tokens = cached_tokens;
    result.completion_tokens = pieces.size() * 2;
    result.reasoning_tokens = pieces.size();
    result.finish_reason = FinishReason::kStop;
    // A scripted final stop piece counts towards usage but is never sent.
    const auto& stops = request.stop_sequences;
    if (!pieces.empty() &&
        std::ranges::find(stops, pieces.back()) != stops.end()) {
      result.finish_reason = FinishReason::kStopSequence;
      result.stop_sequence = pieces.back();
      pieces.pop_back();
    }
    result.ttft_ms = 3.0;
    if (measure)
      measure(request, result);
    for (const std::string& piece : pieces) {
      if ((is_cancelled && is_cancelled()) || (on_token && !on_token(piece))) {
        saw_cancel.store(true);
        result.cancelled = true;
        result.finish_reason = FinishReason::kCancelled;
        return result;
      }
      if (block_workers && request.subagent) {
        for (int i = 0; i < 200; ++i) {
          if ((is_cancelled && is_cancelled())) {
            saw_cancel.store(true);
            result.cancelled = true;
            result.finish_reason = FinishReason::kCancelled;
            return result;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
      }
      result.text += piece;
      result.tokens.push_back(
          static_cast<superroc::tokenization::TokenId>(result.tokens.size()));
    }
    completed.store(true);
    return result;
  }

  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }

  std::function<std::vector<std::string>(const ChatRequest&)> script;
  std::function<void(const ChatRequest&, Result&)> measure;
  std::size_t prompt_tokens{7};
  std::size_t cached_tokens{5};
  std::atomic<int> chat_calls{0};
  std::atomic<int> lead_calls{0};
  std::atomic<int> worker_calls{0};
  std::atomic<bool> completed{false};
  std::atomic<bool> saw_cancel{false};
  bool block_workers{false};
};

HttpRequest ChatHttp(std::string body, std::string client = "c1") {
  HttpRequest request;
  request.method = "POST";
  request.path = "/v1/chat/completions";
  request.body = std::move(body);
  request.client_id = std::move(client);
  return request;
}

Value ParseBody(const HttpResponse& response) {
  Expect(response.status == 200, "request is accepted");
  return superroc::json::parse(response.body);
}

std::string MessageContent(const Value& body) {
  const Value* choices = body.find("choices");
  Expect(choices != nullptr && choices->is_array() && !choices->empty(),
         "chat reply has a choice");
  const Value& message = *choices->items()[0].find("message");
  return message.member_str("content");
}

// Masks ids and times so plain and team replies can be compared.
Value Normalized(const Value& value) {
  if (value.is_object()) {
    Value out = Value::object();
    for (const auto& [key, member] : value.members()) {
      if (key == "id" || key == "item_id" || key == "call_id" ||
          key == "created" || key == "created_at" || key == "timings" ||
          key == "ms" || key == "wall_ms" || key == "started_ms" ||
          key == "finished_ms") {
        out[key] = 0;
      } else {
        out[key] = Normalized(member);
      }
    }
    return out;
  }
  if (value.is_array()) {
    Value out = Value::array();
    for (const auto& item : value.items())
      out.push_back(Normalized(item));
    return out;
  }
  return value;
}

std::vector<Value> CollectChunks(HttpResponse& response) {
  Expect(static_cast<bool>(response.streaming_body),
         "streaming request returns a streaming body");
  std::vector<Value> chunks;
  response.streaming_body([&](std::string_view part) {
    if (part == "data: [DONE]\n\n")
      return true;
    Expect(part.starts_with("data: "), "stream chunk is an SSE data line");
    chunks.push_back(superroc::json::parse(part.substr(6)));
    return true;
  });
  return chunks;
}

void MaskChunks(std::vector<Value>* chunks) {
  for (auto& chunk : *chunks)
    chunk = Normalized(chunk);
}

std::string DelegateCallPieces(const std::string& tasks_json) {
  return "<tool_call>\n<function=delegate>\n<parameter=tasks>\n" + tasks_json +
         "\n</parameter>\n</function>\n</tool_call>";
}

std::string ClientCallPieces(const std::string& name, const std::string& args,
                             const std::string& key = "id") {
  return "<tool_call>\n<function=" + name + ">\n<parameter=" + key + ">\n" +
         args + "\n</parameter>\n</function>\n</tool_call>";
}

void TestStripSuffix() {
  std::string model = "test-model:team";
  Expect(superroc::server::team::StripTeamSuffix(&model), "suffix stripped");
  Expect(model == "test-model", "suffix leaves the base model");
  model = "test-model";
  Expect(!superroc::server::team::StripTeamSuffix(&model),
         "plain model has no suffix");
  Expect(model == "test-model", "plain model is unchanged");
  model = ":team";
  Expect(superroc::server::team::StripTeamSuffix(&model), "bare suffix");
  Expect(model.empty(), "bare suffix leaves an empty base");
  model = "test-model:team:team";
  Expect(superroc::server::team::StripTeamSuffix(&model), "one suffix");
  Expect(model == "test-model:team", "only one suffix is removed");
}

void TestDelegateTool() {
  const auto tool = superroc::server::team::DelegateTool();
  Expect(tool.name == "delegate", "delegate tool name");
  Expect(tool.description ==
             "Run several independent subtasks in parallel with workers that "
             "already have this whole conversation. Use it when the work "
             "splits into parts that do not depend on each other. Each "
             "worker returns text only. You combine the results.",
         "delegate tool description");
  const Value schema = superroc::json::parse(tool.parameters_json);
  Expect(schema.member_str("type") == "object", "delegate schema is object");
  bool tasks_required = false;
  if (const Value* required = schema.find("required");
      required != nullptr && required->is_array()) {
    for (const auto& entry : required->items()) {
      if (entry.is_string() && entry.str() == "tasks")
        tasks_required = true;
    }
  }
  Expect(tasks_required, "delegate schema requires tasks");
}

void TestParseDelegateArguments() {
  const SubagentOptions options = TestOptions();
  std::vector<superroc::server::team::TeamTask> out;
  std::string error;
  using superroc::server::team::ParseDelegateArguments;
  Expect(ParseDelegateArguments(R"({"tasks":[
      {"id":"a","prompt":"do a"},
      {"id":"b","prompt":"use {{a}}","depends_on":["a"]}]})",
                                options, &out, &error),
         "valid delegate arguments parse: " + error);
  Expect(out.size() == 2, "two tasks parse");
  Expect(out[1].depends_on.size() == 1 && out[1].depends_on[0] == "a",
         "dependency parses");
  Expect(!ParseDelegateArguments(R"({"tasks":[]})", options, &out, &error),
         "empty tasks fail");
  Expect(!ParseDelegateArguments(
             R"({"tasks":[{"id":"a","prompt":"x"},{"id":"a","prompt":"y"}]})",
             options, &out, &error) &&
             error.find("duplicate task id") != std::string::npos,
         "duplicate ids fail");
  Expect(!ParseDelegateArguments(
             R"({"tasks":[{"id":"a","prompt":"x","depends_on":["b"]}]})",
             options, &out, &error) &&
             error.find("unknown dependency") != std::string::npos,
         "unknown dependency fails");
  Expect(!ParseDelegateArguments(
             R"({"tasks":[{"id":"a","prompt":"x","depends_on":["a"]}]})",
             options, &out, &error) &&
             error.find("depends on itself") != std::string::npos,
         "self dependency fails");
  Expect(!ParseDelegateArguments(
             R"({"tasks":[{"id":"a","prompt":"use {{b}}","depends_on":["b"]},
        {"id":"b","prompt":"use {{a}}","depends_on":["a"]}]})",
             options, &out, &error) &&
             error.find("dependency cycle") != std::string::npos,
         "cycles fail");
  Expect(!ParseDelegateArguments(
             R"({"tasks":[{"id":"a","prompt":"use {{b.x}}"},
        {"id":"b","prompt":"use {{a}}"}]})",
             options, &out, &error) &&
             error.find("dependency cycle") != std::string::npos,
         "cycles through references alone fail");
  // An error costs the lead a whole turn, so what it surely meant is done.
  Expect(
      ParseDelegateArguments(
          R"({"tasks":[{"id":"a","prompt":"use {{b}} in {{ghost}} and ${{ x }}"},
        {"id":"b","prompt":"base"}]})",
          options, &out, &error) &&
          out[0].depends_on == std::vector<std::string>{"b"},
      "a named part is waited for, other braces are text: " + error);
  std::string eight;
  for (int i = 0; i < 8; ++i)
    eight += (i ? "," : "") + std::string(R"({"id":"p)") + std::to_string(i) +
             R"(","prompt":"x")" + (i == 0 ? R"(,"max_tokens":9000)" : "") +
             "}";
  Expect(ParseDelegateArguments("{\"tasks\":[" + eight + "]}", options, &out,
                                &error) &&
             out[0].effective_max_tokens == 4096 &&
             out[7].effective_max_tokens == 1755,
         "eight parts without limits share the total: " + error);
  Expect(
      ParseDelegateArguments(
          R"({"tasks":[{"id":"a","prompt":"x","max_tokens":4096},{"id":"b","prompt":"x","max_tokens":4096},
        {"id":"c","prompt":"x","max_tokens":4096},{"id":"d","prompt":"x","max_tokens":4096},
        {"id":"e","prompt":"x","max_tokens":4096}]})",
          options, &out, &error) &&
          out[4].effective_max_tokens == 3276,
      "limits that do not fit together are shared out: " + error);
  SubagentOptions tight = options;
  tight.max_total_completion_tokens = 10;
  Expect(!ParseDelegateArguments(
             R"({"tasks":[{"id":"a","prompt":"x","max_tokens":6},
        {"id":"b","prompt":"y","max_tokens":6}]})",
             tight, &out, &error) &&
             error.find("token limits") != std::string::npos,
         "token budget fails");
}

void TestWorkerRequest() {
  ChatRequest lead;
  lead.messages.push_back({superroc::tokenization::ChatRole::kUser, "hello"});
  lead.tools.push_back(superroc::server::team::DelegateTool());
  lead.client_id = "c9";
  superroc::server::team::TeamTask task;
  task.id = "w1";
  task.prompt = "do the thing";
  task.effective_max_tokens = 128;
  const ChatRequest worker = superroc::server::team::WorkerRequest(lead, task);
  Expect(worker.messages.size() == 2, "worker keeps the lead messages");
  Expect(worker.messages[0].content == "hello", "worker keeps lead content");
  Expect(worker.messages[1].content.find("do the thing") != std::string::npos,
         "worker carries the part prompt");
  Expect(worker.tools.size() == lead.tools.size(), "worker keeps lead tools");
  Expect(worker.subagent, "worker is a subagent");
  Expect(!worker.team, "worker is not a team lead");
  Expect(!worker.constrained_tools, "worker is unconstrained");
  Expect(worker.output_budget == 128, "worker budget is the task limit");
  task.context = superroc::server::team::TeamTask::Context::kNone;
  const ChatRequest lone = superroc::server::team::WorkerRequest(lead, task);
  Expect(lone.messages.size() == 1, "isolated worker has one message");
  Expect(lone.tools.empty(), "isolated worker has no tools");
}

void TestDelegateResult() {
  using superroc::server::orchestration::Result;
  Result result;
  Value ok = Value::object();
  ok["id"] = "w1";
  ok["status"] = "completed";
  ok["content"] = "alpha";
  Value bad = Value::object();
  bad["id"] = "w2";
  bad["status"] = "failed";
  Value error = Value::object();
  error["message"] = "boom";
  bad["error"] = std::move(error);
  result.results = {ok, bad};
  const Value parsed =
      superroc::json::parse(superroc::server::team::DelegateResult(result));
  const Value* results = parsed.find("results");
  Expect(results != nullptr && results->is_array() && results->size() == 2,
         "delegate result keeps both tasks");
  Expect(results->items()[0].member_str("content") == "alpha",
         "delegate result keeps content");
  Expect(results->items()[1].member_str("error") == "boom",
         "delegate result keeps errors");
}

void TestWorkerPromptPrefix() {
  ChatRequest lead;
  lead.messages.push_back(
      {superroc::tokenization::ChatRole::kSystem, "Be brief."});
  lead.messages.push_back(
      {superroc::tokenization::ChatRole::kUser, "Split this."});
  lead.tools.push_back(superroc::server::team::DelegateTool());
  superroc::server::team::TeamTask task;
  task.id = "w1";
  task.prompt = "first part";
  task.effective_max_tokens = 64;
  const ChatRequest worker = superroc::server::team::WorkerRequest(lead, task);
  std::string error;
  std::size_t lead_stable = 0;
  const auto lead_render = superroc::tokenization::QwenChatTemplate::Render(
      std::span<const superroc::tokenization::ChatMessage>(lead.messages),
      std::span<const superroc::tokenization::ChatTool>(lead.tools), {}, &error,
      nullptr, &lead_stable);
  std::size_t worker_stable = 0;
  const auto worker_render = superroc::tokenization::QwenChatTemplate::Render(
      std::span<const superroc::tokenization::ChatMessage>(worker.messages),
      std::span<const superroc::tokenization::ChatTool>(worker.tools), {},
      &error, nullptr, &worker_stable);
  Expect(lead_render.has_value() && worker_render.has_value(),
         "both prompts render");
  // The trailing assistant header is not stable; everything before it is
  // the lead's exact prompt and must survive byte for byte.
  Expect(worker_stable >= lead_stable,
         "worker keeps the whole stable lead prefix");
  Expect(worker_render->substr(0, lead_stable) ==
             lead_render->substr(0, lead_stable),
         "worker prompt starts with the lead prompt");
}

std::string ChatBody(const std::string& model, const std::string& content,
                     bool stream, const Value* tools = nullptr,
                     bool orchestration = false) {
  Value body = Value::object();
  body["model"] = model;
  Value messages = Value::array();
  Value user = Value::object();
  user["role"] = "user";
  user["content"] = content;
  messages.push_back(std::move(user));
  body["messages"] = std::move(messages);
  if (tools != nullptr)
    body["tools"] = *tools;
  body["stream"] = stream;
  if (stream) {
    Value options = Value::object();
    options["include_usage"] = true;
    if (orchestration)
      options["include_orchestration"] = true;
    body["stream_options"] = std::move(options);
  }
  return body.dump();
}

Value LookupToolDef() {
  Value tool = Value::object();
  tool["type"] = "function";
  Value function = Value::object();
  function["name"] = "lookup";
  function["description"] = "look things up";
  Value parameters = Value::object();
  parameters["type"] = "object";
  Value properties = Value::object();
  Value id = Value::object();
  id["type"] = "string";
  properties["id"] = std::move(id);
  parameters["properties"] = std::move(properties);
  Value required = Value::array();
  required.push_back(Value(std::string("id")));
  parameters["required"] = std::move(required);
  function["parameters"] = std::move(parameters);
  tool["function"] = std::move(function);
  return tool;
}

// Generic SSE collector: chat chunks are bare data lines, Responses and
// Messages use named events. [DONE] only ends chat streams.
std::vector<Value> CollectEvents(HttpResponse& response) {
  Expect(static_cast<bool>(response.streaming_body),
         "streaming request returns a streaming body");
  std::vector<Value> events;
  response.streaming_body([&](std::string_view part) {
    if (part == "data: [DONE]\n\n")
      return true;
    const std::size_t at = part.find("data: ");
    Expect(at != std::string_view::npos, "stream part carries data");
    events.push_back(superroc::json::parse(part.substr(at + 6)));
    return true;
  });
  return events;
}

bool HasToolCalls(const Value& body) {
  const Value* choices = body.find("choices");
  if (choices == nullptr || !choices->is_array() || choices->empty())
    return false;
  return choices->items()[0].find("message")->find("tool_calls") != nullptr;
}

void TestNoDelegationEqual() {
  for (const bool stream : {false, true}) {
    for (const char* api : {"chat", "responses", "messages"}) {
      FakeBackend plain_backend;
      plain_backend.script = [](const ChatRequest&) {
        return std::vector<std::string>{"hello"};
      };
      FakeBackend team_backend;
      team_backend.script = [](const ChatRequest&) {
        return std::vector<std::string>{"hello"};
      };
      // Chat runs through the HTTP layer, exercising the `:team`
      // model suffix. Responses and Messages run through their
      // compatibility entry points with the team flag set, exactly
      // as the HTTP layer does after stripping the suffix.
      HttpResponse plain_response;
      HttpResponse team_response;
      if (std::string(api) == "chat") {
        plain_response = superroc::server::HandleOpenAiChat(
            ChatHttp(ChatBody("test-model", "hi", stream), "c-eq"),
            plain_backend);
        team_response = superroc::server::HandleOpenAiChat(
            ChatHttp(ChatBody("test-model:team", "hi", stream, nullptr, true),
                     "c-eq"),
            team_backend);
      } else {
        ChatRequest plain_chat;
        plain_chat.messages.push_back(
            {superroc::tokenization::ChatRole::kUser, "hi", "", ""});
        plain_chat.client_id = "c-eq";
        ChatRequest team_chat = plain_chat;
        team_chat.team = true;
        HttpRequest request;
        request.method = "POST";
        request.client_id = "c-eq";
        superroc::sampling::SamplingConfig sampling;
        if (std::string(api) == "responses") {
          plain_response = superroc::server::CreateOpenAiResponse(
              request, plain_backend, plain_chat, 64, sampling, stream);
          team_response = superroc::server::CreateOpenAiResponse(
              request, team_backend, team_chat, 64, sampling, stream);
        } else {
          plain_response = superroc::server::CreateAnthropicMessage(
              request, plain_backend, plain_chat, 64, sampling, stream);
          team_response = superroc::server::CreateAnthropicMessage(
              request, team_backend, team_chat, 64, sampling, stream);
        }
      }
      // Both say with which thinking they answer, before the first byte.
      const auto thinking = [](const HttpResponse& response) {
        for (const auto& [name, value] : response.headers)
          if (name == superroc::server::kReasoningHeader)
            return value;
        return std::string();
      };
      Expect(thinking(plain_response) == "applied=on; asked=-; source=maker" &&
                 thinking(team_response) == thinking(plain_response),
             "plain and team replies name their thinking");
      Expect(plain_response.status == 200 && team_response.status == 200,
             "plain and team requests are accepted");
      if (!stream) {
        const Value plain =
            Normalized(superroc::json::parse(plain_response.body));
        const Value team =
            Normalized(superroc::json::parse(team_response.body));
        Expect(plain.dump() == team.dump(),
               "team reply without delegation matches the plain model");
      } else {
        auto plain_chunks = CollectEvents(plain_response);
        auto team_chunks = CollectEvents(team_response);
        MaskChunks(&plain_chunks);
        MaskChunks(&team_chunks);
        Expect(plain_chunks.size() == team_chunks.size(),
               "team stream without delegation has the same chunk count");
        for (std::size_t i = 0; i < plain_chunks.size(); ++i) {
          if (plain_chunks[i].dump() != team_chunks[i].dump()) {
            std::cerr << "PLAIN[" << i << "]: " << plain_chunks[i].dump()
                      << "\nTEAM[" << i << "]: " << team_chunks[i].dump()
                      << "\n";
          }
          Expect(plain_chunks[i].dump() == team_chunks[i].dump(),
                 "team stream chunk matches the plain model");
        }
      }
    }
  }
}

void TestTeamAnswerRoom() {
  ChatRequest step;
  step.reasoning.budget_tokens = 8000;
  step.reasoning.budget_from_server = true;
  for (const auto& [length, expected] : {std::pair{6000, 4500},
                                         {1024, 768},
                                         {8000, 6000},
                                         {512, 256},
                                         {511, 8000},
                                         {0, 8000}}) {
    superroc::server::team::SetTurnBudget(&step, length);
    Expect(step.reasoning.budget_tokens == expected,
           "recompute from the original server limit for each reply length");
  }
  step.reasoning.enabled = false;
  superroc::server::team::SetTurnBudget(&step, 1024);
  Expect(step.reasoning.budget_tokens == 8000, "leave thinking off");

  struct Case {
    std::size_t server_limit;
    bool explicit_limit;
  };
  for (const bool streaming : {false, true}) {
    for (const auto& [server_limit, explicit_limit] :
         {Case{8000, false}, Case{2000, false}, Case{8000, true}}) {
      FakeBackend backend;
      backend.defaults.budget_tokens = server_limit;
      backend.script = [&](const ChatRequest& request) {
        const bool worker = request.subagent;
        const bool resumed =
            !worker && request.messages.back().role ==
                           superroc::tokenization::ChatRole::kTool;
        const std::size_t length = worker ? 1024 : (resumed ? 5998 : 6000);
        const std::size_t expected =
            explicit_limit ? 8000 : std::min(server_limit, length - length / 4);
        Expect(request.output_budget == length,
               "each team step uses its own output length");
        Expect(request.reasoning.budget_tokens == expected,
               "only inherited budgets leave answer room on each team step");
        Expect(expected == server_limit
                   ? !request.reasoning.shortened_from
                   : request.reasoning.shortened_from == server_limit,
               "retain the original server limit across team turns");
        if (worker || resumed)
          return std::vector<std::string>{"done"};
        return std::vector<std::string>{DelegateCallPieces(
            R"([{"id":"w1","prompt":"one","max_tokens":1024},
                {"id":"w2","prompt":"two","max_tokens":1024,"context":"none"}])")};
      };
      Value body = superroc::json::parse(
          ChatBody("test-model:team", "answer reserve", streaming));
      body["max_tokens"] = 6000;
      if (explicit_limit)
        body["reasoning_budget_tokens"] = 8000;
      auto response = superroc::server::HandleOpenAiChat(
          ChatHttp(body.dump(), "c-reserve"), backend);
      if (streaming)
        (void)CollectChunks(response);
      else
        (void)ParseBody(response);
      Expect(backend.worker_calls == 2 && backend.lead_calls == 2,
             "check both worker contexts and the resumed lead");
    }
  }

  // A model that always thinks, a short reply, and the server budget.
  const auto always_thinks = [](FakeBackend* backend) {
    backend->defaults.budget_tokens = 8000;
    backend->defaults.maker =
        &superroc::MakerProfileOf(superroc::MakerModel::kInkling2);
  };
  const auto two_lead_turns = [](FakeBackend* backend,
                                 std::size_t expected_budget,
                                 std::string_view message) {
    backend->script = [expected_budget, message](const ChatRequest& request) {
      if (request.subagent)
        return std::vector<std::string>{"done"};
      Expect(request.reasoning.budget_tokens == expected_budget, message);
      const bool resumed = request.messages.back().role ==
                           superroc::tokenization::ChatRole::kTool;
      if (resumed)
        return std::vector<std::string>{"{}"};
      return std::vector<std::string>{DelegateCallPieces(
          R"([{"id":"w1","prompt":"one","max_tokens":1024}])")};
    };
  };

  {
    FakeBackend backend;
    always_thinks(&backend);
    two_lead_turns(&backend, 150,
                   "lead keeps half the reply for a required JSON format");
    Value body =
        superroc::json::parse(ChatBody("test-model:team", "json half", false));
    body["max_tokens"] = 300;
    body["response_format"] =
        superroc::json::parse(R"({"type":"json_object"})");
    auto response = superroc::server::HandleOpenAiChat(
        ChatHttp(body.dump(), "c-json-half"), backend);
    (void)ParseBody(response);
    Expect(backend.lead_calls == 2,
           "JSON format request runs a first and a second lead turn");
  }
  {
    FakeBackend backend;
    always_thinks(&backend);
    two_lead_turns(&backend, 8000,
                   "without a JSON format the short reply keeps the server "
                   "budget");
    Value body =
        superroc::json::parse(ChatBody("test-model:team", "plain half", false));
    body["max_tokens"] = 300;
    auto response = superroc::server::HandleOpenAiChat(
        ChatHttp(body.dump(), "c-plain-half"), backend);
    (void)ParseBody(response);
    Expect(backend.lead_calls == 2,
           "plain request runs a first and a second lead turn");
  }
}

void TestOneDelegation() {
  FakeBackend backend;
  backend.script = [](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos) {
      if (last.find("alpha") != std::string::npos)
        return std::vector<std::string>{"A-done"};
      if (last.find("beta") != std::string::npos)
        return std::vector<std::string>{"B-done"};
      return std::vector<std::string>{"C-done"};
    }
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"the end"};
    }
    return std::vector<std::string>{
        DelegateCallPieces(R"([{"id":"w1","prompt":"do alpha"},
          {"id":"w2","prompt":"do beta"},{"id":"w3","prompt":"do gamma"}])")};
  };
  const auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "split it", false), "c-del"),
      backend);
  const Value body = ParseBody(response);
  Expect(MessageContent(body) == "the end", "delegated reply is ordinary");
  Expect(!HasToolCalls(body), "delegate calls stay hidden");
  const Value* usage = body.find("usage");
  Expect(usage != nullptr, "team reply carries usage");
  Expect(usage->member_size("prompt_tokens") == 7,
         "prompt counts the lead prompt");
  Expect(usage->member_size("completion_tokens") == 10,
         "completion sums lead turns and workers");
  Expect(usage->find("completion_tokens_details")
                 ->member_size("reasoning_tokens") == 5,
         "thinking tokens sum lead turns and workers");
  const Value* orch = usage->find("orchestration");
  Expect(orch != nullptr, "usage carries orchestration");
  Expect(orch->member_size("delegations") == 1, "one delegation ran");
  Expect(orch->member_size("workers") == 3, "three workers ran");
  Expect(orch->member_size("worker_completion_tokens") == 6,
         "worker tokens are summed");
  Expect(orch->member_size("shared_prompt_tokens") == 15,
         "shared prompt tokens are summed");
  Expect(backend.worker_calls.load() == 3, "three worker generations ran");
  Expect(backend.lead_calls.load() == 2, "lead ran twice");
}

void TestTeamWorkTotals() {
  using Result = TextGenerationBackend::Result;
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.script = [](const ChatRequest& chat) {
      const auto& last = chat.messages.back();
      if (chat.subagent) {
        if (last.content.find("fail") != std::string::npos)
          throw std::invalid_argument("worker rejected");
        if (last.content.find("short") != std::string::npos)
          return std::vector<std::string>{"A", "B"};
        return std::vector<std::string>{"C", "D", "E"};
      }
      if (last.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"the", " final", " answer", "."};
      return std::vector<std::string>{DelegateCallPieces(
          R"([{"id":"a","prompt":"short"},{"id":"b","prompt":"long"},
              {"id":"c","prompt":"fail"},
              {"id":"d","prompt":"skip","depends_on":["c"]}])")};
    };
    bool missing = false;
    double invalid = 0.0;
    backend.measure = [&](const ChatRequest& chat, Result& r) {
      const auto pieces = r.completion_tokens / 2;
      r.ttft_ms = 2.0 + pieces;
      r.prefill_tokens = pieces + 1;
      r.prompt_tokens = r.cached_prompt_tokens + r.prefill_tokens;
      r.prefill_chunks = 1;
      r.prefill_ms = 2.0 * r.prefill_tokens;
      r.decode_ms = 4.0 * r.completion_tokens;
      r.multi_token_steps = pieces + 1;
      r.multi_token_selections = 2 * pieces;
      r.draft_rounds = pieces;
      r.draft_tokens = 2 * pieces;
      r.draft_accepted_tokens = pieces;
      if (missing && chat.subagent && pieces == 2) {
        r.prefill_ms = invalid;
        r.decode_ms = invalid;
      }
    };
    const auto run = [&] {
      auto response = superroc::server::HandleOpenAiChat(
          ChatHttp(ChatBody("test-model:team", "split", stream), "c-work"),
          backend);
      if (!stream)
        return ParseBody(response);
      const auto chunks = CollectChunks(response);
      Expect(chunks.size() >= 2 && chunks.back().find("timings") &&
                 chunks[chunks.size() - 2].find("timings") &&
                 chunks.back().find("timings")->dump() ==
                     chunks[chunks.size() - 2].find("timings")->dump(),
             "terminal and usage chunks carry the same timings");
      return chunks.back();
    };
    const auto body = run();
    Expect(backend.chat_calls == 5 && backend.worker_calls == 2,
           "two leads, two workers, one rejected and one skipped worker");
    const auto* timings = body.find("timings");
    const auto* usage = body.find("usage");
    const auto* metrics = usage ? usage->find("superroc") : nullptr;
    Expect(timings && metrics && usage->member_size("prompt_tokens") == 7 &&
               usage->member_size("cached_tokens") == 5 &&
               metrics->member_double("ttft_ms") == 3.0,
           "the first lead determines prompt usage and first token latency");
    Expect(timings->member_size("predicted_n") == 20 &&
               timings->member_double("predicted_ms") == 80.0 &&
               timings->member_double("predicted_per_second") == 250.0 &&
               metrics->member_double("decode_ms") == 80.0 &&
               usage->member_double("completion_tokens_per_second") == 250.0,
           "decode time covers every lead and worker token");
    Expect(timings->member_size("prompt_n") == 14 &&
               timings->member_double("prompt_ms") == 28.0 &&
               metrics->member_size("prefill_chunks") == 4 &&
               usage->member_double("prompt_tokens_per_second") == 500.0,
           "prefill time and executed tokens include hidden turns");
    Expect(timings->member_size("multi_token_steps") == 14 &&
               timings->member_size("multi_token_selections") == 20 &&
               metrics->member_size("multi_token_steps") == 14 &&
               metrics->member_size("multi_token_selections") == 20,
           "runner steps include hidden work even when no draft was offered");
    Expect(timings->member_size("draft_rounds") == 10 &&
               timings->member_size("draft_n") == 20 &&
               timings->member_size("draft_n_accepted") == 10 &&
               metrics->member_size("draft_rounds") == 10 &&
               usage->member_size("draft_tokens") == 20 &&
               usage->member_size("draft_tokens_accepted") == 10,
           "draft counters cover the same work as completion tokens");
    missing = true;
    for (double ms : {0.0, -5.0, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
      invalid = ms;
      const auto untimed = run();
      const auto* counts = untimed.find("timings");
      const auto* rates = untimed.find("usage");
      Expect(
          counts && rates && counts->member_size("predicted_n") == 20 &&
              counts->member_double("predicted_ms", -1) == 0.0 &&
              counts->member_size("prompt_n") == 14 &&
              counts->member_double("prompt_ms", -1) == 0.0 &&
              rates->member_double("completion_tokens_per_second", -1) == 0.0 &&
              rates->member_double("prompt_tokens_per_second", -1) == 0.0,
          "an untimed worker keeps its tokens without inflating the rate");
    }
  }
}

void TestMessagesStopAfterDelegation() {
  using superroc::tokenization::ChatRole;
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.script = [](const ChatRequest& chat) {
      if (chat.subagent)
        return std::vector<std::string>{"worker reply"};
      if (chat.messages.back().role == ChatRole::kTool)
        return std::vector<std::string>{"answer", "<END>"};
      return std::vector<std::string>{
          DelegateCallPieces(R"([{"id":"w1","prompt":"check"}])")};
    };
    HttpRequest request;
    request.client_id = stream ? "c-stop-stream" : "c-stop";
    ChatRequest chat;
    chat.client_id = request.client_id;
    chat.team = true;
    chat.messages.push_back({ChatRole::kUser, "delegate then answer"});
    chat.stop_sequences = {"unused", "<END>"};
    auto response = superroc::server::CreateAnthropicMessage(
        request, backend, chat, 64, {}, stream);
    Value terminal;
    if (stream) {
      for (const auto& event : CollectEvents(response))
        if (event.member_str("type") == "message_delta")
          terminal = event;
    } else {
      terminal = ParseBody(response);
    }
    Expect(backend.lead_calls == 2 && backend.worker_calls == 1,
           "the lead answers after one hidden delegation");
    const auto* stop = stream ? terminal.find("delta") : &terminal;
    Expect(stop && stop->member_str("stop_reason") == "stop_sequence",
           "Messages reports the final lead's stop reason");
    Expect(stop->member_str("stop_sequence") == "<END>",
           "Messages preserves the final lead's matched stop sequence");
    const auto* usage = terminal.find("usage");
    const auto* details =
        usage ? usage->find("output_tokens_details") : nullptr;
    Expect(details && usage->member_size("output_tokens") == 8 &&
               details->member_size("thinking_tokens") == 4,
           "Messages counts both lead turns and the worker");
  }
}

// The conversation belongs to the user: a worker that waits for another one
// reads it as it was written.
void TestConversationKeepsItsBraces() {
  FakeBackend backend;
  std::mutex mutex;
  std::string seen;
  backend.script = [&](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos) {
      if (last.find("write the title") != std::string::npos)
        return std::vector<std::string>{"Old bikes"};
      const std::lock_guard<std::mutex> lock(mutex);
      seen = request.messages.front().content + "|" + last;
      return std::vector<std::string>{"B-done"};
    }
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"the end"};
    }
    return std::vector<std::string>{
        DelegateCallPieces(R"([{"id":"title","prompt":"write the title"},
          {"id":"body","prompt":"write the text for {{title}}"}])")};
  };
  const auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "Fill <h1>{{title}}</h1>", false),
               "c-braces"),
      backend);
  Expect(MessageContent(ParseBody(response)) == "the end", "both parts ran");
  Expect(seen.starts_with("Fill <h1>{{title}}</h1>|") &&
             seen.find("write the text for Old bikes") != std::string::npos,
         "the result goes into the task alone: " + seen);
}

void TestStreamTextBeforeWorkers() {
  FakeBackend backend;
  std::atomic<bool> release{false};
  std::atomic<int> worker_done{0};
  backend.script = [&](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos) {
      while (!release.load())
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      ++worker_done;
      return std::vector<std::string>{"W-done"};
    }
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"the end"};
    }
    return std::vector<std::string>{
        "working...",
        DelegateCallPieces(R"([{"id":"w1","prompt":"gated work"}])")};
  };
  auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "go", true), "c-stream"), backend);
  std::string output;
  std::mutex mutex;
  std::thread writer([&] {
    response.streaming_body([&](std::string_view chunk) {
      const std::lock_guard<std::mutex> lock(mutex);
      output.append(chunk);
      return true;
    });
  });
  bool saw_text = false;
  for (int i = 0; i < 200 && !saw_text; ++i) {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      saw_text = output.find("working...") != std::string::npos;
    }
    if (!saw_text)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  Expect(saw_text, "lead text streams before workers finish");
  Expect(worker_done.load() == 0, "no worker finished before the release");
  release.store(true);
  writer.join();
  Expect(output.find("the end") != std::string::npos,
         "streamed reply completes");
  Expect(output.find("data: [DONE]") != std::string::npos, "stream ends");
}

void TestClientOnly() {
  FakeBackend backend;
  backend.script = [](const ChatRequest&) {
    return std::vector<std::string>{ClientCallPieces("lookup", "1")};
  };
  Value tools = Value::array();
  tools.push_back(LookupToolDef());
  const auto team_response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "look", false, &tools), "c-co"),
      backend);
  const Value team = ParseBody(team_response);
  Expect(HasToolCalls(team), "client tool call is forwarded");
  FakeBackend plain_backend;
  plain_backend.script = [](const ChatRequest&) {
    return std::vector<std::string>{ClientCallPieces("lookup", "1")};
  };
  const auto plain_response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model", "look", false, &tools), "c-co2"),
      plain_backend);
  const Value plain = Normalized(superroc::json::parse(plain_response.body));
  const Value masked_team = Normalized(team);
  Expect(plain.dump() == masked_team.dump(),
         "client-only team reply matches the plain model");
}

void TestDelegateAndClientOrders() {
  for (const bool delegate_first : {true, false}) {
    FakeBackend backend;
    backend.script = [&](const ChatRequest& request) {
      const std::string& last = request.messages.back().content;
      if (last.find("Do only this part") != std::string::npos)
        return std::vector<std::string>{"W-done"};
      // The second lead turn echoes the hidden tool results so the test
      // can see what the first turn did with each call.
      for (const auto& message : request.messages) {
        if (message.role == superroc::tokenization::ChatRole::kTool) {
          std::string echo = "echo|";
          for (const auto& other : request.messages) {
            if (other.role == superroc::tokenization::ChatRole::kTool)
              echo += other.content + "|";
          }
          return std::vector<std::string>{echo};
        }
      }
      std::string delegate =
          DelegateCallPieces(R"([{"id":"w1","prompt":"solo"}])");
      std::string client = ClientCallPieces("lookup", "7");
      if (delegate_first)
        return std::vector<std::string>{delegate + client};
      return std::vector<std::string>{client + delegate};
    };
    Value tools = Value::array();
    tools.push_back(LookupToolDef());
    const auto response = superroc::server::HandleOpenAiChat(
        ChatHttp(ChatBody("test-model:team", "mix", false, &tools),
                 delegate_first ? "c-mix-a" : "c-mix-b"),
        backend);
    const Value body = ParseBody(response);
    if (delegate_first) {
      Expect(!HasToolCalls(body), "delegate-first turn hides every call");
      Expect(MessageContent(body).find("Not run") != std::string::npos,
             "delegate-first turn leaves the client call for later");
      const Value* orch = body.find("usage")->find("orchestration");
      Expect(orch != nullptr && orch->member_size("delegations") == 1,
             "delegate-first turn runs one delegation");
    } else {
      Expect(HasToolCalls(body), "client-first call is forwarded");
      const Value* usage = body.find("usage");
      Expect(usage == nullptr || usage->find("orchestration") == nullptr ||
                 usage->find("orchestration")->member_size("workers") == 0,
             "client-first turn drops the delegate call");
    }
  }
}

void TestParseErrorThenSuccess() {
  FakeBackend backend;
  backend.script = [](const ChatRequest& request) {
    int tools_seen = 0;
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        ++tools_seen;
    }
    if (tools_seen >= 2)
      return std::vector<std::string>{"recovered"};
    if (tools_seen == 1) {
      return std::vector<std::string>{
          DelegateCallPieces(R"([{"id":"w1","prompt":"fine"}])")};
    }
    return std::vector<std::string>{
        DelegateCallPieces(R"([{"id":"w1","prompt":"x"},
          {"id":"w1","prompt":"dupe"}])")};
  };
  const auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "go", false), "c-perr"), backend);
  const Value body = ParseBody(response);
  Expect(MessageContent(body) == "recovered", "parse error then success");
  const Value* orch = body.find("usage")->find("orchestration");
  Expect(orch != nullptr && orch->member_size("delegations") == 2,
         "parse error costs a delegation");
  Expect(orch != nullptr && orch->member_size("workers") == 1,
         "the retry runs one worker");
}

void TestDependency() {
  FakeBackend backend;
  backend.script = [](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos) {
      if (last.find("second") != std::string::npos) {
        Expect(last.find("FIRST-RESULT") != std::string::npos,
               "dependency reference is substituted");
        return std::vector<std::string>{"SECOND-RESULT"};
      }
      return std::vector<std::string>{"FIRST-RESULT"};
    }
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"combined"};
    }
    return std::vector<std::string>{DelegateCallPieces(
        R"([{"id":"w1","prompt":"first step"},
          {"id":"w2","prompt":"second step after {{w1}}",
           "depends_on":["w1"]}])")};
  };
  const auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "chain", false), "c-dep"), backend);
  Expect(MessageContent(ParseBody(response)) == "combined",
         "dependent tasks run in order");
}

void TestWantsTool() {
  FakeBackend backend;
  backend.script = [](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos)
      return std::vector<std::string>{ClientCallPieces("lookup", "42")};
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"saw|" + message.content + "|"};
    }
    return std::vector<std::string>{
        DelegateCallPieces(R"([{"id":"w1","prompt":"call something"}])")};
  };
  Value tools = Value::array();
  tools.push_back(LookupToolDef());
  const auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "want", false, &tools), "c-wt"),
      backend);
  const std::string content = MessageContent(ParseBody(response));
  Expect(content.find("wants_tool") != std::string::npos,
         "worker tool call surfaces as wants_tool");
  Expect(content.find("lookup") != std::string::npos,
         "wants_tool names the tool");
  Expect(content.find("42") != std::string::npos,
         "wants_tool carries the arguments");
}

void TestFifthRefused() {
  FakeBackend backend;
  backend.script = [](const ChatRequest& request) {
    if (request.messages.back().content.find("Do only this part") !=
        std::string::npos)
      return std::vector<std::string>{"W"};
    int delegates = 0;
    std::string seen;
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kAssistant &&
          !message.tool_calls.empty())
        ++delegates;
      if (message.role == superroc::tokenization::ChatRole::kTool)
        seen += message.content + "|";
    }
    if (delegates >= 5)
      return std::vector<std::string>{"gave up|" + seen};
    return std::vector<std::string>{
        DelegateCallPieces(R"([{"id":"w1","prompt":"again"}])")};
  };
  const auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "more", false), "c-5th"), backend);
  const Value body = ParseBody(response);
  const std::string content = MessageContent(body);
  Expect(content.find("no delegations left") != std::string::npos,
         "the fifth delegation is refused");
  const Value* orch = body.find("usage")->find("orchestration");
  Expect(orch != nullptr && orch->member_size("delegations") == 4,
         "at most four delegations run");
}

void TestDisconnectCancels() {
  FakeBackend backend;
  backend.block_workers = true;
  backend.script = [](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos)
      return std::vector<std::string>{"never"};
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"late"};
    }
    return std::vector<std::string>{
        "starting", DelegateCallPieces(R"([{"id":"w1","prompt":"slow"}])")};
  };
  auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "go", true, nullptr, true),
               "c-disc"),
      backend);
  bool disconnected = false;
  response.streaming_body([&](std::string_view chunk) {
    if (chunk.find("task.started") != std::string::npos) {
      disconnected = true;
      return false;  // Client is gone.
    }
    return true;
  });
  Expect(disconnected, "disconnect lands during the worker run");
  Expect(backend.saw_cancel.load(), "disconnect cancels the workers");
}

void TestHiddenRestore() {
  FakeBackend backend;
  backend.script = [](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos)
      return std::vector<std::string>{"W-done"};
    if (last == "again") {
      bool calls = false;
      for (const auto& message : request.messages) {
        if (message.role == superroc::tokenization::ChatRole::kAssistant &&
            !message.tool_calls.empty())
          calls = true;
      }
      return std::vector<std::string>{calls ? "restored-ok" : "not-restored"};
    }
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"visible-answer"};
    }
    return std::vector<std::string>{
        DelegateCallPieces(R"([{"id":"w1","prompt":"solo"}])")};
  };
  const auto first = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "split please", false), "c-hid"),
      backend);
  Expect(MessageContent(ParseBody(first)) == "visible-answer",
         "first reply is the visible answer");
  Value second = Value::object();
  second["model"] = "test-model:team";
  Value messages = Value::array();
  Value user = Value::object();
  user["role"] = "user";
  user["content"] = "split please";
  messages.push_back(std::move(user));
  Value replay = Value::object();
  replay["role"] = "assistant";
  replay["content"] = "visible-answer";
  messages.push_back(std::move(replay));
  Value follow = Value::object();
  follow["role"] = "user";
  follow["content"] = "again";
  messages.push_back(std::move(follow));
  second["messages"] = std::move(messages);
  const auto again = superroc::server::HandleOpenAiChat(
      ChatHttp(second.dump(), "c-hid"), backend);
  Expect(MessageContent(ParseBody(again)) == "restored-ok",
         "hidden exchange is restored on the next request");
}

void TestReservedTool() {
  FakeBackend backend;
  backend.script = [](const ChatRequest&) {
    return std::vector<std::string>{"ok"};
  };
  Value tools = Value::array();
  Value reserved = Value::object();
  reserved["type"] = "function";
  Value function = Value::object();
  function["name"] = "delegate";
  function["description"] = "mine";
  reserved["function"] = std::move(function);
  tools.push_back(std::move(reserved));
  const auto refused = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "hi", false, &tools), "c-rsv"),
      backend);
  Expect(refused.status == 400, "reserved tool name is rejected");
  Expect(refused.body.find("tool_name_reserved") != std::string::npos,
         "reserved error names the code");
  const auto allowed = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model", "hi", false, &tools), "c-rsv2"), backend);
  Expect(allowed.status == 200, "plain model keeps its behavior");
}

void TestDisabled404() {
  static SubagentOptions disabled = TestOptions();
  disabled.enabled = false;
  superroc::server::SetTeamSubagentOptions(&disabled);
  FakeBackend backend;
  backend.script = [](const ChatRequest&) {
    return std::vector<std::string>{"ok"};
  };
  const auto chat = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "hi", false), "c-off"), backend);
  Expect(chat.status == 404, "team chat is unknown without orchestrator");
  Expect(chat.body.find("model_not_found") != std::string::npos,
         "team chat 404 names the code");
  Value route_body = Value::object();
  route_body["model"] = "test-model:team";
  route_body["input"] = "hi";
  Expect(superroc::server::RouteTeamModel(&route_body, backend) ==
             superroc::server::TeamModelRoute::kUnknown,
         "team responses route 404s without orchestrator");
  EnableTeam();
}

void TestKeepalive() {
  FakeBackend backend;
  backend.block_workers = true;
  backend.script = [](const ChatRequest& request) {
    const std::string& last = request.messages.back().content;
    if (last.find("Do only this part") != std::string::npos)
      return std::vector<std::string>{"W-done"};
    for (const auto& message : request.messages) {
      if (message.role == superroc::tokenization::ChatRole::kTool)
        return std::vector<std::string>{"the end"};
    }
    return std::vector<std::string>{
        DelegateCallPieces(R"([{"id":"w1","prompt":"slow"}])")};
  };
  auto response = superroc::server::HandleOpenAiChat(
      ChatHttp(ChatBody("test-model:team", "go", true, nullptr, true),
               "c-keep"),
      backend);
  std::string output;
  response.streaming_body([&](std::string_view chunk) {
    output.append(chunk);
    return true;
  });
  Expect(output.find("the end") != std::string::npos,
         "slow workers still complete");
  int keepalives = 0;
  std::size_t at = 0;
  while ((at = output.find("\"delta\":{}", at)) != std::string::npos) {
    const std::size_t end = output.find("\n\n", at);
    const std::string chunk = output.substr(at, end - at);
    if (chunk.find("orchestration") == std::string::npos &&
        chunk.find("timings") == std::string::npos)
      ++keepalives;
    at = end;
  }
  Expect(keepalives >= 1, "a keepalive is written while workers run");
  Expect(output.find("task.completed") != std::string::npos,
         "orchestration events stream alongside");
}

void TestModelList() {
  FakeBackend backend;
  // Plain and unknown models pass through untouched.
  Value plain = Value::object();
  plain["model"] = "test-model";
  Expect(superroc::server::RouteTeamModel(&plain, backend) ==
             superroc::server::TeamModelRoute::kPlain,
         "plain models are untouched");
  Expect(plain.member_str("model") == "test-model",
         "plain model names are unchanged");
  Value missing = Value::object();
  Expect(superroc::server::RouteTeamModel(&missing, backend) ==
             superroc::server::TeamModelRoute::kPlain,
         "requests without a model pass through");
  // The team suffix strips to the base model.
  Value team = Value::object();
  team["model"] = "test-model:team";
  Expect(superroc::server::RouteTeamModel(&team, backend) ==
             superroc::server::TeamModelRoute::kTeam,
         "team models route to the lead loop");
  Expect(team.member_str("model") == "test-model",
         "team routing strips the suffix");
  // Another process's team model stays unknown.
  Value other = Value::object();
  other["model"] = "other-model:team";
  Expect(superroc::server::RouteTeamModel(&other, backend) ==
             superroc::server::TeamModelRoute::kUnknown,
         "foreign team models stay unknown");
  // The list entry carries the team id next to the base model.
  const Value entry = superroc::server::TeamModelEntry(backend);
  Expect(entry.member_str("id") == "test-model:team",
         "team model is listed next to the base model");
  Expect(entry.member_str("object") == "model", "list entry is a model");
}

int RunTeamTests() {
  EnableTeam();
  TestStripSuffix();
  TestDelegateTool();
  TestParseDelegateArguments();
  TestWorkerRequest();
  TestDelegateResult();
  TestWorkerPromptPrefix();
  TestNoDelegationEqual();
  TestTeamAnswerRoom();
  TestOneDelegation();
  TestTeamWorkTotals();
  TestMessagesStopAfterDelegation();
  TestConversationKeepsItsBraces();
  TestStreamTextBeforeWorkers();
  TestClientOnly();
  TestDelegateAndClientOrders();
  TestParseErrorThenSuccess();
  TestDependency();
  TestWantsTool();
  TestFifthRefused();
  TestDisconnectCancels();
  TestHiddenRestore();
  TestReservedTool();
  TestKeepalive();
  TestDisabled404();
  TestModelList();
  std::cout << "team_test: all assertions passed\n";
  return 0;
}

}  // namespace

int main() {
  return RunTeamTests();
}
