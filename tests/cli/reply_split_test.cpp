// What the model writes is split into thought, answer and tool calls the same
// way for every model family and on every route: a buffered chat reply, a
// streamed one cut into pieces at any byte, a task of a batch route, and the
// Responses and Messages endpoints.
// Every case is a reply as a model writes it, with what a client must get.
// Run with --report to list every difference instead of stopping at the first.

#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"

namespace {

using superroc::server::ChatRequest;
using Backend = superroc::server::TextGenerationBackend;
using State = Backend::InitialOutputState;
using Finish = Backend::FinishReason;
using ToolFormat = superroc::sampling::JsonConstraint::ToolFormat;

/// Which parser the server picks for the family.
struct Family {
  bool channels{false};
  bool inkling{false};
  bool gemma4{false};
  bool nemochonk{false};
  bool pythonic{false};
  bool native_tools{false};
  std::optional<ToolFormat> format{ToolFormat::kQwen};
};

struct Call {
  std::string name;
  std::string arguments;
  bool operator==(const Call&) const = default;
};

struct Reply {
  std::string reasoning;
  std::string content;
  std::vector<Call> calls;
  std::string finish;
  std::string error;
};

struct Case {
  std::string name;
  Family family;
  State initial{State::kReasoning};
  /// Offer get_weather and search_web.
  bool tools{false};
  /// The name that search_web has instead.
  std::string search{"search_web"};
  /// The tools take no arguments beside the declared ones.
  bool closed{false};
  /// Ask for a JSON object.
  bool json{false};
  /// With tools: a call is required.
  bool required{false};
  std::string raw;
  std::string reasoning;
  std::string content;
  std::vector<Call> calls;
  Finish finish{Finish::kStop};
  /// The client takes one call at a time.
  bool one_call{false};
  /// The limit fell behind the first call, where the reply had ended.
  bool ends_with_call{false};
  /// What the model writes of it when the generation asks where the reply ends
  /// (ChatRequest::reply_end), if that is not all of it.
  std::optional<std::string> generated;
  /// Whether this run's generation asks.
  bool asks{false};
};

class FormatRequest final : public Backend::GenerationRequest {
public:
  FormatRequest(
      std::shared_ptr<GenerationRequest> inner,
      std::optional<superroc::sampling::JsonConstraint::ToolFormat> format)
      : inner_(std::move(inner)), format_(format) {}
  Backend::Result Wait(const Backend::TokenCallback& on_token,
                       const Backend::ProgressCallback& on_progress,
                       const Backend::StartCallback& on_start) override {
    return inner_->Wait(on_token, on_progress, on_start);
  }
  void Cancel() noexcept override { inner_->Cancel(); }
  std::optional<superroc::sampling::JsonConstraint::ToolFormat> ToolFormat()
      const override {
    return format_;
  }

private:
  std::shared_ptr<GenerationRequest> inner_;
  std::optional<superroc::sampling::JsonConstraint::ToolFormat> format_;
};

/// The pieces of the last generation that asked.
std::vector<std::string> generated_pieces;

/// Replays fixed pieces and ends the way the case asks.
class FakeBackend final : public Backend {
public:
  [[nodiscard]] std::string model_id() const override { return "test-model"; }
  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] InitialOutputState initial_output_state(
      const ChatRequest&) const override {
    return initial;
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }
  Result chat(const ChatRequest& request, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck&,
              const TokenCallback& on_token) override {
    Result result;
    result.prompt_tokens = 1;
    const auto ends = asks && request.reply_end
                          ? request.reply_end(family.format)
                          : ChatRequest::ReplyEnd();
    if (asks)
      generated_pieces.clear();
    for (const std::string& piece : pieces) {
      if (on_token && !on_token(piece)) {
        result.cancelled = true;
        result.finish_reason = FinishReason::kCancelled;
        return result;
      }
      result.text += piece;
      result.tokens.push_back(
          static_cast<superroc::tokenization::TokenId>(result.tokens.size()));
      if (asks)
        generated_pieces.push_back(piece);
      if (ends && ends(piece)) {
        result.completion_tokens = result.tokens.size();
        result.reply_ended = true;
        return result;
      }
    }
    result.completion_tokens = result.tokens.size();
    result.finish_reason = finish;
    return result;
  }
  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, bool stream_output) override {
    return std::make_shared<FormatRequest>(
        Backend::start_chat(request, max_tokens, sampling, is_cancelled,
                            stream_output),
        family.format);
  }
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  [[nodiscard]] bool muse_channel_parse() const override {
    return family.channels;
  }
  [[nodiscard]] bool lfm2_pythonic_tools() const override {
    return family.pythonic;
  }
  [[nodiscard]] bool inkling_block_parse() const override {
    return family.inkling;
  }
  [[nodiscard]] bool gemma4_channel_parse() const override {
    return family.gemma4;
  }
  [[nodiscard]] bool nemochonk_parse() const override {
    return family.nemochonk;
  }
  [[nodiscard]] bool unconstrained_native_tools() const override {
    return family.native_tools;
  }

  Family family;
  std::vector<std::string> pieces;
  FinishReason finish{FinishReason::kStop};
  InitialOutputState initial{InitialOutputState::kReasoning};
  bool asks{false};
};

superroc::server::HttpRequest Request(std::string body) {
  return {.method = "POST",
          .path = "/v1/chat/completions",
          .query = {},
          .body = std::move(body),
          .headers = {},
          .is_cancelled = {}};
}

constexpr std::string_view kTools = R"([
    {"type":"function","function":{"name":"get_weather",
      "description":"Current weather for a city",
      "parameters":{"type":"object","properties":{
        "city":{"type":"string"},"day":{"type":"string"}},
        "required":["city"]}}},
    {"type":"function","function":{"name":"search_web",
      "description":"Search the web",
      "parameters":{"type":"object","properties":{
        "query":{"type":"string"}},"required":["query"]}}}])";

superroc::json::Value ToolsOf(const Case& test) {
  std::string tools(kTools);
  constexpr std::string_view name = "search_web";
  tools.replace(tools.find(name), name.size(), test.search);
  constexpr std::string_view required = R"("required":)";
  for (auto at = tools.find(required); test.closed && at != std::string::npos;
       at = tools.find(required, at + 2 * required.size() + 20))
    tools.insert(at, R"("additionalProperties":false,)");
  return superroc::json::parse(tools);
}

void SetUp(const Case& test, std::vector<std::string> pieces,
           FakeBackend* backend) {
  backend->family = test.family;
  backend->initial = test.initial;
  backend->finish = test.finish;
  backend->pieces = std::move(pieces);
  backend->asks = test.asks;
}

// An answer or an event that cannot be read, such as one that holds half a
// letter, is a fault of the reply.
superroc::json::Value Read(std::string_view text, Reply* reply) {
  try {
    return superroc::json::parse(text);
  } catch (const std::exception& error) {
    reply->error = "not JSON: " + std::string(error.what());
    return superroc::json::Value::object();
  }
}

Reply Buffered(const superroc::server::HttpResponse& response) {
  Reply reply;
  if (response.status != 200) {
    reply.error = response.body;
    return reply;
  }
  const auto output = Read(response.body, &reply);
  const auto* choices = output.find("choices");
  const auto* choice =
      choices && !choices->empty() ? &choices->items()[0] : nullptr;
  const auto* message = choice ? choice->find("message") : nullptr;
  if (!message) {
    reply.error = "no message: " + response.body;
    return reply;
  }
  reply.finish = choice->member_str("finish_reason");
  reply.content = message->member_str("content");
  reply.reasoning = message->member_str("reasoning_content");
  if (const auto* found = message->find("tool_calls"))
    for (const auto& call : found->items()) {
      const auto* function = call.find("function");
      reply.calls.push_back(function ? Call{function->member_str("name"),
                                            function->member_str("arguments")}
                                     : Call{});
    }
  return reply;
}

Reply Streamed(const superroc::server::HttpResponse& response) {
  Reply reply;
  if (response.status != 200 || !response.streaming_body) {
    reply.error = "no stream: " + response.body;
    return reply;
  }
  std::string output;
  response.streaming_body([&](std::string_view part) {
    output += part;
    return true;
  });
  std::size_t cursor = 0;
  while ((cursor = output.find("data: ", cursor)) != std::string::npos) {
    const auto begin = cursor + 6;
    cursor = output.find('\n', begin);
    const auto payload = output.substr(begin, cursor - begin);
    if (payload == "[DONE]")
      break;
    const auto event = Read(payload, &reply);
    if (const auto* error = event.find("error"))
      reply.error = error->member_str("message");
    const auto* choices = event.find("choices");
    if (!choices || choices->empty())
      continue;
    const auto& choice = choices->items()[0];
    if (!choice.member_str("finish_reason").empty())
      reply.finish = choice.member_str("finish_reason");
    const auto* delta = choice.find("delta");
    if (!delta)
      continue;
    reply.content += delta->member_str("content");
    reply.reasoning += delta->member_str("reasoning_content");
    if (const auto* found = delta->find("tool_calls"))
      for (const auto& item : found->items()) {
        const auto index = item.member_size("index");
        if (index >= reply.calls.size())
          reply.calls.resize(index + 1);
        if (const auto* function = item.find("function")) {
          reply.calls[index].name += function->member_str("name");
          reply.calls[index].arguments += function->member_str("arguments");
        }
      }
  }
  return reply;
}

std::string Body(const Case& test, bool stream) {
  auto body = superroc::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"Go."}]})");
  if (test.tools) {
    body["tools"] = ToolsOf(test);
    body["tool_choice"] = test.required ? "required" : "auto";
  }
  if (test.one_call)
    body["parallel_tool_calls"] = false;
  if (test.json)
    body["response_format"] =
        superroc::json::parse(R"({"type":"json_object"})");
  body["stream"] = stream;
  return body.dump();
}

Reply Chat(const Case& test, std::vector<std::string> pieces, bool stream) {
  FakeBackend backend;
  SetUp(test, std::move(pieces), &backend);
  const auto response =
      superroc::server::HandleOpenAiChat(Request(Body(test, stream)), backend);
  return stream ? Streamed(response) : Buffered(response);
}

std::string Describe(const Reply& reply) {
  std::string text =
      "reasoning=[" + reply.reasoning + "] content=[" + reply.content + "]";
  for (const auto& call : reply.calls)
    text += " call=" + call.name + call.arguments;
  text += " finish=" + reply.finish;
  if (!reply.error.empty())
    text += " error=" + reply.error;
  return text;
}

// A task of a batch route. `watched`: the reply comes in pieces too, and what
// they add up to is what the reply says.
Reply Task(const Case& test, std::vector<std::string> pieces, bool watched) {
  FakeBackend backend;
  SetUp(test, std::move(pieces), &backend);
  Reply seen;
  superroc::server::TaskTextFn on_text;
  if (watched)
    on_text = [&](std::string_view piece, bool reasoning) {
      (reasoning ? seen.reasoning : seen.content) += piece;
    };
  const auto output = superroc::server::RunTaskChat(Request(Body(test, false)),
                                                    backend, on_text);
  Reply reply;
  if (const auto* error = output.find("error"))
    reply.error = error->dump();
  else
    reply = Buffered({.status = 200, .body = output.dump()});
  if (watched &&
      (seen.reasoning != reply.reasoning || seen.content != reply.content))
    reply.error = "pieces add up to " + Describe(seen);
  return reply;
}

/// The request as the Responses and Messages endpoints hand it over.
ChatRequest ParsedRequest(const Case& test) {
  ChatRequest chat({{superroc::tokenization::ChatRole::kUser, "Go."}});
  if (test.tools) {
    const auto tools = ToolsOf(test);
    for (const auto& tool : tools.items()) {
      const auto& function = *tool.find("function");
      chat.tools.push_back(
          {.name = function.member_str("name"),
           .description = function.member_str("description"),
           .parameters_json = function.find("parameters")->dump(),
           .definition_json = tool.dump()});
    }
    chat.constrained_tools = true;
    if (test.required)
      chat.tool_choice = ChatRequest::ToolChoice::kRequired;
    chat.parallel_tool_calls = !test.one_call;
  }
  if (test.json)
    chat.response_format = superroc::sampling::JsonConstraint::Object();
  return chat;
}

// The Responses endpoint builds its items from the same split.
Reply Responses(const Case& test, bool stream) {
  const ChatRequest chat = ParsedRequest(test);
  FakeBackend backend;
  SetUp(test, {test.raw}, &backend);
  const auto response = superroc::server::CreateOpenAiResponse(
      Request("{}"), backend, chat, 256, {}, stream);
  Reply reply;
  if (response.status != 200) {
    reply.error = response.body;
    return reply;
  }
  const auto collect = [&](const superroc::json::Value& completed) {
    const auto* output = completed.find("output");
    if (!output) {
      reply.error = "no output: " + completed.dump();
      return;
    }
    for (const auto& item : output->items()) {
      const auto type = item.member_str("type");
      if (type == "function_call")
        reply.calls.push_back(
            {item.member_str("name"), item.member_str("arguments")});
      const char* list = type == "reasoning" ? "summary" : "content";
      const auto* parts = item.find(list);
      if (type == "reasoning" && (!parts || parts->empty()))
        parts = item.find("content");
      if (!parts || !parts->is_array())
        continue;
      for (const auto& part : parts->items())
        (type == "reasoning" ? reply.reasoning : reply.content) +=
            part.member_str("text");
    }
    // The words of the chat endpoint for what this one says in two fields.
    const auto* cut = completed.find("incomplete_details");
    reply.finish =
        completed.member_str("status") != "completed"
            ? (cut && cut->member_str("reason") == "max_output_tokens"
                   ? "length"
                   : completed.member_str("status"))
            : (reply.calls.empty() ? "stop" : "tool_calls");
  };
  if (!stream) {
    collect(Read(response.body, &reply));
    return reply;
  }
  response.streaming_body([&](std::string_view chunk) {
    const auto at = chunk.find("data: ");
    if (at == std::string_view::npos ||
        chunk.substr(at + 6).starts_with("[DONE]"))
      return true;
    const auto event = Read(chunk.substr(at + 6), &reply);
    const auto type = event.member_str("type");
    if (type == "response.completed" || type == "response.incomplete")
      collect(*event.find("response"));
    return true;
  });
  return reply;
}

// So does the Messages endpoint its content blocks.
Reply Messages(const Case& test, bool stream) {
  FakeBackend backend;
  SetUp(test, {test.raw}, &backend);
  const auto response = superroc::server::CreateAnthropicMessage(
      Request("{}"), backend, ParsedRequest(test), 256, {}, stream);
  Reply reply;
  if (response.status != 200) {
    reply.error = response.body;
    return reply;
  }
  // The words of the chat endpoint.
  const auto finish = [&](const superroc::json::Value& message) {
    const auto reason = message.member_str("stop_reason");
    reply.finish = reason == "end_turn"     ? "stop"
                   : reason == "max_tokens" ? "length"
                   : reason == "tool_use"   ? "tool_calls"
                                            : reason;
  };
  if (!stream) {
    const auto message = Read(response.body, &reply);
    if (!reply.error.empty())
      return reply;
    for (const auto& block : message.find("content")->items()) {
      reply.content += block.member_str("text");
      reply.reasoning += block.member_str("thinking");
      if (block.member_str("type") == "tool_use")
        reply.calls.push_back(
            {block.member_str("name"), block.find("input")->dump()});
    }
    finish(message);
    return reply;
  }
  response.streaming_body([&](std::string_view chunk) {
    const auto at = chunk.find("data: ");
    if (at == std::string_view::npos)
      return true;
    const auto event = Read(chunk.substr(at + 6), &reply);
    const auto type = event.member_str("type");
    if (type == "error")
      reply.error = event.dump();
    if (type == "content_block_start" &&
        event.find("content_block")->member_str("type") == "tool_use")
      reply.calls.push_back(
          {event.find("content_block")->member_str("name"), ""});
    const auto* delta = event.find("delta");
    if (type == "message_delta")
      finish(*delta);
    if (type != "content_block_delta")
      return true;
    reply.content += delta->member_str("text");
    reply.reasoning += delta->member_str("thinking");
    if (!reply.calls.empty())
      reply.calls.back().arguments += delta->member_str("partial_json");
    return true;
  });
  return reply;
}

std::string_view Trim(std::string_view value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos)
    return {};
  return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

bool SameJson(const std::string& got, const std::string& want) {
  try {
    return superroc::json::parse(got).dump() ==
           superroc::json::parse(want).dump();
  } catch (const std::exception&) {
    return false;
  }
}

struct Report {
  bool list{false};
  std::map<std::string, std::pair<std::size_t, std::string>> failures;
  std::size_t runs{0};
  std::map<std::string, Reply> first;  // by case, what its first run gave

  void Check(const Case& test, const Reply& got, const std::string& route,
             const std::string& split) {
    ++runs;
    const std::string finish =
        test.finish == Finish::kLength && !test.ends_with_call ? "length"
        : test.calls.empty()                                   ? "stop"
                                                               : "tool_calls";
    // White space at the ends of a thought or an answer: what the buffered
    // reply has. A block of the Messages endpoint never ends in any.
    const auto& whole = first.try_emplace(test.name, got).first->second;
    bool same = got.error.empty() && Trim(got.reasoning) == test.reasoning &&
                Trim(got.content) == test.content && got.finish == finish &&
                (route == "messages" || (got.reasoning == whole.reasoning &&
                                         got.content == whole.content)) &&
                got.calls.size() == test.calls.size();
    for (std::size_t i = 0; same && i < got.calls.size(); ++i)
      same = got.calls[i].name == test.calls[i].name &&
             SameJson(got.calls[i].arguments, test.calls[i].arguments);
    if (same)
      return;
    Fail(test, route,
         split + "\n    got  " + Describe(got) + "\n    want " +
             Describe({test.reasoning, test.content, test.calls, finish, {}}));
  }

  void CheckWritten(const Case& test, const std::string& got,
                    const std::string& want, const std::string& split) {
    ++runs;
    if (got != want)
      Fail(test, "written",
           split + "\n    got  [" + got + "]\n    want [" + want + "]");
  }

  void Fail(const Case& test, const std::string& route,
            const std::string& what) {
    auto& entry = failures[test.name + " | " + route];
    if (++entry.first != 1)
      return;
    entry.second = what;
    if (!list) {
      std::cerr << "Assertion failed: " << test.name << " | " << route << " "
                << entry.second << "\n";
      std::exit(1);
    }
  }
};

// Every case with an answer again with white space around the answer.
std::vector<Case> WithWhiteSpace(std::vector<Case> cases) {
  const std::size_t count = cases.size();
  for (std::size_t i = 0; i < count; ++i) {
    const Case test = cases[i];
    const auto at = test.raw.rfind(test.content);
    if (test.content.empty() || !test.calls.empty() || at == std::string::npos)
      continue;
    auto behind = test;
    behind.name += ", white space behind the answer";
    behind.raw.insert(at + test.content.size(), " \n\n");
    cases.push_back(std::move(behind));
    auto front = test;
    front.name += ", white space in front of the answer";
    front.raw.insert(at, "\n\n");
    cases.push_back(std::move(front));
  }
  return cases;
}

std::vector<Case> Cases() {
  const Family channels{.channels = true, .native_tools = true};
  const Family inkling{.inkling = true};
  const Family gemma4{.gemma4 = true, .native_tools = true, .format = {}};
  const Family nemochonk{.nemochonk = true, .native_tools = true};
  const Family lfm2{.pythonic = true};
  const Family qwen{};
  const Family flint{.format = ToolFormat::kFlint};
  const Family north{.native_tools = true, .format = ToolFormat::kCohere2Moe};
  const std::string to_user = "<|start|>assistant to=user<|message|>";
  const std::string to_self = "<|start|>assistant to=self<|message|>";
  const std::string call =
      "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
      "<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>\n"
      "</atem:function_calls>";
  const auto call_of = [](const std::string& name) {
    return "<atem:function_calls>\n<atem:invoke name=\"" + name +
           "\">\n<atem:parameter name=\"query\">Rome</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>";
  };
  const std::vector<Call> rome{{"get_weather", R"({"city":"Rome"})"}};
  const std::vector<Call> quoted{
      {"get_weather",
       R"({"city":"\"}}<|end_message|><|message_model|><|content_text|>Rome"})"}};
  const std::string qwen_call =
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>";
  return {
      // Message channels. The prompt ends in "<|start|>assistant" with
      // thinking on, after the answer header with thinking off, and after
      // "to=" with thinking off and tools (the server puts that part back in
      // front of the text).
      {.name = "channels, thought and answer",
       .family = channels,
       .raw = " to=self<|message|>Two plus two.<|eom|>" + to_user + "4",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "channels, answer at once",
       .family = channels,
       .raw = " to=user<|message|>4",
       .content = "4"},
      {.name = "channels, answer without a recipient",
       .family = channels,
       .raw = "<|message|>4",
       .content = "4"},
      // Only its end closes a message. The sampler reads it the same way.
      {.name = "channels, answer that quotes the start of a thought",
       .family = channels,
       .raw = " to=user<|message|>See " + to_self + " here.",
       .content = "See <|start|>assistant to=self<|message|> here."},
      {.name = "channels, thought closed before its header",
       .family = channels,
       .raw = "<|eom|>" + to_user + "391",
       .content = "391"},
      {.name = "channels, thought closed after one header token",
       .family = channels,
       .raw = " to<|eom|>" + to_user + "391",
       .content = "391"},
      {.name = "channels, thought closed inside its header",
       .family = channels,
       .raw = " to=self<|eom|>" + to_user + "391",
       .content = "391"},
      {.name = "channels, thought closed inside its header, tools",
       .family = channels,
       .tools = true,
       .raw = " to=<|eom|>" + to_user + "391",
       .content = "391"},
      {.name = "channels, thought closed as it opens",
       .family = channels,
       .raw = " to=self<|message|><|eom|>" + to_user + "391",
       .content = "391"},
      {.name = "channels, thought and call",
       .family = channels,
       .tools = true,
       .raw = " to=self<|message|>I look it up.<|eom|><|start|>assistant "
              "to=get_weather<|message|>" +
              call,
       .reasoning = "I look it up.",
       .calls = rome},
      {.name = "channels, thought, progress text and call",
       .family = channels,
       .tools = true,
       .raw = " to=self<|message|>I look it up.<|eom|><|start|>assistant "
              "to=commentary<|message|>One moment.<|eom|><|start|>assistant "
              "to=get_weather<|message|>" +
              call,
       .reasoning = "I look it up.",
       .content = "One moment.",
       .calls = rome},
      {.name = "channels, progress text and answer",
       .family = channels,
       .raw =
           " to=commentary<|message|>One moment.<|eom|>" + to_user + "It is 4.",
       .content = "One moment.\n\nIt is 4."},
      {.name = "channels, thinking off",
       .family = channels,
       .initial = State::kContent,
       .raw = "4",
       .content = "4"},
      {.name = "channels, thinking off, answer that looks like a tag",
       .family = channels,
       .initial = State::kContent,
       .raw = "<",
       .content = "<"},
      {.name = "channels, thinking off, answer that looks like a header",
       .family = channels,
       .initial = State::kContent,
       .raw = " to=x means assignment",
       .content = "to=x means assignment"},
      {.name = "channels, thinking off, later thought",
       .family = channels,
       .initial = State::kContent,
       .raw = "It is 4.<|eom|>" + to_self + "Was that right? Yes.<|eom|>" +
              to_user + " Really.",
       .content = "It is 4. Really."},
      {.name = "channels, thinking off, cut inside a later thought",
       .family = channels,
       .initial = State::kContent,
       .raw = "It is 4.<|eom|>" + to_self + "Was that right?",
       .content = "It is 4.",
       .finish = Finish::kLength},
      {.name = "channels, thinking off, tools, call",
       .family = channels,
       .initial = State::kContent,
       .tools = true,
       .raw = "<|start|>assistant to=get_weather<|message|>" + call,
       .calls = rome},
      {.name = "channels, thinking off, tools, thought after the call",
       .family = channels,
       .initial = State::kContent,
       .tools = true,
       .raw = "<|start|>assistant to=get_weather<|message|>" + call +
              "<|eom|>" + to_self + "Now I wait.",
       .calls = rome},
      {.name = "channels, thinking off, tools, a thought first",
       .family = channels,
       .initial = State::kContent,
       .tools = true,
       .raw = to_self + "Hm.<|eom|>" + to_user + "Hello.",
       .content = "Hello."},
      // A function can have the name of a reader of the model's own messages.
      {.name = "channels, a call of a function named user",
       .family = channels,
       .tools = true,
       .search = "user",
       .raw = " to=self<|message|>I ask.<|eom|>" + to_user + call_of("user"),
       .reasoning = "I ask.",
       .calls = {{"user", R"({"query":"Rome"})"}}},
      {.name = "channels, thinking off, a call of a function named user",
       .family = channels,
       .initial = State::kContent,
       .tools = true,
       .search = "user",
       .required = true,
       .raw = " to=user<|message|>" + call_of("user"),
       .calls = {{"user", R"({"query":"Rome"})"}}},
      {.name = "channels, an answer beside a function named user",
       .family = channels,
       .tools = true,
       .search = "user",
       .raw = " to=user<|message|><atem:function is a tag.",
       .content = "<atem:function is a tag."},
      {.name = "channels, a call of a function named user, cut",
       .family = channels,
       .tools = true,
       .search = "user",
       .raw = " to=user<|message|><atem:function_calls>\n<atem:inv",
       .finish = Finish::kLength},
      {.name = "channels, progress text and a call of a function named "
               "commentary",
       .family = channels,
       .tools = true,
       .search = "commentary",
       .raw = " to=commentary<|message|>I look.<|eom|><|start|>assistant "
              "to=commentary<|message|>" +
              call_of("commentary"),
       .content = "I look.",
       .calls = {{"commentary", R"({"query":"Rome"})"}}},
      {.name = "channels, cut inside a header",
       .family = channels,
       .raw = " to=self<|message|>Two plus two.<|eom|><|start|>assistant to=us",
       .reasoning = "Two plus two.",
       .finish = Finish::kLength},
      // The same with a JSON answer.
      {.name = "channels, thought and JSON answer",
       .family = channels,
       .json = true,
       .raw = " to=self<|message|>Paris.<|eom|>" + to_user +
              R"({"capital":"Paris"})",
       .reasoning = "Paris.",
       .content = R"({"capital":"Paris"})"},
      {.name = "channels, progress text and JSON answer",
       .family = channels,
       .json = true,
       .raw = " to=self<|message|>Paris.<|eom|><|start|>assistant "
              "to=commentary<|message|>One moment.<|eom|>" +
              to_user + R"({"capital":"Paris"})",
       .reasoning = "Paris.\n\nOne moment.",
       .content = R"({"capital":"Paris"})"},
      {.name = "channels, thinking off, JSON answer",
       .family = channels,
       .initial = State::kContent,
       .json = true,
       .raw = R"({"capital":"Paris"})",
       .content = R"({"capital":"Paris"})"},
      {.name = "channels, thinking off, tools, JSON answer",
       .family = channels,
       .initial = State::kContent,
       .tools = true,
       .json = true,
       .raw = to_user + R"({"capital":"Paris"})",
       .content = R"({"capital":"Paris"})"},
      {.name = "channels, tools and JSON answer, call",
       .family = channels,
       .tools = true,
       .json = true,
       .raw = " to=self<|message|>I look it up.<|eom|><|start|>assistant "
              "to=get_weather<|message|>" +
              call,
       .reasoning = "I look it up.",
       .calls = rome},
      // Think tags opened by the prompt.
      {.name = "think tag from the prompt, blank lines in the thought",
       .family = qwen,
       .raw = "\n\nTwo plus two.\n\n  Four. \n\n</think>\n\n4",
       .reasoning = "Two plus two.\n\n  Four.",
       .content = "4"},
      {.name = "think tag from the prompt, a blank thought",
       .family = qwen,
       .raw = "\n \n</think>\n\n4",
       .content = "4"},
      {.name = "think tags in the text, blank lines in the thought",
       .family = qwen,
       .initial = State::kAuto,
       .raw = "<think>\nTwo plus two.\n\nFour.\n</think>\n\n4",
       .reasoning = "Two plus two.\n\nFour.",
       .content = "4"},
      {.name = "think tag from the prompt",
       .family = qwen,
       .raw = "Two plus two.\n</think>\n\n4",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "think tag from the prompt, call",
       .family = qwen,
       .tools = true,
       .raw = "I look it up.\n</think>\n\n" + qwen_call,
       .reasoning = "I look it up.",
       .calls = rome},
      {.name = "think tag from the prompt, call inside the thought",
       .family = qwen,
       .tools = true,
       .raw = "I look it up.\n" + qwen_call,
       .reasoning = "I look it up.",
       .calls = rome},
      // Models trained on this call format do not all write its line breaks:
      // the value closes on its last line, or stands on the line of its tag.
      {.name = "tag calls, the value closes on its last line",
       .family = qwen,
       .initial = State::kContent,
       .tools = true,
       .raw = "I will check.\n\n<tool_call>\n<function=get_weather>\n"
              "<parameter=city>\nRome</parameter>\n</function>\n</tool_call>",
       .content = "I will check.",
       .calls = rome},
      {.name = "tag calls, the value on the line of its tag",
       .family = qwen,
       .tools = true,
       .raw = "I look it up.\n</think>\n\nI will check.\n\n<tool_call>\n"
              "<function=get_weather>\n<parameter=city>Rome</parameter>\n"
              "</function>\n</tool_call>",
       .reasoning = "I look it up.",
       .content = "I will check.",
       .calls = rome},
      {.name = "tag calls, no line breaks behind the value",
       .family = qwen,
       .initial = State::kContent,
       .tools = true,
       .raw = "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome"
              "</parameter></function></tool_call>",
       .calls = rome},
      // A closing tag inside a line of the value is text, as in code.
      {.name = "tag calls, a value that holds the closing tag",
       .family = qwen,
       .initial = State::kContent,
       .tools = true,
       .raw = "<tool_call>\n<function=get_weather>\n<parameter=city>\n"
              "<parameter=x>1</parameter> and\n</parameter> </function>\n"
              "s = \"</parameter>\"\n</parameter>\n</function>\n</tool_call>",
       .calls = {{"get_weather",
                  R"({"city":"<parameter=x>1</parameter> and\n</parameter> )"
                  R"(</function>\ns = \"</parameter>\""})"}}},
      {.name = "think tag from the prompt, JSON answer",
       .family = qwen,
       .json = true,
       .raw = "Paris.\n</think>\n\n{\"capital\":\"Paris\"}",
       .reasoning = "Paris.",
       .content = R"({"capital":"Paris"})"},
      // Think tags the model writes itself.
      {.name = "think tag from the model",
       .family = flint,
       .initial = State::kAuto,
       .raw = "<think>Two plus two.</think>4",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "think tag from the model, closed at once",
       .family = flint,
       .initial = State::kAuto,
       .raw = "<think></think>4",
       .content = "4"},
      {.name = "think tag from the model, blanks in front of it",
       .family = flint,
       .initial = State::kAuto,
       .raw = "\n<think>\n</think>4",
       .content = "4"},
      {.name = "think tag from the model, blanks in front and not closed",
       .family = flint,
       .initial = State::kAuto,
       .raw = "\n<think>Two",
       .reasoning = "Two"},
      {.name = "think tag from the model, JSON answer",
       .family = flint,
       .initial = State::kAuto,
       .json = true,
       .raw = R"(<think>Paris.</think>{"capital":"Paris"})",
       .reasoning = "Paris.",
       .content = R"({"capital":"Paris"})"},
      {.name = "think tag from the model, call",
       .family = flint,
       .initial = State::kAuto,
       .tools = true,
       .raw = "<think>I look it up.</think><tool_call>get_weather<arg_key>city"
              "</arg_key><arg_value>Rome</arg_value></tool_call>",
       .reasoning = "I look it up.",
       .calls = rome},
      {.name = "think tag from the model, bracket calls",
       .family = lfm2,
       .initial = State::kAuto,
       .tools = true,
       .raw = "<think>I look it up.</think><|tool_call_start|>"
              "[get_weather(city=\"Rome\")]<|tool_call_end|>",
       .reasoning = "I look it up.",
       .calls = rome},
      // Message blocks.
      {.name = "blocks, thought and answer",
       .family = inkling,
       .initial = State::kContent,
       .raw =
           "<|message_model|><|content_thinking|>Two plus two.<|end_message|>"
           "<|message_model|><|content_text|>4<|end_message|>",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "blocks, thought closed at once",
       .family = inkling,
       .initial = State::kContent,
       .raw = "<|message_model|><|content_thinking|><|end_message|><|message_"
              "model|>"
              "<|content_text|>4<|end_message|>",
       .content = "4"},
      {.name = "blocks, JSON answer",
       .family = inkling,
       .initial = State::kContent,
       .json = true,
       .raw = R"({"capital":"Paris"})",
       .content = R"({"capital":"Paris"})"},
      {.name = "blocks, bare JSON that names the tags",
       .family = inkling,
       .initial = State::kContent,
       .json = true,
       .raw =
           R"({"a":"<|message_model|><|content_text|>","b":"<|end_message|>"})",
       .content =
           R"({"a":"<|message_model|><|content_text|>","b":"<|end_message|>"})"},
      {.name = "blocks, thought and JSON",
       .family = inkling,
       .initial = State::kContent,
       .json = true,
       .raw = "<|message_model|><|content_thinking|>Paris.<|end_message|>"
              R"(<|message_model|><|content_text|>{"capital":"Paris"})",
       .reasoning = "Paris.",
       .content = R"({"capital":"Paris"})"},
      {.name = "blocks, JSON that names the tags",
       .family = inkling,
       .initial = State::kContent,
       .json = true,
       .raw = "<|message_model|><|content_thinking|>It is.<|end_message|>"
              R"(<|message_model|><|content_text|>{"a":"<|end_message|>",)"
              R"("b":"<|message_model|>"}<|end_message|>)",
       .reasoning = "It is.",
       .content = R"({"a":"<|end_message|>","b":"<|message_model|>"})"},
      {.name = "blocks, JSON with tools beside it",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .json = true,
       .raw = "<|message_model|><|content_thinking|><|end_message|>"
              R"(<|message_model|><|content_text|>{"capital":"Paris"})",
       .content = R"({"capital":"Paris"})"},
      {.name = "blocks, a call in the place of JSON",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .json = true,
       .raw =
           "<|message_model|><|content_thinking|>I look it up.<|end_message|>"
           "<|message_model|>get_weather<|content_invoke_tool_json|>"
           R"({"name":"get_weather","args":{"city":"Rome"}})"
           "<|end_message|>",
       .reasoning = "I look it up.",
       .calls = rome},
      {.name = "blocks, a required call with JSON beside it",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .json = true,
       .required = true,
       .raw = "<|message_model|>get_weather<|content_invoke_tool_json|>"
              R"({"name":"get_weather","args":{"city":"Rome"}})"
              "<|end_message|>",
       .calls = rome},
      {.name = "blocks, thought and a required call",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .required = true,
       .raw =
           "<|message_model|><|content_thinking|>I look it up.<|end_message|>"
           "<|message_model|>get_weather<|content_invoke_tool_json|>"
           R"({"name":"get_weather","args":{"city":"Rome"}})"
           "<|end_message|>",
       .reasoning = "I look it up.",
       .calls = rome},
      {.name = "blocks, thought and call",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .raw =
           "<|message_model|><|content_thinking|>I look it up.<|end_message|>"
           "<|message_model|>get_weather<|content_invoke_tool_json|>"
           R"({"name":"get_weather","args":{"city":"Rome"}})"
           "<|end_message|>",
       .reasoning = "I look it up.",
       .calls = rome},
      {.name = "blocks, a required call that quotes the tags",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .required = true,
       .raw =
           "<|message_model|><|content_thinking|>I look it up.<|end_message|>"
           "<|message_model|>get_weather<|content_invoke_tool_json|>"
           R"({"name":"get_weather","args":{"city":")"
           R"(\"}}<|end_message|><|message_model|><|content_text|>Rome"}})"
           "<|end_message|>",
       .reasoning = "I look it up.",
       .calls = quoted},
      {.name = "blocks, a broken call before a good one",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .raw = "<|message_model|>get_weather<|content_invoke_tool_json|>"
              R"({"name":"get_weather","args":{"city":"Oslo}})"
              "<|end_message|>"
              "<|message_model|>get_weather<|content_invoke_tool_json|>"
              R"({"name":"get_weather","args":{"city":"Rome"}})"
              "<|end_message|>",
       .content = "<|message_model|>get_weather<|content_invoke_tool_json|>"
                  R"({"name":"get_weather","args":{"city":"Oslo}})"
                  "<|end_message|>",
       .calls = rome},
      {.name = "blocks, a call cut behind a quoted tag",
       .family = inkling,
       .initial = State::kContent,
       .tools = true,
       .raw =
           "<|message_model|><|content_thinking|>I look it up.<|end_message|>"
           "<|message_model|>get_weather<|content_invoke_tool_json|>"
           R"({"name":"get_weather","args":{"city":"a<|end_message|> and)",
       .reasoning = "I look it up.",
       .finish = Finish::kLength},
      // Bracket tags.
      {.name = "bracket tags, the opener in the answer, then a call",
       .family = nemochonk,
       .initial = State::kContent,
       .tools = true,
       .raw = "`[TOOL_CALLS]` opens it.[TOOL_CALLS]get_weather[ARGS]"
              R"({"city":"Rome"})",
       .content = "`[TOOL_CALLS]` opens it.",
       .calls = {{"get_weather", R"({"city":"Rome"})"}}},
      {.name = "bracket tags, a call of no tool, then a call",
       .family = nemochonk,
       .initial = State::kContent,
       .tools = true,
       .raw = "[TOOL_CALLS]get_time[ARGS]{}[TOOL_CALLS]get_weather[ARGS]"
              R"({"city":"Rome"})",
       .content = "",
       .calls = {{"get_time", "{}"}, {"get_weather", R"({"city":"Rome"})"}}},
      {.name = "bracket tags, a call of no tool",
       .family = nemochonk,
       .initial = State::kContent,
       .tools = true,
       .raw = "[TOOL_CALLS]get_time[ARGS]{}",
       .content = "",
       .calls = {{"get_time", "{}"}}},
      {.name = "bracket tags, the name in the space of functions",
       .family = nemochonk,
       .initial = State::kContent,
       .tools = true,
       .raw = "I'll check.[TOOL_CALLS]function.get_weather[ARGS]"
              R"({"city":"Rome"})",
       .content = "I'll check.",
       .calls = {{"get_weather", R"({"city":"Rome"})"}}},
      {.name = "bracket tags, that space and no tool of ours",
       .family = nemochonk,
       .initial = State::kContent,
       .tools = true,
       .raw = "[TOOL_CALLS]functions.get_time[ARGS]{}",
       .content = "",
       .calls = {{"get_time", "{}"}}},
      {.name = "bracket tags, thought and answer",
       .family = nemochonk,
       .initial = State::kContent,
       .raw = "[THINK]Two plus two.[/THINK]4",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "bracket tags, thought closed at once",
       .family = nemochonk,
       .initial = State::kContent,
       .raw = "[THINK][/THINK]4",
       .content = "4"},
      {.name = "bracket tags, only the close",
       .family = nemochonk,
       .initial = State::kContent,
       .raw = "[/THINK]4",
       .content = "4"},
      {.name = "bracket tags, thought and call",
       .family = nemochonk,
       .initial = State::kContent,
       .tools = true,
       .raw = "[THINK]I look it up.[/THINK][TOOL_CALLS]get_weather[ARGS]"
              R"({"city":"Rome"})",
       .reasoning = "I look it up.",
       .calls = rome},
      // Thought channel.
      {.name = "thought channel, thought and answer",
       .family = gemma4,
       .initial = State::kAuto,
       .raw = "<|channel>thought\nTwo plus two.<channel|>4",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "thought channel, opened by the prompt",
       .family = gemma4,
       .raw = "Two plus two.<channel|>4",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "thought channel, thinking off, empty block",
       .family = gemma4,
       .initial = State::kContent,
       .raw = "<|channel>thought\n<channel|>4",
       .content = "4"},
      // Block tags opened by the prompt.
      {.name = "block tags, thought and answer",
       .family = north,
       .raw = "Two plus two.<|END_THINKING|><|START_TEXT|>4<|END_TEXT|>",
       .reasoning = "Two plus two.",
       .content = "4"},
      {.name = "block tags, JSON answer",
       .family = north,
       .json = true,
       .raw = "Paris.<|END_THINKING|><|START_TEXT|>{\"capital\":\"Paris\"}"
              "<|END_TEXT|>",
       .reasoning = "Paris.",
       .content = R"({"capital":"Paris"})"},
  };
}

/// Two calls in one reply, as each family writes them. A client that takes one
/// call at a time gets a reply that ends with the first, whatever the model
/// writes behind it and wherever the token limit falls there. `limited`: the
/// replies whose second call the limit may cut, with the end of the first.
std::vector<Case> TwoCallCases(
    std::vector<std::pair<Case, std::size_t>>* limited) {
  struct Written {
    std::string name;
    Family family;
    std::string raw;
    /// What the model may add behind its calls, where they stay calls then.
    std::string behind;
    /// The generation ends behind the first of these.
    std::string end;
    /// The calls are complete together, not one by one.
    bool one_list{false};
  };
  const auto message = [](std::string tool, std::string calls) {
    return "to=" + tool + "<|message|><atem:function_calls>\n" + calls +
           "</atem:function_calls>";
  };
  const auto invoke =
      [](std::string tool,
         std::vector<std::pair<std::string, std::string>> args) {
        std::string call = "<atem:invoke name=\"" + tool + "\">\n";
        for (const auto& [key, value] : args)
          call += "<atem:parameter name=\"" + key + "\">" + value +
                  "</atem:parameter>\n";
        return call + "</atem:invoke>\n";
      };
  const std::string weather =
      invoke("get_weather", {{"city", "Rome"}, {"day", "now"}});
  const std::string search = invoke("search_web", {{"query", "boats"}});
  const std::string channel_text =
      "<|eom|><|start|>assistant to=user<|message|>Done.";
  const std::string tag_calls =
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n<parameter=day>\nnow\n</parameter>\n</function>\n"
      "</tool_call>\n<tool_call>\n<function=search_web>\n<parameter=query>\n"
      "boats\n</parameter>\n</function>\n</tool_call>";
  const std::string key_value_calls =
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome"
      "</arg_value><arg_key>day</arg_key><arg_value>now</arg_value>"
      "</tool_call><tool_call>search_web<arg_key>query</arg_key><arg_value>"
      "boats</arg_value></tool_call>";
  const std::vector<Written> written = {
      {"channels",
       {.channels = true, .native_tools = true},
       " " + message("get_weather", weather) + "<|eom|><|start|>assistant " +
           message("search_web", search),
       channel_text,
       "</atem:invoke>"},
      {"channels, one message",
       {.channels = true, .native_tools = true},
       " " + message("get_weather", weather + search),
       channel_text,
       "</atem:invoke>"},
      {"tag calls", {}, tag_calls, "\n\nDone.", "</tool_call>"},
      {"tag calls without a grammar",
       {.native_tools = true},
       tag_calls,
       "\n\nDone.",
       "</tool_call>"},
      {"key and value tags",
       {.format = ToolFormat::kFlint},
       key_value_calls,
       "\nDone.",
       "</tool_call>"},
      {"key and value tags without a grammar",
       {.native_tools = true},
       key_value_calls,
       "\nDone.",
       "</tool_call>"},
      {"function tags",
       {.format = ToolFormat::kMiniCpm5},
       "<function name=\"get_weather\"><param name=\"city\">Rome</param>"
       "<param name=\"day\">now</param></function>"
       "<function name=\"search_web\"><param name=\"query\">boats</param>"
       "</function>",
       "\nDone.",
       "</function>"},
      {"DSML",
       {.format = ToolFormat::kDeepSeek},
       "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
       "<｜DSML｜parameter name=\"city\" string=\"true\">Rome"
       "</｜DSML｜parameter>\n"
       "<｜DSML｜parameter name=\"day\" string=\"true\">now"
       "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
       "<｜DSML｜invoke name=\"search_web\">\n"
       "<｜DSML｜parameter name=\"query\" string=\"true\">boats"
       "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
       "",
       "</｜DSML｜invoke>"},
      {"bracket calls",
       {.pythonic = true},
       "<|tool_call_start|>[get_weather(city=\"Rome\", day=\"now\"), "
       "search_web(query=\"boats\")]<|tool_call_end|>",
       "Done.",
       "<|tool_call_end|>",
       true},
      {"bracket calls, two lists",
       {.pythonic = true},
       "<|tool_call_start|>[get_weather(city=\"Rome\", day=\"now\")]"
       "<|tool_call_end|><|tool_call_start|>[search_web(query=\"boats\")]"
       "<|tool_call_end|>",
       "Done.",
       "<|tool_call_end|>"},
      {"blocks",
       {.inkling = true},
       "<|message_model|>get_weather<|content_invoke_tool_json|>"
       R"({"name":"get_weather","args":{"city":"Rome","day":"now"}})"
       "<|end_message|><|message_model|>search_web"
       "<|content_invoke_tool_json|>"
       R"({"name":"search_web","args":{"query":"boats"}})"
       "<|end_message|>",
       "<|message_model|><|content_text|>Done.<|end_message|>",
       "<|end_message|>"},
      {"bracket tags",
       {.nemochonk = true, .native_tools = true},
       R"([TOOL_CALLS]get_weather[ARGS]{"city":"Rome","day":"now"})"
       R"([TOOL_CALLS]search_web[ARGS]{"query":"boats"})",
       "",
       "}[TOOL_CALLS]"},
      {"call tags",
       {.gemma4 = true, .native_tools = true, .format = {}},
       "<|tool_call>call:get_weather{city:<|\"|>Rome<|\"|>,day:<|\"|>now"
       "<|\"|>}<tool_call|>"
       "<|tool_call>call:search_web{query:<|\"|>boats<|\"|>}<tool_call|>",
       "Done.",
       "<tool_call|>"},
      // Seen from Gemma 4 26B: no colon in front of a quoted string.
      {"call tags without a colon",
       {.gemma4 = true, .native_tools = true, .format = {}},
       "<|tool_call>call:get_weather{city<|\"|>Rome<|\"|>,day<|\"|>now"
       "<|\"|>}<tool_call|>"
       "<|tool_call>call:search_web{query <|\"|>boats<|\"|>}<tool_call|>",
       "Done.",
       "<tool_call|>"},
      {"an action block",
       {.native_tools = true, .format = ToolFormat::kCohere2Moe},
       "<|START_ACTION|>["
       R"({"tool_call_id":"0","tool_name":"get_weather",)"
       R"("parameters":{"city":"Rome","day":"now"}},)"
       R"({"tool_call_id":"1","tool_name":"search_web",)"
       R"("parameters":{"query":"boats"}}])"
       "<|END_ACTION|>",
       "<|START_TEXT|>Done.<|END_TEXT|>",
       "<|END_ACTION|>",
       true},
  };
  std::vector<Case> cases;
  for (const auto& reply : written) {
    Case test{
        .name = "two calls, " + reply.name,
        .family = reply.family,
        .initial = reply.family.channels ? State::kReasoning : State::kContent,
        .tools = true,
        .raw = reply.raw};
    test.calls = {{"get_weather", R"({"city":"Rome","day":"now"})"},
                  {"search_web", R"({"query":"boats"})"}};
    cases.push_back(test);
    test.name += ", one taken";
    test.one_call = true;
    test.calls.pop_back();
    test.generated =
        reply.raw.substr(0, reply.raw.find(reply.end) + reply.end.size());
    test.raw += reply.behind;
    cases.push_back(test);
    // The token limit ends the generation, the reply is whole all the same,
    // also when it falls into the second call.
    test.name += ", then the limit";
    test.finish = Finish::kLength;
    test.ends_with_call = true;
    cases.push_back(test);
    if (reply.one_list)
      continue;
    test.name += " in the second call";
    test.raw = reply.raw.substr(0, reply.raw.find("boats") + 2);
    cases.push_back(test);
    const std::size_t first = reply.raw.find("now") + 3;
    const std::size_t end =
        reply.family.nemochonk
            ? reply.raw.find('}', first) + 1
            : reply.raw.find(reply.end, first) + reply.end.size();
    limited->emplace_back(test, end);
    test.one_call = test.ends_with_call = false;
    limited->emplace_back(std::move(test), end);
  }
  // A call that a thought only shows is none, and must not end the reply.
  const std::string shown_message =
      "I could write <atem:function_calls>\n<atem:invoke name=\"get_weather\">"
      "\n<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>\n"
      "</atem:function_calls> but I know it.";
  const std::string shown_bracket =
      R"(I could write [TOOL_CALLS]get_weather[ARGS]{"city":"Rome"} but I )"
      "know it.";
  const std::string shown_call =
      "I could write <|tool_call>call:get_weather{city:<|\"|>Rome<|\"|>}"
      "<tool_call|> but I know it.";
  const std::vector<std::tuple<std::string, Family, State, std::string,
                               std::string, std::string>>
      thoughts = {
          {"channels",
           {.channels = true, .native_tools = true},
           State::kReasoning,
           " to=self<|message|>",
           shown_message,
           "<|eom|><|start|>assistant to=user<|message|>"},
          {"bracket tags",
           {.nemochonk = true, .native_tools = true},
           State::kContent,
           "[THINK]",
           shown_bracket,
           "[/THINK]"},
          {"call tags",
           {.gemma4 = true, .native_tools = true, .format = {}},
           State::kReasoning,
           "",
           shown_call,
           "<channel|>"},
      };
  for (const auto& [name, family, initial, open, thought, close] : thoughts) {
    Case test{.name = "a call shown in the thought, " + name,
              .family = family,
              .initial = initial,
              .tools = true,
              .raw = open + thought + close + "Warm.",
              .reasoning = family.gemma4
                               ? "I could write call:get_weather{city:Rome} "
                                 "but I know it."
                               : thought,
              .content = "Warm."};
    cases.push_back(test);
    test.name += ", one taken";
    test.one_call = true;
    cases.push_back(test);
  }
  // Nor does a call that the answer quotes, before its quotes are closed.
  const std::string tag_call =
      tag_calls.substr(0, tag_calls.find("\n<tool", 1));
  const std::string key_call =
      key_value_calls.substr(0, key_value_calls.find("<tool", 1));
  const std::vector<std::tuple<std::string, Family, std::string>> quoted = {
      {"tag calls", {}, tag_call},
      {"tag calls without a grammar", {.native_tools = true}, tag_call},
      {"key and value tags", {.format = ToolFormat::kFlint}, key_call},
      {"key and value tags without a grammar",
       {.native_tools = true},
       key_call},
      {"bracket tags",
       {.nemochonk = true, .native_tools = true},
       R"([TOOL_CALLS]get_weather[ARGS]{"city":"Rome"})"},
      {"bracket calls",
       {.pythonic = true},
       "<|tool_call_start|>[get_weather(city=\"Rome\")]<|tool_call_end|>"},
      {"DSML",
       {.format = ToolFormat::kDeepSeek},
       "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
       "<｜DSML｜parameter name=\"city\" string=\"true\">Rome"
       "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>"},
  };
  for (const auto& [name, family, call] : quoted) {
    for (const std::string fence : {"`", "\n```\n"}) {
      const std::string answer =
          "A call looks like" + (fence == "`" ? " `" : fence) + call +
          (fence == "`" ? "`" : fence) + (fence == "`" ? " here." : "Clear?");
      Case test{.name = "a call quoted in the answer, " + name +
                        (fence == "`" ? "" : ", fenced"),
                .family = family,
                .initial = State::kContent,
                .tools = true,
                .raw = answer,
                .content = answer};
      cases.push_back(test);
      test.name += ", one taken";
      test.one_call = true;
      cases.push_back(test);
    }
  }
  // A quoted call may be the one that is made then. In the thought it is none
  // with or without quotation marks. One that fits its schema exactly counts
  // as a call until the quotation is closed.
  const std::string search_tags = tag_calls.substr(tag_call.size() + 1);
  const std::string search_keys = key_value_calls.substr(key_call.size());
  for (const auto& [name, family, weather_call] : quoted) {
    for (const std::string kind : {"", ", one taken", ", exact, one taken"}) {
      const bool one_call = !kind.empty();
      const bool exact = kind.starts_with(", exact");
      const bool brackets = family.nemochonk;
      const bool tags = exact && weather_call.find("now") != std::string::npos;
      const std::string call =
          !tags ? weather_call
                : (weather_call == tag_call ? search_tags : search_keys);
      const Call read = tags
                            ? Call{"search_web", R"({"query":"boats"})"}
                            : Call{"get_weather",
                                   weather_call.find("now") == std::string::npos
                                       ? R"({"city":"Rome"})"
                                       : R"({"city":"Rome","day":"now"})"};
      const std::string shown = "The call is `" + call + "`.";
      for (const bool in_thought : {false, true}) {
        Case test{.name = "a quoted call, then the same twice, " + name +
                          (in_thought ? ", in the thought" : "") + kind,
                  .family = family,
                  .initial = in_thought && !brackets ? State::kReasoning
                                                     : State::kContent,
                  .tools = true,
                  .closed = exact,
                  .raw = (in_thought
                              ? (brackets ? "[THINK]" : "") + shown +
                                    (brackets ? "[/THINK]" : "\n</think>\n\n") +
                                    "Now."
                              : shown + " Now:") +
                         "\n\n" + call + (brackets ? "" : "\n") + call,
                  .reasoning = in_thought ? shown : "",
                  .content = in_thought ? "Now." : shown + " Now:",
                  .calls = {read, read},
                  .one_call = one_call};
        if (one_call) {
          test.calls.pop_back();
          // Behind the call, or behind the opener that follows it.
          const std::string closer = brackets          ? "}[TOOL_CALLS]"
                                     : name == "DSML"  ? "</｜DSML｜invoke>"
                                     : family.pythonic ? "<|tool_call_end|>"
                                                       : "</tool_call>";
          test.generated = test.raw.substr(
              0, test.raw.find(closer, test.raw.find("Now")) + closer.size());
        }
        cases.push_back(std::move(test));
      }
    }
  }
  // Text behind a call follows the text in front of it, white space included:
  // the stream has sent that before it sees the call. Tags that no grammar
  // holds end the answer at the first call, and two line breaks in front of
  // DSML belong to it.
  auto beside = quoted;
  beside.push_back({"function tags",
                    {.format = ToolFormat::kMiniCpm5},
                    "<function name=\"get_weather\"><param name=\"city\">Rome"
                    "</param></function>"});
  beside.push_back({"tool blocks",
                    {.gemma4 = true, .native_tools = true, .format = {}},
                    "<|tool_call>call:get_weather{city:<|\"|>Rome<|\"|>}"
                    "<tool_call|>"});
  for (const auto& [name, family, call] : beside) {
    const bool first_ends = name.ends_with("without a grammar");
    const Call read{"get_weather", call.find("now") == std::string::npos
                                       ? R"({"city":"Rome"})"
                                       : R"({"city":"Rome","day":"now"})"};
    for (const std::string front : {"", "\n", "Let me look.\n", "Look. \n\n"}) {
      const std::string kept =
          name == "DSML" && front.ends_with("\n\n") ? "Look. " : front;
      for (const std::string behind :
           {"Done.", "\u00dcbrigens", "\u6674\u308c"}) {
        const std::string shown =
            superroc::json::Value(front + "..." + behind).dump();
        const std::string raw = front + call + behind;
        cases.push_back(
            {.name = "text beside a call, " + name + ": " + shown,
             .family = family,
             .initial = State::kContent,
             .tools = true,
             .raw = raw,
             .content = std::string(Trim(first_ends ? kept : kept + behind)),
             .calls = {read}});
        // DSML has one envelope for all calls.
        if (name == "DSML")
          continue;
        cases.push_back(
            {.name = "text beside two calls, " + name + ": " + shown,
             .family = family,
             .initial = State::kContent,
             .tools = true,
             .raw = front + call + "Then\n" + call + behind,
             .content = std::string(
                 Trim(first_ends ? kept : kept + "Then\n" + behind)),
             .calls = {read, read}});
      }
    }
  }
  // The same behind a thought with a lone mark, and with a second call that
  // the token limit cuts.
  const std::string bracket_call =
      "<|tool_call_start|>[get_weather(city=\"Rome\")]<|tool_call_end|>";
  cases.push_back({.name = "text beside a call behind a thought, bracket calls",
                   .family = {.pythonic = true},
                   .tools = true,
                   .raw = "That `is it.\n</think>\n\nLet me look.\n" +
                          bracket_call + "\u00dcbrigens",
                   .reasoning = "That `is it.",
                   .content = "Let me look.\n\u00dcbrigens",
                   .calls = {{"get_weather", R"({"city":"Rome"})"}}});
  cases.push_back(
      {.name = "text beside a call, then half a call, bracket calls",
       .family = {.pythonic = true},
       .initial = State::kContent,
       .tools = true,
       .raw = "Let me look.\n" + bracket_call +
              "\u00dcbrigens\n<|tool_call_start|>[get_wea",
       .content = "Let me look.\n\u00dcbrigens",
       .calls = {{"get_weather", R"({"city":"Rome"})"}},
       .finish = Finish::kLength});
  cases.push_back({.name = "text, then half a call, bracket calls",
                   .family = {.pythonic = true},
                   .initial = State::kContent,
                   .tools = true,
                   .raw = "Let me look.\n<|tool_call_start|>[get_wea",
                   .content = "Let me look.",
                   .finish = Finish::kLength});
  // Prose behind a single call stays.
  cases.push_back({.name = "one call, then prose, one taken",
                   .family = {},
                   .initial = State::kContent,
                   .tools = true,
                   .raw = tag_call + "\nThen I check the wind.",
                   .content = "Then I check the wind.",
                   .calls = {{"get_weather", R"({"city":"Rome","day":"now"})"}},
                   .one_call = true,
                   .generated = tag_call});
  // With a quoted call in front, the first real one ends the reply.
  const std::string example =
      "`<tool_call>\n<function=search_web>\n<parameter=query>\nboats\n"
      "</parameter>\n</function>\n</tool_call>` is how. Now:";
  cases.push_back({.name = "a quoted call, then two calls, one taken",
                   .family = {},
                   .initial = State::kContent,
                   .tools = true,
                   .raw = example + "\n\n" + tag_calls,
                   .content = example,
                   .calls = {{"get_weather", R"({"city":"Rome","day":"now"})"}},
                   .one_call = true,
                   .generated = example + "\n\n" + tag_call});
  // So does the first behind a thought or an answer, whatever marks these
  // hold. The thought names the opener.
  const std::string thought = "I need `<tool_call>`.\n\nThat `is it";
  cases.push_back(
      {.name = "a thought, text and two calls, one taken",
       .tools = true,
       .raw = thought + "\n</think>\n\nLet me look.\n\n" + tag_calls,
       .reasoning = thought,
       .content = "Let me look.",
       .calls = {{"get_weather", R"({"city":"Rome","day":"now"})"}},
       .one_call = true,
       .generated = thought + "\n</think>\n\nLet me look.\n\n" + tag_call});
  // A list that the prompt opened.
  const std::string opened =
      "[get_weather(city=\"Rome\", day=\"now\")]<|tool_call_end|>";
  cases.push_back({.name = "bracket calls, required, one taken",
                   .family = {.pythonic = true},
                   .initial = State::kContent,
                   .tools = true,
                   .required = true,
                   .raw = opened + "<|tool_call_start|>[search_web(query="
                                   "\"boats\")]<|tool_call_end|>",
                   .calls = {{"get_weather", R"({"city":"Rome","day":"now"})"}},
                   .one_call = true,
                   .generated = opened});
  // The generation goes on where text behind a call may still make it a part
  // of something else: of a quotation, or of a value of the call around it.
  cases.push_back({.name = "a call behind an open mark, one taken",
                   .family = {},
                   .initial = State::kContent,
                   .tools = true,
                   .closed = true,
                   .raw = "A lone ` and " + search_tags + "\nDone.",
                   .content = "A lone ` and \nDone.",
                   .calls = {{"search_web", R"({"query":"boats"})"}},
                   .one_call = true});
  const std::string shown_in_value =
      "how <tool_call>\n<function=get_weather>\n</function>\n</tool_call> "
      "works";
  cases.push_back(
      {.name = "a call in a value of the first call, one taken",
       .family = {},
       .initial = State::kContent,
       .tools = true,
       .raw = "<tool_call>\n<function=search_web>\n<parameter=query>" +
              shown_in_value + "</parameter>\n</function>\n</tool_call>",
       .calls = {{"search_web",
                  "{\"query\":" + superroc::json::Value(shown_in_value).dump() +
                      "}"}},
       .one_call = true});
  const std::string channel_quote = "Write <atem:function_calls>\n" + search +
                                    "</atem:function_calls> there.";
  cases.push_back({.name = "a call quoted in the answer, channels, one taken",
                   .family = {.channels = true, .native_tools = true},
                   .tools = true,
                   .raw = " to=user<|message|>" + channel_quote,
                   .content = channel_quote,
                   .one_call = true});
  return cases;
}

/// The word for thinking in the start line of the log. A model that opens its
/// thoughts itself thinks unless it is turned off, although every reply of a
/// block format starts as content.
bool StatusSaysWhetherItThinks() {
  struct Status {
    Family family;
    State initial;
    std::optional<bool> enabled;
    std::string_view word;
  };
  const Family qwen, inkling{.inkling = true}, nemochonk{.nemochonk = true};
  for (const auto& test : {Status{qwen, State::kReasoning, {}, "on"},
                           Status{qwen, State::kContent, {}, "off"},
                           Status{qwen, State::kContent, false, "off"},
                           Status{qwen, State::kAuto, {}, "auto"},
                           Status{inkling, State::kContent, {}, "auto"},
                           Status{inkling, State::kContent, true, "auto"},
                           Status{inkling, State::kContent, false, "off"},
                           Status{nemochonk, State::kContent, {}, "auto"},
                           Status{nemochonk, State::kContent, false, "off"}}) {
    FakeBackend backend;
    backend.family = test.family;
    backend.initial = test.initial;
    superroc::server::ChatRequest request;
    request.reasoning.enabled = test.enabled;
    if (backend.thinking_status(request) != test.word) {
      std::cerr << "Assertion failed: thinking=" << test.word << " expected, "
                << backend.thinking_status(request) << " said\n";
      return false;
    }
  }
  return true;
}

/// The same case with a generation that asks where the reply ends: the client
/// reads the same reply, and nothing is written behind its end.
void CheckEnded(Case test, const std::vector<std::string>& bytes,
                Report* report) {
  test.name += ", ended by the generation";
  test.asks = true;
  if (test.generated) {
    test.finish = Finish::kStop;
    if (test.generated->find(test.content) == std::string::npos)
      test.content.clear();
  }
  const std::string end = test.generated.value_or(test.raw);
  // What is written ends with the piece that holds the end.
  const auto written = [&](const std::vector<std::string>& pieces,
                           const std::string& split) {
    std::string expected, got;
    for (const auto& piece : pieces) {
      if (expected.size() >= end.size())
        break;
      expected += piece;
    }
    for (const auto& piece : generated_pieces)
      got += piece;
    report->CheckWritten(test, got, expected, split);
  };
  report->Check(test, Chat(test, {test.raw}, false), "buffered", "");
  report->Check(test, Chat(test, bytes, false), "buffered", "byte by byte");
  written(bytes, "buffered");
  report->Check(test, Chat(test, bytes, true), "stream", "byte by byte");
  written(bytes, "stream");
  report->Check(test, Task(test, bytes, true), "task", "byte by byte");
  written(bytes, "task");
  for (std::size_t at = 1; at < test.raw.size(); ++at) {
    const std::vector<std::string> halves{test.raw.substr(0, at),
                                          test.raw.substr(at)};
    report->Check(test, Chat(test, halves, true), "stream",
                  "cut at " + std::to_string(at));
    written(halves, "cut at " + std::to_string(at));
  }
  report->Check(test, Responses(test, true), "responses", "stream");
  report->Check(test, Messages(test, true), "messages", "stream");
}

/// The limit cuts the second call at every place: the first one is whole, and
/// no byte of the other is text.
void CheckLimits(const Case& whole, std::size_t first, Report* report) {
  for (std::size_t end = first; end <= whole.raw.size(); ++end) {
    Case test = whole;
    test.raw.resize(end);
    // The markers of these families are one token each.
    if ((test.family.nemochonk || test.family.gemma4) &&
        test.raw.find_last_of("[<") + 1 > test.raw.find_last_of("]>") + 1)
      continue;
    const std::string where = "cut at " + std::to_string(end);
    report->Check(test, Chat(test, {test.raw}, false), "buffered", where);
    // A stream has told of a call before the limit cuts it.
    if (test.one_call || test.family.nemochonk || test.family.gemma4)
      report->Check(test, Chat(test, {test.raw}, true), "stream", where);
    report->Check(test, Responses(test, false), "responses", where);
    report->Check(test, Messages(test, false), "messages", where);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Report report;
  std::string only;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--report")
      report.list = true;
    else
      only = argv[i];
  }
  if (!StatusSaysWhetherItThinks())
    return 1;
  auto cases = Cases();
  std::vector<std::pair<Case, std::size_t>> limited;
  for (auto& test : TwoCallCases(&limited))
    cases.push_back(std::move(test));
  for (auto& [test, first] : limited) {
    test.name += test.one_call ? ", anywhere" : ", anywhere, all taken";
    if (only.empty() || test.name.find(only) != std::string::npos)
      CheckLimits(test, first, &report);
  }
  for (const auto& test : WithWhiteSpace(std::move(cases))) {
    if (!only.empty() && test.name.find(only) == std::string::npos)
      continue;
    report.Check(test, Chat(test, {test.raw}, false), "buffered", "");
    report.Check(test, Chat(test, {test.raw}, true), "stream", "in one piece");
    std::vector<std::string> bytes;
    for (const char byte : test.raw)
      bytes.emplace_back(1, byte);
    report.Check(test, Chat(test, bytes, true), "stream", "byte by byte");
    report.Check(test, Task(test, {test.raw}, false), "task", "");
    report.Check(test, Task(test, bytes, true), "task", "byte by byte");
    for (std::size_t at = 1; at < test.raw.size(); ++at) {
      const std::vector<std::string> halves{test.raw.substr(0, at),
                                            test.raw.substr(at)};
      report.Check(test, Chat(test, halves, true), "stream",
                   "cut at " + std::to_string(at));
      report.Check(test, Task(test, halves, true), "task",
                   "cut at " + std::to_string(at));
    }
    report.Check(test, Responses(test, false), "responses", "buffered");
    report.Check(test, Responses(test, true), "responses", "stream");
    report.Check(test, Messages(test, false), "messages", "buffered");
    report.Check(test, Messages(test, true), "messages", "stream");
    CheckEnded(test, bytes, &report);
  }
  for (const auto& [key, entry] : report.failures)
    std::cout << entry.first << "\t" << key << " " << entry.second << "\n";
  std::cout << (report.failures.empty()
                    ? "All reply split tests passed"
                    : "FAILED kinds=" + std::to_string(report.failures.size()))
            << " (" << report.runs << " runs)\n";
  return report.failures.empty() ? 0 : 1;
}
