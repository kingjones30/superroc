#include "src/cli/serve/openai_chat.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/cli/serve/stream_output.hpp"
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/thought_quotes.hpp"
#include "src/models/deepseek_v4_flash/chat_template.hpp"
#include "src/models/north/north_chat.hpp"
#include "src/models/qwen/control_tokens.hpp"

using superroc::tokenization::kImEnd;

namespace {

using namespace std::chrono_literals;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

bool Accepts(const superroc::sampling::JsonConstraint& grammar,
             std::string_view text) {
  auto state = grammar.Start();
  for (const unsigned char byte : text) {
    state = grammar.Advance(state, byte);
    if (state.empty())
      return false;
  }
  return grammar.Complete(state);
}

/// Streaming splits deltas differently from the buffered path, so content that
/// differs only in surrounding whitespace is the same response.
std::string Trimmed(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return {};
  return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

/// Reports fixed prompt progress before delegating token generation.
class ProgressRequest final
    : public superroc::server::TextGenerationBackend::GenerationRequest {
public:
  using Backend = superroc::server::TextGenerationBackend;

  ProgressRequest(std::shared_ptr<GenerationRequest> inner,
                  std::vector<Backend::PromptProgress> progress,
                  std::optional<superroc::sampling::JsonConstraint::ToolFormat>
                      tool_format = {},
                  std::size_t step_tokens = 0)
      : inner_(std::move(inner)),
        progress_(std::move(progress)),
        tool_format_(tool_format),
        step_tokens_(step_tokens) {}

  Backend::Result Wait(const Backend::TokenCallback& on_token,
                       const Backend::ProgressCallback& on_progress,
                       const Backend::StartCallback& on_start) override {
    for (const auto& value : progress_) {
      if (on_progress && !on_progress(value)) {
        inner_->Cancel();
        break;
      }
    }
    // Mirror the scheduler for an armed request: one fabricated meta per
    // streamed piece, delivered before the piece. Only tests that set the
    // transport callback observe it.
    std::size_t index = 0;
    auto wrapped = [&](std::string_view piece) {
      if (meta_callback_) {
        Backend::TokenMeta meta;
        meta.token = static_cast<superroc::sampling::TokenId>(index);
        meta.piece = std::string(piece);
        meta.logprobs.token = meta.token;
        meta.logprobs.logprob = -0.1 * static_cast<double>(index + 1);
        meta.logprobs.text = std::string(piece);
        meta.logprobs.top.push_back(
            {meta.token, meta.logprobs.logprob, std::string(piece)});
        if (!meta_callback_(meta)) {
          inner_->Cancel();
          return false;
        }
      }
      ++index;
      // Mirror the scheduler: the drained callback runs behind each step.
      return !on_token || (on_token(piece) &&
                           (!drained_callback_ || index % step_tokens_ != 0 ||
                            drained_callback_()));
    };
    auto result = inner_->Wait(wrapped, on_progress, on_start);
    if (drained_callback_ && !result.cancelled && index % step_tokens_ != 0 &&
        !drained_callback_())
      result.cancelled = true;
    return result;
  }
  void SetDrainedCallback(const Backend::DrainedCallback& callback) override {
    if (step_tokens_ > 0)
      drained_callback_ = callback;
  }
  [[nodiscard]] bool reports_drained() const override {
    return step_tokens_ > 0;
  }
  void SetTokenMetaCallback(
      const Backend::TokenMetaCallback& callback) override {
    meta_callback_ = callback;
  }
  void Cancel() noexcept override { inner_->Cancel(); }
  std::optional<superroc::sampling::JsonConstraint::ToolFormat> ToolFormat()
      const override {
    return tool_format_;
  }

private:
  std::shared_ptr<GenerationRequest> inner_;
  std::vector<Backend::PromptProgress> progress_;
  const std::optional<superroc::sampling::JsonConstraint::ToolFormat>
      tool_format_;
  Backend::TokenMetaCallback meta_callback_;
  Backend::DrainedCallback drained_callback_;
  const std::size_t step_tokens_;
};

class FakeBackend final : public superroc::server::TextGenerationBackend {
public:
  [[nodiscard]] std::string model_id() const override { return "test-model"; }
  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] bool gemma4_channel_parse() const override {
    return gemma4_channels;
  }
  [[nodiscard]] SamplingDefaults sampling_defaults() const override {
    return defaults;
  }
  [[nodiscard]] superroc::ReasoningOptions reasoning_defaults() const override {
    return reasoning_defaults_value;
  }
  [[nodiscard]] InitialOutputState initial_output_state(
      const superroc::server::ChatRequest& request) const override {
    if (initial_output_state_override)
      return *initial_output_state_override;
    return request.reasoning.enabled.value_or(false)
               ? InitialOutputState::kReasoning
               : InitialOutputState::kContent;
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
    ++chat_calls;
    last_request = request;
    last_max_tokens = max_tokens;
    last_temperature = sampling.temperature;
    last_sampling = sampling;

    Result result;
    result.prompt_tokens = 7;
    result.cached_prompt_tokens = 5;
    result.prefill_tokens = 2;
    result.reasoning_tokens = reasoning_tokens;
    result.prefill_chunks = 1;
    result.queue_depth_at_submit = 3;
    result.client_queue_depth_at_submit = 1;
    result.resident_requests_at_admission = 2;
    result.requested_logical_concurrency = 4;
    result.physical_execution_width = 2;
    result.queue_ms = 1.25;
    result.prefill_ms = 2.5;
    result.decode_ms = 4.0;
    result.ttft_ms = 3.75;
    result.mean_inter_token_ms = 2.0;
    result.max_inter_token_ms = 2.5;
    result.execution_plan = "serial-fallback";
    result.cache_hit = cache_miss_reason.empty();
    result.cache_miss_reason = cache_miss_reason;
    if (!result.cache_hit) {
      result.cached_prompt_tokens = 0;
      result.prefill_tokens = result.prompt_tokens;
      result.cache_common_prefix_tokens = 2;
      result.cache_checkpoint_tokens = 5;
    }
    for (const std::string& piece : pieces) {
      if ((is_cancelled && is_cancelled()) || (on_token && !on_token(piece))) {
        result.cancelled = true;
        result.finish_reason = FinishReason::kCancelled;
        return result;
      }
      result.text += piece;
      result.tokens.push_back(
          static_cast<superroc::tokenization::TokenId>(result.tokens.size()));
      if (block_after_first_piece &&
          result.tokens.size() == static_cast<std::size_t>(1)) {
        {
          const std::lock_guard<std::mutex> lock(mutex);
          first_piece_emitted = true;
        }
        condition.notify_all();
        std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock, [&] { return released; });
      }
    }
    if (throw_behind_pieces)
      throw std::runtime_error("the model broke off");
    result.completion_tokens = result.tokens.size();
    result.finish_reason = finish_reason;
    result.stop_sequence = stop_sequence;
    // Mirror an armed runner: one fabricated report per emitted token, so
    // the response-shape tests pin the transport, not the sampler.
    if (sampling.logprobs) {
      for (std::size_t i = 0; i < result.tokens.size(); ++i) {
        superroc::sampling::CapturedTokenLogprobs logged;
        logged.token = result.tokens[i];
        logged.logprob = -0.1 * static_cast<double>(i + 1);
        logged.text = pieces[i];
        logged.top.push_back({result.tokens[i], logged.logprob, pieces[i]});
        logged.top.push_back(
            {static_cast<superroc::sampling::TokenId>(1000 + i), -1.0, "top"});
        result.token_logprobs.push_back(std::move(logged));
      }
    }
    completed.store(true);
    return result;
  }

  std::shared_ptr<GenerationRequest> start_chat(
      const superroc::server::ChatRequest& request, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, bool stream_output) override {
    if (reject_on_start.has_value()) {
      throw superroc::server::TextGenerationError(
          *reject_on_start, "injected admission rejection");
    }
    return std::make_shared<ProgressRequest>(
        TextGenerationBackend::start_chat(request, max_tokens, sampling,
                                          is_cancelled, stream_output),
        progress, tool_format, step_tokens);
  }

  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  [[nodiscard]] bool supports_images() const override { return image_support; }
  bool image_support{true};
  [[nodiscard]] bool unconstrained_native_tools() const override {
    return native_tools;
  }
  bool native_tools{false};  // Ling3
  [[nodiscard]] bool inkling_block_parse() const override { return inkling; }
  bool inkling{false};  // Inkling 2 block stream
  [[nodiscard]] bool lfm2_pythonic_tools() const override { return lfm2; }
  bool lfm2{false};  // LFM2.5 pythonic tools
  [[nodiscard]] bool muse_channel_parse() const override { return muse; }
  bool muse{false};  // Muse channels
  [[nodiscard]] bool nemochonk_parse() const override { return nemochonk; }
  bool nemochonk{false};  // NemoChonk thought/tool tags

  bool WaitForFirstPiece() {
    std::unique_lock<std::mutex> lock(mutex);
    return condition.wait_for(lock, 2s, [&] { return first_piece_emitted; });
  }

  void Release() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      released = true;
    }
    condition.notify_all();
  }

  bool gemma4_channels{false};
  std::vector<std::string> pieces;
  std::size_t step_tokens{0};  // Tokens of one step; 0 knows no steps.
  bool throw_behind_pieces{false};
  std::vector<PromptProgress> progress;
  std::optional<superroc::sampling::JsonConstraint::ToolFormat> tool_format;
  std::string cache_miss_reason;
  FinishReason finish_reason{FinishReason::kStop};
  std::string stop_sequence;
  bool block_after_first_piece{false};
  std::atomic<bool> completed{false};
  std::atomic<int> chat_calls{0};
  superroc::server::ChatRequest last_request;
  SamplingDefaults defaults;
  superroc::ReasoningOptions reasoning_defaults_value;
  std::optional<InitialOutputState> initial_output_state_override;
  std::size_t last_max_tokens{0};
  std::size_t reasoning_tokens{0};
  float last_temperature{0.0F};
  superroc::sampling::SamplingConfig last_sampling;
  std::optional<superroc::server::TextGenerationErrorCode> reject_on_start;

private:
  std::mutex mutex;
  std::condition_variable condition;
  bool first_piece_emitted{false};
  bool released{false};
};

superroc::server::HttpRequest Request(
    std::string body,
    std::vector<std::pair<std::string, std::string>> headers = {}) {
  return {
      .method = "POST",
      .path = "/v1/chat/completions",
      .query = {},
      .body = std::move(body),
      .headers = std::move(headers),
      .is_cancelled = {},
  };
}

superroc::json::Value ParseBody(
    const superroc::server::HttpResponse& response) {
  Expect(response.status == 200, "request is accepted");
  return superroc::json::parse(response.body);
}

std::vector<superroc::json::Value> CollectChunks(
    superroc::server::HttpResponse& response) {
  Expect(static_cast<bool>(response.streaming_body),
         "streaming request returns a streaming body");
  std::vector<superroc::json::Value> chunks;
  response.streaming_body([&](std::string_view part) {
    if (part == "data: [DONE]\n\n")
      return true;
    chunks.push_back(superroc::json::parse(part.substr(6)));
    return true;
  });
  return chunks;
}

void AppendToolDeltas(std::vector<superroc::json::Value>& calls,
                      const superroc::json::Value& deltas, bool stream) {
  for (const auto& delta : deltas.items()) {
    if (!stream) {
      calls.push_back(delta);
      continue;
    }
    const auto index = delta.member_size("index");
    Expect(index <= calls.size(), "tool indexes have no gaps");
    if (index == calls.size())
      calls.push_back(superroc::json::Value::object());
    auto& call = calls[index];
    if (!delta.member_str("id").empty()) {
      Expect(call.member_str("id").empty(), "tool ID is sent once");
      call["id"] = delta.member_str("id");
      call["type"] = delta.member_str("type");
    }
    if (const auto* function = delta.find("function"))
      for (const auto* key : {"name", "arguments"})
        call["function"][key] =
            call["function"].member_str(key) + function->member_str(key);
  }
}

// How often a stream sends (`stream_interval`): the same reply in every mode,
// and the messages of one step in one write.
struct IntervalReply {
  std::string content;
  std::string reasoning;
  std::vector<std::string> arguments;
  std::string finish;
  std::string usage;
  std::string error;
  // Messages that carry text or a part of a call, and writes in all.
  std::size_t messages{0};
  std::size_t calls_grew{0};
  std::size_t writes{0};
  // The kinds of the messages in their order: r, c, t.
  std::string order;
  bool same(const IntervalReply& other) const {
    return content == other.content && reasoning == other.reasoning &&
           arguments == other.arguments && finish == other.finish &&
           usage == other.usage && error == other.error;
  }
};

IntervalReply ReadIntervalReply(superroc::server::HttpResponse& response) {
  Expect(response.status == 200 && static_cast<bool>(response.streaming_body),
         "a request with an interval streams");
  IntervalReply reply;
  std::string wire;
  response.streaming_body([&](std::string_view part) {
    if (!part.empty()) {
      ++reply.writes;
      Expect(part.ends_with("\n\n"), "a write ends with a whole message");
    }
    wire.append(part);
    return true;
  });
  const auto note = [&](char kind) {
    ++reply.messages;
    if (!reply.order.ends_with(kind))
      reply.order.push_back(kind);
  };
  std::size_t cursor = 0;
  while ((cursor = wire.find("data: ", cursor)) != std::string::npos) {
    const auto begin = cursor + 6;
    cursor = wire.find('\n', begin);
    const auto payload = wire.substr(begin, cursor - begin);
    if (payload == "[DONE]")
      continue;
    const auto event = superroc::json::parse(payload);
    if (const auto* error = event.find("error");
        error != nullptr && error->is_object())
      reply.error = error->member_str("message");
    if (const auto* usage = event.find("usage"); usage != nullptr)
      reply.usage = usage->dump();
    const auto type = event.member_str("type");
    // Responses
    if (type == "response.output_text.delta") {
      note('c');
      reply.content += event.member_str("delta");
    } else if (type == "response.reasoning_summary_text.delta") {
      note('r');
      reply.reasoning += event.member_str("delta");
    } else if (type == "response.function_call_arguments.delta") {
      note('t');
      ++reply.calls_grew;
    } else if (type == "response.function_call_arguments.done") {
      reply.arguments.push_back(event.member_str("arguments"));
    } else if (type.starts_with("response.") && event.find("response")) {
      reply.finish = event.find("response")->member_str("status");
      reply.usage = event.find("response")->find("usage")->dump();
    }
    // Messages
    if (type == "content_block_start" &&
        event.find("content_block")->member_str("type") == "tool_use")
      reply.arguments.emplace_back();
    if (type == "content_block_delta") {
      const auto& delta = *event.find("delta");
      const auto kind = delta.member_str("type");
      note(kind == "text_delta" ? 'c' : kind == "thinking_delta" ? 'r' : 't');
      reply.content += delta.member_str("text");
      reply.reasoning += delta.member_str("thinking");
      if (kind == "input_json_delta") {
        ++reply.calls_grew;
        reply.arguments.back() += delta.member_str("partial_json");
      }
    }
    if (type == "message_delta")
      reply.finish = event.find("delta")->member_str("stop_reason");
    // Chat
    const auto* choices = event.find("choices");
    if (choices == nullptr || choices->empty())
      continue;
    const auto& choice = choices->items()[0];
    if (const auto finish = choice.member_str("finish_reason"); !finish.empty())
      reply.finish = finish;
    const auto& delta = *choice.find("delta");
    if (const auto text = delta.member_str("content"); !text.empty()) {
      note('c');
      reply.content += text;
    }
    if (const auto text = delta.member_str("reasoning_content");
        !text.empty()) {
      note('r');
      reply.reasoning += text;
    }
    if (const auto* calls = delta.find("tool_calls")) {
      note('t');
      ++reply.calls_grew;
      for (const auto& call : calls->items()) {
        const auto index = call.member_size("index");
        if (reply.arguments.size() <= index)
          reply.arguments.resize(index + 1);
        reply.arguments[index] +=
            call.find("function")->member_str("arguments");
      }
    }
  }
  return reply;
}

superroc::json::Value IntervalBody(const superroc::json::Value& interval) {
  auto body = superroc::json::parse(R"({"model":"test-model",
    "messages":[{"role":"user","content":"hi"}],"stream":true,
    "stream_options":{"include_usage":true},
    "tools":[{"type":"function","function":{"name":"write","parameters":{
      "type":"object","properties":{"path":{"type":"string"},
      "text":{"type":"string"}}}}}]})");
  if (!interval.is_null())
    body["stream_interval"] = interval;
  return body;
}

void TestStreamIntervalKeepsTheReply() {
  using superroc::json::Value;
  using superroc::server::kStreamAtEnd;
  using superroc::server::kStreamPerStep;
  using superroc::server::kStreamPerToken;
  // Text alone: what goes out, and in how many writes.
  const auto text = [](FakeBackend& backend, const Value& interval) {
    backend.pieces = {"a", "b", "c", "d", "e", "f", "g", "h"};
    auto response = superroc::server::HandleOpenAiChat(
        Request(IntervalBody(interval).dump()), backend);
    return ReadIntervalReply(response);
  };
  for (const auto& [interval, messages, writes] :
       std::vector<std::tuple<Value, std::size_t, std::size_t>>{
           {Value(), 8, 4},
           {Value("token"), 8, 4},
           {Value(1), 8, 4},
           {Value("step"), 2, 4},
           {Value(3), 3, 4},
           {Value("3"), 3, 4},
           {Value(100), 1, 2},
           {Value("end"), 1, 2}}) {
    FakeBackend backend;
    backend.step_tokens = 4;
    const auto reply = text(backend, interval);
    Expect(reply.content == "abcdefgh" && reply.finish == "stop",
           "every interval sends the whole text: " + interval.dump());
    Expect(reply.messages == messages, interval.dump() + " sends " +
                                           std::to_string(reply.messages) +
                                           " messages");
    // The role, each step that has something to send, and the end.
    Expect(
        reply.writes == writes,
        interval.dump() + " takes " + std::to_string(reply.writes) + " writes");
    // A backend without steps sends behind every token, `step` as well.
    FakeBackend plain;
    const auto live = text(plain, interval);
    Expect(live.same(reply) &&
               live.messages == (interval.str() == "step" ? 8 : messages),
           interval.dump() + " works without steps");
  }

  // Reasoning, an answer and a call, in each dialect and each spelling of a
  // call. Gemma 4 and NemoChonk open one with a token of their own.
  const std::vector<std::string> generic = {"I ",          "th",
                                            "ink",         " so.",
                                            "</think>",    "\n\n",
                                            "I ",          "wri",
                                            "te it.",      "<tool_call>",
                                            "\n",          "<function=",
                                            "write>\n",    "<parameter=path>",
                                            "\n",          "a.txt",
                                            "\n",          "</parameter>",
                                            "\n",          "<parameter=text>\n",
                                            "one ",        "two ",
                                            "three ",      "four ",
                                            "five",        "\n</parameter>\n",
                                            "</function>", "\n",
                                            "</tool_call>"};
  const std::vector<std::string> gemma = {
      "I ",     "wri",    "te ",         "it.",    "<|tool_call>", "call:",
      "write",  "{path:", "<|\"|>",      "a.txt",  "<|\"|>",       ",text:",
      "<|\"|>", "one ",   "two ",        "three ", "four ",        "five",
      "<|\"|>", "}",      "<tool_call|>"};
  const std::vector<std::string> nemochonk = {
      "[THINK]", "I ",          "think",     " so.",         "[/THINK]",
      "I ",      "wri",         "te it.",    "[TOOL_CALLS]", "write",
      "[ARGS]",  "{\"path\": ", "\"a.txt\"", ", ",           "\"text\": ",
      "\"one ",  "two ",        "three ",    "four ",        "five",
      "\"}"};
  enum class Dialect { kChat, kResponses, kMessages };
  for (const auto* pieces : {&generic, &gemma, &nemochonk}) {
    for (const auto dialect :
         {Dialect::kChat, Dialect::kResponses, Dialect::kMessages}) {
      const auto run = [&](std::size_t interval, bool fail = false) {
        FakeBackend backend;
        backend.step_tokens = 4;
        backend.throw_behind_pieces = fail;
        backend.gemma4_channels = pieces == &gemma;
        backend.nemochonk = pieces == &nemochonk;
        backend.initial_output_state_override =
            pieces == &generic ? FakeBackend::InitialOutputState::kReasoning
                               : FakeBackend::InitialOutputState::kContent;
        backend.pieces = *pieces;
        const Value value = interval == kStreamAtEnd     ? Value("end")
                            : interval == kStreamPerStep ? Value("step")
                                                         : Value(interval);
        const auto body = IntervalBody(value);
        superroc::server::HttpResponse response;
        if (dialect == Dialect::kChat) {
          response =
              superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        } else {
          // The routes parse the field; the chat request carries it on.
          FakeBackend parsed;
          (void)superroc::server::HandleOpenAiChat(Request(body.dump()), parsed)
              .streaming_body([](std::string_view) { return true; });
          superroc::server::ChatRequest chat = parsed.last_request;
          Expect(chat.stream_interval == interval,
                 "the chat request carries the interval");
          response =
              dialect == Dialect::kResponses
                  ? superroc::server::CreateOpenAiResponse(
                        Request(body.dump()), backend, chat, 64, {}, true)
                  : superroc::server::CreateAnthropicMessage(
                        Request(body.dump()), backend, chat, 64, {}, true);
        }
        auto reply = ReadIntervalReply(response);
        if (fail)
          Expect(response.stream_log->error_event_sent &&
                     response.stream_log->error_code == "generation_failed",
                 "a reply that breaks off reports its error");
        return reply;
      };
      const auto token = run(kStreamPerToken);
      Expect(token.arguments.size() == 1 &&
                 (pieces == &generic || token.calls_grew > 3) &&
                 token.arguments[0].find("one two three four five") !=
                     std::string::npos &&
                 token.content.find("I write it.") != std::string::npos,
             "the fixture streams its call: " + token.content + "|" +
                 token.reasoning + "|" + token.order + "|" + token.error + "|" +
                 std::to_string(token.calls_grew) + "|" +
                 (token.arguments.empty() ? "" : token.arguments[0]));
      for (const std::size_t interval :
           {kStreamPerStep, std::size_t{3}, kStreamAtEnd}) {
        const auto joined = run(interval);
        Expect(joined.same(token) && joined.order == token.order,
               "a joined stream carries the same reply in the same order: " +
                   joined.content + "|" + joined.reasoning + "|" +
                   joined.order + "|" + token.order);
        Expect(joined.messages < token.messages, "and fewer messages");
        Expect(joined.writes <= token.writes, "and no more writes");
        if (interval == kStreamPerStep && pieces != &generic)
          Expect(joined.calls_grew > 1,
                 "a call still arrives while the model writes it");
        if (interval == kStreamAtEnd)
          Expect(joined.messages == token.order.size(),
                 "one message for each part of the reply");
        // What was held goes out before the error.
        const auto broken = run(interval, true);
        const auto whole = run(kStreamPerToken, true);
        Expect(broken.content == whole.content &&
                   broken.reasoning == whole.reasoning &&
                   broken.order == whole.order && !whole.content.empty(),
               "an error does not swallow what was held back");
      }
    }
  }

  // Log probabilities belong to one token each, so those stay apart.
  {
    FakeBackend backend;
    backend.step_tokens = 4;
    backend.pieces = {"a", "b", "c", "d", "e"};
    auto body = IntervalBody("end");
    body["logprobs"] = true;
    auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    const auto reply = ReadIntervalReply(response);
    Expect(reply.content == "abcde" && reply.messages == 5,
           "log probabilities keep one message per token");
  }

  // A client that leaves: the failed write ends the generation, and an error
  // that never left is not reported as sent.
  for (const char* interval : {"token", "step", "2", "end"}) {
    FakeBackend backend;
    backend.step_tokens = 2;
    backend.pieces.assign(40, "word ");
    auto response = superroc::server::HandleOpenAiChat(
        Request(IntervalBody(interval).dump()), backend);
    std::size_t writes = 0;
    response.streaming_body([&](std::string_view) { return ++writes < 3; });
    Expect(writes <= 3, "nothing is written behind a failed write");
    Expect(std::string_view(interval) == "end" || !backend.completed,
           "a client that left ends the generation");
    FakeBackend failing;
    failing.step_tokens = 2;
    failing.pieces = {"a", "b", "c"};
    failing.throw_behind_pieces = true;
    response = superroc::server::HandleOpenAiChat(
        Request(IntervalBody(interval).dump()), failing);
    response.streaming_body([&](std::string_view part) {
      return part.find("generation failed") == std::string_view::npos;
    });
    Expect(response.stream_log->error_code == "generation_failed" &&
               !response.stream_log->error_event_sent,
           "an error that did not reach the client is not reported as sent");
  }

  // The server's own default, and one request that differs.
  {
    superroc::server::DefaultStreamInterval() = kStreamAtEnd;
    FakeBackend backend;
    backend.step_tokens = 4;
    Expect(text(backend, Value()).messages == 1 &&
               text(backend, Value("token")).messages == 8,
           "a request wins over the server option");
    superroc::server::DefaultStreamInterval() = kStreamPerToken;
  }

  for (const char* bad :
       {R"("nope")", R"("")", R"("0")", R"("-1")", R"("1.5")", "0", "-1", "1.5",
        "1e300", "true", "[]", "{}", R"("99999999999999999999999999")"}) {
    FakeBackend backend;
    const auto response = superroc::server::HandleOpenAiChat(
        Request(IntervalBody(superroc::json::parse(bad)).dump()), backend);
    Expect(
        response.status == 400 && backend.chat_calls == 0 &&
            response.body.find("invalid_stream_interval") != std::string::npos,
        std::string("a bad interval is refused: ") + bad);
  }
}

// A reader that never catches up still sends, and holds little.
void TestStreamBatchStaysSmall() {
  std::size_t writes = 0;
  std::size_t largest = 0;
  superroc::server::StreamBatch batch(
      [&](std::string_view part) {
        ++writes;
        largest = std::max(largest, part.size());
        return writes < 5;
      },
      true);
  const std::string message(1000, 'x');
  std::size_t taken = 0;
  while (taken < 1000 && batch.Write(message))
    ++taken;
  Expect(writes == 5 && taken < 100 && largest < std::size_t{18} * 1024,
         "gathered messages leave at a fixed size");
  Expect(!batch.Flush() && !batch.Write(message) && writes == 5,
         "a connection that failed stays closed");
}

void TestStreamingIsLive() {
  FakeBackend backend;
  backend.pieces = {"Hel<tool_call>", "lo"};
  backend.finish_reason =
      superroc::server::TextGenerationBackend::FinishReason::kLength;
  backend.block_after_first_piece = true;

  auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "max_tokens":2,
        "stream":true,
        "stream_options":{"include_usage":true}
      })"),
                                                     backend);
  Expect(response.status == 200, "Streaming request is accepted");
  Expect(static_cast<bool>(response.streaming_body),
         "Streaming request returns a streaming body");

  std::mutex output_mutex;
  std::condition_variable output_condition;
  std::string output;
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view chunk) {
      {
        const std::lock_guard<std::mutex> lock(output_mutex);
        output.append(chunk);
      }
      output_condition.notify_all();
      return true;
    });
  });

  Expect(backend.WaitForFirstPiece(), "Backend emits the first token");
  {
    std::unique_lock<std::mutex> lock(output_mutex);
    Expect(output_condition.wait_for(
               lock, 2s,
               [&] {
                 return output.find(R"("content":"Hel<tool_call>")") !=
                        std::string::npos;
               }),
           "First content delta is written promptly");
    Expect(!backend.completed.load(),
           "First content delta arrives before generation completes");
  }

  backend.Release();
  writer.join();

  Expect(output.find(R"("finish_reason":"length")") != std::string::npos,
         "Token limit is reported as finish_reason length");
  Expect(output.find(R"("prompt_tokens":7)") != std::string::npos,
         "Usage is emitted when requested");
  Expect(output.find(R"("cached_tokens":5)") != std::string::npos,
         "Usage reports transparently reused prompt tokens");
  Expect(output.find(R"("prefill_tokens":2)") != std::string::npos,
         "Usage reports actual prefill work");
  Expect(output.find(R"("prompt_n":2)") != std::string::npos,
         "Timings exclude cached tokens");
  Expect(output.find(R"("prompt_tokens_per_second":800)") != std::string::npos,
         "Usage throughput counts only tokens actually prefilled");
  Expect(output.find(R"("prefill_ms":2.5)") != std::string::npos,
         "Usage reports server prefill time");
  Expect(output.find(R"("decode_ms":4)") != std::string::npos,
         "Usage reports server decode time");
  Expect(
      output.find(R"("requested_logical_concurrency":4)") != std::string::npos,
      "Usage reports configured logical concurrency");
  Expect(
      output.find(R"("execution_plan":"serial-fallback")") != std::string::npos,
      "Usage reports the executed serving plan");
  Expect(output.ends_with("data: [DONE]\n\n"),
         "Stream terminates with the OpenAI DONE sentinel");
  Expect(response.stream_log &&
             response.stream_log->details.find("cached_tokens=5") !=
                 std::string::npos &&
             response.stream_log->details.find("finish=length") !=
                 std::string::npos,
         "Streaming completion retains request diagnostics");
}

void TestChatLogprobsValidation() {
  FakeBackend backend;
  backend.pieces = {"Hello"};
  const auto post = [&](std::string_view body) {
    return superroc::server::HandleOpenAiChat(Request(std::string(body)),
                                              backend);
  };
  Expect(
      post(R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":"yes"})")
              .status == 400,
      "logprobs must be a boolean");
  Expect(
      post(R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":1})")
              .status == 400,
      "logprobs must be a boolean, not a number");
  Expect(
      post(R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":true,"top_logprobs":21})")
              .status == 400,
      "top_logprobs above 20 is rejected");
  Expect(
      post(R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":true,"top_logprobs":-1})")
              .status == 400,
      "negative top_logprobs is rejected");
  Expect(
      post(R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "top_logprobs":2})")
              .status == 400,
      "top_logprobs requires logprobs");
  const auto answers_without_logprobs = [&](std::string_view body) {
    const auto response = post(body);
    if (response.status != 200)
      return false;
    const auto parsed = superroc::json::parse(response.body);
    const auto* choices = parsed.find("choices");
    return choices != nullptr && !choices->items().empty() &&
           choices->items()[0].find("logprobs") == nullptr;
  };
  Expect(
      answers_without_logprobs(
          R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":null})"),
      "null logprobs stays off");
  Expect(
      answers_without_logprobs(
          R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":false})"),
      "false logprobs stays off");
  const auto armed = post(
      R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":true,"top_logprobs":2})");
  Expect(armed.status == 200 && backend.last_sampling.logprobs &&
             backend.last_sampling.logprobs_top_n == 2,
         "logprobs arming reaches the sampler config");
  const auto no_top = post(
      R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],
      "logprobs":true})");
  Expect(no_top.status == 200 && backend.last_sampling.logprobs &&
             backend.last_sampling.logprobs_top_n == 0,
         "logprobs without top_logprobs reports the token alone");
}

void TestChatLogprobsNonStreamingShape() {
  FakeBackend backend;
  backend.pieces = {"Hello", " world"};
  const auto body = ParseBody(
      superroc::server::HandleOpenAiChat(Request(R"({"model":"test-model",
        "messages":[{"role":"user","content":"hi"}],
        "logprobs":true,"top_logprobs":2})"),
                                         backend));
  const auto& choice = body.find("choices")->items()[0];
  const auto* logprobs = choice.find("logprobs");
  Expect(logprobs != nullptr, "armed chat reports choice logprobs");
  const auto& content = logprobs->find("content")->items();
  Expect(content.size() == 2, "one entry per emitted token");
  Expect(content[0].member_str("token") == "Hello" &&
             content[0].member_double("logprob") == -0.1,
         "first token reports its text and logprob");
  const auto& bytes = content[0].find("bytes")->items();
  Expect(bytes.size() == 5 && bytes[0].as_double() == 72 &&
             bytes[4].as_double() == 111,
         "token bytes quote the UTF-8 text");
  const auto& top = content[0].find("top_logprobs")->items();
  Expect(top.size() == 2 && top[0].member_str("token") == "Hello" &&
             top[0].member_double("logprob") == -0.1 &&
             top[1].member_str("token") == "top" &&
             top[1].member_double("logprob") == -1.0,
         "top entries rank the reported tokens");
  Expect(content[1].member_str("token") == " world" &&
             content[1].member_double("logprob") == -0.2,
         "second token reports its own logprob");
  const auto plain = ParseBody(
      superroc::server::HandleOpenAiChat(Request(R"({"model":"test-model",
        "messages":[{"role":"user","content":"hi"}]})"),
                                         backend));
  Expect(plain.find("choices")->items()[0].find("logprobs") == nullptr,
         "unarmed chat omits logprobs exactly as before");
}

void TestChatLogprobsStreamingShape() {
  FakeBackend backend;
  backend.pieces = {"Hello", " world"};
  auto response =
      superroc::server::HandleOpenAiChat(Request(R"({"model":"test-model",
        "messages":[{"role":"user","content":"hi"}],
        "stream":true,"logprobs":true,"top_logprobs":1})"),
                                         backend);
  const auto chunks = CollectChunks(response);
  std::vector<superroc::json::Value> logged;
  for (const auto& chunk : chunks) {
    for (const auto& choice : chunk.find("choices")->items()) {
      const auto* delta = choice.find("delta");
      if (delta == nullptr || delta->find("content") == nullptr) {
        continue;
      }
      const auto* logprobs = choice.find("logprobs");
      Expect(logprobs != nullptr,
             "content chunks carry choice-level logprobs when armed");
      Expect(delta->find("logprobs") == nullptr,
             "streamed logprobs are siblings of delta, never inside it");
      logged.push_back(*logprobs);
      Expect(delta->member_str("content") ==
                 logprobs->find("content")->items()[0].member_str("token"),
             "the reported token matches the streamed text");
    }
  }
  Expect(logged.size() == 2, "one logprobs chunk per token");
  Expect(
      logged[0].find("content")->items()[0].member_double("logprob") == -0.1 &&
          logged[1].find("content")->items()[0].member_double("logprob") ==
              -0.2,
      "streamed logprobs quote each token in order");
  Expect(logged[0]
                 .find("content")
                 ->items()[0]
                 .find("top_logprobs")
                 ->items()
                 .size() == 1,
         "streamed top entries honour the requested depth");
}

void TestChatStreamingLogprobsHeldMarkerSuffix() {
  // A reasoning suffix held back across chunks must not duplicate or drop
  // metadata: the split token's report attaches to the emission that
  // completes it, and every token's report arrives exactly once, in order.
  FakeBackend backend;
  backend.initial_output_state_override =
      superroc::server::TextGenerationBackend::InitialOutputState::kReasoning;
  backend.pieces = {"ABCDE</thi", "s not end>"};
  auto response =
      superroc::server::HandleOpenAiChat(Request(R"({"model":"test-model",
        "messages":[{"role":"user","content":"hi"}],
        "stream":true,"logprobs":true,"top_logprobs":1})"),
                                         backend);
  const auto chunks = CollectChunks(response);
  std::vector<std::string> tokens;
  std::vector<double> logprobs;
  for (const auto& chunk : chunks) {
    for (const auto& choice : chunk.find("choices")->items()) {
      const auto* delta = choice.find("delta");
      if (delta == nullptr || (delta->find("content") == nullptr &&
                               delta->find("reasoning_content") == nullptr)) {
        continue;
      }
      const auto* reported = choice.find("logprobs");
      Expect(delta->find("logprobs") == nullptr,
             "held-back streaming logprobs stay siblings of delta");
      if (reported == nullptr) {
        continue;
      }
      for (const auto& entry : reported->find("content")->items()) {
        tokens.push_back(entry.member_str("token"));
        logprobs.push_back(entry.member_double("logprob"));
      }
    }
  }
  Expect(tokens == std::vector<std::string>{"ABCDE</thi", "s not end>"},
         "every token's report arrives exactly once, in order");
  Expect(logprobs.size() == 2 && logprobs[0] == -0.1 && logprobs[1] == -0.2,
         "held-back reports quote each token in order");
}

// White space that may end a thought, or an answer of Gemma 4, waits for what
// follows. The report of its token goes out with it, or with neither.
void TestChatStreamingLogprobsFollowHeldWhiteSpace() {
  using State = superroc::server::TextGenerationBackend::InitialOutputState;
  using Texts = std::vector<std::vector<std::string>>;
  const auto check = [](FakeBackend& backend, const Texts& want) {
    auto response =
        superroc::server::HandleOpenAiChat(Request(R"({"model":"test-model",
        "messages":[{"role":"user","content":"hi"}],
        "stream":true,"logprobs":true})"),
                                           backend);
    Texts got;
    for (const auto& chunk : CollectChunks(response)) {
      for (const auto& choice : chunk.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        const auto text = delta->member_str("reasoning_content") +
                          delta->member_str("content");
        if (text.empty())
          continue;
        std::string reported;
        got.emplace_back();
        for (const auto& entry :
             choice.find("logprobs")->find("content")->items()) {
          got.back().push_back(entry.member_str("token"));
          reported += got.back().back();
        }
        Expect(reported == text, "the reports cover the text of their chunk: " +
                                     reported + " for " + text);
      }
    }
    Expect(got == want, "white space at the end has no report");
  };
  FakeBackend gemma4;
  gemma4.gemma4_channels = true;
  gemma4.initial_output_state_override = State::kContent;
  gemma4.pieces = {"\n", "One", "\n", "two", ".", "\n", "\n"};
  check(gemma4, {{"One"}, {"\n", "two"}, {"."}});
  FakeBackend tags;
  tags.initial_output_state_override = State::kReasoning;
  tags.pieces = {"I", "\n", "think.", "\n", "</think>", "\n\n", "Yes."};
  check(tags, {{"I"}, {"\n", "think."}, {"Yes."}});
}

// The reply to continue_final_message stands behind the client's text: the
// space between the two words is part of it, and a new reply still has none.
void TestGemma4ContinuedReplyKeepsItsFirstSpace() {
  using State = superroc::server::TextGenerationBackend::InitialOutputState;
  for (const bool continued : {true, false}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.gemma4_channels = true;
      backend.initial_output_state_override = State::kContent;
      backend.pieces = {" ", "important", " rivers", ".", "\n", "\n"};
      auto response = superroc::server::HandleOpenAiChat(
          Request(std::string(R"({"model":"test-model","messages":[
              {"role":"user","content":"Write about the Rhine."},
              {"role":"assistant","content":"One of the most"}],
              "logprobs":true,"continue_final_message":)") +
                  (continued ? "true" : "false") + R"(,"stream":)" +
                  (stream ? "true}" : "false}")),
          backend);
      Expect(response.status == 200, "Gemma 4 goes on with a begun message");
      std::string text;
      std::string reported;
      const auto read = [&](const superroc::json::Value& choice,
                            const std::string& field) {
        text += choice.find(field)->member_str("content");
        const auto* logprobs = choice.find("logprobs");
        if (logprobs == nullptr || logprobs->is_null())
          return;
        for (const auto& entry : logprobs->find("content")->items())
          reported += entry.member_str("token");
      };
      if (stream) {
        for (const auto& chunk : CollectChunks(response))
          for (const auto& choice : chunk.find("choices")->items())
            read(choice, "delta");
      } else {
        read(superroc::json::parse(response.body).find("choices")->items()[0],
             "message");
      }
      const std::string want =
          continued ? " important rivers." : "important rivers.";
      Expect(text == want, "the front of the reply is as written: '" + text +
                               "' for '" + want + "'");
      if (stream)
        Expect(reported == want, "its first space is reported: " + reported);
    }
  }
}

void TestChatSupportListIsAccepted() {
  FakeBackend backend;
  backend.pieces = {R"({"a": 1})"};
  superroc::json::Value body = superroc::json::parse(R"({
    "model": "test-model",
    "messages": [{"role": "user", "content": "hi"}],
    "temperature": 0.7, "top_k": 40, "top_p": 0.9, "min_p": 0.05,
    "min_keep": 1, "seed": 42, "repeat_penalty": 1.1, "repeat_last_n": 64,
    "frequency_penalty": 0.1, "presence_penalty": 0.1,
    "max_tokens": 16, "max_completion_tokens": 16,
    "stream": false, "stream_options": {"include_usage": false},
    "n": 1, "stop": ["STOP"],
    "tools": [{"type": "function", "function": {"name": "get_weather",
      "description": "weather", "parameters": {"type": "object"}}}] ,
    "tool_choice": "auto", "parallel_tool_calls": false,
    "response_format": {"type": "json_object"},
    "tool_repeat_guard": ["get_weather"], "reasoning_decider": "off",
    "tool_cycle_guard": ["get_weather"],
    "thinking": {"type": "disabled"}, "reasoning_effort": "none",
    "reasoning_budget_tokens": -1, "thinking_budget_tokens": -1,
    "reasoning_budget_message": "Done.",
    "reasoning": {"effort": "none"}, "enable_thinking": false,
    "think": false, "thinking_budget": -1, "thinking_token_budget": -1,
    "chat_template_kwargs": {"enable_thinking": false},
    "modalities": ["text"],
    "cache_prompt": true, "return_progress": false,
    "logprobs": true, "top_logprobs": 5, "logit_bias": {"42": -100},
    "stream_interval": "token"
  })");
  // Every field the support list advertises must survive the parser.
  for (const std::string_view field : superroc::server::ChatAcceptedFields()) {
    Expect(body.find(std::string(field)) != nullptr,
           std::string("support list field present in probe: ") +
               std::string(field));
  }
  const auto response =
      superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200, "every supported field parses together");
}

void TestLessThanProseStreamsBeforeCompletion() {
  FakeBackend backend;
  backend.pieces = {"3 < 5 and x < y", " are comparisons."};
  backend.block_after_first_piece = true;
  auto response = superroc::server::HandleOpenAiChat(Request(R"({
    "model":"test-model","messages":[{"role":"user","content":"explain"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
    "stream":true,"reasoning_effort":"none"
  })"),
                                                     backend);
  std::mutex mutex;
  std::condition_variable ready;
  std::string content;
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view part) {
      if (part == "data: [DONE]\n\n")
        return true;
      const auto event = superroc::json::parse(part.substr(6));
      {
        const std::lock_guard lock(mutex);
        for (const auto& choice : event.find("choices")->items()) {
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        }
      }
      ready.notify_all();
      return true;
    });
  });
  Expect(backend.WaitForFirstPiece(), "backend reaches the comparison prose");
  bool arrived;
  {
    std::unique_lock lock(mutex);
    arrived =
        ready.wait_for(lock, 2s, [&] { return content == backend.pieces[0]; });
  }
  const auto completed = backend.completed.load();
  backend.Release();
  writer.join();
  Expect(arrived && !completed,
         "all comparison prose streams while generation is still blocked");
  Expect(content == "3 < 5 and x < y are comparisons.",
         "comparison content stays exact");
}

void TestCachePromptOption() {
  for (bool stream : {false, true}) {
    for (const auto value : {"true", "false", "null", "0", "\"false\""}) {
      FakeBackend backend;
      auto response = superroc::server::HandleOpenAiChat(
          Request(
              std::string(
                  R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":)") +
              (stream ? "true" : "false") + R"(,"cache_prompt":)" + value +
              "}"),
          backend);
      // As in llama-server, null keeps the default.
      const bool valid = std::string_view(value) == "true" ||
                         std::string_view(value) == "false" ||
                         std::string_view(value) == "null";
      Expect(response.status == (valid ? 200 : 400),
             "cache_prompt accepts only JSON booleans or null");
      if (valid) {
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        Expect(backend.last_request.cache_prompt ==
                   (std::string_view(value) != "false"),
               "cache_prompt reaches both buffered and streaming backends");
      }
    }
  }
}

void TestStreamingWithoutUsage() {
  for (const auto* options :
       {"", R"(,"stream_options":{"include_usage":false})"}) {
    FakeBackend backend;
    backend.pieces = {"ok"};
    auto response = superroc::server::HandleOpenAiChat(
        Request(
            std::string(
                R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":true)") +
            options + "}"),
        backend);
    Expect(response.status == 200 && response.streaming_body,
           "Stream without usage is accepted");
    std::string output;
    response.streaming_body([&](std::string_view chunk) {
      output += chunk;
      return true;
    });
    Expect(output.find(R"("usage":)") == std::string::npos &&
               output.ends_with("data: [DONE]\n\n"),
           "Usage chunk is opt-in");
    Expect(
        output.find(R"("prompt_per_second":800)") != std::string::npos &&
            output.find(R"("cache_n":5)") != std::string::npos,
        "Terminal timings survive omitted or disabled usage on cached turns");
    Expect(response.stream_log &&
               response.stream_log->details.find("generated_tokens=1") !=
                   std::string::npos,
           "Request diagnostics do not depend on client usage preference");
  }
}

void TestUtf8Output() {
  const auto check = [](std::vector<std::string> pieces,
                        const std::string& expected, bool reasoning) {
    FakeBackend backend;
    backend.pieces = std::move(pieces);
    auto body = superroc::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"hello"}]
    })");
    body["chat_template_kwargs"]["enable_thinking"] = reasoning;
    const auto field = reasoning ? "reasoning_content" : "content";
    const auto complete =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(complete.status == 200, "Unicode completion succeeds");
    const auto parsed = superroc::json::parse(complete.body);
    Expect(
        parsed.find("choices")->items().front().find("message")->member_str(
            field) == expected,
        "Non-streaming UTF-8 preserves scalars and replaces malformed bytes");
    body["stream"] = true;
    const auto stream =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(stream.status == 200 && stream.streaming_body,
           "Unicode stream succeeds");
    std::string text;
    stream.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n")
        return true;
      Expect(chunk.starts_with("data: "), "SSE has a data prefix");
      const auto event = superroc::json::parse(chunk.substr(6));
      for (const auto& choice : event.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta)
          text += delta->member_str(field);
      }
      Expect(expected.starts_with(text) &&
                 (text.size() == expected.size() ||
                  (static_cast<unsigned char>(expected[text.size()]) & 0xC0) !=
                      0x80),
             "Every SSE event ends at a complete Unicode scalar");
      return true;
    });
    Expect(text == expected, "Streaming and non-streaming UTF-8 agree");
  };
  const std::string valid = "Aé中┌😀Z";
  const std::string replacement = "\xEF\xBF\xBD";
  for (const bool reasoning : {false, true}) {
    for (std::size_t split = 1; split < valid.size(); ++split)
      check({valid.substr(0, split), valid.substr(split)}, valid, reasoning);
    std::vector<std::string> bytes;
    for (char byte : valid)
      bytes.emplace_back(1, byte);
    check(bytes, valid, reasoning);
    check({"\xE2\x82", "X"}, replacement + "X", reasoning);
    check({"\xF0", "\x9F"}, replacement, reasoning);
    check({"\x80", "ok"}, replacement + "ok", reasoning);
    check({"\xC0\xAF"}, replacement + replacement, reasoning);
    check({"\xED", "\xA0\x80"}, replacement + replacement + replacement,
          reasoning);
    check({"\xF4\x90\x80\x80"},
          replacement + replacement + replacement + replacement, reasoning);
  }
}

void TestCachedPrefillMetrics() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})"),
      backend);
  Expect(response.status == 200, "Cached non-streaming response succeeds");
  const auto body = superroc::json::parse(response.body);
  const auto* usage = body.find("usage");
  const auto* timings = body.find("timings");
  Expect(body.find("metrics") == nullptr,
         "One timing schema prevents proxies from subtracting cached tokens "
         "twice");
  Expect(usage && usage->member_size("prompt_tokens") == 7,
         "Token usage includes cached tokens");
  Expect(timings && timings->member_size("prompt_n") == 2 &&
             timings->member_double("prompt_per_second") == 800 &&
             timings->member_double("prompt_per_token_ms") == 1.25,
         "Non-streaming timings report executed prefill work");

  superroc::server::TextGenerationBackend::Result cached;
  cached.prompt_tokens = cached.cached_prompt_tokens = 1024;
  cached.prefill_ms = 0.01;
  Expect(superroc::server::PrefillTokensPerSecond(cached) == 0,
         "Full cache hits cannot report artificial prefill throughput");
  cached.prefill_tokens = 10;
  cached.prefill_ms = 0;
  Expect(superroc::server::PrefillTokensPerSecond(cached) == 0,
         "Untimed work does not divide by zero");
  cached.component_cache.emplace();
  cached.component_cache->borrowed_capacity_bytes = 4096;
  const auto component_timings = superroc::server::GenerationTimings(cached);
  const auto* component = component_timings.find("component_cache");
  Expect(component && component->member_str("schema") == "component-cache-v1" &&
             component->member_size("borrowed_capacity_bytes") == 4096,
         "Shared Chat/Responses/Messages timings retain component cache work");

  backend.cache_miss_reason = "prefix_changed";
  const auto miss = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"changed"}]})"),
      backend);
  const auto miss_body = superroc::json::parse(miss.body);
  const auto* miss_usage = miss_body.find("usage");
  const auto* metrics = miss_usage ? miss_usage->find("superroc") : nullptr;
  Expect(metrics &&
             metrics->member_str("cache_miss_reason") == "prefix_changed" &&
             metrics->member_size("cache_common_prefix_tokens") == 2 &&
             metrics->member_size("cache_checkpoint_tokens") == 5,
         "Usage explains cache misses without exposing prompt text");
}

// lemonade's bench reads a llama.cpp-shaped `timings` object from both
// completion transports, so every text family reports the same fields and
// keeps the per_second = n / ms * 1000 identities.
void TestResponseTimingsAreLlamaCompatible() {
  FakeBackend backend;
  backend.pieces.assign(20, "x");
  const auto response = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})"),
      backend);
  Expect(response.status == 200, "Timings response succeeds");
  const auto body = superroc::json::parse(response.body);
  const auto* timings = body.find("timings");
  Expect(timings != nullptr, "Non-streaming chat plumbs timings at top level");
  Expect(
      timings->member_size("prompt_n") == 2 &&
          timings->member_size("cache_n") == 5 &&
          timings->member_size("prompt_n") + timings->member_size("cache_n") ==
              body.find("usage")->member_size("prompt_tokens"),
      "prompt_n + cache_n equals the prompt token count");
  Expect(timings->member_double("prompt_ms") == 2.5 &&
             timings->member_double("prompt_per_token_ms") == 1.25 &&
             timings->member_double("prompt_per_second") == 800.0,
         "prompt per_token/per_second derive from n and ms");
  Expect(timings->member_size("predicted_n") == 20 &&
             timings->member_double("predicted_ms") == 4.0 &&
             timings->member_double("predicted_per_token_ms") == 0.2 &&
             timings->member_double("predicted_per_second") == 5000.0,
         "predicted per_token/per_second derive from n and ms");
  Expect(timings->member_size("draft_n") == 0 &&
             timings->member_size("draft_n_accepted") == 0,
         "draft counters exist and default to zero");

  // A lone completion token has no first-to-last window: the llama.cpp pair
  // is 0 ms and 0 per second, never a queue-jitter throughput spike.
  backend.pieces = {"solo"};
  const auto single = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})"),
      backend);
  const auto single_body = superroc::json::parse(single.body);
  const auto* single_timings = single_body.find("timings");
  Expect(single_timings && single_timings->member_size("predicted_n") == 1 &&
             single_timings->member_double("predicted_ms") == 0.0 &&
             single_timings->member_double("predicted_per_token_ms") == 0.0 &&
             single_timings->member_double("predicted_per_second") == 0.0,
         "predicted_n <= 1 reports the zero llama.cpp pair");
  Expect(single_body.find("usage") &&
             single_body.find("usage")->member_double(
                 "completion_tokens_per_second", -1) == 0.0,
         "a one-token reply has no completion rate in usage either");
  Expect(
      body.find("usage") &&
          body.find("usage")->member_double("completion_tokens_per_second") ==
              timings->member_double("predicted_per_second"),
      "longer replies agree across usage and timings");

  // Keep the last measured rate when a later request has no interval.
  superroc::server::TextGenerationBackend::Result r{};
  r.completion_tokens = 20;
  r.decode_ms = 4.0;
  superroc::server::RecordRequestMetrics(r);
  r.completion_tokens = 1;
  r.decode_ms = 0.01;
  superroc::server::RecordRequestMetrics(r);
  Expect(superroc::server::detail::LastGenSpeed().load() == 5000.0,
         "one token cannot replace the measured rate");
  Expect(superroc::server::GenerationLogDetails(r).find(" decode_tps=0.0 ") !=
             std::string::npos,
         "no one-token rate in the log");
}

void TestToolCallsAreStructured() {
  FakeBackend backend;
  backend.pieces = {
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>",
  };

  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"weather in Rome"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"get_weather",
            "description":"Get weather",
            "parameters":{
              "type":"object",
              "properties":{"city":{"type":"string"}},
              "required":["city"]
            }
          }
        }],
        "tool_choice":"required",
        "stream":false
      })"),
                                                           backend);

  Expect(response.status == 200, "Tool request is accepted");
  Expect(response.body.find(R"("finish_reason":"tool_calls")") !=
             std::string::npos,
         "Tool generation reports tool_calls finish reason");
  Expect(response.body.find(R"("name":"get_weather")") != std::string::npos,
         "Tool name is translated to OpenAI format");
  Expect(response.body.find(R"(\"city\":\"Rome\")") != std::string::npos,
         "Tool arguments are translated to JSON");
  Expect(backend.last_request.tools.size() == 1,
         "Tool schema reaches the model backend");
  Expect(backend.last_request.tool_choice ==
             superroc::server::ChatRequest::ToolChoice::kRequired,
         "Required tool choice reaches the model backend");
}

// Numeric tool arguments reach the client exactly as the model wrote them.
// Written from a double, 9007199254740993 came back as 9007199254740992 and
// 1.0 as 1.
void TestToolArgumentNumbersKeepTheirSpelling() {
  const auto request_body = [](bool stream) {
    auto request = superroc::json::parse(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"look it up"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"lookup",
            "parameters":{
              "type":"object",
              "properties":{
                "id":{"type":"integer"},
                "ratio":{"type":"number"},
                "scale":{"type":"number"}
              },
              "required":["id","ratio","scale"]
            }
          }
        }],
        "tool_choice":"required"
      })");
    request["stream"] = stream;
    return request;
  };
  const std::vector<std::string> pieces = {
      "<tool_call>\n<function=lookup>\n<parameter=id>\n9007199254740993\n"
      "</parameter>\n<parameter=ratio>\n1.0\n</parameter>\n<parameter=scale>\n"
      "1e5\n</parameter>\n</function>\n</tool_call>",
  };
  const std::string_view expected =
      R"({"id":9007199254740993,"ratio":1.0,"scale":1e5})";
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.pieces = pieces;
    auto response = superroc::server::HandleOpenAiChat(
        Request(request_body(stream).dump()), backend);
    Expect(response.status == 200, "numeric tool request is accepted");
    std::vector<superroc::json::Value> calls;
    if (!stream) {
      const auto body = ParseBody(response);
      const auto& message = *body.find("choices")->items()[0].find("message");
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
    } else {
      for (const auto& chunk : CollectChunks(response))
        if (const auto* choices = chunk.find("choices"))
          for (const auto& choice : choices->items())
            if (const auto* delta = choice.find("delta"))
              if (const auto* found = delta->find("tool_calls"))
                AppendToolDeltas(calls, *found, true);
    }
    Expect(calls.size() == 1, "one numeric tool call is returned");
    if (calls.size() != 1)
      continue;
    const auto* function = calls[0].find("function");
    Expect(function && function->member_str("name") == "lookup",
           "numeric tool call keeps its name");
    const auto arguments =
        function ? function->member_str("arguments") : std::string();
    Expect(arguments == expected,
           stream ? "streamed tool arguments keep the model's numbers"
                  : "buffered tool arguments keep the model's numbers");
  }
  // Messages returns the arguments as an object inside the reply body.
  FakeBackend backend;
  backend.pieces = pieces;
  superroc::server::ChatRequest chat;
  Expect(!superroc::server::ParseOpenAiResponseControls(request_body(false),
                                                        &chat),
         "numeric tool controls parse");
  const auto message = superroc::server::CreateAnthropicMessage(
      Request("{}"), backend, chat, 4096, {}, false);
  Expect(message.status == 200 &&
             message.body.find("\"input\":" + std::string(expected)) !=
                 std::string::npos,
         "Messages tool input keeps the model's numbers");
}

// Numbers in what the client sends are rendered into the prompt in one
// spelling whatever the client wrote (1.0, 1e5 and 0.10 as 1, 100000 and 0.1),
// so the same request always renders the same prompt. The one exception is an
// integer a double cannot hold: it keeps its digits instead of turning into
// its neighbour.
void TestPromptNumbersKeepTheirRendering() {
  // The body is built as text, so the numbers reach the server exactly as a
  // client would spell them.
  const auto run = [](std::string_view schema, std::string_view arguments,
                      FakeBackend* backend) {
    backend->pieces = {"ok"};
    const std::string body =
        R"({"model":"test-model","messages":[)"
        R"({"role":"user","content":"set it"},)"
        R"({"role":"assistant","content":null,"tool_calls":[{"id":"call_1",)"
        R"("type":"function","function":{"name":"set","arguments":)" +
        superroc::json::Value(std::string(arguments)).dump() +
        R"(}}]},{"role":"tool","tool_call_id":"call_1","content":"done"},)"
        R"({"role":"user","content":"again"}],"tools":[{"type":"function",)"
        R"("function":{"name":"set","parameters":)" +
        std::string(schema) + "}}]}";
    return superroc::server::HandleOpenAiChat(Request(body), *backend);
  };
  {
    FakeBackend backend;
    const auto response = run(
        R"({"type":"object","properties":{"ratio":{"type":"number","minimum":1.0,"maximum":1e5,"multipleOf":0.10}}})",
        R"({"ratio":1.0,"limit":1e5,"step":0.10})", &backend);
    Expect(response.status == 200, "prompt number request is accepted");
    const auto& request = backend.last_request;
    Expect(
        request.tools.size() == 1 &&
            request.tools[0].parameters_json ==
                R"({"type":"object","properties":{"ratio":{"type":"number","minimum":1,"maximum":100000,"multipleOf":0.1}}})",
        "tool definition numbers render in the one spelling");
    Expect(
        request.tools.size() == 1 &&
            request.tools[0].definition_json ==
                R"({"type":"function","function":{"name":"set","parameters":{"type":"object","properties":{"ratio":{"type":"number","minimum":1,"maximum":100000,"multipleOf":0.1}}}}})",
        "tool definition text renders in the one spelling");
    Expect(
        request.messages.size() == 4 &&
            request.messages[1].tool_calls.size() == 1 &&
            request.messages[1].tool_calls[0].arguments.size() == 3 &&
            request.messages[1].tool_calls[0].arguments[0].value == "1" &&
            request.messages[1].tool_calls[0].arguments[1].value == "100000" &&
            request.messages[1].tool_calls[0].arguments[2].value == "0.1",
        "replayed argument numbers render in the one spelling");
  }
  {
    FakeBackend backend;
    const auto response = run(
        R"({"type":"object","properties":{"id":{"type":"integer","maximum":9007199254740993}}})",
        R"({"id":9007199254740993,"ids":[9007199254740993,7]})", &backend);
    Expect(response.status == 200, "large integer request is accepted");
    const auto& request = backend.last_request;
    Expect(
        request.tools.size() == 1 &&
            request.tools[0].parameters_json ==
                R"({"type":"object","properties":{"id":{"type":"integer","maximum":9007199254740993}}})",
        "tool definition keeps an integer a double cannot hold");
    Expect(request.messages.size() == 4 &&
               request.messages[1].tool_calls.size() == 1 &&
               request.messages[1].tool_calls[0].arguments.size() == 2 &&
               request.messages[1].tool_calls[0].arguments[0].value ==
                   "9007199254740993" &&
               request.messages[1].tool_calls[0].arguments[1].value ==
                   "[9007199254740993, 7]",
           "replayed arguments keep an integer a double cannot hold");
  }
}

void TestLing3NativeToolCallsParseWithoutGrammar() {
  // Ling3: Ling-3.0 writes GLM-style calls with zero-width spaces inside the
  // tags (<U+200B tool_call>NAME <arg_key>K</arg_key>
  // <arg_value>V</arg_value>). A backend with unconstrained native tools must
  // route them through ParseGeneration (constrained_tools cleared), for auto
  // and required, buffered and streamed, and parse both calls with schema-typed
  // values.
  const std::string zw = "\xE2\x80\x8B";
  const std::vector<std::string> ling_output = {
      "<" + zw + "tool_call>",
      "get_weather",
      "\n<arg_key>",
      "city",
      "</arg_key>\n<arg_value>",
      "Paris",
      "</arg_value>\n<arg_key>unit</arg_key>\n<arg_value>celsius</arg_value>\n",
      "</" + zw + "tool_call>",
      "\n<" + zw + "tool_call>search_web\n",
      "<arg_key>query</arg_key>\n<arg_value>solid-state "
      "batteries</arg_value>\n",
      "<arg_key>max_results</arg_key>\n<arg_value>3</arg_value>\n",
      "</" + zw + "tool_call>"};
  const auto body = [](const char* choice, bool stream) {
    auto request = superroc::json::parse(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Weather in Paris, and batteries?"}],
        "tools":[
          {"type":"function","function":{"name":"get_weather",
            "description":"Current weather for a city",
            "parameters":{"type":"object","properties":{
              "city":{"type":"string"},
              "unit":{"type":"string","enum":["celsius","fahrenheit"]}},
              "required":["city"]}}},
          {"type":"function","function":{"name":"search_web",
            "description":"Search the web",
            "parameters":{"type":"object","properties":{
              "query":{"type":"string"},"max_results":{"type":"integer"}},
              "required":["query"]}}}]
      })");
    request["tool_choice"] = choice;
    request["stream"] = stream;
    return request.dump();
  };
  const auto collect = [](const superroc::server::HttpResponse& response,
                          bool stream, std::string* finish,
                          std::string* content) {
    std::vector<superroc::json::Value> calls;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      const auto& choice = output.find("choices")->items()[0];
      *finish = choice.member_str("finish_reason");
      const auto& message = *choice.find("message");
      *content = message.member_str("content");
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
      return calls;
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
      const auto event = superroc::json::parse(payload);
      const auto* choices = event.find("choices");
      if (!choices || choices->empty())
        continue;
      const auto& choice = choices->items()[0];
      if (!choice.member_str("finish_reason").empty())
        *finish = choice.member_str("finish_reason");
      const auto* delta = choice.find("delta");
      if (!delta)
        continue;
      *content += delta->member_str("content");
      if (const auto* found = delta->find("tool_calls"))
        AppendToolDeltas(calls, *found, stream);
    }
    return calls;
  };
  for (const auto* choice : {"auto", "required"}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.native_tools = true;
      backend.pieces = ling_output;
      const auto response = superroc::server::HandleOpenAiChat(
          Request(body(choice, stream)), backend);
      Expect(response.status == 200, "Ling3 tool request is accepted");
      Expect(!backend.last_request.constrained_tools,
             "Ling3 tool calls are parsed without the grammar path");
      std::string finish;
      std::string content;
      const auto calls = collect(response, stream, &finish, &content);
      Expect(finish == "tool_calls", "Ling3 calls finish as tool_calls");
      Expect(content.find("tool_call") == std::string::npos &&
                 content.find("arg_key") == std::string::npos,
             "Ling3 call markup never leaks into content");
      Expect(calls.size() == 2, "both Ling3 calls are parsed");
      if (calls.size() != 2)
        continue;
      const auto& weather = *calls[0].find("function");
      const auto& search = *calls[1].find("function");
      const auto weather_args =
          superroc::json::parse(weather.member_str("arguments"));
      const auto search_args =
          superroc::json::parse(search.member_str("arguments"));
      Expect(weather.member_str("name") == "get_weather" &&
                 weather_args.member_str("city") == "Paris" &&
                 weather_args.member_str("unit") == "celsius",
             "GLM-style string arguments are preserved");
      Expect(search.member_str("name") == "search_web" &&
                 search_args.member_str("query") == "solid-state batteries" &&
                 search_args.find("max_results") &&
                 search_args.find("max_results")->is_number() &&
                 search_args.find("max_results")->as_double(0) == 3.0,
             "GLM-style integer arguments follow the declared type");
    }
  }
  // Without the hook the HTTP layer keeps the grammar path (the int default).
  {
    FakeBackend backend;
    backend.pieces = ling_output;
    (void)superroc::server::HandleOpenAiChat(Request(body("auto", false)),
                                             backend);
    Expect(backend.last_request.constrained_tools,
           "other backends keep constrained tool requests");
  }
  // Required still cannot return prose; auto may.
  for (const auto* choice : {"auto", "required"}) {
    FakeBackend backend;
    backend.native_tools = true;
    backend.pieces = {"Hello! How can I help you today?"};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(body(choice, false)), backend);
    if (std::string_view(choice) == "required") {
      Expect(response.status == 502 &&
                 response.body.find("tool_choice_unsatisfied") !=
                     std::string::npos,
             "Ling3 prose cannot satisfy a required tool choice");
    } else {
      std::string finish;
      std::string content;
      const auto calls = collect(response, false, &finish, &content);
      Expect(response.status == 200 && calls.empty() && finish == "stop" &&
                 content == "Hello! How can I help you today?",
             "Ling3 prose answers an auto tool choice");
    }
  }
}

void TestInklingBlockStreamServing() {
  // Inkling 2 (Super ROC): the <|message_model|> block stream (thinking ->
  // reasoning_content, text -> content, NAME<|content_invoke_tool_json|> ->
  // tool_calls) parses after generation with no grammar and no vocabulary, on
  // both transports. The three real greedy outputs below are the exact
  // "text" fields of the reference greedy-cli.jsonl (chars
  // 216/245/150); the cli-g1/2/3.out generations next to it agree
  // with them modulo the trailing newline plus the CLI's terminal noise, and
  // carry no block tags in either file because llama-cli strips special
  // tokens on display (the prompt echo keeps its tags, the generation does
  // not). The closed-block case re-attaches the stripped thinking framing to
  // the same bytes; that is the input both parsers agree on exactly.
  const std::string kRealG1 =
      "[Start thinking]\n\nThe user wants a Python function that returns the "
      "n-th Fibonacci number iteratively, with a docstring. Need answer likely "
      "just code. Need consider indexing convention. Common Fibonacci: "
      "F(0)=0, F(1\n";
  const std::string kRealG2 =
      "[Start thinking]\n\nThe user asks: \"Explain how a hash map handles "
      "collisions in three sentences.\" Need answer exactly three sentences "
      "likely. Need craft concise explanation. Need ensure three sentences. "
      "Content: hash map maps keys to buckets via\n";
  const std::string kRealG3 =
      "[Start thinking]\n\nThe user wants a brief calculation. Train leaves "
      "at 9:15, travels 210 km at 84 km/h. Time = distance/speed = 210/84 = "
      "2.5 hours = 2\n";
  const std::string kThinkOpen = "<|message_model|><|content_thinking|>";
  const std::string kTextOpen = "<|message_model|><|content_text|>";
  const std::string kEnd = "<|end_message|>";
  const std::string kTurn =
      "<|message_model|><|content_thinking|>Let me check both.<|end_message|>"
      "<|message_model|><|content_text|>On it.<|end_message|>"
      "<|message_model|>get_weather<|content_invoke_tool_json|>"
      "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\",\"units\":"
      "\"metric\","
      "\"days\":3}}<|end_message|>"
      "<|message_model|>search_web<|content_invoke_tool_json|>"
      "{\"name\":\"search_web\",\"args\":{\"query\":\"fjords\",\"max_results\":"
      "5}}"
      "<|end_message|>";
  // Chunk boundaries inside tags, the tool name, JSON and the end tag.
  const std::vector<std::string> kHostilePieces = {
      "<|message_mo",
      "del|><|content_th",
      "inking|>Let me check",
      " both.<|end_mes",
      "sage|><|message_model|><|content_text|>On",
      " it.<|end_message|><|message_model|>get_wea",
      "ther<|content_",
      "invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Os",
      "lo\",\"units\":\"metric\",\"days\":3}}<|end_me",
      "ssage|>",
      "<|message_model|>search_web<|content_invoke_tool_json|>{\"name\":",
      "\"search_web\",\"args\":{\"query\":\"fjords\",\"max_results\":5}}",
      "<|end_message|>"};
  const std::string kMalformedCall =
      "<|message_model|>get_weather<|content_invoke_tool_json|>"
      "{\"name\":\"get_weather\",\"args\":{\"city\":}}<|end_message|>";
  const auto tool_body = [](const char* choice, bool stream) {
    auto request = superroc::json::parse(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Weather in Oslo, and fjords?"}],
        "tools":[
          {"type":"function","function":{"name":"get_weather",
            "description":"Current weather for a city",
            "parameters":{"type":"object","properties":{
              "city":{"type":"string"},"units":{"type":"string"},
              "days":{"type":"integer"}},
              "required":["city"]}}},
          {"type":"function","function":{"name":"search_web",
            "description":"Search the web",
            "parameters":{"type":"object","properties":{
              "query":{"type":"string"},"max_results":{"type":"integer"}},
              "required":["query"]}}}]
      })");
    request["tool_choice"] = choice;
    request["stream"] = stream;
    return request.dump();
  };
  const auto plain_body = [](bool stream) {
    auto request = superroc::json::parse(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Say hi."}],
        "tool_choice":"auto"
      })");
    request["stream"] = stream;
    return request.dump();
  };
  struct Parsed {
    std::string finish;
    std::string content;
    std::string reasoning;
    std::vector<superroc::json::Value> calls;
  };
  const auto collect = [](const superroc::server::HttpResponse& response,
                          bool stream) {
    Parsed parsed;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      const auto& choice = output.find("choices")->items()[0];
      parsed.finish = choice.member_str("finish_reason");
      const auto& message = *choice.find("message");
      parsed.content = message.member_str("content");
      parsed.reasoning = message.member_str("reasoning_content");
      if (const auto* found = message.find("tool_calls"))
        parsed.calls.assign(found->items().begin(), found->items().end());
      return parsed;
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
      const auto event = superroc::json::parse(payload);
      const auto* choices = event.find("choices");
      if (!choices || choices->empty())
        continue;
      const auto& choice = choices->items()[0];
      if (!choice.member_str("finish_reason").empty())
        parsed.finish = choice.member_str("finish_reason");
      const auto* delta = choice.find("delta");
      if (!delta)
        continue;
      parsed.content += delta->member_str("content");
      parsed.reasoning += delta->member_str("reasoning_content");
      if (const auto* found = delta->find("tool_calls"))
        AppendToolDeltas(parsed.calls, *found, stream);
    }
    return parsed;
  };
  const auto check_calls = [](const Parsed& parsed) {
    Expect(parsed.finish == "tool_calls", "Inkling calls finish as tool_calls");
    Expect(parsed.calls.size() == 2, "both Inkling calls are parsed");
    if (parsed.calls.size() != 2)
      return;
    const auto& weather = *parsed.calls[0].find("function");
    const auto& search = *parsed.calls[1].find("function");
    const auto weather_args =
        superroc::json::parse(weather.member_str("arguments"));
    const auto search_args =
        superroc::json::parse(search.member_str("arguments"));
    Expect(weather.member_str("name") == "get_weather" &&
               weather_args.member_str("city") == "Oslo" &&
               weather_args.member_str("units") == "metric" &&
               weather_args.find("days") &&
               weather_args.find("days")->is_number() &&
               weather_args.find("days")->as_double(0) == 3.0,
           "Inkling string arguments stay strings, integers stay typed");
    Expect(search.member_str("name") == "search_web" &&
               search_args.member_str("query") == "fjords" &&
               search_args.find("max_results") &&
               search_args.find("max_results")->is_number() &&
               search_args.find("max_results")->as_double(0) == 5.0,
           "the second Inkling call keeps its name and typed arguments");
    const std::string id0 = parsed.calls[0].member_str("id");
    const std::string id1 = parsed.calls[1].member_str("id");
    Expect(
        id0.rfind("call_", 0) == 0 && id1.rfind("call_", 0) == 0 && id0 != id1,
        "Inkling call ids look like the other families and differ");
  };
  // The tag-stripped real outputs fail close to content: no blocks for either
  // parser to split, so no reasoning and no calls on either transport.
  for (const std::string* real : {&kRealG1, &kRealG2, &kRealG3}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces = {*real};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(plain_body(stream)), backend);
      Expect(response.status == 200, "Inkling real output is accepted");
      Expect(!backend.last_request.constrained_tools,
             "Inkling blocks parse without the grammar path");
      const auto parsed = collect(response, stream);
      Expect(parsed.finish == "stop" && parsed.calls.empty() &&
                 parsed.reasoning.empty() && parsed.content == *real,
             "tag-stripped real output fail-closes to content, no calls");
    }
  }
  // The same bytes inside the stripped thinking framing split exactly like
  // llama.cpp's grammar: reasoning takes the block, content stays empty.
  for (const std::string* real : {&kRealG1, &kRealG2, &kRealG3}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces = {kThinkOpen + *real + kEnd};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(plain_body(stream)), backend);
      Expect(response.status == 200, "Inkling thinking block is accepted");
      const auto parsed = collect(response, stream);
      Expect(parsed.finish == "stop" && parsed.calls.empty() &&
                 parsed.content.empty() && parsed.reasoning == *real,
             "closed thinking block parses to reasoning_content");
    }
  }
  // A synthetic multi-block turn with two tool calls, buffered and streamed
  // (the streamed run splits every tag, name and JSON body across pieces).
  for (const auto* choice : {"auto", "required"}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces =
          stream ? kHostilePieces : std::vector<std::string>{kTurn};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(tool_body(choice, stream)), backend);
      Expect(response.status == 200, "Inkling tool turn is accepted");
      Expect(!backend.last_request.constrained_tools,
             "Inkling tool calls parse without the grammar path");
      const auto parsed = collect(response, stream);
      Expect(parsed.reasoning == "Let me check both." &&
                 parsed.content == "On it." &&
                 parsed.content.find("<|") == std::string::npos &&
                 parsed.reasoning.find("<|") == std::string::npos,
             "Inkling framing never leaks; chunk splits change nothing");
      check_calls(parsed);
    }
  }
  // Malformed JSON args fail the way the other families report it: a required
  // call cannot be satisfied (502), an auto call keeps the markup as content.
  {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces = {kMalformedCall};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("required", false)), backend);
    Expect(
        response.status == 502 &&
            response.body.find("tool_choice_unsatisfied") != std::string::npos,
        "Inkling malformed args cannot satisfy a required tool choice");
  }
  {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces = {kMalformedCall};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("auto", false)), backend);
    Expect(response.status == 200, "Inkling auto survives malformed args");
    const auto parsed = collect(response, false);
    Expect(parsed.calls.empty() && parsed.finish == "stop" &&
               parsed.content.find("<|content_invoke_tool_json|>") !=
                   std::string::npos,
           "Inkling malformed args fail close to content, never a call");
  }
  // Length cutoff inside a tool-call JSON (the exact bytes of a recorded
  // request: content plus reasoning_content): the
  // generation ends mid-JSON with no <|end_message|>. The truncated tool
  // block is dropped whole — no call (the JSON is incomplete) and no framing
  // in content — on both transports, including splits inside the tail.
  const std::string kLengthCutReasoning =
      "The user asks: What is the weather in Oslo? Need use get_weather tool. "
      "Need call get_weather with city Oslo. Then answer based on result. "
      "Let's call.";
  const std::string kLengthCutRaw =
      kThinkOpen + kLengthCutReasoning + kEnd +
      "<|message_model|>get_weather<|content_invoke_tool_json|>"
      "{\"name\":\"get_weather\",\"args\":{\"city\":\"";
  const std::vector<std::string> kLengthCutPieces = {
      "<|message_model|><|content_thinking|>The user asks: What is the "
      "weather in Oslo? Need use get_wea",
      "ther tool. Need call get_weather with city Oslo. Then answer based on "
      "result. Let's call.<|end_message|><|message_model|>get_wea",
      "ther<|content_invoke_tool_js", "on|>{\"name\":\"get_weather\",",
      "\"args\":{\"city\":\""};
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces =
        stream ? kLengthCutPieces : std::vector<std::string>{kLengthCutRaw};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("auto", stream)), backend);
    Expect(response.status == 200, "Inkling length-cut tool turn is accepted");
    const auto parsed = collect(response, stream);
    Expect(parsed.calls.empty() && parsed.content.empty() &&
               parsed.content.find("<|") == std::string::npos &&
               parsed.reasoning == kLengthCutReasoning,
           "length-cut tool block drops whole: no call, no framing leak");
  }
  // The same truncation cannot satisfy a required tool choice either.
  {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces = {kLengthCutRaw};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("required", false)), backend);
    Expect(
        response.status == 502 &&
            response.body.find("tool_choice_unsatisfied") != std::string::npos,
        "Inkling length-cut args cannot satisfy a required tool choice");
  }
  // Trailing partial tags are cut-off framing on both transports: after a
  // closed block, and inside a thinking block cut mid-END.
  for (const std::string raw :
       {kThinkOpen + std::string("Hi") + kEnd + "<|end_mes",
        kThinkOpen + std::string("Hi<|end_mes")}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces = {raw};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(plain_body(stream)), backend);
      Expect(response.status == 200, "Inkling partial-tag tail is accepted");
      const auto parsed = collect(response, stream);
      Expect(parsed.calls.empty() && parsed.content.empty() &&
                 parsed.content.find("<|") == std::string::npos &&
                 parsed.reasoning == "Hi",
             "trailing partial tag drops, prose stands");
    }
  }
  // A length cut that lands on a bare block header (the thinking block is
  // closed and the next block has only its header) is cut-off framing too:
  // nothing lands in content, on both transports.
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces = stream
                         ? std::vector<std::string>{kThinkOpen + "Hi" + kEnd,
                                                    "<|message_model|>"}
                         : std::vector<std::string>{kThinkOpen + "Hi" + kEnd +
                                                    "<|message_model|>"};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(plain_body(stream)), backend);
    Expect(response.status == 200, "Inkling bare-header tail is accepted");
    const auto parsed = collect(response, stream);
    Expect(parsed.calls.empty() && parsed.content.empty() &&
               parsed.reasoning == "Hi",
           "a bare block header at a length cut drops, prose stands");
  }
  // The same cut inside a tool block's name, before its payload tag: no call
  // and nothing in content.
  for (const std::string tail :
       {std::string("<|message_model|>get_wea"),
        std::string("<|message_model|>get_weather"),
        std::string("<|message_model|>get_weather<|content_invoke_tool_js")}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces =
          stream ? std::vector<std::string>{kThinkOpen + "Hi" + kEnd, tail}
                 : std::vector<std::string>{kThinkOpen + "Hi" + kEnd + tail};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(tool_body("auto", stream)), backend);
      Expect(response.status == 200, "Inkling tool-name tail is accepted");
      const auto parsed = collect(response, stream);
      Expect(parsed.calls.empty() && parsed.content.empty() &&
                 parsed.reasoning == "Hi",
             "a length cut inside a tool block's name drops whole");
    }
  }
  // The payload names the call. A header that carries another verb than the
  // payload's "name" still calls the tool the payload names, on both
  // transports; a payload naming an undeclared tool is a call with auto,
  // whatever the header says.
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.inkling = true;
    const std::string block =
        "<|message_model|>lookup<|content_invoke_tool_json|>"
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}"
        "<|end_message|>";
    backend.pieces =
        stream ? std::vector<std::string>{block.substr(0, 30), block.substr(30)}
               : std::vector<std::string>{block};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("auto", stream)), backend);
    Expect(response.status == 200, "Inkling renamed-header call is accepted");
    const auto parsed = collect(response, stream);
    Expect(parsed.finish == "tool_calls" && parsed.calls.size() == 1 &&
               parsed.content.empty(),
           "a header with another verb still yields the payload's call");
    if (parsed.calls.size() == 1) {
      const auto& function = *parsed.calls[0].find("function");
      Expect(function.member_str("name") == "get_weather" &&
                 superroc::json::parse(function.member_str("arguments"))
                         .member_str("city") == "Oslo",
             "the call is named by its payload, with its arguments");
    }
  }
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces = {
        "<|message_model|>get_weather"
        "<|content_invoke_tool_json|>"
        "{\"name\":\"lookup\",\"args\":{\"city\":\"Oslo\"}}"
        "<|end_message|>"};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("auto", stream)), backend);
    const auto parsed = collect(response, stream);
    Expect(parsed.finish == "tool_calls" && parsed.calls.size() == 1 &&
               parsed.content.empty(),
           "a payload naming an undeclared tool is a call with auto");
    if (parsed.calls.size() == 1) {
      const auto& function = *parsed.calls[0].find("function");
      Expect(function.member_str("name") == "lookup" &&
                 superroc::json::parse(function.member_str("arguments"))
                         .member_str("city") == "Oslo",
             "an undeclared call keeps its name and arguments");
    }
  }
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces = {
        "<|message_model|>get_weather"
        "<|content_invoke_tool_json|>"
        "{\"name\":\"lookup\",\"args\":{\"city\":\"Oslo\"}}"
        "<|end_message|>"};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("required", stream)), backend);
    if (!stream) {
      Expect(response.status == 502 &&
                 response.body.find("tool_choice_unsatisfied") !=
                     std::string::npos,
             "an undeclared call cannot satisfy a required choice");
    } else {
      const auto parsed = collect(response, stream);
      Expect(parsed.calls.empty(), "required keeps only declared names");
    }
  }
  // A cut-off block of an unknown kind that is not a tool name still
  // fail-closes to content, as a closed one does.
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.inkling = true;
    backend.pieces = {kThinkOpen + "Hi" + kEnd + "<|message_model|>Sure, it"};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(tool_body("auto", stream)), backend);
    const auto parsed = collect(response, stream);
    Expect(parsed.calls.empty() &&
               parsed.content == "<|message_model|>Sure, it" &&
               parsed.reasoning == "Hi",
           "a cut-off block of unknown kind still fail-closes to content");
  }
  // A cut tool name with whitespace around it, or a whitespace-only header,
  // is trimmed the way a complete tool block's name is: no call and nothing
  // in content.
  for (const std::string tail : {std::string("<|message_model|>\nget_wea"),
                                 std::string("<|message_model|>get_weather "),
                                 std::string("<|message_model|>\n")}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces =
          stream ? std::vector<std::string>{kThinkOpen + "Hi" + kEnd, tail}
                 : std::vector<std::string>{kThinkOpen + "Hi" + kEnd + tail};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(tool_body("auto", stream)), backend);
      Expect(response.status == 200,
             "Inkling spaced tool-name tail is accepted");
      const auto parsed = collect(response, stream);
      Expect(parsed.calls.empty() && parsed.content.empty() &&
                 parsed.reasoning == "Hi",
             "a cut tool name is trimmed before the name check");
    }
  }
  // After a valid tool block, a thinking or text block ends the turn and
  // everything from its header on is dropped. Prose before that header is
  // content once, and the call stands, on both transports.
  const std::string kOneCall =
      "<|message_model|>get_weather<|content_invoke_tool_json|>"
      "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}"
      "<|end_message|>";
  struct AfterTool {
    std::string tail;
    std::string content;
  };
  for (const AfterTool& after_tool :
       {AfterTool{kThinkOpen + "x" + kEnd + "<|message_model|>Sure", ""},
        AfterTool{kThinkOpen + "x" + kEnd + "tail prose", ""},
        AfterTool{"Q" + kTextOpen + "T\xC3\xABxt", "Q"},
        AfterTool{"Q" + kTextOpen + "Text" + kEnd + "more", "Q"}}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces =
          stream ? std::vector<std::string>{kOneCall, after_tool.tail}
                 : std::vector<std::string>{kOneCall + after_tool.tail};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(tool_body("auto", stream)), backend);
      Expect(response.status == 200, "Inkling post-tool tail is accepted");
      const auto parsed = collect(response, stream);
      Expect(parsed.finish == "tool_calls" && parsed.calls.size() == 1 &&
                 parsed.content == after_tool.content &&
                 parsed.reasoning.empty(),
             "a block after a tool call ends the turn on both transports");
    }
  }
  // Prose outside blocks is content even when it starts with '<'.
  for (const std::string raw :
       {std::string("<i>x</i>"),
        kTextOpen + std::string("hi") + kEnd + "<b>bold</b>"}) {
    const std::string want = raw == "<i>x</i>" ? raw : "hi<b>bold</b>";
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.inkling = true;
      backend.pieces = {raw};
      const auto response = superroc::server::HandleOpenAiChat(
          Request(plain_body(stream)), backend);
      Expect(response.status == 200, "Inkling '<'-led prose is accepted");
      const auto parsed = collect(response, stream);
      Expect(parsed.calls.empty() && parsed.content == want &&
                 parsed.reasoning.empty(),
             "'<'-led prose outside blocks is content on both transports");
    }
  }
  // The buffered parse and the streaming filter report the same reply for the
  // same generated text, whatever the chunking: content, reasoning and calls
  // (name and arguments) are equal for pieces of 1, 2, 3 and 7 bytes, on a
  // reply that ended by itself and on one the token limit cut.
  const std::vector<std::string> kGenerations = {
      kTurn,
      kTurn + "Q" + kTextOpen + "Text" + kEnd,
      kOneCall + "Q" + kTextOpen + "T\xC3\xABxt",
      kOneCall + kThinkOpen + "x" + kEnd + "tail prose",
      kOneCall + "between" + kOneCall,
      kThinkOpen + "Hi" + kEnd + "<i>x</i>",
      kTextOpen + "hi" + kEnd + "<b>bold</b> and more",
      kThinkOpen + "Hi" + kEnd + "<|message_model|>\nget_wea",
      kThinkOpen + "Hi" + kEnd + "<|message_model|>get_weather ",
      kThinkOpen + "Hi" + kEnd + "<|message_model|>\n",
      kThinkOpen + "Hi" + kEnd + "<|message_model|><|content_te",
      kTextOpen + "cut in the m\xC3\xAB",
      kMalformedCall + "after",
      "<|message_model|>note<|end_message|>plain prose",
      "prose first " + kTextOpen + "Sure" + kEnd,
      kTextOpen + "unterminated" + kTextOpen + "second" + kEnd};
  for (const std::string& generated : kGenerations) {
    for (const bool tools : {true, false}) {
      for (const auto finish :
           {superroc::server::TextGenerationBackend::FinishReason::kStop,
            superroc::server::TextGenerationBackend::FinishReason::kLength}) {
        const auto run = [&](std::size_t chunk) {
          FakeBackend backend;
          backend.inkling = true;
          backend.finish_reason = finish;
          if (chunk == 0) {
            backend.pieces = {generated};
          } else {
            for (std::size_t at = 0; at < generated.size(); at += chunk)
              backend.pieces.push_back(generated.substr(at, chunk));
          }
          const bool stream = chunk != 0;
          const auto response = superroc::server::HandleOpenAiChat(
              Request(tools ? tool_body("auto", stream) : plain_body(stream)),
              backend);
          Expect(response.status == 200, "Inkling chunked reply is accepted");
          return collect(response, stream);
        };
        const auto calls_of = [](const Parsed& parsed) {
          std::vector<std::pair<std::string, std::string>> calls;
          for (const auto& call : parsed.calls) {
            const auto& function = *call.find("function");
            calls.emplace_back(function.member_str("name"),
                               function.member_str("arguments"));
          }
          return calls;
        };
        const auto buffered = run(0);
        for (const std::size_t chunk : {1U, 2U, 3U, 7U}) {
          const auto streamed = run(chunk);
          if (streamed.content != buffered.content ||
              streamed.reasoning != buffered.reasoning ||
              calls_of(streamed) != calls_of(buffered))
            std::cerr << "generated=" << generated << " tools=" << tools
                      << " chunk=" << chunk << "\n buffered content=["
                      << buffered.content << "] reasoning=["
                      << buffered.reasoning
                      << "] calls=" << buffered.calls.size()
                      << "\n streamed content=[" << streamed.content
                      << "] reasoning=[" << streamed.reasoning
                      << "] calls=" << streamed.calls.size() << "\n";
          Expect(streamed.content == buffered.content &&
                     streamed.reasoning == buffered.reasoning &&
                     calls_of(streamed) == calls_of(buffered),
                 "buffered and chunked streamed Inkling replies agree");
        }
      }
    }
  }
  // A call is sent while the model writes it: its name once the arguments are
  // open, then their text piece by piece. A client that shows or runs a long
  // file otherwise sees nothing until the last byte.
  const std::string kFile =
      "<|message_model|>get_weather<|content_invoke_tool_json|>"
      "{\"name\": \"get_weather\", \"args\": {\"days\": 3, \"city\": \"" +
      std::string(200, 'x') + "\\n\\u00eb<|end_message|>\\\"q\"}}" + kEnd;
  for (const bool offered : {true, false}) {
    std::string text = kFile;
    if (!offered)
      text.replace(text.find("\"get_weather\""), 13, "\"get_weather2\"");
    std::list<FakeBackend> backends;  // A streamed body reads its backend.
    const auto serve = [&](std::size_t chunk) {
      FakeBackend& backend = backends.emplace_back();
      backend.inkling = true;
      for (std::size_t at = 0; at < text.size(); at += chunk)
        backend.pieces.push_back(text.substr(at, chunk));
      return superroc::server::HandleOpenAiChat(
          Request(tool_body("auto", chunk < text.size())), backend);
    };
    std::string sent;
    serve(5).streaming_body([&](std::string_view part) {
      sent += part;
      return true;
    });
    std::size_t pieces = 0;
    for (std::size_t at = 0;
         (at = sent.find("\"tool_calls\":[", at)) != std::string::npos; ++at)
      ++pieces;
    // A tool that was not offered may be damaged text, so it waits.
    Expect(offered ? pieces > 20 : pieces == 1,
           "an offered Inkling call arrives piece by piece");
    const auto whole = collect(serve(text.size()), false);
    const auto joined = collect(serve(5), true);
    Expect(whole.calls.size() == 1 && joined.calls.size() == 1 &&
               joined.calls[0].find("function")->member_str("arguments") ==
                   whole.calls[0].find("function")->member_str("arguments"),
           "the pieces of an Inkling call join to the whole call");
  }
}

void TestGlmCallRenamesTheOneUnknownKeyToTheMissingRequiredField() {
  // Flint writes "command" for a shell tool whose
  // schema asks for "cmd". One unknown key + one missing required field = that
  // field; anything less certain stays as the model wrote it.
  const auto body = [](bool stream) {
    auto request = superroc::json::parse(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Run the test."}],
        "tools":[{"type":"function","function":{"name":"shell",
          "description":"Run a bash command",
          "parameters":{"type":"object","properties":{
            "cmd":{"type":"string"},"timeout":{"type":"integer"}},
            "required":["cmd"]}}}],
        "tool_choice":"auto"
      })");
    request["stream"] = stream;
    return request.dump();
  };
  const auto args_of = [](const superroc::server::HttpResponse& response,
                          bool stream) {
    std::string arguments;
    std::string text = response.body;
    if (stream) {
      text.clear();
      response.streaming_body([&](std::string_view part) {
        text += part;
        return true;
      });
    }
    for (std::size_t at = 0;
         (at = text.find("\"arguments\":\"", at)) != std::string::npos;) {
      at += 13;
      std::size_t end = at;
      while (end < text.size() && !(text[end] == '"' && text[end - 1] != '\\'))
        ++end;
      arguments += text.substr(at, end - at);
      at = end;
    }
    return arguments;
  };
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.native_tools = true;
    backend.pieces = {"<tool_call>shell<arg_key>command</arg_key><arg_value>",
                      "cd /work && python -c \"print(1)\"",
                      "</arg_value></tool_call>"};
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body(stream)), backend);
    const auto args = args_of(response, stream);
    Expect(response.status == 200 &&
               args.find("\\\"cmd\\\":\\\"cd /work && python -c") !=
                   std::string::npos &&
               args.find("command") == std::string::npos,
           "the one unknown key becomes the missing required field");
  }
  // Two unknown keys: ambiguous, left alone.
  {
    FakeBackend backend;
    backend.native_tools = true;
    backend.pieces = {
        "<tool_call>shell<arg_key>command</arg_key><arg_value>ls"
        "</arg_value><arg_key>dir</arg_key><arg_value>/work"
        "</arg_value></tool_call>"};
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body(false)), backend);
    const auto args = args_of(response, false);
    Expect(args.find("\\\"cmd\\\"") == std::string::npos &&
               args.find("\\\"command\\\"") != std::string::npos,
           "two unknown keys are not guessed");
  }
  // The required field is present: an extra unknown key is not renamed.
  {
    FakeBackend backend;
    backend.native_tools = true;
    backend.pieces = {
        "<tool_call>shell<arg_key>cmd</arg_key><arg_value>ls"
        "</arg_value><arg_key>note</arg_key><arg_value>x"
        "</arg_value></tool_call>"};
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body(false)), backend);
    const auto args = args_of(response, false);
    Expect(args.find("\\\"note\\\"") != std::string::npos &&
               args.find("\\\"cmd\\\":\\\"ls") != std::string::npos,
           "a present required field keeps every other key as written");
  }
}

void TestToolParameterCompatibility() {
  using superroc::json::Value;
  const std::pair<const char*, const char*> cases[] = {
      {R"({"name":"f"})", "{}"},
      {R"({"name":"f","parameters":null})", "{}"},
      {R"({"name":"f","parameters":{}})", "{}"},
      {R"({"name":"f","parametersJsonSchema":null})", "{}"},
      {R"({"name":"f","parametersJsonSchema":{"type":"object"}})",
       R"({"type":"object"})"},
      {R"({"name":"f","parameters":null,"parametersJsonSchema":{"type":"object"}})",
       R"({"type":"object"})"},
      {R"({"name":"f","parameters":{},"parametersJsonSchema":"ignored"})",
       "{}"},
  };
  for (bool flat : {false, true}) {
    for (bool stream : {false, true}) {
      for (const auto& [function_json, expected_parameters] : cases) {
        FakeBackend backend;
        backend.pieces = {
            "<tool_call>\n<function=f>\n</function>\n</tool_call>"};
        auto body = superroc::json::parse(R"({
          "model":"test-model","messages":[{"role":"user","content":"call f"}],
          "tool_choice":"required","tools":[]
        })");
        auto definition = Value::object();
        definition["type"] = "function";
        auto function = superroc::json::parse(function_json);
        if (flat) {
          for (const auto& [key, value] : function.members())
            definition.append_member(key, value);
        } else {
          definition["function"] = function;
        }
        body["tools"].push_back(std::move(definition));
        body["stream"] = stream;
        const auto response =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "Compatible tool schema is accepted");
        std::string output = response.body;
        if (stream) {
          Expect(static_cast<bool>(response.streaming_body),
                 "Compatible tool request supports streaming");
          response.streaming_body([&](std::string_view chunk) {
            output += chunk;
            return true;
          });
        }
        Expect(output.find(R"("name":"f")") != std::string::npos &&
                   output.find(R"("finish_reason":"tool_calls")") !=
                       std::string::npos,
               "No-argument function returns a structured tool call");
        Expect(backend.last_request.tools.size() == 1,
               "Normalized tool reaches the backend");
        const auto& tool = backend.last_request.tools.front();
        Expect(tool.parameters_json == expected_parameters,
               "Missing/null schemas normalize and parameters take precedence");
        auto expected_function = Value::object();
        expected_function["name"] = "f";
        expected_function["parameters"] =
            superroc::json::parse(expected_parameters);
        auto expected_definition = Value::object();
        expected_definition["type"] = "function";
        expected_definition["function"] = expected_function;
        Expect(tool.definition_json == expected_definition.dump(),
               "Templates receive the normalized nested definition");
      }
    }
  }
}

void TestInvalidToolsFailBeforeGeneration() {
  const char* invalid[] = {
      "null",
      "42",
      R"({"function":{"name":"f"}})",
      R"({"type":42,"function":{"name":"f"}})",
      R"({"type":"custom","custom":{"name":"shell"}})",
      R"({"type":"function","function":null,"name":"f"})",
      R"({"type":"function","function":[],"name":"f"})",
      R"({"type":"function","function":{}})",
      R"({"type":"function","name":""})",
      R"({"type":"function","name":42})",
      R"({"type":"function","name":"f","parameters":"bad"})",
      R"({"type":"function","name":"f","parameters":[]})",
      R"({"type":"function","name":"f","parameters":false})",
      R"({"type":"function","name":"f","parametersJsonSchema":[]})",
  };
  for (bool stream : {false, true}) {
    for (bool valid_first : {false, true}) {
      for (const char* entry : invalid) {
        FakeBackend backend;
        auto body = superroc::json::parse(R"({
          "model":"test-model","messages":[{"role":"user","content":"use tools"}],
          "tools":[]
        })");
        if (valid_first)
          body["tools"].push_back(superroc::json::parse(
              R"({"type":"function","function":{"name":"valid","parameters":{}}})"));
        body["tools"].push_back(superroc::json::parse(entry));
        body["stream"] = stream;
        const auto response =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 400 &&
                   response.body.find("invalid_tools") != std::string::npos &&
                   !response.streaming_body && backend.chat_calls == 0,
               "Invalid tools fail before generation, including mixed lists");
      }
    }
  }
}

// Agent clients with large tool sets send more than 128 functions. There is no
// fixed cap on the count; duplicate names are still refused.
void TestManyFunctionToolsAreAccepted() {
  auto body = superroc::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"use tools"}],
    "tools":[]
  })");
  for (int i = 0; i < 200; ++i)
    body["tools"].push_back(superroc::json::parse(
        R"({"type":"function","function":{"name":"tool_)" + std::to_string(i) +
        R"(","parameters":{"type":"object"}}})"));
  FakeBackend backend;
  const auto accepted =
      superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(accepted.status == 200 && backend.chat_calls == 1,
         "A request with 200 distinct function tools is accepted");
  body["tools"].push_back(superroc::json::parse(
      R"({"type":"function","function":{"name":"tool_7","parameters":{}}})"));
  FakeBackend duplicate_backend;
  const auto duplicate = superroc::server::HandleOpenAiChat(
      Request(body.dump()), duplicate_backend);
  Expect(duplicate.status == 400 &&
             duplicate.body.find("function names must be unique") !=
                 std::string::npos &&
             duplicate_backend.chat_calls == 0,
         "A duplicated function name among 201 tools is refused");
}

void TestResponsesToolStrictness() {
  // llama.cpp retains the parameter schema for omitted/null strictness. Pi
  // omits strict, so optional arguments must remain optional on that path too.
  for (const bool namespaced : {false, true}) {
    for (const std::string strict : {"omitted", "null", "false", "true"}) {
      auto tool = superroc::json::parse(R"({
        "type":"function","name":"todo","parameters":{"type":"object",
          "properties":{"action":{"type":"string"},"status":{"type":"string"},
            "id":{"type":"integer"}},"required":["action"],
          "additionalProperties":false}})");
      if (strict != "omitted")
        tool["strict"] = superroc::json::parse(strict);
      if (strict == "true")
        tool["parameters"]["required"] =
            superroc::json::parse(R"(["action","status","id"])");
      auto body = superroc::json::parse(R"({"tools":[]})");
      if (namespaced) {
        auto group = superroc::json::parse(
            R"({"type":"namespace","name":"tasks","tools":[]})");
        group["tools"].push_back(tool);
        body["tools"].push_back(std::move(group));
      } else {
        body["tools"].push_back(tool);
      }
      superroc::server::ChatRequest chat;
      Expect(
          !superroc::server::ParseOpenAiResponseControls(body, &chat) &&
              chat.tools.size() == 1 && chat.constrained_tools,
          "Responses accepts each tool strictness without disabling grammar");
      auto expected = superroc::json::Value::object();
      for (const auto& [key, value] : tool.members())
        if (key != "type")
          expected.append_member(key, value);
      const auto definition =
          superroc::json::parse(chat.tools.front().definition_json);
      Expect(definition.find("function")->dump() == expected.dump() &&
                 chat.tools.front().parameters_json ==
                     expected.find("parameters")->dump(),
             "Responses preserves the supplied schema for every strictness");
    }
  }
  superroc::server::ChatRequest invalid;
  Expect(
      superroc::server::ParseOpenAiResponseControls(
          superroc::json::parse(R"({"tools":[{"type":"function","name":"todo",
               "strict":true,"parameters":{"type":"object","properties":{
                 "id":{"type":"integer"}},"required":[],
               "additionalProperties":false}}]})"),
          &invalid)
          .has_value(),
      "Explicit strict true still rejects optional fields");
}

void TestResponsesClientCompatTolerances() {
  // Hosted tool types (Responses-only) are skipped, not rejected. Namespaces
  // group client-executed functions and flatten to the function list, while a
  // malformed function still fails the controls.
  {
    auto body = superroc::json::parse(R"({
      "tools":[
        {"type":"function","name":"exec","parameters":{"type":"object",
          "properties":{"cmd":{"type":"string"}},"required":["cmd"]}},
        {"type":"web_search","external_web_access":false},
        {"type":"namespace","name":"agents","tools":[{"type":"function",
          "name":"spawn"}]},
        {"type":"code_interpreter"}]})");
    superroc::server::ChatRequest chat;
    Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
           "Responses skips hosted tool types without failing");
    Expect(chat.tools.size() == 2 && chat.tools[0].name == "exec" &&
               chat.tools[1].name == "spawn",
           "Function tools survive, including those nested in namespaces");
  }
  {
    // A namespace is a client-side grouping, not a hosted tool: its functions
    // must reach the model with their schema and strictness intact.
    superroc::server::ChatRequest chat;
    Expect(
        !superroc::server::ParseOpenAiResponseControls(
            superroc::json::parse(R"({"tools":[{"type":"namespace","name":"crm",
                 "description":"Local customer tools","tools":[{"type":"function",
                 "name":"lookup","parameters":{"type":"object","properties":{},
                 "required":[],"additionalProperties":false},"strict":true}]}]})"),
            &chat) &&
            chat.tools.size() == 1 && chat.tools[0].name == "lookup" &&
            chat.tools[0].definition_json.find("\"strict\":true") !=
                std::string::npos,
        "Namespace function tools are flattened with their definitions");
    // Rejected parses leave the request untouched, so every case parses into
    // fresh state instead of inheriting tools from a previous parse.
    superroc::server::ChatRequest ambiguous;
    Expect(superroc::server::ParseOpenAiResponseControls(
               superroc::json::parse(R"({"tools":[
                 {"type":"function","name":"lookup"},
                 {"type":"namespace","name":"crm","tools":[{"type":"function",
                  "name":"lookup"}]}]})"),
               &ambiguous)
               .has_value(),
           "Namespace routing is rejected when function names are ambiguous");
    superroc::server::ChatRequest malformed;
    Expect(superroc::server::ParseOpenAiResponseControls(
               superroc::json::parse(R"({"tools":[{"type":"namespace",
                 "name":"crm"}]})"),
               &malformed)
               .has_value(),
           "A namespace without a tools array is rejected");
  }
  {
    // There is no cap on the number of functions: 128 functions flattened
    // from a namespace plus one outside it are accepted in either order.
    std::string nested = R"({"type":"namespace","name":"crm","tools":[)";
    for (int i = 0; i < 128; ++i) {
      if (i != 0)
        nested += ",";
      nested += R"({"type":"function","name":"f)" + std::to_string(i) + "\"}";
    }
    nested += "]}";
    const std::string outside = R"({"type":"function","name":"outside"})";
    superroc::server::ChatRequest accepted;
    Expect(!superroc::server::ParseOpenAiResponseControls(
               superroc::json::parse(R"({"tools":[)" + nested + "]}"),
               &accepted) &&
               accepted.tools.size() == 128,
           "Exactly 128 functions flattened from a namespace are accepted");
    for (const bool outside_first : {false, true}) {
      const auto body = outside_first
                            ? R"({"tools":[)" + outside + "," + nested + "]}"
                            : R"({"tools":[)" + nested + "," + outside + "]}";
      superroc::server::ChatRequest overflow;
      Expect(!superroc::server::ParseOpenAiResponseControls(
                  superroc::json::parse(body), &overflow)
                     .has_value() &&
                 overflow.tools.size() == 129,
             "Both orderings accept a 129th flattened function");
      // The name set spans the namespace, so a name repeated across its
      // boundary is still refused in either order.
      const std::string repeated = R"({"type":"function","name":"f5"})";
      const auto clash = outside_first
                             ? R"({"tools":[)" + repeated + "," + nested + "]}"
                             : R"({"tools":[)" + nested + "," + repeated + "]}";
      superroc::server::ChatRequest duplicate;
      const auto refused = superroc::server::ParseOpenAiResponseControls(
          superroc::json::parse(clash), &duplicate);
      Expect(refused.has_value() &&
                 refused->body.find("function names must be unique") !=
                     std::string::npos,
             "A name repeated across a namespace boundary is refused");
    }
  }
  {
    superroc::server::ChatRequest chat;
    Expect(
        superroc::server::ParseOpenAiResponseControls(
            superroc::json::parse(
                R"({"tools":[{"type":"function","function":null,"name":"f"}]})"),
            &chat)
            .has_value(),
        "Responses still rejects a malformed function tool");
  }

  // reasoning.summary is accepted and ignored; effort still applies; a
  // genuinely unknown reasoning member still fails.
  {
    superroc::server::ChatRequest chat;
    Expect(!superroc::server::ParseOpenAiResponseControls(
               superroc::json::parse(
                   R"({"reasoning":{"effort":"low","summary":"auto"}})"),
               &chat) &&
               chat.reasoning.enabled == true &&
               chat.reasoning.effort == superroc::ReasoningEffort::kLow,
           "reasoning.summary is accepted while effort still applies");
    Expect(superroc::server::ParseOpenAiResponseControls(
               superroc::json::parse(
                   R"({"reasoning":{"effort":"low","bogus":1}})"),
               &chat)
               .has_value(),
           "Unknown reasoning members are still rejected");
  }

  // text.verbosity is accepted and leaves the response format unset;
  // text.format still applies beside it; an unknown text member still fails.
  {
    superroc::server::ChatRequest chat;
    Expect(
        !superroc::server::ParseOpenAiResponseControls(
            superroc::json::parse(R"({"text":{"verbosity":"low"}})"), &chat) &&
            !chat.response_format,
        "text.verbosity is accepted without forcing a response format");
    superroc::server::ChatRequest formatted;
    Expect(
        !superroc::server::ParseOpenAiResponseControls(
            superroc::json::parse(R"({"text":{"format":{"type":"json_object"},
                 "verbosity":"low"}})"),
            &formatted) &&
            formatted.response_format,
        "text.format still applies alongside verbosity");
    superroc::server::ChatRequest rejected;
    Expect(superroc::server::ParseOpenAiResponseControls(
               superroc::json::parse(R"({"text":{"bogus":1}})"), &rejected)
               .has_value(),
           "Unknown text members are still rejected");
  }

  // Codex routes calls by namespace and name: a flattened function call must
  // carry its namespace, while a top-level function call carries none.
  for (const bool stream : {false, true}) {
    auto body = superroc::json::parse(R"({"input":"go","tools":[
      {"type":"function","name":"exec","strict":false,
       "parameters":{"type":"object","properties":{}}},
      {"type":"namespace","name":"multi_agent_v1","tools":[
        {"type":"function","name":"close_agent","strict":false,
         "parameters":{"type":"object","properties":{}}}]}]})");
    body["stream"] = stream;
    superroc::server::ChatRequest chat;
    Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts a namespace beside a function");
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"close_agent\",\"arguments\":{}}</tool_call>"
        "<tool_call>{\"name\":\"exec\",\"arguments\":{}}</tool_call>"};
    auto response = superroc::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 256, {}, stream);
    Expect(response.status == 200, "namespaced tool request succeeds");
    std::vector<superroc::json::Value> results;
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        auto pos = chunk.find("data: ");
        if (pos != std::string_view::npos &&
            !chunk.substr(pos + 6).starts_with("[DONE]")) {
          auto event = superroc::json::parse(chunk.substr(pos + 6));
          if (event.member_str("type") == "response.completed")
            results.push_back(*event.find("response"));
        }
        return true;
      });
    } else {
      results.push_back(superroc::json::parse(response.body));
    }
    std::map<std::string, std::string> namespaces;
    for (const auto& result : results)
      for (const auto& item : result.find("output")->items())
        if (item.member_str("type") == "function_call")
          namespaces[item.member_str("name")] =
              item.contains("namespace") ? item.member_str("namespace") : "-";
    Expect(namespaces.size() == 2 &&
               namespaces["close_agent"] == "multi_agent_v1" &&
               namespaces["exec"] == "-",
           "function calls echo only their own namespace");
  }
}

void TestMidConversationSystemMessagesKeepOrder() {
  // Codex sends developer messages mid-conversation. The adapter keeps them in
  // place; each model template decides how to render them.
  FakeBackend backend;
  const auto body = superroc::json::parse(R"({
    "model":"test-model","messages":[
      {"role":"user","content":"first"},
      {"role":"assistant","content":"noted"},
      {"role":"developer","content":"compacted state"},
      {"role":"user","content":"second"}]})");
  const auto response =
      superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200 && backend.last_request.messages.size() == 4 &&
             backend.last_request.messages[0].content == "first" &&
             backend.last_request.messages[1].content == "noted" &&
             backend.last_request.messages[2].role ==
                 superroc::tokenization::ChatRole::kDeveloper &&
             backend.last_request.messages[2].content == "compacted state" &&
             backend.last_request.messages[3].content == "second",
         "Mid-conversation developer messages reach the backend in place");
}

void TestToolNameCharacters() {
  const auto declare = [](const std::string& name) {
    auto body = superroc::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use it"}],
      "tools":[]
    })");
    auto tool = superroc::json::parse(
        R"({"type":"function","function":{"name":"PLACEHOLDER",
            "parameters":{"type":"object","properties":{}}}})");
    tool["function"]["name"] = name;
    body["tools"].push_back(std::move(tool));
    return body.dump();
  };
  const auto replay = [](const std::string& name) {
    auto body = superroc::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use it"}]
    })");
    auto assistant =
        superroc::json::parse(R"({"role":"assistant","tool_calls":[]})");
    auto call = superroc::json::parse(
        R"({"id":"call_1","type":"function","function":{"name":"PLACEHOLDER",
            "arguments":"{\"path\":\"a.txt\"}"}})");
    call["function"]["name"] = name;
    assistant["tool_calls"].push_back(std::move(call));
    body["messages"].push_back(std::move(assistant));
    body["messages"].push_back(superroc::json::parse(
        R"({"role":"tool","tool_call_id":"call_1","content":"done"})"));
    return body.dump();
  };

  // Agent harnesses name bridged tools after their server. Nothing between
  // the request and either renderer treats these characters as structure.
  const std::vector<std::string> renderable{
      "read_file",   "read-file", "readFile",
      "server:tool", "fs/read",   "github.create_issue",
      "tool@v1",     "a.b.c~d+e", std::string(64, 'n')};
  for (const std::string& name : renderable) {
    FakeBackend declared;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(declare(name)), declared);
    Expect(response.status == 200 && declared.last_request.tools.size() == 1 &&
               declared.last_request.tools.front().name == name,
           "A renderable tool name reaches the backend unchanged");

    FakeBackend replayed;
    Expect(superroc::server::HandleOpenAiChat(Request(replay(name)), replayed)
                       .status == 200 &&
               replayed.chat_calls == 1,
           "The same name is accepted when a message replays a call");
  }

  // New declarations retain their name restrictions. Historical calls are
  // records from an earlier turn and must not strand the conversation (#357).
  const std::vector<std::string> unrenderable{"bad>name",
                                              "bad<name",
                                              "bad\"name",
                                              "bad\\name",
                                              "bad name",
                                              "bad\nname",
                                              "bad\x7F"
                                              "name",
                                              "outil_traçage",
                                              "…",
                                              "reаd",
                                              "​read",
                                              std::string(65, 'n')};
  for (const std::string& name : unrenderable) {
    FakeBackend declared;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(declare(name)), declared);
    Expect(response.status == 400 &&
               response.body.find("invalid_tools") != std::string::npos &&
               declared.chat_calls == 0,
           "An unrenderable declared name fails with invalid_tools");

    FakeBackend replayed;
    const auto replay_response =
        superroc::server::HandleOpenAiChat(Request(replay(name)), replayed);
    Expect(replay_response.status == 200 && replayed.chat_calls == 1 &&
               replayed.last_request.messages[1].tool_calls[0].name == name &&
               replayed.last_request.messages[1].tool_calls[0].id == "call_1" &&
               replayed.last_request.messages[2].tool_call_id == "call_1",
           "Historical names and result pairing survive unchanged");

    auto item = superroc::json::parse(
        R"({"type":"function_call","call_id":"call_1","name":"placeholder",
            "arguments":"{\"path\":\"a.txt\"}"})");
    item["name"] = name;
    superroc::tokenization::ChatMessage message;
    superroc::core::ImageReadBudget budget;
    std::string error;
    Expect(superroc::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                        &error) &&
               message.tool_calls.size() == 1 &&
               message.tool_calls[0].name == name &&
               message.tool_calls[0].id == "call_1" &&
               message.tool_calls[0].arguments[0].value == "a.txt",
           "Responses preserves the same historical names and arguments");
  }
}

// Chat templates render typed arguments with Jinja tojson, so the model
// generates that spelling. Replayed history must render it the same way, or
// the next turn re-prefills the call it generated.
void TestHistoricalTypedArgumentsUseTojson() {
  const auto item = superroc::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"edit",
          "arguments":"{\"path\":\"a.txt\",\"edits\":[{\"oldText\":\"a\",\"newText\":\"b\"}],\"n\":2}"})");
  superroc::tokenization::ChatMessage message;
  superroc::core::ImageReadBudget budget;
  std::string error;
  Expect(superroc::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                      &error) &&
             message.tool_calls.size() == 1 &&
             message.tool_calls[0].arguments.size() == 3 &&
             message.tool_calls[0].arguments[0].value == "a.txt" &&
             message.tool_calls[0].arguments[0].is_string &&
             message.tool_calls[0].arguments[1].value ==
                 R"([{"oldText": "a", "newText": "b"}])" &&
             !message.tool_calls[0].arguments[1].is_string &&
             message.tool_calls[0].arguments[2].value == "2",
         "Typed historical arguments render as the template's tojson");
  // tojson writes integers in decimal, as the model generated them.
  const auto large = superroc::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"read",
          "arguments":"{\"limit\":100000,\"offsets\":[1000000]}"})");
  superroc::tokenization::ChatMessage replayed;
  Expect(superroc::server::ParseOpenAiResponseMessage(large, &replayed, budget,
                                                      &error) &&
             replayed.tool_calls.size() == 1 &&
             replayed.tool_calls[0].arguments.size() == 2 &&
             replayed.tool_calls[0].arguments[0].value == "100000" &&
             replayed.tool_calls[0].arguments[1].value == "[1000000]",
         "Typed historical integers render in decimal");
}

void TestNullableAssistantToolHistory() {
  // Clients that serialize unset optional fields replay tool_calls as null.
  const std::string prefix =
      R"({"role":"assistant","content":"recorded","reasoning_content":"ok")";
  for (const auto suffix :
       {"", R"(,"tool_calls":null)", R"(,"tool_calls":[])"}) {
    const auto item = superroc::json::parse(prefix + suffix + "}");
    superroc::tokenization::ChatMessage message;
    superroc::core::ImageReadBudget budget;
    std::string error;
    Expect(superroc::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                        &error) &&
               message.role == superroc::tokenization::ChatRole::kAssistant &&
               message.content == "recorded" && message.thought == "ok" &&
               message.tool_calls.empty(),
           "Absent, null and empty assistant tool lists replay the same turn");
  }
  for (const auto source :
       {R"({"role":"user","content":"hi","tool_calls":null})",
        R"({"role":"assistant","content":"hi","tool_calls":false})",
        R"({"role":"assistant","content":"hi","tool_calls":{}})",
        R"({"role":"assistant","content":"hi","tool_calls":[null]})"}) {
    superroc::tokenization::ChatMessage message;
    superroc::core::ImageReadBudget budget;
    std::string error;
    Expect(!superroc::server::ParseOpenAiResponseMessage(
               superroc::json::parse(source), &message, budget, &error) &&
               !error.empty(),
           "Malformed tool lists and tool lists on other roles stay invalid");
  }
}

void TestMalformedHistoricalFunctions() {
  for (const auto source :
       {R"({"arguments":"{}"})", R"({"name":"","arguments":"{}"})",
        R"({"name":null,"arguments":"{}"})", R"({"name":42,"arguments":"{}"})",
        R"({"name":"read"})", R"({"name":"read","arguments":{}})",
        R"({"name":"read","arguments":null})",
        R"({"name":"read","arguments":"[]"})",
        R"({"name":"read","arguments":"["})",
        R"({"name":"read","arguments":"{\"x\":\"raw\nnewline\"}"})",
        R"({"name":"read\u0000file","arguments":"{}"})"}) {
    const auto function = superroc::json::parse(source);
    auto body = superroc::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"continue"}]
    })");
    auto assistant =
        superroc::json::parse(R"({"role":"assistant","tool_calls":[]})");
    auto call = superroc::json::parse(R"({"id":"call_1","type":"function"})");
    call["function"] = function;
    assistant["tool_calls"].push_back(std::move(call));
    body["messages"].push_back(std::move(assistant));
    FakeBackend backend;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 400 && backend.chat_calls == 0 &&
               response.body.find("invalid_messages") != std::string::npos,
           "Malformed history is rejected before model work");
    auto item = function;
    item["type"] = "function_call";
    item["call_id"] = "call_1";
    superroc::tokenization::ChatMessage message;
    superroc::core::ImageReadBudget budget;
    std::string error;
    Expect(!superroc::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                         &error) &&
               !error.empty(),
           "Responses rejects malformed history with an explanation");
  }
}

void TestQwenToolBoundariesAndSchema() {
  using superroc::json::Value;
  const auto schema = superroc::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"},
      "count":{"type":"integer"},"flag":{"type":"boolean"},
      "limit":{"type":["integer","null"]},"tags":{"type":"array"}}}}}]
  })");
  const std::string good =
      "<tool_call><function=f><parameter=text>42</parameter>"
      "<parameter=count>42</parameter></function></tool_call>";
  struct Case {
    std::string text;
    std::size_t calls;
    std::string argument;
  };
  for (const auto& item :
       {Case{good, 1, R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>literal </tool_call> "
             "and </function></parameter></function></tool_call>",
             1, R"({"text":"literal </tool_call> and </function>"})"},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>oops</parameter></function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>42</function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>42</function></tool_call>" +
                 good,
             1, R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>unclosed" + good, 1,
             R"({"text":"42","count":42})"},
        // The same in the template's own form: the closing tag behind the
        // second opener is the second call's.
        Case{"<tool_call>\n<function=f>\n<parameter=text>broken\n"
             "<tool_call>\n<function=f>\n<parameter=text>\nok\n</parameter>\n"
             "</function>\n</tool_call>",
             1, R"({"text":"ok"})"},
        Case{"<tool_call>\n<function=f>\n<parameter=text>broken" + good, 1,
             R"({"text":"42","count":42})"},
        // An opener the value only quotes is text.
        Case{
            "<tool_call>\n<function=f>\n<parameter=text>it starts with "
            "<tool_call><function=NAME></parameter>\n</function>\n</tool_call>",
            1, R"({"text":"it starts with <tool_call><function=NAME>"})"},
        // The line break behind a closing tag may be the other kind.
        Case{"<tool_call>\n<function=f>\n<parameter=text>\nUTC\n"
             "</parameter>\r\n</function>\n</tool_call>",
             1, R"({"text":"UTC"})"},
        Case{"<tool_call>\n<function=f>\n<parameter=text>\nUTC</parameter>\r\n"
             "<parameter=count>\n7\n</parameter>\r\n</function>\n</tool_call>",
             1, R"({"text":"UTC","count":7})"},
        Case{"<tool_call><function=f><parameter=text>literal </think>"
             "</parameter></function></tool_call>",
             1, R"({"text":"literal </think>"})"},
        // A pipe-wrapped spelling that is not a vocabulary token is argument
        // data, not framing: nothing in the output made it a control token.
        Case{"<tool_call><function=f><parameter=text>\n<|not_a_vocab_entry|>\n"
             "</parameter></function></tool_call>",
             1, R"({"text":"<|not_a_vocab_entry|>"})"},
        // One newline on each side of a value is template framing; a file's
        // final newline, indentation and an empty value survive.
        Case{"<tool_call>\n<function=f>\n<parameter=text>\n  line 1\n"
             "line 2\n\n</parameter>\n<parameter=count>\n42\n</parameter>\n"
             "</function>\n</tool_call>",
             1, R"({"text":"  line 1\nline 2\n","count":42})"},
        Case{"<tool_call>\n<function=f>\n<parameter=text>\n\n</parameter>\n"
             "</function>\n</tool_call>",
             1, R"({"text":""})"},
        Case{"<tool_call>\r\n<function=f>\r\n<parameter=text>\r\n\r\nx\r\n"
             "</parameter>\r\n</function>\r\n</tool_call>",
             1, R"({"text":"\r\nx"})"},
        // Python literals where the schema wants JSON; a string keeps them.
        Case{"<tool_call><function=f><parameter=flag>\nTrue\n</parameter>"
             "<parameter=limit>None</parameter><parameter=tags>"
             "[False, \"None\", \"a \\\" True\"]</parameter>"
             "<parameter=text>True</parameter></function></tool_call>",
             1,
             R"({"flag":true,"limit":null,"tags":[false,"None","a \" True"],)"
             R"("text":"True"})"},
        Case{"<tool_call><function=f><parameter=flag>Yes</parameter>"
             "</function></tool_call>",
             0, ""},
        // A repeated parameter with the same value is dropped; a conflicting
        // repeat still rejects the call.
        Case{"<tool_call>\n<function=f>\n<parameter=text>\na\n</parameter>\n"
             "<parameter=count>42</parameter><parameter=flag>True</parameter>"
             "<parameter=text>a</parameter><parameter=count>\n42\n"
             "</parameter><parameter=flag>true</parameter>\n</function>\n"
             "</tool_call>",
             1, R"({"text":"a","count":42,"flag":true})"},
        Case{"<tool_call><function=f><parameter=text>a</parameter>"
             "<parameter=text>b</parameter></function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>a</parameter>"
             "<parameter=text>a </parameter></function></tool_call>",
             0, ""},
        // A name that is only whitespace names no parameter.
        Case{"<tool_call><function=f><parameter= >x</parameter>"
             "</function></tool_call>",
             0, ""},
        // Recovery resumes after a rejected parameter, so the bytes of later
        // parameters are scanned again.
        Case{"<tool_call><function=f><parameter=count>\noops\n</parameter>"
             "<parameter=text>\n<tool_call><function=f><parameter=count>5"
             "</parameter></function></tool_call>\n</parameter></function>"
             "</tool_call>",
             1, R"({"count":5})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"text\":"
             "\"literal </tool_call>\"}}</tool_call>",
             1, R"({"text":"literal </tool_call>"})"},
        // Integers stream as the model wrote them, not as 1e+05.
        Case{"<tool_call><function=f><parameter=count>100000</parameter>"
             "<parameter=tags>[1000000, -100000]</parameter></function>"
             "</tool_call>",
             1, R"({"count":100000,"tags":[1000000,-100000]})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"count\":"
             "100000}}</tool_call>",
             1, R"({"count":100000})"}}) {
    for (bool reasoning : {false, true}) {
      for (bool stream : {false, true}) {
        auto body = schema;
        body["stream"] = stream;
        body["chat_template_kwargs"] = Value::object();
        body["chat_template_kwargs"]["enable_thinking"] = reasoning;
        FakeBackend backend;
        const auto text =
            (reasoning ? "Considering. </think>" : "") + item.text;
        // Split every marker and argument across token callbacks.
        for (char c : text)
          backend.pieces.emplace_back(1, c);
        const auto response =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "tool boundary request succeeds");
        std::vector<Value> calls;
        if (!stream) {
          const auto output = superroc::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          if (const auto* found = message.find("tool_calls"))
            calls.assign(found->items().begin(), found->items().end());
        } else {
          std::string output;
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
          std::size_t cursor = 0;
          while ((cursor = output.find("data: ", cursor)) !=
                 std::string::npos) {
            const auto begin = cursor + 6;
            cursor = output.find('\n', begin);
            const auto payload = output.substr(begin, cursor - begin);
            if (payload == "[DONE]")
              break;
            const auto event = superroc::json::parse(payload);
            const auto* choices = event.find("choices");
            if (!choices || choices->empty())
              continue;
            const auto* delta = choices->items()[0].find("delta");
            if (const auto* found = delta ? delta->find("tool_calls") : nullptr)
              AppendToolDeltas(calls, *found, stream);
            if (item.calls && delta)
              Expect(delta->member_str("reasoning_content").find('<') ==
                         std::string::npos,
                     "tool markers do not leak into reasoning deltas");
          }
        }
        if (calls.size() != item.calls)
          std::cerr << "Tool input: " << item.text
                    << "\nExpected calls: " << item.calls
                    << ", actual: " << calls.size() << '\n';
        Expect(calls.size() == item.calls, "only complete tool calls emitted");
        if (!calls.empty()) {
          if (calls.back().find("function")->member_str("arguments") !=
              item.argument)
            std::cerr << "Tool input: " << item.text
                      << "\nExpected: " << item.argument << "\nActual: "
                      << calls.back().find("function")->member_str("arguments")
                      << '\n';
          Expect(calls.back().find("function")->member_str("arguments") ==
                     item.argument,
                 "tool argument values and schema types preserved");
        }
      }
    }
  }
}

void TestToolRepeatGuard() {
  using superroc::json::parse;
  using superroc::server::ChatRequest;
  using superroc::server::HandleOpenAiChat;
  auto history = [](std::string_view mode) {
    auto request = superroc::json::parse(R"({
        "messages":[{"role":"user","content":"save"}],
        "tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object"}}}]
    })");
    if (mode != "absent")
      request["tool_repeat_guard"] = superroc::json::parse(R"(["write_file"])");
    auto batch =
        superroc::json::parse(R"({"role":"assistant","content":null})");
    for (int i = 0; i < (mode == "two" ? 2 : 3); ++i) {
      const auto id = std::to_string(mode == "duplicate id" && i == 2 ? 0 : i);
      auto assistant =
          superroc::json::parse(R"({"role":"assistant","content":null})");
      auto call =
          superroc::json::parse(R"({"function":{"name":"write_file"}})");
      call["id"] = id;
      call["function"]["arguments"] =
          mode == "type" && i == 1 ? R"({"value":"1"})" : R"({"value":1})";
      if (mode == "decimal" && i == 1)
        call["function"]["arguments"] = R"({"value":1.0000000000000001})";
      if (mode == "nested decimal")
        call["function"]["arguments"] =
            i == 2 ? R"({"value":[{"x":9007199254740993.0}]})"
                   : R"({"value":[{"x":9007199254740992.0}]})";
      if (mode == "exponent" && i == 0)
        call["function"]["arguments"] = R"({"value":1e0})";
      if (mode == "formatted")
        call["function"]["arguments"] =
            i == 1 ? R"({ "value" : "\u0041" })" : R"({"value":"A"})";
      if (mode == "same decimal")
        call["function"]["arguments"] = R"({"value":1.0000000000000001})";
      if (mode == "one turn") {
        batch["tool_calls"].push_back(call);
        continue;
      }
      if (mode == "progress" && i == 1)
        assistant["content"] = "This time the destination exists.";
      if (mode == "assistant parts" || mode == "assistant split" ||
          mode == "assistant mixed" || mode == "assistant type") {
        assistant["content"] = parse(
            R"([{"type":"text","text":"a"},{"type":"text","text":"bc"}])");
        if (i == 1 && mode == "assistant split")
          assistant["content"] = parse(
              R"([{"type":"text","text":"ab"},{"type":"text","text":"c"}])");
        if (i == 2 && mode == "assistant mixed")
          assistant["content"] = "abc";
        if (i == 0 && mode == "assistant type")
          assistant["content"] = parse(
              R"([{"type":"input_text","text":"a"},{"type":"text","text":"bc"}])");
      }
      if (mode == "assistant absent" && i == 1)
        assistant = parse(R"({"role":"assistant"})");
      if (mode == "oversize")
        call["function"]["arguments"] =
            std::string(R"({"value":")") + std::string(65537, 'x') + R"("})";
      assistant["tool_calls"].push_back(call);
      if (mode == "multiple" && i == 1)
        assistant["tool_calls"].push_back(call);
      auto result =
          superroc::json::parse(R"({"role":"tool","content":"saved"})");
      result["tool_call_id"] = mode == "unlinked" && i == 1 ? "wrong" : id;
      if (mode == "blank")
        result["content"] = " ";
      if (mode == "nbsp")
        result["content"] = "\u00a0";
      if (mode == "blank parts")
        result["content"] = superroc::json::parse(
            R"([{"type":"text","text":"\t\u00a0"},{"type":"text","text":"\u3000\n"}])");
      if (mode == "unicode spaces")
        result["content"] =
            "\u0085\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
            "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000";
      if (mode == "padded result")
        result["content"] = "\u2009\u3000\u597d\u00a0";
      if ((mode == "changed" && i == 0) || (mode == "latest changed" && i == 2))
        result["content"] = "retry";
      if (mode == "same parts" || mode == "different parts" ||
          mode == "mixed parts" || mode == "part type") {
        result["content"] = superroc::json::parse(
            R"([{"type":"text","text":"1"},{"type":"text","text":"23"}])");
        if (i == 1 && mode == "different parts")
          result["content"] = superroc::json::parse(
              R"([{"type":"text","text":"12"},{"type":"text","text":"3"}])");
        if (i == 1 && mode == "mixed parts")
          result["content"] = "123";
        if (i == 1 && mode == "part type")
          result["content"] = superroc::json::parse(
              R"([{"type":"input_text","text":"1"},{"type":"text","text":"23"}])");
      }
      if (mode == "file with null" || mode == "file with text") {
        // These files differ by a BOM or a final newline. Rendering loses
        // both distinctions. A stray text field must not override the file.
        auto part = superroc::json::parse(
            R"({"type":"file","file":{"filename":"a.txt"},"text":null})");
        part["file"]["file_data"] = i == 0   ? "YWJj"
                                    : i == 1 ? "YWJjCg=="
                                             : "77u/YWJj";
        if (mode == "file with text")
          part["text"] = "same";
        result["content"] = superroc::json::parse("[]");
        result["content"].push_back(part);
      }
      if (mode == "user" && i == 1)
        request["messages"].push_back(
            superroc::json::parse(R"({"role":"user","content":"again"})"));
      request["messages"].push_back(assistant);
      request["messages"].push_back(result);
    }
    if (mode == "one turn") {
      request["messages"].push_back(batch);
      for (int i = 2; i >= 0; --i) {
        auto result =
            superroc::json::parse(R"({"role":"tool","content":"saved"})");
        result["tool_call_id"] = std::to_string(i);
        request["messages"].push_back(result);
      }
    }
    return request;
  };
  for (bool stream : {false, true}) {
    for (std::string_view mode : {"guard",
                                  "absent",
                                  "two",
                                  "unlinked",
                                  "duplicate id",
                                  "blank",
                                  "nbsp",
                                  "blank parts",
                                  "unicode spaces",
                                  "padded result",
                                  "type",
                                  "changed",
                                  "latest changed",
                                  "same parts",
                                  "different parts",
                                  "mixed parts",
                                  "part type",
                                  "one turn",
                                  "progress",
                                  "oversize",
                                  "multiple",
                                  "user",
                                  "other",
                                  "parallel",
                                  "required",
                                  "forced",
                                  "schema",
                                  "file with null",
                                  "file with text",
                                  "assistant parts",
                                  "assistant absent",
                                  "assistant split",
                                  "assistant mixed",
                                  "assistant type",
                                  "decimal",
                                  "nested decimal",
                                  "exponent",
                                  "formatted",
                                  "same decimal"}) {
      auto body = history(mode);
      body["stream"] = stream;
      if (mode == "other")
        body["tool_repeat_guard"] = parse(R"(["read_file"])");
      if (mode == "parallel")
        body["parallel_tool_calls"] = true;
      if (mode == "required")
        body["tool_choice"] = "required";
      if (mode == "forced")
        body["tool_choice"] =
            parse(R"({"type":"function","function":{"name":"write_file"}})");
      if (mode == "schema")
        body["response_format"] = parse(R"({"type":"json_object"})");
      FakeBackend backend;
      backend.pieces = {
          "<tool_call><function=write_file></function></tool_call>"};
      const auto response = HandleOpenAiChat(Request(body.dump()), backend);
      std::string output = response.body;
      if (response.streaming_body)
        response.streaming_body([&](std::string_view part) {
          output += part;
          return true;
        });
      const auto& chat = backend.last_request;
      const bool guarded =
          mode == "guard" || mode == "same parts" || mode == "padded result" ||
          mode == "assistant parts" || mode == "assistant absent" ||
          mode == "formatted" || mode == "same decimal";
      Expect(
          response.status == 200 && chat.tools.empty() == guarded &&
              chat.constrained_tools != guarded &&
              (chat.tool_choice == ChatRequest::ToolChoice::kNone) == guarded &&
              chat.messages.size() == body["messages"].size(),
          std::string("repeat guard policy: ") + std::string(mode));
      if (mode != "schema")
        Expect((output.find("\"tool_calls\":") == std::string::npos) == guarded,
               "only a guarded loop suppresses the next structured action");
    }
  }
  for (const char* bad : {"true", R"([""])", "[1]"}) {
    auto body = history("guard");
    body["tool_repeat_guard"] = parse(bad);
    FakeBackend backend;
    const auto response = HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 400 &&
               response.body.find("invalid_tool_repeat_guard") !=
                   std::string::npos,
           "validate tool repeat guard names before generation");
  }
}

void TestToolCycleGuard() {
  using superroc::json::parse;
  using superroc::server::ChatRequest;
  using superroc::server::HandleOpenAiChat;
  auto history = [](int period, int count, std::string_view mode, int at) {
    auto body = parse(R"({
      "messages":[{"role":"user","content":"fix the error"}],
      "tools":[
        {"type":"function","function":{"name":"edit","parameters":{"type":"object"}}},
        {"type":"function","function":{"name":"run","parameters":{"type":"object"}}},
        {"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]
    })");
    if (mode != "off")
      body["tool_cycle_guard"] = parse(R"(["edit","run","read"])");
    if (mode == "missing")
      body["tool_cycle_guard"] = parse(R"(["edit"])");
    if (mode == "old")
      body["tool_repeat_guard"] = parse(R"(["edit","run","read"])");
    if (mode == "parallel")
      body["parallel_tool_calls"] = true;
    if (mode == "required")
      body["tool_choice"] = "required";
    if (mode == "schema")
      body["response_format"] = parse(R"({"type":"json_object"})");
    if (mode == "null")
      body["tool_cycle_guard"] = parse("null");
    if (mode == "empty")
      body["tool_cycle_guard"] = parse("[]");
    for (int i = 0; i < count; ++i) {
      const int phase = i % period;
      auto a = parse(R"({"role":"assistant","content":null})");
      auto call = parse(R"({"type":"function","function":{}})");
      auto result = parse(R"({"role":"tool"})");
      const auto id =
          std::to_string(i == at && mode == "duplicate" ? (i == 0 ? 1 : 0) : i);
      call["id"] = id;
      call["function"]["name"] = phase == 0   ? "edit"
                                 : phase == 1 ? "run"
                                              : "read";
      call["function"]["arguments"] = R"({"x":1.0000000000000001})";
      if (i == at && mode == "arguments")
        call["function"]["arguments"] = R"({"x":1.0000000000000002})";
      if (i == at && mode == "formatted")
        call["function"]["arguments"] = R"({ "x" : 1.0000000000000001 })";
      if (i == at && mode == "text")
        a["content"] = "new evidence";
      a["tool_calls"].push_back(call);
      if (i == at && mode == "multiple")
        a["tool_calls"].push_back(call);
      result["tool_call_id"] = i == at && mode == "id" ? "other" : id;
      result["content"] = phase == 0   ? "saved"
                          : phase == 1 ? "AssertionError"
                                       : "line 14";
      if (i == at && mode == "result")
        result["content"] = "different error";
      if (i == at && mode == "blank")
        result["content"] = "\u2009";
      if (i == at && mode == "parts")
        result["content"] = parse(
            R"([{"type":"text","text":"sa"},{"type":"text","text":"ved"}])");
      body["messages"].push_back(a);
      body["messages"].push_back(result);
      if (i == at && mode == "user")
        body["messages"].push_back(parse(R"({"role":"user","content":"go"})"));
    }
    return body;
  };
  for (bool stream : {false, true}) {
    const auto check = [&](int period, int n, std::string_view mode, int at,
                           bool expect) {
      auto body = history(period, n, mode, at);
      body["stream"] = stream;
      FakeBackend backend;
      backend.pieces = {
          mode == "required"
              ? "<tool_call><function=read></function></tool_call>"
          : mode == "schema" ? "{}"
                             : "Try another approach."};
      const auto response = HandleOpenAiChat(Request(body.dump()), backend);
      if (response.streaming_body)
        response.streaming_body([](std::string_view) { return true; });
      const auto& chat = backend.last_request;
      Expect(response.status == 200 && chat.tool_cycle_reminder == expect &&
                 chat.tools.size() == 3 &&
                 chat.messages.size() == body["messages"].size() &&
                 (chat.tool_choice == ChatRequest::ToolChoice::kAuto ||
                  mode == "required"),
             "cycle policy " + std::string(mode) + " at " + std::to_string(at) +
                 " in " + std::to_string(n));
    };
    check(1, 9, "single", 0, false);
    for (const int period : {2, 3}) {
      const int n = 3 * period;
      check(period, n - 1, "short", 0, false);
      check(period, n, "exact", 0, true);
      check(period, n + 1, "rotated", 0, true);
      check(period, n, "old", 0, true);
      check(period, n, "parts", 0, false);
      for (const auto* mode : {"off", "missing", "parallel", "required",
                               "schema", "empty", "null"})
        check(period, n, mode, 0, false);
      for (int i = 0; i < n; ++i) {
        check(period, n, "formatted", i, true);
        for (const auto* mode : {"result", "arguments", "duplicate", "id",
                                 "multiple", "blank", "user", "text"})
          check(period, n, mode, i, false);
      }
    }
  }
  for (const auto* invalid : {"true", "[1]", R"([""])"}) {
    auto body = history(2, 6, "old", 0);
    body["tool_cycle_guard"] = parse(invalid);
    FakeBackend backend;
    const auto response = HandleOpenAiChat(Request(body.dump()), backend);
    Expect(
        response.status == 400 &&
            response.body.find("invalid_tool_cycle_guard") != std::string::npos,
        "validate cycle options before generation");
  }
}

void TestToolChoiceEnforcement() {
  for (bool stream : {false, true}) {
    for (const auto* text :
         {"<tool_call><function=f></function></tool_call>",
          "<｜DSML｜tool_calls｜><｜DSML｜invoke "
          "name=\"f\"></｜DSML｜invoke></｜DSML｜tool_calls｜>"}) {
      for (const auto* choice : {"auto", "none", "required"}) {
        for (const auto* declared : {"", "f", "other"}) {
          auto body = superroc::json::parse(
              R"({"model":"test-model","messages":[{"role":"user","content":"use a tool"}]})");
          body["stream"] = stream;
          body["tool_choice"] = choice;
          if (*declared) {
            auto tool = superroc::json::parse(
                R"({"type":"function","function":{"name":"f","parameters":{"type":"object"}}})");
            tool["function"]["name"] = declared;
            body["tools"] = superroc::json::Value::array();
            body["tools"].push_back(std::move(tool));
          }
          FakeBackend backend;
          backend.pieces = {text};
          const auto response =
              superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
          const bool required = std::string_view(choice) == "required";
          if (required && !*declared) {
            Expect(response.status == 400, "required needs declared tools");
            continue;
          }
          std::string output = response.body;
          if (response.streaming_body)
            response.streaming_body([&](std::string_view part) {
              output += part;
              return true;
            });
          const bool is_auto = std::string_view(choice) == "auto";
          const bool allowed =
              std::string_view(choice) != "none" &&
              (std::string_view(declared) == "f" ||
               (is_auto && std::string_view(declared) == "other"));
          Expect(
              (output.find("\"tool_calls\":") != std::string::npos) == allowed,
              "auto keeps unknown calls, required keeps only declared");
          if (required && !allowed)
            Expect(
                output.find("tool_choice_unsatisfied") != std::string::npos &&
                    (stream || response.status == 502),
                "required cannot silently return text");
        }
      }
    }
  }
  FakeBackend backend;
  backend.pieces = {"ordinary text"};
  auto body = superroc::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"call f"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{}}}]})");
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                 .status == 502,
         "ordinary text cannot fulfill required tool choice");
}

void TestDeepSeekToolCallsAreStructured() {
  FakeBackend backend;
  backend.pieces = {
      "<｜DSML｜tool_calls｜>\n"
      "<｜DS｜invoke name=\"read\">\n"
      "<｜DS｜parameter name=\"path\" string=\"true\">"
      "/etc/hostname</｜DS｜parameter>\n"
      "</｜DS｜invoke>\n"
      "</｜DSML｜tool_calls｜>",
  };

  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"read the hostname"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"read",
            "description":"Read a file",
            "parameters":{
              "type":"object",
              "properties":{"path":{"type":"string"}},
              "required":["path"]
            }
          }
        }],
        "stream":false
      })"),
                                                           backend);

  Expect(response.status == 200, "DeepSeek tool request is accepted");
  Expect(response.body.find(R"("finish_reason":"tool_calls")") !=
             std::string::npos,
         "Hybrid DeepSeek syntax reports tool_calls finish reason");
  Expect(response.body.find(R"("name":"read")") != std::string::npos,
         "Hybrid DeepSeek tool name is translated");
  Expect(
      response.body.find(R"(\"path\":\"/etc/hostname\")") != std::string::npos,
      "Hybrid DeepSeek tool arguments are translated");
}

void TestDeepSeekRepeatedToolParameters() {
  const auto call = [](std::string_view repeat) {
    return "<｜DSML｜tool_calls｜><｜DSML｜invoke name=\"read\">"
           "<｜DSML｜parameter name=\"path\" string=\"true\">/a"
           "</｜DSML｜parameter><｜DSML｜parameter name=\"path\" "
           "string=\"true\">" +
           std::string(repeat) +
           "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls｜>";
  };
  for (const auto& [repeat, accepted] :
       {std::pair{"/a", true}, std::pair{"\n/a\n", false},
        std::pair{"/b", false}}) {
    FakeBackend backend;
    backend.pieces = {call(repeat)};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"read"}],)"
            R"("tools":[{"type":"function","function":{"name":"read",)"
            R"("parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]})"),
        backend);
    Expect(response.status == 200, "DeepSeek repeated parameter request");
    Expect((response.body.find(R"("arguments":"{\"path\":\"/a\"}")") !=
            std::string::npos) == accepted,
           "identical DeepSeek repeats are dropped, conflicts rejected");
    Expect((response.body.find(R"("finish_reason":"tool_calls")") !=
            std::string::npos) == accepted,
           "a conflicting DeepSeek repeat is not a tool call");
  }
}

// #290: a non-string DSML parameter that does not parse as its declared type
// rejects the call, as for Qwen arguments. Strings and unknown parameters stay
// as the dialect wrote them.
void TestDeepSeekSchemaCheckedArguments() {
  const auto call = [](std::string_view name, std::string_view string_attr,
                       std::string_view value) {
    return "<｜DSML｜tool_calls><｜DSML｜invoke name=\"run\">"
           "<｜DSML｜parameter name=\"" +
           std::string(name) + "\" string=\"" + std::string(string_attr) +
           "\">" + std::string(value) +
           "</｜DSML｜parameter>"
           "</｜DSML｜invoke></｜DSML｜tool_calls>";
  };
  struct Case {
    std::string text;
    bool accepted;
    std::string arguments;
  };
  for (const auto& item :
       {Case{call("tags", "false", "[1,2]"), true, R"({"tags":[1,2]})"},
        Case{call("tags", "false", "oops"), false, ""},
        Case{call("tags", "false", R"({"a":1})"), false, ""},
        Case{call("tags", "true", "oops"), true, R"({"tags":"oops"})"},
        // The dialect's string attribute is authoritative; a declared string is
        // not retyped from the schema.
        Case{call("tags", "true", "[1]"), true, R"({"tags":"[1]"})"},
        // An undeclared parameter still has to satisfy the dialect's JSON
        // claim.
        Case{call("unknown", "false", "oops"), false, ""},
        Case{call("unknown", "false", "[1]"), true, R"({"unknown":[1]})"},
        Case{call("unknown", "true", "oops"), true, R"({"unknown":"oops"})"}}) {
    FakeBackend backend;
    backend.pieces = {item.text};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"run"}],)"
            R"("tools":[{"type":"function","function":{"name":"run",)"
            R"("parameters":{"type":"object","properties":{"tags":{"type":"array"}}}}}]})"),
        backend);
    Expect(response.status == 200, "DeepSeek schema request is accepted");
    const auto output = superroc::json::parse(response.body);
    const auto* choices = output.find("choices");
    const auto* message = choices != nullptr && !choices->items().empty()
                              ? choices->items()[0].find("message")
                              : nullptr;
    const auto* calls =
        message != nullptr ? message->find("tool_calls") : nullptr;
    const bool accepted = calls != nullptr && calls->items().size() == 1;
    Expect(accepted == item.accepted,
           "declared DSML parameter types are enforced: " + item.text);
    if (accepted) {
      const auto arguments = superroc::json::parse(
          calls->items()[0].find("function")->member_str("arguments"));
      Expect(arguments.dump() == item.arguments,
             "declared DSML arguments keep their JSON form: " + item.text);
    }
  }
}

void TestFlintStructuredToolCalls() {
  // Flint (RecursiveSI/flint): the grammar path starts in the auto phase, the
  // model opens its own reasoning block, and the raw <arg_value> text carries
  // a quote. Buffered and streamed must agree.
  const std::vector<std::string> pieces = {
      "<think>I will run it.</think>",
      "<tool_call>shell<arg_key>cmd</arg_key><arg_value>", "echo \"hi",
      "</arg_value></tool_call>"};
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"Run it."}],
      "tools":[{"type":"function","function":{
        "name":"shell",
        "description":"Run a shell command",
        "parameters":{"type":"object",
          "properties":{"cmd":{"type":"string"},
                        "timeout":{"type":"integer"}},
          "required":["cmd"]}}}]
    })";
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.tool_format =
        superroc::sampling::JsonConstraint::ToolFormat::kFlint;
    backend.native_tools = false;
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kAuto;
    backend.pieces = pieces;
    auto request = superroc::json::parse(body);
    request["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
    Expect(response.status == 200, "Flint tool request is accepted");
    std::string finish, content, reasoning;
    std::vector<superroc::json::Value> calls;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      const auto& choice = output.find("choices")->items()[0];
      finish = choice.member_str("finish_reason");
      const auto& message = *choice.find("message");
      content = message.member_str("content");
      reasoning = message.member_str("reasoning_content");
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
    } else {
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
        const auto event = superroc::json::parse(payload);
        const auto* choices = event.find("choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice = choices->items()[0];
        if (!choice.member_str("finish_reason").empty())
          finish = choice.member_str("finish_reason");
        const auto* delta = choice.find("delta");
        if (!delta)
          continue;
        content += delta->member_str("content");
        reasoning += delta->member_str("reasoning_content");
        if (const auto* found = delta->find("tool_calls"))
          AppendToolDeltas(calls, *found, stream);
      }
    }
    Expect(backend.last_request.constrained_tools,
           "Flint tool requests keep the grammar path");
    Expect(finish == "tool_calls", "Flint calls finish as tool_calls");
    Expect(calls.size() == 1, "the Flint call is parsed once");
    Expect(content.empty(), "Flint call markup never leaks into content");
    Expect(reasoning == "I will run it.",
           "Flint reasoning reaches reasoning_content");
    if (calls.size() != 1)
      continue;
    const auto& function = *calls[0].find("function");
    const auto arguments =
        superroc::json::parse(function.member_str("arguments"));
    Expect(function.member_str("name") == "shell",
           "the Flint tool name is preserved");
    Expect(arguments.member_str("cmd") == "echo \"hi",
           "the Flint raw string argument is preserved");
  }
}

void TestLfm2RequiredCallNeverLeaksAsContent() {
  // The required-call render prefills <|tool_call_start|> into the prompt,
  // so the model writes only the pythonic body: "[get_weather(...)]" plus
  // <|tool_call_end|>, with no opener in the output. Every transport must
  // serve that as a tool call and no content, exactly as the buffered Chat
  // parse (which restores the prefix) already does.
  FakeBackend backend;
  backend.lfm2 = true;
  backend.pieces = {"[get_weather(city='Paris')]", "<|tool_call_end|>"};
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"weather in Paris?"}],
      "tool_choice":"required",
      "tools":[{"type":"function","function":{
        "name":"get_weather",
        "description":"Current weather",
        "parameters":{"type":"object",
          "properties":{"city":{"type":"string"}},
          "required":["city"]}}}]
    })";
  for (const bool stream : {false, true}) {
    auto request = superroc::json::parse(body);
    request["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
    Expect(response.status == 200, "the LFM2 required call is accepted");
    std::string content;
    std::string finish;
    std::vector<superroc::json::Value> calls;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      const auto& choice = output.find("choices")->items()[0];
      finish = choice.member_str("finish_reason");
      const auto& message = *choice.find("message");
      if (const auto* text = message.find("content"); text && text->is_string())
        content = text->str();
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
    } else {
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
        const auto event = superroc::json::parse(payload);
        const auto* choices = event.find("choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice = choices->items()[0];
        if (!choice.member_str("finish_reason").empty())
          finish = choice.member_str("finish_reason");
        const auto* delta = choice.find("delta");
        if (!delta)
          continue;
        content += delta->member_str("content");
        if (const auto* found = delta->find("tool_calls"))
          AppendToolDeltas(calls, *found, stream);
      }
    }
    Expect(finish == "tool_calls",
           "a required LFM2 call finishes as tool_calls");
    Expect(content.find("[get_weather") == std::string::npos &&
               content.find("<|tool_call_end|>") == std::string::npos,
           "the pythonic call text never reaches Chat content");
    Expect(calls.size() == 1, "the LFM2 required call is emitted once");
    if (calls.size() == 1) {
      const auto& function = *calls[0].find("function");
      Expect(function.member_str("name") == "get_weather",
             "the LFM2 call keeps its name");
      const auto arguments =
          superroc::json::parse(function.member_str("arguments"));
      Expect(arguments.member_str("city") == "Paris",
             "the LFM2 call keeps its argument");
    }
  }

  // Responses builds its items from the same filter, so a buffered reply
  // must not gain an assistant message carrying the raw call either.
  for (const bool stream : {false, true}) {
    auto request = superroc::json::parse(body);
    request["stream"] = stream;
    superroc::server::ChatRequest chat;
    Expect(!superroc::server::ParseOpenAiResponseControls(request, &chat),
           "the LFM2 Responses request parses");
    const auto response = superroc::server::CreateOpenAiResponse(
        Request(request.dump()), backend, chat, 256, {}, stream);
    Expect(response.status == 200, "the LFM2 Responses request is accepted");
    std::string message_text;
    std::size_t function_calls = 0;
    const auto collect = [&](const superroc::json::Value& completed) {
      for (const auto& item : completed.find("output")->items()) {
        if (item.member_str("type") == "function_call")
          ++function_calls;
        if (item.member_str("type") != "message")
          continue;
        for (const auto& part : item.find("content")->items())
          message_text += part.member_str("text");
      }
    };
    if (!stream) {
      collect(superroc::json::parse(response.body));
    } else {
      response.streaming_body([&](std::string_view chunk) {
        auto pos = chunk.find("data: ");
        if (pos == std::string_view::npos ||
            chunk.substr(pos + 6).starts_with("[DONE]"))
          return true;
        auto event = superroc::json::parse(chunk.substr(pos + 6));
        if (event.member_str("type") == "response.output_text.delta")
          message_text += event.member_str("delta");
        if (event.member_str("type") == "response.completed")
          collect(*event.find("response"));
        return true;
      });
    }
    Expect(function_calls == 1,
           "the Responses adapter reports the required call");
    Expect(message_text.find("[get_weather") == std::string::npos &&
               message_text.find("<|tool_call_end|>") == std::string::npos,
           "the Responses message never carries the pythonic call text");
  }
}

void TestMuseToolRecipientMatchesBothTransports() {
  // With tools off, a tool-recipient channel body is content in the buffered
  // parse. The stream must keep the same bytes: the Muse filter routes by
  // recipient alone, so it dropped the body up to <|eom|> instead.
  FakeBackend backend;
  backend.muse = true;
  backend.pieces = {
      "<|start|>assistant to=functions.lookup<|message|>{\"q\":1}<|eom|>",
      "<|start|>assistant<|message|>Answer<|eot|>"};
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"look it up"}],
      "tools":[{"type":"function","function":{
        "name":"lookup",
        "description":"Lookup",
        "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}],
      "tool_choice":"none"
    })";
  auto serve = [&](bool stream) {
    auto request = superroc::json::parse(body);
    request["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
    Expect(response.status == 200, "the Muse request is accepted");
    std::string content;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      content = output.find("choices")->items()[0].find("message")->member_str(
          "content");
    } else {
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
        const auto event = superroc::json::parse(payload);
        const auto* choices = event.find("choices");
        if (!choices || choices->empty())
          continue;
        const auto* delta = choices->items()[0].find("delta");
        if (delta)
          content += delta->member_str("content");
      }
    }
    return content;
  };
  const auto buffered = serve(false);
  const auto streamed = serve(true);
  Expect(buffered == "{\"q\":1}Answer",
         "a tool-recipient body is content when tools are off");
  Expect(streamed == buffered,
         "the Muse stream keeps the bytes the buffered parse keeps");
}

void TestMuseDoubledToolNameIsReadOnce() {
  // Glimmer 1.5 at times writes a plain tool's name as its own group. The
  // client gets the name it offered, and the values get their declared types.
  struct Case {
    std::string written, offered, expected;
    bool typed;
  };
  const std::vector<Case> cases = {
      {"read.read", R"("read")", "read", true},
      {"read", R"("read")", "read", true},
      {"read.read", R"("read.read")", "read.read", true},
      {"read.write", R"("read")", "read.write", false},
      {"view.view", R"("read")", "view.view", false},
      {"a.b.a.b", R"("a.b")", "a.b", true}};
  for (const auto& item : cases)
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.muse = true;
      backend.native_tools = true;
      backend.pieces = {"<|start|>assistant to=" + item.written +
                        "<|message|><atem:function_calls>\n<atem:invoke "
                        "name=\"" +
                        item.written +
                        "\">\n<atem:parameter name=\"line\">12"
                        "</atem:parameter>\n</atem:invoke>\n"
                        "</atem:function_calls><|eot|>"};
      const std::string body =
          std::string(R"({"model":"test-model","stream":)") +
          (stream ? "true" : "false") +
          R"(,"messages":[{"role":"user","content":"go"}],"tools":[{"type":"function","function":{"name":)" +
          item.offered +
          R"(,"parameters":{"type":"object","properties":{"line":{"type":"integer"}}}}}]})";
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body), backend);
      Expect(response.status == 200, "the request is accepted");
      const std::string label = item.written + (stream ? " streamed" : "");
      std::string reply = response.body;
      if (stream)
        response.streaming_body([&](std::string_view part) {
          reply += part;
          return true;
        });
      Expect(
          reply.find("\"name\":\"" + item.expected + "\"") != std::string::npos,
          "the client gets the name " + item.expected + " for " + label);
      Expect(
          (reply.find("\\\"line\\\":12") != std::string::npos ||
           reply.find("\\\"line\\\": 12") != std::string::npos) == item.typed,
          "the value has its declared type for " + label);
    }
}

void TestMuseAtemNamesAreDecoded() {
  // The Glimmer 1.5 template escapes tool and parameter names (esc_attr), so
  // the model writes them escaped; the client must get the plain names.
  FakeBackend backend;
  backend.muse = true;
  backend.native_tools =
      true;  // the Glimmer runner parses ATEM after generation
  backend.pieces = {
      "<|start|>assistant to=lookup<|message|><atem:function_calls>\n"
      "<atem:invoke name=\"lookup\">\n"
      "<atem:parameter name=\"a&amp;b\">x &amp; y</atem:parameter>\n"
      "<atem:parameter name=\"&quot;q&quot;\">1</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls><|eot|>"};
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"look it up"}],
      "tools":[{"type":"function","function":{
        "name":"lookup",
        "description":"Lookup",
        "parameters":{"type":"object","properties":{
          "a&b":{"type":"string"},"\"q\"":{"type":"string"}}}}}]
    })";
  const auto response =
      superroc::server::HandleOpenAiChat(Request(body), backend);
  Expect(response.status == 200, "the Muse tool request is accepted");
  const auto output = superroc::json::parse(response.body);
  const auto* calls =
      output.find("choices")->items()[0].find("message")->find("tool_calls");
  Expect(calls != nullptr && calls->size() == 1, "one tool call is parsed");
  if (calls == nullptr || calls->size() != 1) {
    return;
  }
  const auto& function = *calls->items()[0].find("function");
  Expect(function.member_str("name") == "lookup", "the tool name is kept");
  const auto arguments =
      superroc::json::parse(function.member_str("arguments"));
  Expect(
      arguments.find("a&b") != nullptr && arguments.find("a&amp;b") == nullptr,
      "an escaped parameter name reaches the client decoded");
  Expect(arguments.find("\"q\"") != nullptr,
         "a quoted parameter name reaches the client decoded");
  Expect(arguments.member_str("a&b") == "x &amp; y",
         "the parameter value is passed through as the model wrote it");
}

void TestMuseCallsAreSentWhileTheyAreWritten() {
  const std::string text =
      "<|start|>assistant to=self<|message|>Two files.<|eom|>"
      "<|start|>assistant to=write<|message|><atem:function_calls>\n"
      "<atem:invoke name=\"write\">\n"
      "<atem:parameter name=\"mode\">420</atem:parameter>\n"
      "<atem:parameter name=\"text\">" +
      std::string(200, 'x') +
      "\n\"q\" \\ </atem:para <b>\xC3\xAB</atem:parameter>\n"
      "</atem:invoke>\n"
      "<atem:invoke name=\"write\">\n"
      "<atem:parameter name=\"text\">b</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls><|eot|>";
  std::list<FakeBackend> backends;  // A streamed body reads its backend.
  const auto serve = [&](std::size_t chunk, std::string_view reply) {
    FakeBackend& backend = backends.emplace_back();
    backend.muse = true;
    backend.native_tools = true;
    for (std::size_t at = 0; at < reply.size(); at += chunk)
      backend.pieces.push_back(std::string(reply.substr(at, chunk)));
    if (!reply.ends_with("<|eot|>"))
      backend.finish_reason =
          superroc::server::TextGenerationBackend::FinishReason::kLength;
    auto body = superroc::json::parse(R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"write two files"}],
      "tools":[{"type":"function","function":{
        "name":"write","description":"Write",
        "parameters":{"type":"object","properties":{
          "text":{"type":"string"},"mode":{"type":"integer"}}}}}]})");
    body["stream"] = chunk < reply.size();
    return superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  };
  const auto whole = superroc::json::parse(serve(text.size(), text).body);
  const auto& calls = whole.find("choices")
                          ->items()[0]
                          .find("message")
                          ->find("tool_calls")
                          ->items();
  Expect(calls.size() == 2, "both calls are read from the whole reply");
  const auto streamed = [&](std::size_t chunk, std::string_view reply) {
    std::vector<std::string> arguments;
    std::size_t pieces = 0;
    std::string sent;
    serve(chunk, reply).streaming_body([&](std::string_view part) {
      sent += part;
      return true;
    });
    for (std::size_t at = 0;
         (at = sent.find("data: {", at)) != std::string::npos;) {
      const auto end = sent.find('\n', at);
      const auto event =
          superroc::json::parse(sent.substr(at + 6, end - at - 6));
      at = end;
      const auto* choices = event.find("choices");
      if (!choices || choices->empty())
        continue;
      const auto* delta = choices->items()[0].find("delta");
      const auto* found = delta ? delta->find("tool_calls") : nullptr;
      if (!found)
        continue;
      ++pieces;
      for (const auto& call : found->items()) {
        const auto index =
            static_cast<std::size_t>(call.find("index")->as_double(0));
        if (index == arguments.size())
          arguments.emplace_back();
        arguments.at(index) += call.find("function")->member_str("arguments");
      }
    }
    return std::pair(pieces, arguments);
  };
  for (const std::size_t chunk : {1U, 2U, 3U, 5U, 7U, 64U}) {
    const auto [pieces, arguments] = streamed(chunk, text);
    // Two calls; the first starts once 128 bytes of it are written.
    Expect(pieces > (chunk < 64 ? 12U : 2U),
           "a Muse call arrives piece by piece");
    Expect(
        arguments.size() == 2 &&
            arguments[0] ==
                calls[0].find("function")->member_str("arguments") &&
            arguments[1] == calls[1].find("function")->member_str("arguments"),
        "the pieces of a Muse call join to the whole call");
  }
  // Wherever the token limit cuts the reply, what was sent is the start of the
  // whole call.
  const auto first = calls[0].find("function")->member_str("arguments");
  for (std::size_t cut = 60; cut < text.size(); cut += 9) {
    const auto [pieces, arguments] = streamed(4, text.substr(0, cut));
    Expect(arguments.empty() || first.starts_with(arguments[0]),
           "a cut Muse call is the start of the whole one");
  }
}

void TestMuseSpacedSelfRecipientIsNotATool() {
  // A model that writes " self" (a space before the recipient) still names
  // the reasoning channel; read as a tool recipient it emptied the reply.
  FakeBackend backend;
  backend.muse = true;
  backend.native_tools = true;
  backend.pieces = {
      "<|start|>assistant to= self<|message|>The answer is 391.<|eot|>"};
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"What is 17*23?"}],
      "tools":[{"type":"function","function":{
        "name":"lookup",
        "description":"Lookup",
        "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
    })";
  const auto response =
      superroc::server::HandleOpenAiChat(Request(body), backend);
  Expect(response.status == 200, "the spaced-recipient request is accepted");
  const auto output = superroc::json::parse(response.body);
  const auto& message = *output.find("choices")->items()[0].find("message");
  const auto* calls = message.find("tool_calls");
  Expect(calls == nullptr || calls->size() == 0,
         "a spaced self recipient is not a tool call");
  Expect(
      message.member_str("content") + message.member_str("reasoning_content") ==
          "The answer is 391.",
      "a spaced self recipient keeps its text");
}

void TestFlintArgValueKeepsDataNewlines() {
  // Flint frames a parameter as <arg_key>K</arg_key><arg_value>V</arg_value>
  // with no newline framing, so a value that begins and ends with a newline
  // is data: a file write must not lose its leading blank line or its final
  // newline.
  const std::vector<std::string> pieces = {
      "<tool_call>write<arg_key>text</arg_key><arg_value>", "\nhi\n",
      "</arg_value></tool_call>"};
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"write hi"}],
      "tools":[{"type":"function","function":{
        "name":"write",
        "description":"Write a file",
        "parameters":{"type":"object",
          "properties":{"text":{"type":"string"}},
          "required":["text"]}}}]
    })";
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.tool_format =
        superroc::sampling::JsonConstraint::ToolFormat::kFlint;
    backend.native_tools = false;
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kAuto;
    backend.pieces = pieces;
    auto request = superroc::json::parse(body);
    request["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
    Expect(response.status == 200, "the Flint write request is accepted");
    std::string finish, content;
    std::vector<superroc::json::Value> calls;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      const auto& choice = output.find("choices")->items()[0];
      finish = choice.member_str("finish_reason");
      const auto& message = *choice.find("message");
      if (const auto* text = message.find("content"); text && text->is_string())
        content = text->str();
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
    } else {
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
        const auto event = superroc::json::parse(payload);
        const auto* choices = event.find("choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice = choices->items()[0];
        if (!choice.member_str("finish_reason").empty())
          finish = choice.member_str("finish_reason");
        const auto* delta = choice.find("delta");
        if (!delta)
          continue;
        content += delta->member_str("content");
        if (const auto* found = delta->find("tool_calls"))
          AppendToolDeltas(calls, *found, stream);
      }
    }
    Expect(finish == "tool_calls", "the Flint write finishes as tool_calls");
    Expect(content.empty(), "the Flint call markup never reaches content");
    Expect(calls.size() == 1, "the Flint write is parsed once");
    if (calls.size() != 1)
      continue;
    const auto arguments = superroc::json::parse(
        calls[0].find("function")->member_str("arguments"));
    Expect(arguments.member_str("text") == "\nhi\n",
           "an <arg_value> keeps the newlines it is written with");
  }
}

void TestMiniCpm5StructuredToolCalls() {
  // The served auto reply. City and unit are strings in the wired schema;
  // required is city only. Text before the opener stays content.
  const std::string call =
      "<function name=\"get_weather\"><param name=\"city\">Paris</param>"
      "<param name=\"unit\">celsius</param></function>";
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"What is the weather in Paris?"}],
      "tools":[{"type":"function","function":{
        "name":"get_weather",
        "description":"Get the current weather for a city",
        "parameters":{"type":"object",
          "properties":{"city":{"type":"string"},
                        "unit":{"type":"string","enum":["celsius","fahrenheit"]}},
          "required":["city"]}}}]
    })";
  const auto run = [&](std::string text, bool stream, const char* choice,
                       FakeBackend::InitialOutputState initial) {
    FakeBackend backend;
    backend.tool_format =
        superroc::sampling::JsonConstraint::ToolFormat::kMiniCpm5;
    backend.native_tools = false;
    backend.initial_output_state_override = initial;
    backend.pieces = {std::move(text)};
    auto request = superroc::json::parse(body);
    request["stream"] = stream;
    request["tool_choice"] = choice;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
    Expect(response.status == 200, "MiniCPM5 tool request is accepted");
    std::string finish, content;
    std::vector<superroc::json::Value> calls;
    std::string output;
    if (!stream) {
      output = response.body;
      const auto parsed = superroc::json::parse(output);
      const auto& choice_json = parsed.find("choices")->items()[0];
      finish = choice_json.member_str("finish_reason");
      const auto& message = *choice_json.find("message");
      const auto* content_value = message.find("content");
      if (content_value != nullptr && content_value->is_string())
        content = content_value->str();
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
    } else {
      response.streaming_body([&](std::string_view part) {
        output.append(part);
        return true;
      });
      std::size_t cursor = 0;
      while ((cursor = output.find("data: ", cursor)) != std::string::npos) {
        const auto begin = cursor + 6;
        cursor = output.find('\n', begin);
        const auto payload = output.substr(begin, cursor - begin);
        if (payload == "[DONE]")
          break;
        const auto event = superroc::json::parse(payload);
        const auto* choices = event.find("choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice_json = choices->items()[0];
        if (!choice_json.member_str("finish_reason").empty())
          finish = choice_json.member_str("finish_reason");
        const auto* delta = choice_json.find("delta");
        if (!delta)
          continue;
        content += delta->member_str("content");
        if (const auto* found = delta->find("tool_calls"))
          AppendToolDeltas(calls, *found, stream);
      }
    }
    Expect(output.find("<function") == std::string::npos,
           "MiniCPM5 call markup never reaches the client");
    Expect(finish == "tool_calls", "MiniCPM5 calls finish as tool_calls");
    Expect(calls.size() == 1, "the MiniCPM5 call is parsed once");
    if (calls.size() != 1)
      return content;
    const auto& function = *calls[0].find("function");
    Expect(function.member_str("name") == "get_weather",
           "the MiniCPM5 tool name is get_weather");
    Expect(function.member_str("arguments") ==
               R"({"city":"Paris","unit":"celsius"})",
           "MiniCPM5 arguments keep the wired string types");
    return content;
  };
  using Initial = FakeBackend::InitialOutputState;
  for (const bool stream : {false, true}) {
    const auto content = run(call, stream, "auto", Initial::kContent);
    Expect(content.empty(), "the auto reply leaves content empty");
    const auto prefixed =
        run("Look up Paris. " + call, stream, "auto", Initial::kContent);
    Expect(prefixed == "Look up Paris. ",
           "text before the MiniCPM5 call stays content");
    const auto required = run(call, stream, "required", Initial::kContent);
    Expect(required.empty(), "a required MiniCPM5 call is not a 502");
    // Thinking-on serves from a prefilled <think>. The same bytes are the
    // implicit reasoning boundary when the model never writes </think>.
    const auto reasoned = run(call, stream, "auto", Initial::kReasoning);
    Expect(reasoned.empty(),
           "a MiniCPM5 call in the reasoning phase is not content");
  }
}

struct NorthReply {
  std::string content;
  std::string reasoning;
  std::vector<std::string> calls;
};

NorthReply CollectNorthReply(superroc::server::HttpResponse& response,
                             bool stream) {
  NorthReply reply;
  if (!stream) {
    Expect(response.status == 200, "North equality request is accepted");
    const auto parsed = superroc::json::parse(response.body);
    const auto& message = *parsed.find("choices")->items()[0].find("message");
    const auto* content_value = message.find("content");
    if (content_value != nullptr && content_value->is_string())
      reply.content = content_value->str();
    const auto* reasoning_value = message.find("reasoning_content");
    if (reasoning_value != nullptr && reasoning_value->is_string())
      reply.reasoning = reasoning_value->str();
    if (const auto* found = message.find("tool_calls")) {
      for (const auto& call : found->items()) {
        const auto& function = *call.find("function");
        reply.calls.push_back(function.member_str("name") + "\n" +
                              function.member_str("arguments"));
      }
    }
    return reply;
  }
  Expect(response.status == 200, "North equality stream is accepted");
  std::string output;
  response.streaming_body([&](std::string_view part) {
    output.append(part);
    return true;
  });
  std::vector<superroc::json::Value> calls;
  std::size_t cursor = 0;
  while ((cursor = output.find("data: ", cursor)) != std::string::npos) {
    const auto begin = cursor + 6;
    cursor = output.find('\n', begin);
    const auto payload = output.substr(begin, cursor - begin);
    if (payload == "[DONE]")
      break;
    const auto event = superroc::json::parse(payload);
    const auto* choices = event.find("choices");
    if (!choices || choices->empty())
      continue;
    const auto* delta = choices->items()[0].find("delta");
    if (!delta)
      continue;
    reply.content += delta->member_str("content");
    reply.reasoning += delta->member_str("reasoning_content");
    if (const auto* found = delta->find("tool_calls"))
      AppendToolDeltas(calls, *found, true);
  }
  for (const auto& call : calls) {
    const auto* function = call.find("function");
    if (function == nullptr)
      continue;
    reply.calls.push_back(function->member_str("name") + "\n" +
                          function->member_str("arguments"));
  }
  return reply;
}

NorthReply RunNorthReply(std::string_view text, bool stream,
                         std::vector<std::string> pieces, bool with_tools,
                         const char* choice,
                         FakeBackend::InitialOutputState initial,
                         FakeBackend::FinishReason finish) {
  FakeBackend backend;
  backend.tool_format =
      superroc::sampling::JsonConstraint::ToolFormat::kCohere2Moe;
  backend.native_tools = true;
  backend.initial_output_state_override = initial;
  backend.finish_reason = finish;
  if (pieces.empty())
    backend.pieces = {std::string(text)};
  else
    backend.pieces = std::move(pieces);
  std::string body =
      R"({"model":"test-model","messages":[{"role":"user","content":"go"}])";
  if (with_tools) {
    body +=
        R"(,"tools":[{"type":"function","function":{"name":"get_weather",)"
        R"("description":"Get the current weather for a city",)"
        R"("parameters":{"type":"object","properties":{"city":{"type":"string"},)"
        R"("unit":{"type":"string"}},"required":["city"]}}},)"
        R"({"type":"function","function":{"name":"add",)"
        R"("description":"Add two numbers",)"
        R"("parameters":{"type":"object","properties":{"x":{"type":"number"},)"
        R"("y":{"type":"number"}},"required":["x"]}}}])";
  }
  body += R"(,"stream":)";
  body += stream ? "true" : "false";
  body += R"(,"tool_choice":")";
  body += choice;
  body += "\"}";
  auto response =
      superroc::server::HandleOpenAiChat(Request(std::move(body)), backend);
  return CollectNorthReply(response, stream);
}

bool SameNorthReply(const NorthReply& left, const NorthReply& right) {
  return left.content == right.content && left.reasoning == right.reasoning &&
         left.calls == right.calls;
}

void ExpectNorthBufferedEqualsStream(std::string_view name,
                                     std::string_view text, bool with_tools,
                                     const char* choice,
                                     FakeBackend::InitialOutputState initial,
                                     FakeBackend::FinishReason finish) {
  const NorthReply buffered =
      RunNorthReply(text, false, {}, with_tools, choice, initial, finish);
  const auto check = [&](const std::vector<std::string>& pieces,
                         std::string_view how) {
    const NorthReply streamed =
        RunNorthReply(text, true, pieces, with_tools, choice, initial, finish);
    if (!SameNorthReply(buffered, streamed)) {
      std::cerr << name << " " << how << " buffered content=["
                << buffered.content << "] stream content=[" << streamed.content
                << "] buffered reasoning=[" << buffered.reasoning
                << "] stream reasoning=[" << streamed.reasoning << "]\n";
      Expect(false, std::string(name) + " " + std::string(how));
    }
  };
  check({std::string(text)}, "whole");
  for (std::size_t at = 0; at <= text.size(); ++at) {
    check({std::string(text.substr(0, at)), std::string(text.substr(at))},
          "split");
  }
  for (const std::size_t width : {1U, 2U, 3U, 7U, 64U}) {
    std::vector<std::string> pieces;
    for (std::size_t at = 0; at < text.size(); at += width) {
      pieces.emplace_back(text.substr(at, width));
    }
    if (pieces.empty())
      pieces.emplace_back();
    check(pieces, "chunks");
  }
}

void TestNorthReplyEquality() {
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  const std::string call =
      "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
      "\"get_weather\", \"parameters\": {\"city\": \"Paris\", \"unit\": "
      "\"celsius\"}}]<|END_ACTION|>";
  const std::string two =
      "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
      "\"get_weather\", \"parameters\": {\"city\": \"Paris\"}}, "
      "{\"tool_call_id\": \"1\", \"tool_name\": \"add\", \"parameters\": "
      "{\"x\": 1, \"y\": 2}}]<|END_ACTION|>";
  const std::string marked =
      "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
      "\"get_weather\", \"parameters\": {\"city\": "
      "\"Paris<|END_ACTION|>\\\"\\\\\"}}]<|END_ACTION|>";

  ExpectNorthBufferedEqualsStream(
      "text before and after one call",
      "<|START_TEXT|>before<|END_TEXT|> mid " + call +
          " after <|START_TEXT|>tail<|END_TEXT|>",
      true, "auto", Initial::kContent, Finish::kStop);
  {
    const auto reply = RunNorthReply(
        "<|START_TEXT|>before<|END_TEXT|> mid " + call +
            " after <|START_TEXT|>tail<|END_TEXT|>",
        false, {}, true, "auto", Initial::kContent, Finish::kStop);
    Expect(reply.content == "before mid  after tail",
           "text before, between, and after the call stays content");
    Expect(reply.calls.size() == 1, "the surrounded call is parsed once");
  }

  ExpectNorthBufferedEqualsStream("two calls in one block", two, true, "auto",
                                  Initial::kContent, Finish::kStop);
  {
    const auto reply = RunNorthReply(two, false, {}, true, "auto",
                                     Initial::kContent, Finish::kStop);
    Expect(reply.calls.size() == 2, "two calls in one block are both parsed");
  }

  ExpectNorthBufferedEqualsStream("marker in string", marked, true, "auto",
                                  Initial::kContent, Finish::kStop);
  {
    const auto reply = RunNorthReply(marked, false, {}, true, "auto",
                                     Initial::kContent, Finish::kStop);
    Expect(reply.calls.size() == 1, "the marker-in-string call is parsed");
    if (reply.calls.size() == 1) {
      Expect(reply.calls[0].find("<|END_ACTION|>") != std::string::npos,
             "the closing marker inside the string stays in the argument");
    }
  }

  ExpectNorthBufferedEqualsStream(
      "call cut by the token limit",
      "<|START_TEXT|>before<|END_TEXT|><|START_ACTION|>[{\"tool_call_id\": "
      "\"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": "
      "\"Par",
      true, "auto", Initial::kContent, Finish::kLength);
  {
    const auto reply = RunNorthReply(
        "<|START_TEXT|>before<|END_TEXT|><|START_ACTION|>[{\"tool_call_id\": "
        "\"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": "
        "\"Par",
        false, {}, true, "auto", Initial::kContent, Finish::kLength);
    Expect(reply.calls.empty(), "the cut call completes no call");
    Expect(reply.content == "before", "text before the cut call stays content");
  }

  ExpectNorthBufferedEqualsStream("no tools with an action block", call, false,
                                  "auto", Initial::kContent, Finish::kStop);
  {
    const auto reply = RunNorthReply(call, false, {}, false, "auto",
                                     Initial::kContent, Finish::kStop);
    Expect(reply.calls.empty(), "no tools means the action is not a call");
    Expect(reply.content == call,
           "with no tools the action block stays in the content");
  }

  ExpectNorthBufferedEqualsStream("tool_choice none with an action block", call,
                                  true, "none", Initial::kContent,
                                  Finish::kStop);
  {
    const auto reply = RunNorthReply(call, false, {}, true, "none",
                                     Initial::kContent, Finish::kStop);
    Expect(reply.calls.empty(), "tool_choice none does not parse a call");
    Expect(reply.content == call,
           "with tool_choice none the action block stays in the content");
  }

  ExpectNorthBufferedEqualsStream(
      "reasoning then call then text",
      "check the sky<|END_THINKING|>" + call + "<|START_TEXT|>done<|END_TEXT|>",
      true, "auto", Initial::kReasoning, Finish::kStop);
  {
    const auto reply = RunNorthReply("check the sky<|END_THINKING|>" + call +
                                         "<|START_TEXT|>done<|END_TEXT|>",
                                     false, {}, true, "auto",
                                     Initial::kReasoning, Finish::kStop);
    Expect(reply.reasoning == "check the sky",
           "thinking before the call is reasoning_content");
    Expect(reply.content == "done", "text after the call stays content");
    Expect(reply.calls.size() == 1, "the reasoned call is parsed once");
  }

  const auto scans = superroc::tokenization::ScanNorthToolCalls(
      "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
      "\"get_weather\", \"parameters\": {\"city\": "
      "\"Paris<|END_ACTION|>\\\"\\\\\"}}]<|END_ACTION|>");
  Expect(scans.size() == 1 && scans.front().complete,
         "the scan keeps a call whose string holds the closing marker");
}

void TestNorthStructuredToolCalls() {
  // The served reply forms: a JSON array in an action block, thinking in
  // a thinking block, the answer in a text block.
  const std::string call =
      "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
      "\"get_weather\", \"parameters\": {\"city\": \"Paris\", \"unit\": "
      "\"celsius\"}}]<|END_ACTION|>";
  const std::string body = R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"What is the weather in Paris?"}],
      "tools":[{"type":"function","function":{
        "name":"get_weather",
        "description":"Get the current weather for a city",
        "parameters":{"type":"object",
          "properties":{"city":{"type":"string"},
                        "unit":{"type":"string","enum":["celsius","fahrenheit"]}},
          "required":["city"]}}}]
    })";
  struct Summary {
    std::string content;
    std::vector<superroc::json::Value> calls;
  };
  const auto run = [&](std::string text, bool stream, const char* choice,
                       FakeBackend::InitialOutputState initial,
                       FakeBackend::FinishReason finish, std::string* reasoning,
                       std::vector<std::string> pieces = {}) {
    FakeBackend backend;
    backend.tool_format =
        superroc::sampling::JsonConstraint::ToolFormat::kCohere2Moe;
    backend.native_tools = true;
    backend.initial_output_state_override = initial;
    backend.finish_reason = finish;
    backend.pieces = pieces.empty() ? std::vector<std::string>{std::move(text)}
                                    : std::move(pieces);
    auto request = superroc::json::parse(body);
    request["stream"] = stream;
    request["tool_choice"] = choice;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
    Expect(response.status == 200, "North tool request is accepted");
    std::string finish_reason, content;
    std::vector<superroc::json::Value> calls;
    std::string output;
    if (!stream) {
      output = response.body;
      const auto parsed = superroc::json::parse(output);
      const auto& choice_json = parsed.find("choices")->items()[0];
      finish_reason = choice_json.member_str("finish_reason");
      const auto& message = *choice_json.find("message");
      const auto* content_value = message.find("content");
      if (content_value != nullptr && content_value->is_string())
        content = content_value->str();
      if (reasoning != nullptr) {
        const auto* value = message.find("reasoning_content");
        if (value != nullptr && value->is_string())
          *reasoning = value->str();
      }
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
    } else {
      response.streaming_body([&](std::string_view part) {
        output.append(part);
        return true;
      });
      std::size_t cursor = 0;
      while ((cursor = output.find("data: ", cursor)) != std::string::npos) {
        const auto begin = cursor + 6;
        cursor = output.find('\n', begin);
        const auto payload = output.substr(begin, cursor - begin);
        if (payload == "[DONE]")
          break;
        const auto event = superroc::json::parse(payload);
        const auto* choices = event.find("choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice_json = choices->items()[0];
        if (!choice_json.member_str("finish_reason").empty())
          finish_reason = choice_json.member_str("finish_reason");
        const auto* delta = choice_json.find("delta");
        if (!delta)
          continue;
        content += delta->member_str("content");
        if (reasoning != nullptr)
          *reasoning += delta->member_str("reasoning_content");
        if (const auto* found = delta->find("tool_calls"))
          AppendToolDeltas(calls, *found, stream);
      }
    }
    Expect(output.find("<|START_ACTION|>") == std::string::npos,
           "North call markup never reaches the client");
    Expect(output.find("<|END_THINKING|>") == std::string::npos,
           "North thinking markup never reaches the client");
    return std::pair{finish_reason, Summary{content, calls}};
  };
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  for (const bool stream : {false, true}) {
    std::string reasoning;
    const auto [finish, summary] =
        run(call, stream, "auto", Initial::kContent, Finish::kStop, &reasoning);
    Expect(finish == "tool_calls", "North calls finish as tool_calls");
    Expect(summary.content.empty(), "the auto reply leaves content empty");
    Expect(summary.calls.size() == 1, "the North call is parsed once");
    if (summary.calls.size() == 1) {
      const auto& function = *summary.calls[0].find("function");
      Expect(function.member_str("name") == "get_weather",
             "the North tool name is get_weather");
      Expect(function.member_str("arguments") ==
                 R"({"city":"Paris","unit":"celsius"})",
             "North arguments keep the JSON values");
    }
    const auto prefixed =
        run("<|START_TEXT|>Look up Paris.<|END_TEXT|>" + call, stream, "auto",
            Initial::kContent, Finish::kStop, nullptr);
    Expect(prefixed.second.content == "Look up Paris.",
           "text before the North call stays content");
    Expect(prefixed.first == "tool_calls", "the prefixed call still finishes");
    const auto required = run(call, stream, "required", Initial::kContent,
                              Finish::kStop, nullptr);
    Expect(required.first == "tool_calls",
           "a required North call is not a 502");
    // Thinking on serves inside the opened thinking block.
    std::string thought;
    const auto reasoned =
        run("check the sky<|END_THINKING|>" + call, stream, "auto",
            Initial::kReasoning, Finish::kStop, &thought);
    Expect(reasoned.first == "tool_calls", "the reasoned call finishes");
    Expect(thought == "check the sky", "thinking becomes reasoning_content");
    Expect(reasoned.second.content.empty(),
           "a North call after thinking is not content");
    // A call that starts before the thinking block closes ends thinking.
    std::string implicit_thought;
    const auto implicit =
        run("check the sky" + call, stream, "auto", Initial::kReasoning,
            Finish::kStop, &implicit_thought);
    Expect(implicit.first == "tool_calls",
           "the implicit-boundary call finishes");
    Expect(implicit_thought == "check the sky",
           "thinking before the call is reasoning_content");
    // A plain answer: text block becomes content, thinking reasoning.
    std::string answer_thought;
    const auto answer =
        run("plan<|END_THINKING|><|START_TEXT|>The answer.<|END_TEXT|>", stream,
            "auto", Initial::kReasoning, Finish::kStop, &answer_thought);
    Expect(answer.first == "stop", "a North text answer finishes as stop");
    Expect(answer.second.content == "The answer.",
           "the text block becomes content");
    Expect(answer_thought == "plan", "the thinking block is reasoning_content");
    // A reply cut by the token limit inside the action block completes no
    // call and shows no markup.
    const auto cut =
        run("<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
            "\"get_weather\", \"parameters\": {\"city\": \"Par",
            stream, "auto", Initial::kContent, Finish::kLength, nullptr);
    Expect(cut.first == "length", "the cut reply finishes as length");
    Expect(cut.second.calls.empty(), "the cut reply completes no call");
    Expect(cut.second.content.empty(), "the cut action block is not content");
  }
  // The same reply in token-sized pieces, with tags split across pieces:
  // the streamed fields still match the buffered parse byte for byte.
  std::string split_thought;
  const auto split =
      run("", true, "auto", Initial::kReasoning, Finish::kStop, &split_thought,
          {"check the sky<|END_THINK",
           "ING|><|START_ACTION|>[{\"tool_call_id\": "
           "\"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": "
           "\"Paris\", \"unit\": \"celsius\"}}]<|END_AC",
           "TION|>"});
  Expect(split.first == "tool_calls", "the split-piece call finishes");
  Expect(split_thought == "check the sky",
         "split thinking becomes reasoning_content");
  Expect(split.second.content.empty(), "the split call is not content");
  Expect(split.second.calls.size() == 1, "the split call is parsed once");
  std::string split_answer_thought;
  const auto split_answer = run(
      "", true, "auto", Initial::kReasoning, Finish::kStop,
      &split_answer_thought,
      {"plan<|END_THINKING|>", "<|START_TEX", "T|>The answer.<|END_TEXT|>"});
  Expect(split_answer.first == "stop", "the split answer finishes as stop");
  Expect(split_answer.second.content == "The answer.",
         "the split text block becomes content");
  Expect(split_answer_thought == "plan",
         "the split thinking block is reasoning_content");
}

void TestBackendSamplingDefaults() {
  FakeBackend backend;
  backend.defaults = {
      .max_tokens = 37,
      .sampling = {.temperature = 0.25F},
  };

  const auto default_response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                                   backend);
  Expect(default_response.status == 200, "Defaulted request is accepted");
  Expect(backend.last_max_tokens == 37,
         "Backend max-token default reaches generation");
  Expect(backend.last_temperature > 0.24F && backend.last_temperature < 0.26F,
         "Backend temperature default reaches generation");

  const auto override_response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "max_tokens":11,
        "temperature":0
      })"),
                                                                    backend);
  Expect(override_response.status == 200, "Sampling override is accepted");
  Expect(backend.last_max_tokens == 11,
         "Explicit max tokens override the backend default");
  Expect(backend.last_temperature == 0.0F,
         "Explicit temperature overrides the backend default");
}

void TestModelSamplingDefaults() {
  using superroc::MakerModel;
  FakeBackend backend;
  backend.defaults.model = MakerModel::kQwen38;
  backend.defaults.supplied = {};
  auto constraint = std::make_shared<superroc::sampling::TokenConstraint>();
  constraint->grammar = superroc::sampling::JsonConstraint::Object();
  constraint->vocabulary =
      std::make_shared<superroc::sampling::ConstraintVocabulary>(
          2, [](std::uint32_t id) {
            return superroc::sampling::ConstraintVocabulary::Piece{
                .text = id == 0 ? "{}" : "", .stop = id == 1};
          });
  backend.defaults.sampling.constraint = constraint;
  auto send = [&](std::string fields) {
    const auto response = superroc::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}]" +
                fields + "}"),
        backend);
    Expect(response.status == 200, "Model default request accepted");
    Expect(backend.last_sampling.constraint ==
               backend.defaults.sampling.constraint,
           "Model presets preserve output constraints");
    return backend.last_sampling;
  };
  auto config = send("");
  Expect(config.temperature == 1.0F && config.top_p == 0.95F &&
             config.top_k == 20 && config.presence_penalty == 0.0F,
         "Qwen defaults follow thinking-on template");
  config = send(R"(,"chat_template_kwargs":{"enable_thinking":false})");
  Expect(config.temperature == 0.7F && config.top_p == 0.8F &&
             config.presence_penalty == 1.5F,
         "Request thinking-off selects its model preset");
  backend.reasoning_defaults_value.enabled = false;
  config = send(R"(,"temperature":null,"top_p":null,"presence_penalty":null)");
  Expect(config.temperature == 0.7F && config.presence_penalty == 1.5F,
         "Nulls inherit effective server thinking preset");
  config = send(R"(,"reasoning_effort":"high")");
  Expect(config.temperature == 1.0F && config.presence_penalty == 0.0F,
         "Effort enables thinking before sampling resolves");
  backend.defaults.sampling.temperature = 0.2F;
  backend.defaults.sampling.top_k = 0;
  backend.defaults.supplied.temperature = true;
  backend.defaults.supplied.top_k = true;
  config = send("");
  Expect(config.temperature == 0.2F && config.top_k == 0 &&
             config.top_p == 0.8F && config.presence_penalty == 1.5F,
         "Partial server override preserves other model defaults");
  config = send(R"(,"temperature":0,"presence_penalty":0,"top_k":40)");
  Expect(config.temperature == 0.0F && config.presence_penalty == 0.0F &&
             config.top_k == 40,
         "Explicit request zero overrides server and model presets");
  backend.defaults.model = MakerModel::kDeepSeekV4Flash;
  backend.defaults.supplied = {};
  for (const bool thinking : {false, true}) {
    backend.reasoning_defaults_value.enabled = thinking;
    config = send("");
    Expect(config.temperature == 1.0F && config.top_p == 0.95F &&
               config.top_k == 0 && config.min_p == 0.0F &&
               config.presence_penalty == 0.0F &&
               config.frequency_penalty == 0.0F &&
               config.repeat_penalty == 1.0F,
           "DeepSeek agentic defaults do not depend on reasoning");
  }
  backend.defaults.supplied = superroc::sampling::SamplingOverrides::All();
  config = send("");
  Expect(config.constraint == backend.defaults.sampling.constraint,
         "Explicit public-API configuration preserves its output constraint");
}

void TestCompleteToolDefinitionsReachTemplate() {
  FakeBackend backend;
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "messages":[{"role":"user","content":"Emit a value."}],
    "tools":[{"type":"function","function":{"parameters":{
      "type":"object","additionalProperties":false},"strict":true,
      "description":"","name":"emit"},
      "vendor":{"version":2}}]
  })"),
                                                           backend);
  Expect(response.status == 200 && backend.last_request.tools.size() == 1,
         "complete function definition reaches the backend");
  const auto& tool = backend.last_request.tools.front();
  Expect(
      tool.definition_json ==
          R"({"type":"function","function":{"parameters":{"type":"object","additionalProperties":false},"strict":true,"description":"","name":"emit"},"vendor":{"version":2}})",
      "Valid nested definitions retain every field and its original order");
  superroc::tokenization::ChatTemplateOptions options;
  options.enable_thinking = false;
  const auto rendered = superroc::tokenization::QwenChatTemplate::Render(
      backend.last_request.messages, backend.last_request.tools, options);
  Expect(
      rendered.has_value() &&
          rendered->find(
              R"({"type": "function", "function": {"parameters": {"type": "object", "additionalProperties": false}, "strict": true, "description": "", "name": "emit"}, "vendor": {"version": 2}})") !=
              std::string::npos,
      "Existing valid tool JSON is unchanged in the Qwen prompt");
}

void TestFlatToolFieldsReachTemplate() {
  for (const char* strict : {"true", "false", "null"}) {
    FakeBackend backend;
    auto body = superroc::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use f"}],
      "tools":[]
    })");
    auto function = superroc::json::parse(R"({
      "name":"f","description":"","parameters":{"type":"object","additionalProperties":false},
      "strict":null,"vendor":{"version":2}
    })");
    function["strict"] = superroc::json::parse(strict);
    auto flat = function;
    flat["type"] = "function";
    body["tools"].push_back(flat);
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 && backend.last_request.tools.size() == 1,
           "Flat function with additional fields is accepted");
    const auto flat_tools = backend.last_request.tools;
    const auto definition =
        superroc::json::parse(flat_tools[0].definition_json);
    const auto* nested = definition.find("function");
    Expect(nested && nested->dump() == function.dump() &&
               !definition.contains("strict") && !definition.contains("vendor"),
           "All flat function fields survive DS4's nested function extraction");
    superroc::tokenization::ChatTemplateOptions options;
    options.enable_thinking = false;
    const auto flat_prompt = superroc::tokenization::QwenChatTemplate::Render(
        backend.last_request.messages, flat_tools, options);
    auto canonical = superroc::json::Value::object();
    canonical["type"] = "function";
    canonical["function"] = function;
    body["tools"] = superroc::json::Value::array();
    body["tools"].push_back(canonical);
    const auto nested_response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(nested_response.status == 200, "Nested equivalent is accepted");
    const auto nested_prompt = superroc::tokenization::QwenChatTemplate::Render(
        backend.last_request.messages, backend.last_request.tools, options);
    Expect(flat_prompt.has_value() && nested_prompt == flat_prompt,
           "Flat and nested tools produce identical Qwen prompts");
  }
}

// Each dialect's renderer and parser describe one wire format. Render a
// historical call through the model's own chat template, hand exactly those
// bytes back as generated text, and require every string argument to return
// unchanged (#290).
void TestToolCallRenderParseRoundTrip() {
  const std::vector<std::string> values = {
      "plain",
      "ends with a newline\n",
      "  indented first line\n    and a second\n",
      "",
      "\nstarts with a newline",
      "blank\n\nlines\n\n",
      "tab\tand trailing space ",
      "quoted <b>markup</b> and \"quotes\"",
  };
  for (const bool deepseek : {false, true}) {
    for (std::size_t index = 0; index < values.size(); ++index) {
      const auto& value = values[index];
      std::string text;
      if (deepseek) {
        superroc::models::deepseek_v4_flash::ChatMessage call;
        call.role = "assistant";
        call.tool_calls.push_back(
            {.name = "record",
             .arguments = {{.name = "text", .value = value},
                           {.name = "other", .value = "x"}},
             .id = "call_0"});
        const auto rendered = superroc::models::deepseek_v4_flash::RenderChat(
            std::vector<superroc::models::deepseek_v4_flash::ChatMessage>{
                {.role = "user", .content = "go"}, call});
        const auto begin = rendered.find("<｜DSML｜tool_calls>");
        const auto end_tag = std::string_view("</｜DSML｜tool_calls>");
        const auto end = rendered.find(end_tag);
        Expect(begin != std::string::npos && end != std::string::npos,
               "DeepSeek renders a historical call");
        text = rendered.substr(begin, end + end_tag.size() - begin);
      } else {
        superroc::tokenization::ChatMessage call;
        call.role = superroc::tokenization::ChatRole::kAssistant;
        call.tool_calls.push_back(
            {.id = "call_0",
             .name = "record",
             .arguments = {{.name = "text", .value = value},
                           {.name = "other", .value = "x"}}});
        std::vector<superroc::tokenization::ChatMessage> history = {
            {superroc::tokenization::ChatRole::kUser, "go"}, call};
        superroc::tokenization::ChatTemplateOptions options;
        options.enable_thinking = false;
        const auto rendered = superroc::tokenization::QwenChatTemplate::Render(
            history, {}, options);
        Expect(rendered.has_value(), "Qwen renders a historical call");
        const auto begin = rendered->find("<tool_call>");
        const auto end_tag = std::string_view("</tool_call>");
        const auto end = rendered->find(end_tag);
        Expect(begin != std::string::npos && end != std::string::npos,
               "Qwen renders a historical call envelope");
        text = rendered->substr(begin, end + end_tag.size() - begin);
      }

      FakeBackend backend;
      backend.pieces = {text};
      const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"record"}],
        "tools":[{"type":"function","function":{"name":"record",
          "parameters":{"type":"object","properties":{
            "text":{"type":"string"},"other":{"type":"string"}}}}}],
        "stream":false
      })"),
                                                               backend);
      const std::string label = std::string(deepseek ? "DeepSeek" : "Qwen") +
                                " case " + std::to_string(index);
      Expect(response.status == 200, label + ": request is accepted");
      const auto body = superroc::json::parse(response.body);
      const auto* choices = body.find("choices");
      const auto* message = choices != nullptr && !choices->items().empty()
                                ? choices->items()[0].find("message")
                                : nullptr;
      const auto* calls =
          message != nullptr ? message->find("tool_calls") : nullptr;
      Expect(calls != nullptr && calls->items().size() == 1,
             label + ": the rendered call parses back as one call");
      const auto* function = calls->items()[0].find("function");
      Expect(function != nullptr, label + ": the call has a function");
      const auto arguments =
          superroc::json::parse(function->member_str("arguments"));
      const auto* text_argument = arguments.find("text");
      Expect(text_argument != nullptr && text_argument->is_string() &&
                 text_argument->get_str() == value &&
                 arguments.member_str("other") == "x",
             label +
                 ": string arguments survive the round trip byte for "
                 "byte");
    }
  }
}

void TestAllSamplingControlsReachBackend() {
  FakeBackend backend;
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "temperature":0.8,
        "top_k":40,
        "top_p":0.9,
        "min_p":0.05,
        "min_keep":3,
        "seed":123,
        "repeat_penalty":1.1,
        "repeat_last_n":32,
        "frequency_penalty":0.25,
        "presence_penalty":0.5
      })"),
                                                           backend);

  Expect(response.status == 200, "Complete sampling request is accepted");
  const auto& sampling = backend.last_sampling;
  Expect(sampling.temperature > 0.79F && sampling.temperature < 0.81F,
         "temperature reaches backend");
  Expect(sampling.top_k == 40, "top-k reaches backend");
  Expect(sampling.top_p > 0.89F && sampling.top_p < 0.91F,
         "top-p reaches backend");
  Expect(sampling.min_p > 0.04F && sampling.min_p < 0.06F,
         "min-p reaches backend");
  Expect(sampling.min_keep == 3, "min-keep reaches backend");
  Expect(sampling.seed == 123, "seed reaches backend");
  Expect(sampling.repeat_penalty > 1.09F && sampling.repeat_penalty < 1.11F,
         "repeat penalty reaches backend");
  Expect(sampling.repeat_last_n == 32, "repeat window reaches backend");
  Expect(
      sampling.frequency_penalty > 0.24F && sampling.frequency_penalty < 0.26F,
      "frequency penalty reaches backend");
  Expect(sampling.presence_penalty > 0.49F && sampling.presence_penalty < 0.51F,
         "presence penalty reaches backend");
}

void TestUnsupportedSamplingControlsAreRejected() {
  FakeBackend backend;
  for (const auto& [field, value] :
       {std::pair{"temperature", 2.01}, std::pair{"presence_penalty", 2.01},
        std::pair{"frequency_penalty", -2.01}}) {
    for (const bool stream : {false, true}) {
      auto request = Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
      auto body = superroc::json::parse(request.body);
      body[field] = value;
      body["stream"] = stream;
      request.body = body.dump();
      const auto response =
          superroc::server::HandleOpenAiChat(request, backend);
      Expect(response.status == 400 &&
                 response.body.find(std::string("invalid_") + field) !=
                     std::string::npos,
             "out-of-range OpenAI sampling fails before streaming");
    }
  }
  for (const double choices : {0.0, 1.4, 2.0, 1e100}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
    auto body = superroc::json::parse(request.body);
    body["n"] = choices;
    request.body = body.dump();
    Expect(superroc::server::HandleOpenAiChat(request, backend).status == 400,
           "n must be exactly one, without truncation or overflow");
  }
  // 0.8 turns each of these sampler switches on; tuning fields that only
  // matter when a switch is on are covered by the neutral-value test.
  for (const auto* field :
       {"draft_temperature", "temperature_draft", "draft_top_k", "draft_top_p",
        "draft_min_p", "draft_seed", "draft_policy", "samplers", "typical_p",
        "tfs_z", "mirostat", "dynatemp_range", "xtc_probability",
        "dry_multiplier", "top_n_sigma"}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
    auto body = superroc::json::parse(request.body);
    body[field] = 0.8;
    request.body = body.dump();
    const auto response = superroc::server::HandleOpenAiChat(request, backend);
    Expect(response.status == 400 &&
               response.body.find("unsupported_sampling") != std::string::npos,
           "unsupported sampling must not be silently ignored");
  }
}

// Text files inside a request become text of the prompt, on both APIs alike;
// everything that is no text is refused by name.
void TestTextFiles() {
  using superroc::json::parse;
  const auto chat = [](const std::string& file, const std::string& role,
                       std::string* error) {
    superroc::tokenization::ChatMessage message;
    superroc::core::ImageReadBudget budget;
    // The same file as a Chat Completions part and as a Responses part.
    const auto item =
        parse(R"({"type":"message","role":")" + role +
              R"(","content":[{"type":"input_text","text":"Sum:"},)"
              R"({"type":"input_file",)" +
              file + R"(},{"type":"input_text","text":"Thanks"}]})");
    return superroc::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                        error)
               ? message.content
               : std::string("refused");
  };
  std::string error;
  // "a,b\n1,2\n", with and without a data URL, and with a wrong media type.
  for (const std::string data :
       {"data:text/csv;base64,YSxiCjEsMgo=", "YSxiCjEsMgo=",
        "data:application/octet-stream;base64,YSxiCjEsMgo="}) {
    Expect(chat(R"("filename":"t.csv","file_data":")" + data + "\"", "user",
                &error) ==
               "Sum:\n<document>\n<title>t.csv</title>\na,b\n1,2\n"
               "</document>\nThanks",
           "the text of the file, with its name: " + data);
  }
  // "Zürich" in UTF-8 behind a byte order mark, and no name.
  Expect(chat(R"("file_data":"77u/WsO8cmljaA==")", "user", &error) ==
             "Sum:\n<document>\nZ\xC3\xBCrich\n</document>\nThanks",
         "a file without a name");
  for (const auto& [file, why] :
       std::initializer_list<std::pair<std::string, std::string>>{
           {R"("filename":"p.pdf","file_data":"JVBERi0xLjcK")",
            "'p.pdf' is a PDF"},
           {R"("filename":"x.bin","file_data":"AAEC")",
            "'x.bin' is not a text file"},
           {R"("filename":"l1.txt","file_data":"WvxyaWNo")",
            "'l1.txt' is not a text file"},
           {R"("filename":"x","file_data":"abc")", "not valid base64"},
           {R"("filename":"x","file_data":"data:text/plain,hi")",
            "must be base64-encoded"},
           {R"("file_id":"file-1")", "'file_id' is not supported"},
           {R"("file_url":"https://a/b.txt")", "'file_url' is not supported"},
           {R"("filename":"x")", "'file_data'"}}) {
    error.clear();
    Expect(chat(file, "user", &error) == "refused" &&
               error.find(why) != std::string::npos,
           "refused by name: " + why + " | " + error);
  }
  Expect(chat(R"("file_data":"YQ==")", "assistant", &error) == "refused",
         "an assistant sends no files");
}

void TestLogitBias() {
  FakeBackend backend;
  const auto send = [&](const std::string& bias) {
    return superroc::server::HandleOpenAiChat(
        Request(R"({"model":"test-model","messages":[{"role":"user",
            "content":"hello"}],"logit_bias":)" +
                bias + "}"),
        backend);
  };
  Expect(send(R"({"42":-100,"7":1.5,"9":0})").status == 200,
         "token ids with numbers");
  const auto bias = backend.last_sampling.logit_bias;
  Expect(bias && bias->entries ==
                     std::vector<std::pair<superroc::sampling::TokenId, float>>{
                         {7, 1.5F}, {42, -100.0F}},
         "the bias reaches the sampler, ordered and without zeros");
  for (const char* none : {"null", "{}", R"({"42":0})"}) {
    Expect(send(none).status == 200 && !backend.last_sampling.logit_bias,
           std::string("nothing to add: ") + none);
  }
  const int calls = backend.chat_calls;
  for (const char* wrong :
       {"0.8", "true", "[[42,1]]", R"({"the":1})", R"({"-1":1})",
        R"({"4.0":1})", R"({" 4":1})", R"({"":1})", R"({"99999999999":1})",
        R"({"42":101})", R"({"42":-100.5})", R"({"42":"1"})", R"({"42":null})",
        R"({"42":1,"042":2})"}) {
    const auto response = send(wrong);
    Expect(response.status == 400 &&
               response.body.find("invalid_logit_bias") != std::string::npos,
           std::string("a bias that cannot be read is refused: ") + wrong);
  }
  Expect(backend.chat_calls == calls, "a refused bias writes nothing");
}

void TestNeutralSamplerFieldsAreAccepted() {
  // Some clients send these sampler fields with their "off" value
  // on every request; nothing unsupported is asked for, so they pass.
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto send = [&backend](const std::string& fields) {
    return superroc::server::HandleOpenAiChat(
        Request(R"({"model":"test-model",)"
                R"("messages":[{"role":"user","content":"hello"}],)" +
                fields + "}"),
        backend);
  };
  for (const auto* fields :
       {R"("mirostat":0)",
        R"("mirostat":null)",
        R"("typical_p":1)",
        R"("typical_p":1.5)",
        R"("tfs_z":1)",
        R"("dynatemp_range":0)",
        R"("top_n_sigma":-1)",
        R"("top_n_sigma":0)",
        R"("xtc_probability":0)",
        R"("xtc_threshold":0.1)",
        R"("xtc_threshold":0.1,"xtc_probability":0)",
        R"("dry_multiplier":0)",
        R"("dry_base":1.75)",
        R"("dry_allowed_length":2)",
        R"("dry_penalty_last_n":-1)",
        R"("dry_sequence_breakers":["\n",":","\"","*"])",
        R"("dry_sequence_breakers":[])",
        R"("mirostat_eta":0.1)",
        R"("mirostat_tau":5)",
        R"("dynatemp_exponent":1)",
        R"("mirostat":0,"mirostat_eta":0.1,"mirostat_tau":5,)"
        R"("typical_p":1,"tfs_z":1,"dynatemp_range":0,)"
        R"("dynatemp_exponent":1,"top_n_sigma":-1,)"
        R"("xtc_probability":0,"xtc_threshold":0.1,)"
        R"("dry_multiplier":0,"dry_base":1.75,"dry_allowed_length":2,)"
        R"("dry_penalty_last_n":-1,"dry_sequence_breakers":["\n"])"}) {
    const auto response = send(fields);
    Expect(response.status == 200,
           std::string("neutral sampler value is accepted: ") + fields);
  }
  for (const auto* fields :
       {R"("mirostat":1)", R"("typical_p":0.5)", R"("xtc_probability":0.5)",
        R"("xtc_threshold":0.1,"xtc_probability":0.5)",
        R"("dry_multiplier":0.8)", R"("dry_multiplier":-0.5)",
        R"("dynatemp_range":0.5)", R"("top_n_sigma":1.5)"}) {
    const auto response = send(fields);
    Expect(response.status == 400 &&
               response.body.find("unsupported_sampling") != std::string::npos,
           std::string("sampler switched on is refused: ") + fields);
  }
  for (const auto* fields :
       {R"("mirostat":"x")", R"("xtc_threshold":"x")",
        R"("dry_sequence_breakers":"x")", R"("dry_sequence_breakers":[1])"}) {
    const auto response = send(fields);
    Expect(
        response.status == 400 &&
            response.body.find("invalid_sampling") != std::string::npos,
        std::string("sampler field of the wrong type is refused: ") + fields);
  }
}

void TestSamplingRanges() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  for (const auto* field : {"temperature", "top_p", "min_p",
                            "frequency_penalty", "presence_penalty"}) {
    const bool penalty = std::string_view(field).ends_with("penalty");
    const double minimum = penalty ? -2 : 0;
    const double maximum =
        penalty || std::string_view(field) == "temperature" ? 2 : 1;
    for (const auto value :
         {minimum - 1e-8, minimum, maximum, maximum + 1e-8}) {
      auto request = Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
      auto body = superroc::json::parse(request.body);
      body[field] = value;
      request.body = body.dump();
      const auto response =
          superroc::server::HandleOpenAiChat(request, backend);
      Expect(
          response.status == (value < minimum || value > maximum ? 400 : 200),
          "sampling range is inclusive and checked before float rounding");
    }
  }
}

void TestAssistantReasoningContentReachesBackend() {
  FakeBackend backend;
  backend.pieces = {"Blue"};
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[
          {"role":"user","content":"Name one color."},
          {
            "role":"assistant",
            "reasoning_content":"I should answer concisely.",
            "content":"Red"
          },
          {"role":"user","content":"Name another."}
        ],
        "max_tokens":1
      })"),
                                                           backend);

  Expect(response.status == 200, "Assistant reasoning history is accepted");
  Expect(backend.last_request.messages.size() == 3,
         "Complete reasoning history reaches the backend");
  Expect(
      backend.last_request.messages[1].thought == "I should answer concisely.",
      "Assistant reasoning_content reaches the model template");
  Expect(backend.last_request.messages[1].content == "Red",
         "Assistant visible content remains separate from reasoning");
}

void TestPiReasoningControlsAndOutputFraming() {
  FakeBackend backend;
  backend.pieces = {"I should verify this.", "</think>\n\n", "Forty-two."};
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"What is six times seven?"}],
        "reasoning_effort":"high",
        "chat_template_kwargs":{
          "enable_thinking":true,
          "reasoning_effort":"high",
          "preserve_thinking":false
        }
      })"),
                                                           backend);

  Expect(response.status == 200, "Pi reasoning request is accepted");
  Expect(backend.last_request.reasoning.enabled == true,
         "Pi enable_thinking reaches the backend");
  Expect(
      backend.last_request.reasoning.effort == superroc::ReasoningEffort::kHigh,
      "Pi reasoning effort reaches the backend");
  Expect(backend.last_request.reasoning.preserve_thinking == false,
         "Pi preservation control reaches the backend");
  Expect(response.body.find(R"("reasoning_content":"I should verify this.")") !=
             std::string::npos,
         "Prompt-opened reasoning is returned separately");
  Expect(response.body.find(R"("content":"Forty-two.")") != std::string::npos,
         "Visible answer excludes reasoning");

  for (const auto effort : {"low", "medium", "xhigh"}) {
    const auto native = superroc::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}],\"chat_template_kwargs\":{"
                "\"reasoning_effort\":\"" +
                std::string(effort) + "\"}}"),
        backend);
    Expect(
        native.status == 200 && backend.last_request.reasoning.enabled == true,
        "Native effort alone enables thinking");
  }
  backend.pieces = {"Done."};
  const auto disabled = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low"}})"),
      backend);
  Expect(
      disabled.status == 200 && backend.last_request.reasoning.enabled == false,
      "Template enable_thinking=false suppresses the configured effort");
  Expect(disabled.body.find(R"("content":"Done.")") != std::string::npos,
         "Explicit thinking-off produces visible content");
  const auto vision_ids = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"add_vision_id":true}})"),
      backend);
  Expect(vision_ids.status == 200 && backend.last_request.add_vision_id,
         "Official add_vision_id option reaches the model formatter");
  const auto invalid_ids = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"add_vision_id":"true"}})"),
      backend);
  Expect(invalid_ids.status == 400, "add_vision_id requires a boolean");
}

void TestPiNativeDeepSeekThinkingObject() {
  FakeBackend backend;
  backend.pieces = {"Check.", "</think>", "Done."};
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Check this."}],
        "thinking":{"type":"enabled"},
        "reasoning_effort":"high"
      })"),
                                                           backend);
  Expect(response.status == 200,
         "Pi native DeepSeek thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == true,
         "Pi DeepSeek thinking.type enables reasoning");
  Expect(
      backend.last_request.reasoning.effort == superroc::ReasoningEffort::kHigh,
      "Pi DeepSeek reasoning effort reaches the backend");

  const auto disabled = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Answer directly."}],
        "thinking":{"type":"disabled"}
      })"),
                                                           backend);
  Expect(disabled.status == 200,
         "Pi native DeepSeek disabled thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == false,
         "Pi DeepSeek thinking.type disables reasoning");
}

void TestStreamingPromptOpenedReasoning() {
  FakeBackend backend;
  backend.pieces = {"Check", " carefully", "</thi", "nk>\n\n", "Done"};
  auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Check it."}],
        "reasoning_effort":"xhigh",
        "stream":true
      })"),
                                                     backend);
  Expect(response.status == 200, "Streaming reasoning request is accepted");
  std::string output;
  response.streaming_body([&](std::string_view chunk) {
    output.append(chunk);
    return true;
  });
  Expect(output.find(R"("reasoning_content":"Check")") != std::string::npos,
         "Streaming reasoning uses reasoning_content deltas");
  Expect(output.find(R"("content":"Done")") != std::string::npos,
         "Streaming answer switches to content after think end");
  Expect(output.find(R"("content":"Check")") == std::string::npos,
         "Reasoning is never exposed as visible content");
}

void TestInitialOutputPhases() {
  using superroc::json::Value;
  struct Case {
    std::string text;
    bool automatic{false};
  };
  for (const auto& item :
       {Case{"<think>literal example</think>"},
        Case{" \n<think>literal example</think>\nanswer"},
        Case{"<think>unfinished example"},
        Case{"<think>Check carefully.</think>\nAnswer.", true}}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      // Disabled thinking starts in the content phase. Tags requested as
      // literal output remain data. Automatic detection still recognizes an
      // initial reasoning block, including across token boundaries.
      if (item.automatic)
        backend.initial_output_state_override =
            FakeBackend::InitialOutputState::kAuto;
      for (const char byte : item.text)
        backend.pieces.emplace_back(1, byte);
      auto body = superroc::json::parse(R"({
        "model":"test-model","messages":[]
      })");
      if (!item.automatic)
        body["reasoning_effort"] = "none";
      auto message = Value::object();
      message["role"] = "user";
      message["content"] =
          item.automatic
              ? "Answer carefully."
              : "Copy this XML exactly, without code fences: " + item.text;
      body["messages"].push_back(std::move(message));
      body["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "output-phase request succeeds");
      std::string content, reasoning;
      const auto collect = [&](const Value& message) {
        content += message.member_str("content");
        reasoning += message.member_str("reasoning_content");
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          const auto payload = chunk.substr(chunk.find("data: ") + 6);
          if (!payload.starts_with("[DONE]")) {
            const auto event = superroc::json::parse(payload);
            for (const auto& choice : event.find("choices")->items())
              collect(*choice.find("delta"));
          }
          return true;
        });
      } else {
        const auto output = superroc::json::parse(response.body);
        collect(*output.find("choices")->items()[0].find("message"));
      }
      Expect(content == (item.automatic ? "Answer." : item.text) &&
                 reasoning == (item.automatic ? "Check carefully." : ""),
             "initial output phase controls reasoning tag interpretation");
    }
  }
}

void TestReasoningAnswerSeparator() {
  using superroc::json::Value;
  for (const bool thinking : {false, true})
    for (const bool stream : {false, true})
      for (const bool split : {false, true})
        for (const int mode : {0, 1, 2})
          for (const std::string separator :
               {"", "\n\n", "\r\n\r\n", " \t\n\n\f\v"})
            for (const bool truncated : {false, true}) {
              const std::string answer =
                  truncated   ? ""
                  : mode == 2 ? R"({"answer":9,"text":"\n\nliteral"})"
                              : "9\n\nNext paragraph.\n    Indented line.";
              const std::string raw =
                  (thinking ? "Check</think>" : "") + separator + answer;
              FakeBackend backend;
              if (truncated)
                backend.finish_reason = FakeBackend::FinishReason::kLength;
              backend.tool_format =
                  superroc::sampling::JsonConstraint::ToolFormat::kQwen;
              if (split) {
                for (const char byte : raw)
                  backend.pieces.emplace_back(1, byte);
              } else {
                backend.pieces = {raw};
              }
              auto body = superroc::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"4+5?"}],
            "temperature":0})");
              body["stream"] = stream;
              body["reasoning_effort"] = thinking ? "low" : "none";
              if (mode == 1) {
                body["tools"] =
                    superroc::json::parse(R"([{"type":"function","function":{
              "name":"unused","parameters":{"type":"object","properties":{},
              "additionalProperties":false}}}])");
                body["tool_choice"] = "auto";
              } else if (mode == 2) {
                body["response_format"] = superroc::json::parse(R"({
              "type":"json_schema","json_schema":{"name":"answer","strict":true,
              "schema":{"type":"object","properties":{"answer":{"type":"integer"},
              "text":{"type":"string"}},
              "required":["answer","text"],"additionalProperties":false}}})");
              }
              const auto response = superroc::server::HandleOpenAiChat(
                  Request(body.dump()), backend);
              Expect(response.status == 200,
                     "reasoning separator request succeeds");
              std::string content;
              if (stream) {
                response.streaming_body([&](std::string_view piece) {
                  const auto payload = piece.substr(piece.find("data: ") + 6);
                  if (!payload.starts_with("[DONE]")) {
                    const auto event = superroc::json::parse(payload);
                    for (const auto& choice : event.find("choices")->items())
                      if (const auto* delta = choice.find("delta"))
                        content += delta->member_str("content");
                  }
                  return true;
                });
              } else {
                const auto parsed = superroc::json::parse(response.body);
                content = parsed.find("choices")
                              ->items()[0]
                              .find("message")
                              ->member_str("content");
              }
              const auto expected = thinking ? answer : separator + answer;
              if (content != expected)
                std::cerr << "separator thinking=" << thinking
                          << " stream=" << stream << " split=" << split
                          << " mode=" << mode << " truncated=" << truncated
                          << " content=" << Value(content).dump() << "\n";
              Expect(content == expected,
                     "only the reasoning separator is removed; answer "
                     "whitespace survives");
            }
}

void TestOffWinsOverAnEffort() {
  FakeBackend backend;
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "reasoning_effort":"high",
        "chat_template_kwargs":{"enable_thinking":false}
      })"),
                                                           backend);
  Expect(response.status == 200,
         "Fields that contradict each other do not refuse a request");
  Expect(backend.chat_calls.load() == 1 &&
             backend.last_request.reasoning.enabled == false &&
             !backend.last_request.reasoning.effort.has_value(),
         "Off wins over an effort");
}

void TestWrongModelIsRejected() {
  FakeBackend backend;
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"wrong-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                           backend);

  Expect(response.status == 404, "Unknown model is rejected");
  Expect(response.body.find("model_not_found") != std::string::npos,
         "Unknown model returns a stable error code");
  Expect(backend.chat_calls.load() == 0,
         "Rejected request never reaches the backend");
}

void TestARequestWithoutAModelNameMeansTheLoadedOne() {
  for (const char* const field : {"", "\"model\":null,", "\"model\":\"\","}) {
    FakeBackend backend;
    const auto response = superroc::server::HandleOpenAiChat(
        Request(std::string("{") + field +
                R"("messages":[{"role":"user","content":"hello"}]})"),
        backend);
    Expect(response.status == 200 && backend.chat_calls.load() == 1,
           "A request without a model name is answered");
    Expect(superroc::json::parse(response.body).member_str("model") ==
               backend.model_id(),
           "The reply names the loaded model");
  }
}

void TestAnyModelNameAcceptedWhenAllowed() {
  FakeBackend backend;
  superroc::server::SetAcceptAnyModelName(true);
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"lemonade-forwarded-name",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                           backend);
  superroc::server::SetAcceptAnyModelName(false);
  Expect(response.status == 200, "Any model name is accepted when allowed");
  Expect(backend.chat_calls.load() == 1,
         "Accepted request reaches the backend once");
}

void TestClientIdentityReachesBackend() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  for (const auto* header : {"pi-agent-2", "contains spaces", "rotated"}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})",
        {{"X-Client-ID", header}});
    request.client_id = "192.0.2.7";
    const auto response = superroc::server::HandleOpenAiChat(request, backend);
    Expect(response.status == 200 &&
               backend.last_request.client_id == request.client_id,
           "untrusted headers cannot change the transport identity");
  }
}

void TestStreamingOverloadIsRejectedBeforeHeaders() {
  FakeBackend backend;
  backend.reject_on_start =
      superroc::server::TextGenerationErrorCode::kQueueFull;
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "stream":true
      })"),
                                                           backend);

  Expect(response.status == 429,
         "streaming overload is rejected synchronously");
  Expect(!response.streaming_body,
         "overloaded stream does not commit successful SSE headers");
  Expect(response.body.find("queue_full") != std::string::npos,
         "overload response carries a stable retry code");
  bool retry_after = false;
  for (const auto& [name, value] : response.headers) {
    retry_after = retry_after || (name == "Retry-After" && value == "1");
  }
  Expect(retry_after, "retryable overload advertises Retry-After");
}

void TestImagePartsRetainOrderAndIdentity() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "stop":["END"],
    "messages":[{"role":"user","content":[
      {"type":"text","text":"left"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"auto"}},
      {"type":"text","text":"right"},
      {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BAUG"}}
    ]}]
  })"),
                                                           backend);
  Expect(response.status == 200, "image content parts reach the backend");
  Expect(backend.last_request.stop_sequences == std::vector<std::string>{"END"},
         "image requests preserve explicit stop sequences");
  const auto& message = backend.last_request.messages.front();
  Expect(message.content == "leftright" && message.images.size() == 2,
         "images do not become text placeholders before model preparation");
  Expect(message.images[0].offset == 4 && message.images[1].offset == 9,
         "image placement relative to text is preserved");
  Expect(*message.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}) &&
             *message.images[1].bytes == std::vector<std::uint8_t>({4, 5, 6}),
         "each image retains its own decoded transport bytes");
  for (
      const auto* body :
      {R"({"messages":[{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"ultra"}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///tmp/image.png"}}]}]})"}) {
    Expect(superroc::server::HandleOpenAiChat(Request(body), backend).status ==
               400,
           "unsupported image role, policy and URL are rejected");
  }
}

void TestImageDetailAcceptsStandardValues() {
  // Every standard detail value maps to the model's one resolution policy;
  // a coding client always sends "high".
  for (const auto* detail : {"auto", "low", "high", "original"}) {
    FakeBackend backend;
    backend.pieces = {"ok"};
    const auto body =
        std::string(R"({"model":"test-model","messages":[{"role":"user",)"
                    R"("content":[{"type":"image_url","image_url":{"url":)"
                    R"("data:image/png;base64,AQID","detail":")") +
        detail + R"("}}]}]})";
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body), backend);
    Expect(response.status == 200 &&
               backend.last_request.messages.size() == 1 &&
               backend.last_request.messages.front().images.size() == 1 &&
               backend.last_request.messages.front().images[0].low_detail ==
                   (std::string_view(detail) == "low") &&
               *backend.last_request.messages.front().images[0].bytes ==
                   std::vector<std::uint8_t>({1, 2, 3}),
           std::string("image detail '") + detail + "' reaches the backend");
  }
  for (const auto* detail : {R"("ultra")", "1"}) {
    FakeBackend backend;
    backend.pieces = {"ok"};
    const auto body =
        std::string(R"({"model":"test-model","messages":[{"role":"user",)"
                    R"("content":[{"type":"image_url","image_url":{"url":)"
                    R"("data:image/png;base64,AQID","detail":)") +
        detail + R"(}}]}]})";
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body), backend);
    Expect(response.status == 400 &&
               response.body.find("'original'") != std::string::npos,
           std::string("image detail ") + detail +
               " is refused with the accepted values");
  }
  // Responses copies an input_image detail into the same image part, both in
  // user messages and in tool outputs.
  for (const auto* text :
       {R"({"role":"user","content":[{"type":"input_image",)"
        R"("image_url":"data:image/png;base64,AQID","detail":"high"}]})",
        R"({"type":"function_call_output","call_id":"call_picture",)"
        R"("output":[{"type":"input_image",)"
        R"("image_url":"data:image/png;base64,AQID","detail":"original"}]})"}) {
    superroc::core::ImageReadBudget budget;
    superroc::tokenization::ChatMessage message;
    std::string error;
    Expect(superroc::server::ParseOpenAiResponseMessage(
               superroc::json::parse(text), &message, budget, &error) &&
               message.images.size() == 1,
           "Responses image detail reaches the backend: " + error);
  }
  superroc::core::ImageReadBudget budget;
  superroc::tokenization::ChatMessage message;
  std::string error;
  Expect(!superroc::server::ParseOpenAiResponseMessage(
             superroc::json::parse(
                 R"({"role":"user","content":[{"type":"input_image",)"
                 R"("image_url":"data:image/png;base64,AQID",)"
                 R"("detail":"ultra"}]})"),
             &message, budget, &error) &&
             error.find("'original'") != std::string::npos,
         "Responses refuses an unknown image detail with the accepted values");
}

// The scheduler marks an end of the thought that the thought only quotes. The
// client reads the thought without the marks and the answer behind the real
// end. Where a reply stopped without one, the last quoted end was meant.
void TestQuotedThoughtEnd() {
  const auto quoted = superroc::sampling::ThoughtQuotes::Marked("</think>");
  struct Case {
    std::vector<std::string> pieces;
    std::string_view reasoning;
    std::string_view content;
    bool stopped;
  };
  const Case cases[] = {
      {{"The `", quoted, "` tag", " ends it.", "\n</think>", "\n\n", "It ends",
        " a thought."},
       "The `</think>` tag ends it.",
       "It ends a thought.",
       true},
      {{"The `", quoted, "\n\n", "It ends", " a thought."},
       "The `",
       "It ends a thought.",
       true},
      {{"The `", quoted, "` tag"}, "The `</think>` tag", "", false},
  };
  for (const auto& test : cases) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.pieces = test.pieces;
      if (!test.stopped)
        backend.finish_reason = FakeBackend::FinishReason::kLength;
      auto body = superroc::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"hello"}]
      })");
      body["chat_template_kwargs"]["enable_thinking"] = true;
      body["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "the reply is accepted");
      std::string reasoning;
      std::string content;
      const auto add = [&](const superroc::json::Value& message) {
        reasoning += message.member_str("reasoning_content");
        content += message.member_str("content");
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          if (!chunk.starts_with("data: {"))
            return true;
          const auto event = superroc::json::parse(chunk.substr(6));
          for (const auto& choice : event.find("choices")->items())
            if (const auto* delta = choice.find("delta"))
              add(*delta);
          return true;
        });
      } else {
        const auto output = superroc::json::parse(response.body);
        add(*output.find("choices")->items().front().find("message"));
      }
      Expect(content == test.content, "the answer stands behind the end");
      // A stream has sent the text behind a quoted end as thought by then.
      Expect(stream ? reasoning.starts_with(test.reasoning)
                    : reasoning == test.reasoning,
             "the thought comes without marks");
      Expect(reasoning.find(quoted) == std::string::npos,
             "no mark reaches the client");
    }
  }
}

// The same for a call that the thought only shows: none is made.
void TestShownCallInThought() {
  const auto shown = superroc::sampling::ThoughtQuotes::Marked("<tool_call>");
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.pieces = {"It looks like\n\n<tool",
                      "_call" + shown.substr(10),
                      "\n<function=look>\n</function>\n</tool_call>\n",
                      "So.",
                      "\n</think>",
                      "\n\n",
                      "It has tags."};
    auto body = superroc::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"hello"}],
      "tools":[{"type":"function","function":{"name":"look",
                "parameters":{"type":"object","properties":{}}}}]
    })");
    body["chat_template_kwargs"]["enable_thinking"] = true;
    body["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "the reply is accepted");
    std::string reasoning;
    std::string content;
    bool called = false;
    const auto add = [&](const superroc::json::Value& message) {
      reasoning += message.member_str("reasoning_content");
      content += message.member_str("content");
      const auto* calls = message.find("tool_calls");
      called |= calls != nullptr && !calls->items().empty();
    };
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        if (!chunk.starts_with("data: {"))
          return true;
        const auto event = superroc::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            add(*delta);
        return true;
      });
    } else {
      const auto output = superroc::json::parse(response.body);
      add(*output.find("choices")->items().front().find("message"));
    }
    Expect(!called, "a call that the thought shows is not made");
    Expect(content == "It has tags.", "the answer stands behind the thought");
    Expect(reasoning.starts_with("It looks like\n\n<tool_call>\n<function=look>"
                                 "\n</function>\n</tool_call>\nSo."),
           "the thought comes as the model wrote it: " + reasoning);
  }
}

void TestTextOnlyBackendRefusesImagesBeforeReading() {
  FakeBackend backend;
  backend.image_support = false;
  // An unresolvable HTTPS host would fail differently if it were fetched, and
  // a data URL would fail differently if it were decoded.
  for (const auto* url : {"https://image-fetch-must-not-happen.invalid/x.png",
                          "data:image/png;base64,!!!not-base64!!!"}) {
    const auto body =
        std::string(R"({"model":"test-model","messages":[{"role":"user",)"
                    R"("content":[{"type":"image_url","image_url":{"url":")") +
        url + R"("}}]}]})";
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body), backend);
    Expect(response.status == 400 &&
               response.body.find("does not support image input") !=
                   std::string::npos,
           "a text-only model refuses images before reading them");
  }
}

void TestImageCountAndByteBudget() {
  const auto message = superroc::json::parse(R"({"role":"user","content":[
    {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]})");
  for (const unsigned count : {17u, 257u}) {
    for (const bool split : {false, true}) {
      FakeBackend backend;
      auto body = superroc::json::Value::object();
      body["model"] = "test-model";
      body["messages"] = superroc::json::Value::array();
      if (split) {
        for (unsigned i = 0; i < count; ++i)
          body["messages"].push_back(message);
      } else {
        auto combined = message;
        for (unsigned i = 1; i < count; ++i)
          combined["content"].push_back(message.find("content")->items()[0]);
        body["messages"].push_back(std::move(combined));
      }
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      std::size_t observed = 0;
      for (const auto& parsed : backend.last_request.messages)
        observed += parsed.images.size();
      Expect(response.status == 200 && observed == count,
             "all image parts reach the model within the byte budget");
    }
  }
  const auto response_message = superroc::json::parse(R"({
    "role":"user","content":[{"type":"input_image",
    "image_url":"data:image/png;base64,AQID"}]})");
  superroc::core::ImageReadBudget budget;
  budget.remaining_bytes = 17 * 3;
  std::string error;
  for (unsigned i = 0; i < 17; ++i) {
    superroc::tokenization::ChatMessage parsed;
    Expect(superroc::server::ParseOpenAiResponseMessage(
               response_message, &parsed, budget, &error) &&
               parsed.images.size() == 1,
           "Responses accepts more than sixteen images across messages");
  }
  superroc::tokenization::ChatMessage parsed;
  Expect(!superroc::server::ParseOpenAiResponseMessage(
             response_message, &parsed, budget, &error) &&
             error.find("byte") != std::string::npos,
         "aggregate byte protection still covers every message");
}

void TestToolImagesRetainOrderAndIdentity() {
  using superroc::json::parse;
  using superroc::tokenization::ChatRole;
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = superroc::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "messages":[{"role":"tool","tool_call_id":"call_picture","content":[
      {"type":"text","text":"left "},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}},
      {"type":"text","text":" right"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,BAUG"}}
    ]}]
  })"),
                                                           backend);
  Expect(response.status == 200, "Chat tool images reach the backend");
  const auto& chat = backend.last_request.messages.front();
  Expect(chat.role == ChatRole::kTool && chat.tool_call_id == "call_picture" &&
             chat.content == "left  right" && chat.images.size() == 2 &&
             chat.images[0].offset == 5 && chat.images[1].offset == 11,
         "Chat images stay attached to the tool result at their text offsets");

  for (const auto* kind : {"function_call_output", "custom_tool_call_output"}) {
    for (const bool text : {false, true}) {
      auto item = parse(R"({"call_id":"call_picture","output":[
        {"type":"input_image","image_url":"data:image/png;base64,AQID"}
      ]})");
      item["type"] = kind;
      if (text)
        item["output"] = parse(R"([
          {"type":"input_text","text":"left "},
          {"type":"input_image","image_url":"data:image/png;base64,AQID"},
          {"type":"input_text","text":" right"}
        ])");
      superroc::core::ImageReadBudget budget;
      budget.remaining_bytes = 3;
      superroc::tokenization::ChatMessage message;
      std::string error;
      Expect(superroc::server::ParseOpenAiResponseMessage(item, &message,
                                                          budget, &error),
             "Responses accepts image-bearing tool outputs: " + error);
      Expect(
          message.role == ChatRole::kTool &&
              message.tool_call_id == "call_picture" &&
              message.content == (text ? "left  right" : "") &&
              message.images.size() == 1 &&
              message.images[0].offset == (text ? 5 : 0) &&
              *message.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}),
          "Responses retains call association, image bytes and order");
      superroc::tokenization::ChatMessage overflow;
      Expect(!superroc::server::ParseOpenAiResponseMessage(item, &overflow,
                                                           budget, &error),
             "tool output images consume the shared request byte budget");
    }
    auto literal = parse(R"({"call_id":"literal",
      "output":"data:image/png;base64,AQID"})");
    literal["type"] = kind;
    superroc::core::ImageReadBudget budget;
    budget.remaining_bytes = 0;
    superroc::tokenization::ChatMessage message;
    std::string error;
    Expect(superroc::server::ParseOpenAiResponseMessage(literal, &message,
                                                        budget, &error) &&
               message.images.empty() &&
               message.content == "data:image/png;base64,AQID",
           "string tool output stays literal text even when it spells an image "
           "URL");
  }
  for (const auto* role : {"assistant", "system", "developer"}) {
    auto message = parse(R"({"content":[
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}
    ]})");
    message["role"] = role;
    auto body = superroc::json::Value::object();
    body["model"] = "test-model";
    body["messages"] = superroc::json::Value::array();
    body["messages"].push_back(std::move(message));
    Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                   .status == 400,
           "images remain rejected on non-observation roles");
  }
  for (const auto* image :
       {R"({"url":17})",
        R"({"url":"data:image/png;base64,AQID","detail":"ultra"})",
        R"({"url":"file:///tmp/image.png"})",
        R"({"url":"data:image/png;base64,A==="})"}) {
    auto part = parse(R"({"type":"image_url"})");
    part["image_url"] = parse(image);
    auto message = parse(R"({"role":"tool","content":[]})");
    message["content"].push_back(std::move(part));
    auto body = parse(R"({"messages":[]})");
    body["model"] = "test-model";
    body["messages"].push_back(std::move(message));
    Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                   .status == 400,
           "tool images preserve URL, encoding and resolution validation");
  }
}

void TestStopSequencesAndDefaultFields() {
  using superroc::json::Value;
  const auto base = superroc::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
  for (const auto& [field, value, message] :
       {std::tuple{"model", "5", "'model' must be a string"},
        std::tuple{"reasoning_effort", "\"bogus\"",
                   "reasoning_effort must be none, minimal"}}) {
    auto invalid = base;
    invalid[field] = superroc::json::parse(value);
    FakeBackend backend;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(invalid.dump()), backend);
    Expect(response.status == 400 &&
               response.body.find(message) != std::string::npos,
           "validation errors describe the accepted values");
  }
  for (const auto* stop : {"null", "[]", "\"END\"", "[\"END\",\"終\"]",
                           "[\"END\",\"2\",\"3\",\"4\",\"5\",\"6\",\"7\",\"8\","
                           "\"9\",\"10\",\"11\",\"12\",\"13\",\"14\",\"15\","
                           "\"16\"]"}) {
    auto body = base;
    body["stop"] = superroc::json::parse(stop);
    FakeBackend backend;
    backend.pieces = {"hello"};
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "supported stop forms are accepted");
    const auto& expected = body["stop"];
    const std::size_t count = expected.is_null()     ? 0
                              : expected.is_string() ? 1
                                                     : expected.items().size();
    Expect(backend.last_request.stop_sequences.size() == count,
           "stop sequences reach the backend");
    if (count)
      Expect(backend.last_request.stop_sequences.front() == "END",
             "stop string bytes are preserved");
  }
  for (const bool stream : {false, true}) {
    for (const auto* stop :
         {"true", "123", "{}", "\"\"", "[\"\"]", "[\"END\",null]",
          "[\"1\",\"2\",\"3\",\"4\",\"5\",\"6\",\"7\",\"8\",\"9\",\"10\","
          "\"11\",\"12\",\"13\",\"14\",\"15\",\"16\",\"17\"]"}) {
      auto body = base;
      body["stream"] = stream;
      body["stop"] = superroc::json::parse(stop);
      FakeBackend backend;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 400 && backend.chat_calls == 0 &&
                 !response.streaming_body,
             "invalid stops fail before generation or streaming headers");
    }
  }
  auto body = base;
  body["stop"] = std::string(4097, 's');
  FakeBackend backend;
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                 .status == 400,
         "oversized stop sequences are bounded");
  backend.defaults.max_tokens = 37;
  backend.defaults.sampling.temperature = 0.7F;
  backend.defaults.sampling.top_p = 0.9F;
  backend.defaults.sampling.seed = 123;
  backend.defaults.sampling.frequency_penalty = 0.5F;
  backend.defaults.sampling.presence_penalty = 0.3F;
  body = base;
  for (const auto* field :
       {"tools", "tool_choice", "stream", "stream_options", "n", "max_tokens",
        "max_completion_tokens", "logprobs", "top_logprobs", "response_format",
        "modalities", "audio", "temperature", "top_p", "seed", "logit_bias",
        "frequency_penalty", "presence_penalty", "reasoning_effort"})
    body[field] = Value();
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                 .status == 200,
         "nullable API defaults do not enable unsupported features");
  Expect(backend.last_max_tokens == backend.defaults.max_tokens,
         "null token limits retain the configured default");
  Expect(backend.last_sampling.temperature ==
                 backend.defaults.sampling.temperature &&
             backend.last_sampling.top_p == backend.defaults.sampling.top_p &&
             backend.last_sampling.seed == backend.defaults.sampling.seed &&
             backend.last_sampling.frequency_penalty ==
                 backend.defaults.sampling.frequency_penalty &&
             backend.last_sampling.presence_penalty ==
                 backend.defaults.sampling.presence_penalty,
         "null sampling fields retain server defaults");
  for (const std::string field : {"max_tokens", "max_completion_tokens"}) {
    auto invalid = base;
    invalid[field] = 0;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(invalid.dump()), backend);
    Expect(
        response.status == 400 &&
            response.body.find("'" + field + "' must be a positive integer") !=
                std::string::npos,
        "an invalid token limit names the field that carried it");
  }
  body["logprobs"] = false;
  body["logit_bias"] = Value::object();
  body["response_format"] = superroc::json::parse(R"({"type":"text"})");
  body["modalities"] = superroc::json::parse(R"(["text"])");
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                 .status == 200,
         "explicit text-only and disabled logprobs defaults work");
  for (const auto* request :
       {R"({"modalities":["text","audio"]})", R"({"audio":{}})",
        R"({"response_format":{"type":"text","unexpected":true}})"}) {
    auto invalid = base;
    const auto fields = superroc::json::parse(request);
    for (const auto& [key, value] : fields.members())
      invalid[key] = value;
    const auto before = backend.chat_calls.load();
    Expect(superroc::server::HandleOpenAiChat(Request(invalid.dump()), backend)
                       .status == 400 &&
               backend.chat_calls == before,
           "actual unsupported feature requests remain explicit errors");
  }
}

void TestStructuredResponseFormat() {
  FakeBackend backend;
  backend.reasoning_defaults_value.enabled = true;
  auto body = superroc::json::parse(
      R"({"model":"test-model", "messages":[{"role":"user","content":"Return a value"}]})");
  for (
      const char* format :
      {R"({"type":"json_object"})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}})"}) {
    body["response_format"] = superroc::json::parse(format);
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 && backend.last_request.response_format,
           "compiled format reaches backend");
    Expect(backend.last_request.reasoning.enabled == true,
           "structured output retains the model reasoning default");
    for (
        const char* incompatible :
        {R"({"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]})"}) {
      auto request = body;
      const auto fields = superroc::json::parse(incompatible);
      for (const auto& [key, value] : fields.members())
        request[key] = value;
      const auto accepted =
          superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
      Expect(accepted.status == 200 && backend.last_request.tools.size() == 1,
             "structured requests keep their active tools");
    }
  }
  body["response_format"]["json_schema"]["description"] =
      "Use the requested labels.";
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                     .status == 200 &&
             backend.last_request.response_format_description ==
                 "Use the requested labels.",
         "format description reaches the model request");
  const std::string literal =
      R"({"text":"<think>literal</think> <tool_call>literal</tool_call> ┌"})";
  backend.pieces = {literal.substr(0, literal.size() - 4),
                    literal.substr(literal.size() - 4, 1),
                    literal.substr(literal.size() - 3)};
  body["response_format"] = superroc::json::parse(R"({"type":"json_object"})");
  body["reasoning_effort"] = "none";
  const auto buffered =
      superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(superroc::json::parse(buffered.body)
                 .find("choices")
                 ->items()[0]
                 .find("message")
                 ->member_str("content") == literal,
         "JSON strings do not activate output protocol markers");
  body["stream"] = true;
  const auto streamed =
      superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  std::string content;
  streamed.streaming_body([&](std::string_view chunk) {
    if (chunk == "data: [DONE]\n\n")
      return true;
    const auto event = superroc::json::parse(chunk.substr(6));
    for (const auto& choice : event.find("choices")->items()) {
      const auto* delta = choice.find("delta");
      if (delta) {
        Expect(!delta->contains("reasoning_content") &&
                   !delta->contains("tool_calls"),
               "JSON literals remain ordinary content in SSE");
        content += delta->member_str("content");
      }
    }
    return true;
  });
  Expect(content == literal,
         "streaming retains JSON bytes and UTF-8 boundaries");
  for (const bool stream : {false, true}) {
    body["stream"] = stream;
    body["reasoning_effort"] = "high";
    backend.pieces = {"Consider <tool_call> as text.", "</thi", "nk>", literal};
    const auto reply =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(reply.status == 200, "thinking and structured output coexist");
    std::string answer, reasoning;
    if (stream) {
      reply.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = superroc::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items()) {
          if (const auto* delta = choice.find("delta")) {
            answer += delta->member_str("content");
            reasoning += delta->member_str("reasoning_content");
          }
        }
        return true;
      });
    } else {
      const auto response = superroc::json::parse(reply.body);
      const auto* message =
          response.find("choices")->items()[0].find("message");
      answer = message->member_str("content");
      reasoning = message->member_str("reasoning_content");
    }
    Expect(answer == literal && reasoning == "Consider <tool_call> as text.",
           "only the reasoning delimiter changes structured-output phase");
  }
  // #580: as in llama.cpp, response schemas that omit additionalProperties
  // are admitted and keep declared objects closed; additionalProperties true
  // or a schema admits extra keys. Strict tool parameters keep requiring
  // explicitly closed objects.
  {
    auto open = superroc::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"Who?"}],
            "response_format":{"type":"json_schema","json_schema":{
              "name":"person","strict":true,"schema":{"type":"object",
              "properties":{"name":{"type":"string"},
                "born":{"type":"integer","description":"birth year"}},
              "required":["name","born"]}}}})");
    for (const bool stream : {false, true}) {
      open["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(open.dump()), backend);
      Expect(response.status == 200 && backend.last_request.response_format,
             "response schemas without additionalProperties are admitted");
      Expect(
          Accepts(*backend.last_request.response_format,
                  R"({"name":"Nostradamus","born":1503})") &&
              !Accepts(*backend.last_request.response_format,
                       R"({"name":"Nostradamus","born":1503,"note":"seer"})") &&
              !Accepts(*backend.last_request.response_format,
                       R"({"name":"Nostradamus"})"),
          "omitted additionalProperties keeps declared objects closed");
    }
    open["stream"] = false;
    open["tools"] = superroc::json::parse(
        R"([{"type":"function","function":{"name":"f","strict":true,
            "parameters":{"type":"object","properties":{"x":{"type":"string"}},
            "required":["x"]}}}])");
    const auto calls = backend.chat_calls.load();
    const auto rejected =
        superroc::server::HandleOpenAiChat(Request(open.dump()), backend);
    Expect(rejected.status == 400 && backend.chat_calls == calls &&
               rejected.body.find("invalid_tools") != std::string::npos,
           "strict tools still require closed parameter objects");
    superroc::server::ChatRequest responses;
    Expect(!superroc::server::ParseOpenAiResponseControls(
               superroc::json::parse(R"({"text":{"format":{"type":"json_schema",
                 "name":"person","strict":true,"schema":{"type":"object",
                 "properties":{"name":{"type":"string"}},"required":["name"],
                 "additionalProperties":{"type":"integer"}}}}})"),
               &responses) &&
               responses.response_format &&
               Accepts(*responses.response_format, R"({"name":"a","b":1})") &&
               !Accepts(*responses.response_format, R"({"name":"a","b":"1"})"),
           "Responses text.format admits typed additional properties");
  }
  body["stop"] = "END";
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                 .status == 200,
         "structured requests accept explicit stops");
  body = superroc::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"value"}]})");
  for (
      const char* invalid :
      {R"({"type":"unknown"})",
       R"({"type":"json_schema","json_schema":{"name":"bad name","schema":{}}})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":1,"schema":{}}})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","schema":{"type":"object","properties":{},"additionalProperties":false,"not":{}}}})"}) {
    body["response_format"] = superroc::json::parse(invalid);
    body["stream"] = true;
    const auto calls = backend.chat_calls.load();
    const auto rejected =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(
        rejected.status == 400 && !rejected.streaming_body &&
            backend.chat_calls == calls &&
            rejected.body.find("invalid_response_format") != std::string::npos,
        "invalid schema fails before stream headers or admission");
  }
}

void TestExplicitStopOutputFraming() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  for (const bool stream : {false, true}) {
    for (const bool thinking : {false, true}) {
      FakeBackend backend;
      // The scheduler already removed the stop marker. Test protocol framing
      // independently, including a required tool interrupted before its call.
      backend.pieces = {"safe"};
      backend.finish_reason = Finish::kStopSequence;
      backend.stop_sequence = "END";
      auto body = superroc::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
              "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
              "tool_choice":"required","stop":"END"})");
      body["stream"] = stream;
      body["chat_template_kwargs"] = superroc::json::Value::object();
      body["chat_template_kwargs"]["enable_thinking"] = thinking;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "explicit stop completes successfully");
      std::string output = response.body;
      if (response.streaming_body)
        response.streaming_body([&](std::string_view piece) {
          output += piece;
          return true;
        });
      Expect(output.find("\"finish_reason\":\"stop\"") != std::string::npos &&
                 output.find("tool_choice_unsatisfied") == std::string::npos &&
                 output.find("END") == std::string::npos,
             "explicit stop wins over required tools and hides its marker");
      Expect(
          output.find(thinking ? "\"reasoning_content\":\"safe\""
                               : "\"content\":\"safe\"") != std::string::npos,
          "stopped text retains reasoning/content framing");
    }
  }
}

void TestStructuredToolTruncation() {
  const std::string call =
      R"(<tool_call>{"name":"f","arguments":{}}</tool_call>)";
  for (const bool stream : {false, true}) {
    for (std::size_t length = 0; length <= call.size(); ++length) {
      FakeBackend backend;
      backend.pieces = {call.substr(0, length)};
      backend.finish_reason =
          superroc::server::TextGenerationBackend::FinishReason::kLength;
      auto body = superroc::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "response_format":{"type":"json_object"},"reasoning_effort":"none",
        "tool_choice":"required",
        "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]
      })");
      body["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200,
             "truncated constrained tool is a length result");
      if (stream) {
        std::string output;
        response.streaming_body([&](std::string_view chunk) {
          output += chunk;
          return true;
        });
        Expect(
            output.find("\"finish_reason\":\"length\"") != std::string::npos &&
                output.find("\"error\"") == std::string::npos &&
                output.find("<tool") == std::string::npos,
            "partial tool delimiters are not exposed as structured content");
      } else {
        const auto output = superroc::json::parse(response.body);
        const auto& choice = output.find("choices")->items()[0];
        Expect(choice.member_str("finish_reason") == "length" &&
                   choice.find("message")->member_str("content").empty() &&
                   choice.find("message")->contains("tool_calls") ==
                       (length == call.size()),
               "buffered truncated tools retain the length contract");
      }
    }
  }
}

void TestStrictToolSchema() {
  auto body = superroc::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"call f"}],
    "reasoning_effort":"none","parallel_tool_calls":false,
    "tools":[{"type":"function","function":{"name":"f","strict":true,
      "parameters":{"type":"object","properties":{"text":{"type":"string"}},
        "required":["text"],"additionalProperties":false}}}]
  })");
  const std::string call =
      R"(<tool_call>{"name":"f","arguments":{"text":"<think>x</think></tool_call>"}}</tool_call>)";
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.pieces = {"Calling f. "};
    for (char byte : call)
      backend.pieces.emplace_back(1, byte);
    backend.pieces.emplace_back(" After f.");
    body["stream"] = stream;
    body["tool_choice"] =
        superroc::json::parse(R"({"type":"function","function":{"name":"f"}})");
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string output = response.body;
    std::string content;
    const auto collect = [&](const superroc::json::Value& event) {
      for (const auto& choice : event.find("choices")->items()) {
        const auto* message = choice.find(stream ? "delta" : "message");
        if (message)
          content += message->member_str("content");
      }
    };
    if (response.streaming_body)
      response.streaming_body([&](std::string_view chunk) {
        output += chunk;
        if (chunk != "data: [DONE]\n\n")
          collect(superroc::json::parse(chunk.substr(6)));
        return true;
      });
    else
      collect(superroc::json::parse(response.body));
    Expect(response.status == 200 && backend.last_request.constrained_tools &&
               !backend.last_request.response_format &&
               !backend.last_request.parallel_tool_calls &&
               backend.last_request.tool_choice ==
                   superroc::server::ChatRequest::ToolChoice::kRequired,
           "strict tool schemas and forced choice reach the runner "
           "independently of response_format");
    Expect(
        output.find("\"finish_reason\":\"tool_calls\"") != std::string::npos &&
            content == "Calling f.  After f." &&
            output.find("<think>x</think></tool_call>") != std::string::npos &&
            output.find("reasoning_content") == std::string::npos,
        "strict tool payload markers remain argument data in buffered and "
        "streaming responses");
  }
  body["tool_choice"] = "auto";
  body["parallel_tool_calls"] = true;
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    const auto raw = " Before " + call + " between " + call + " after <";
    for (char byte : raw)
      backend.pieces.emplace_back(1, byte);
    body["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string content;
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = superroc::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        return true;
      });
    } else {
      content = superroc::json::parse(response.body)
                    .find("choices")
                    ->items()[0]
                    .find("message")
                    ->member_str("content");
    }
    Expect(content == " Before  between  after <",
           "parallel strict calls preserve surrounding prose and whitespace");
  }
  body["parallel_tool_calls"] = false;
  for (
      const char* invalid :
      {R"({"tool_choice":{"type":"function","function":{"name":"absent"}}})",
       R"({"parallel_tool_calls":"false"})",
       R"({"tools":[{"type":"function","function":{"name":"bad<name","parameters":{}}}]})",
       R"({"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"f"}}]})",
       R"({"tools":[{"type":"function","function":{"name":"bad","strict":true,"parameters":{"type":"object"}}}]})"}) {
    FakeBackend backend;
    auto request = body;
    const auto fields = superroc::json::parse(invalid);
    for (const auto& [key, value] : fields.members())
      request[key] = value;
    Expect(superroc::server::HandleOpenAiChat(Request(request.dump()), backend)
                       .status == 400 &&
               backend.chat_calls == 0,
           "invalid tool constraints fail before generation");
  }
  body["tool_choice"] = "auto";
  for (const bool stream : {false, true}) {
    FakeBackend prose;
    prose.pieces = {"A literal ", "<"};
    body["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), prose);
    std::string content;
    if (response.streaming_body)
      response.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = superroc::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        return true;
      });
    else
      content = superroc::json::parse(response.body)
                    .find("choices")
                    ->items()[0]
                    .find("message")
                    ->member_str("content");
    Expect(
        response.status == 200 && content == "A literal <",
        "automatic strict tools preserve ordinary text ending with a partial "
        "marker");
  }
  for (std::size_t length = 1; length < call.size(); ++length) {
    FakeBackend backend;
    backend.pieces = {"Calling f. ", call.substr(0, length)};
    backend.finish_reason =
        superroc::server::TextGenerationBackend::FinishReason::kLength;
    body["stream"] = false;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 &&
               response.body.find("\"finish_reason\":\"length\"") !=
                   std::string::npos &&
               response.body.find("\"tool_calls\"") == std::string::npos,
           "incomplete strict calls never become API tool calls");
  }
  FakeBackend no_arguments;
  no_arguments.pieces = {
      R"(<tool_call>{"name":"f","arguments":{}}</tool_call>)"};
  body["tools"] = superroc::json::parse(
      R"([{"type":"function","function":{"name":"f","strict":true}}])");
  const auto response =
      superroc::server::HandleOpenAiChat(Request(body.dump()), no_arguments);
  Expect(response.status == 200 && no_arguments.last_request.constrained_tools,
         "omitted parameters define a strict function without arguments");
  body["tools"] = superroc::json::parse(
      R"([{"type":"function","function":{"name":"f","parameters":{"type":"object"},"strict":false}}])");
  body["parallel_tool_calls"] = false;
  FakeBackend non_strict;
  non_strict.pieces = no_arguments.pieces;
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), non_strict)
                     .status == 200 &&
             non_strict.last_request.constrained_tools,
         "parallel_tool_calls false also constrains non-strict tools");
}

void TestStopInsideToolArguments() {
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  for (const bool stream : {false, true}) {
    for (const bool thinking : {false, true}) {
      for (const auto* partial :
           {"<tool_call><function=f><parameter=text>partial-",
            "<｜DSML｜tool_calls｜><｜DSML｜invoke name=\"f\">"
            "<｜DSML｜parameter name=\"text\" string=\"true\">partial-"}) {
        for (const bool earlier_call : {false, true}) {
          FakeBackend backend;
          backend.finish_reason = Finish::kStopSequence;
          backend.stop_sequence = "STOP";
          const std::string raw =
              std::string(earlier_call
                              ? "<tool_call><function=f></function></tool_call>"
                              : "") +
              partial;
          backend.pieces = {"safe"};
          // Constrained reasoning must close before a tool can start.
          if (thinking)
            backend.pieces.emplace_back("</think>");
          // Exercise splits inside XML delimiters and multibyte DSML tags.
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
          auto body = superroc::json::parse(
              R"({"model":"test-model","messages":[{"role":"user","content":"call f"}],
                  "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
                  "tool_choice":"required","stop":"STOP"})");
          body["stream"] = stream;
          body["chat_template_kwargs"] = superroc::json::Value::object();
          body["chat_template_kwargs"]["enable_thinking"] = thinking;
          const auto response =
              superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
          Expect(response.status == 200,
                 "a stop inside a tool argument succeeds");
          std::string output = response.body;
          if (response.streaming_body)
            response.streaming_body([&](std::string_view piece) {
              output += piece;
              return true;
            });
          Expect(output.find("partial-") == std::string::npos &&
                     output.find("<tool_call>") == std::string::npos &&
                     output.find("DSML") == std::string::npos,
                 "unfinished tool markup is never emitted as ordinary content");
          Expect((output.find("\"tool_calls\":") != std::string::npos) ==
                     earlier_call,
                 "only calls completed before the stop can be emitted");
          Expect(
              output.find("\"finish_reason\":\"stop\"") != std::string::npos &&
                  output.find(thinking ? "\"reasoning_content\":\"safe\""
                                       : "\"content\":\"safe\"") !=
                      std::string::npos,
              "preceding text and reasoning survive interrupted calls");
        }
      }
    }
  }
}

void TestNativeToolImplicitReasoningEnd() {
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    const std::string call =
        qwen ? "<tool_call>\n<function=read>\n<parameter=path>\nfile.txt\n"
               "</parameter>\n</function>\n</tool_call>"
             : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read\">\n"
               "<｜DSML｜parameter name=\"path\" string=\"true\">file.txt"
               "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    for (const bool responses : {false, true})
      for (const bool stream : {false, true})
        for (const bool quoted : {false, true})
          for (const bool interrupted : {false, true}) {
            const std::string thought = quoted ? "Example:\n```xml\n" + call +
                                                     "\n```\nRead the file.\n\n"
                                               : "Read the file.\n\n";
            const std::string text =
                thought + (quoted ? "</think>" : "") +
                (interrupted ? call.substr(0, call.find("file.txt") + 4)
                             : call);
            // llama.cpp treats the two newlines before a DeepSeek call as
            // TC_SEPARATOR, including when the model omitted </think>.
            const std::string expected_thought =
                qwen || quoted ? thought
                               : thought.substr(0, thought.size() - 2);
            auto body = superroc::json::parse(R"({
              "model":"test-model","messages":[{"role":"user","content":"read the file"}],
              "reasoning_effort":"low","tool_choice":"required","parallel_tool_calls":false,
              "tools":[{"type":"function","function":{"name":"read","parameters":{
                "type":"object","properties":{"path":{"type":"string"}},
                "required":["path"],"additionalProperties":false}}}]})");
            body["stream"] = stream;
            FakeBackend backend;
            backend.tool_format = format;
            backend.finish_reason =
                interrupted ? Finish::kLength : Finish::kStop;
            for (const char byte : text)
              backend.pieces.emplace_back(1, byte);
            superroc::server::HttpResponse response;
            if (responses) {
              auto flat = *body["tools"].items()[0].find("function");
              flat["type"] = "function";
              body["tools"] = superroc::json::Value::array();
              body["tools"].push_back(std::move(flat));
              superroc::server::ChatRequest chat;
              chat.reasoning.enabled = true;
              Expect(
                  !superroc::server::ParseOpenAiResponseControls(body, &chat),
                  "implicit tool fixture has valid Responses controls");
              response = superroc::server::CreateOpenAiResponse(
                  Request(body.dump()), backend, chat, 512, {}, stream);
            } else {
              response = superroc::server::HandleOpenAiChat(
                  Request(body.dump()), backend);
            }
            Expect(response.status == 200,
                   "implicit native tool request succeeds");
            superroc::json::Value result;
            std::string streamed_reasoning, streamed_content;
            std::string streamed_arguments, finish;
            if (!stream)
              result = superroc::json::parse(response.body);
            else
              response.streaming_body([&](std::string_view piece) {
                if (piece == "data: [DONE]\n\n")
                  return true;
                const auto event = superroc::json::parse(
                    piece.substr(piece.find("data: ") + 6));
                if (responses) {
                  if (event.member_str("type") ==
                      "response.reasoning_summary_text.delta")
                    streamed_reasoning += event.member_str("delta");
                  if (event.member_str("type") == "response.output_text.delta")
                    streamed_content += event.member_str("delta");
                  if (event.member_str("type") == "response.completed" ||
                      event.member_str("type") == "response.incomplete")
                    result = *event.find("response");
                } else if (const auto* choices = event.find("choices")) {
                  for (const auto& choice : choices->items()) {
                    if (!choice.member_str("finish_reason").empty())
                      finish = choice.member_str("finish_reason");
                    if (const auto* delta = choice.find("delta")) {
                      streamed_reasoning +=
                          delta->member_str("reasoning_content");
                      streamed_content += delta->member_str("content");
                      if (const auto* tools = delta->find("tool_calls"))
                        for (const auto& tool : tools->items())
                          streamed_arguments +=
                              tool.find("function")->member_str("arguments");
                    }
                  }
                }
                return true;
              });
            std::string reasoning, content;
            std::size_t calls = 0;
            if (responses) {
              for (const auto& item : result.find("output")->items()) {
                if (item.member_str("type") == "function_call") {
                  calls += item.member_str("status") == "completed";
                  streamed_arguments = item.member_str("arguments");
                }
                for (const auto* field : {"summary", "content"})
                  if (const auto* parts = item.find(field))
                    for (const auto& part : parts->items())
                      (std::string_view(field) == "summary" ? reasoning
                                                            : content) +=
                          part.member_str("text");
              }
            } else if (!stream) {
              const auto& message =
                  *result.find("choices")->items()[0].find("message");
              reasoning = message.member_str("reasoning_content");
              content = message.member_str("content");
              if (const auto* tools = message.find("tool_calls"))
                calls = tools->size();
            } else {
              reasoning = streamed_reasoning;
              content = streamed_content;
              calls = finish == "tool_calls";
            }
            Expect(calls == (interrupted ? 0u : 1u),
                   "only a complete unquoted native call is invoked");
            if (stream && interrupted)
              Expect(streamed_arguments == R"({"path":"file)",
                     "an interrupted call retains only its unfinished prefix");
            Expect(content.empty() && reasoning == expected_thought,
                   "implicit call markup is not leaked into either output "
                   "channel");
            if (stream)
              Expect(streamed_content.empty() &&
                         streamed_reasoning == expected_thought,
                     "implicit reasoning boundary is correct during streaming");
          }
  }
}

void TestToolMarkersInsideConstrainedReasoning() {
  using superroc::json::Value;
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  const std::string reasoning =
      "Confirmed garbage on the docstring line. The broken line is:\n"
      "`    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"}}]}}</tool_call>\n\n<tool_call>('tool', '{`\n"
      "A quoted <tool_call> is file data, not the end of reasoning.\n"
      "Also <｜DSML｜tool_calls> is quoted data. Preserve oldText exactly.";
  auto arguments = Value::object();
  arguments["path"] = "tests/unit/shared/test_vpc_block_public_access.py";
  arguments["edits"] = Value::array();
  auto replacement = Value::object();
  replacement["oldText"] =
      "    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"}}]}}</tool_call>\n\n<tool_call>('tool', '{";
  replacement["newText"] =
      "    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"";
  arguments["edits"].push_back(std::move(replacement));
  const std::string call =
      "<tool_call>\n<function=edit>\n<parameter=path>\n" +
      arguments.member_str("path") + "\n</parameter>\n<parameter=edits>\n" +
      arguments["edits"].dump() + "\n</parameter>\n</function>\n</tool_call>";
  const std::string prose = "\nVerify the file, then run mypy and tests.";
  // The reasoning separator is framing; newlines inside the edit and the
  // prose following its call remain data in both APIs and transports.
  const std::string complete = "</think>\n\n" + call + prose;
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const bool bytewise : {false, true})
        for (const bool strict : {false, true})
          for (const std::string& tail :
               {complete, std::string{}, std::string{"</thi"}}) {
            const bool truncated = tail != complete;
            const std::string expected_reasoning =
                reasoning + (truncated ? tail : "");
            const std::string expected_content = truncated ? "" : prose;
            auto body = superroc::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"fix the docstring"}],
            "chat_template_kwargs":{"enable_thinking":true},
            "parallel_tool_calls":false,"tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"edit",
              "parameters":{"type":"object","properties":{
                "path":{"type":"string"},"edits":{"type":"array","items":{
                  "type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},
                  "required":["oldText","newText"],"additionalProperties":false}}},
                "required":["path","edits"],"additionalProperties":false}}}]
          })");
            body["stream"] = stream;
            auto tool = body["tools"].items()[0];
            tool["function"]["strict"] = strict;
            body["tools"] = Value::array();
            body["tools"].push_back(std::move(tool));
            FakeBackend backend;
            backend.finish_reason = truncated ? Finish::kLength : Finish::kStop;
            const std::string raw = reasoning + tail;
            if (bytewise)
              for (char byte : raw)
                backend.pieces.emplace_back(1, byte);
            else
              backend.pieces = {raw};
            superroc::server::HttpResponse response;
            if (responses) {
              auto flat = *body["tools"].items()[0].find("function");
              flat["type"] = "function";
              body["tools"] = Value::array();
              body["tools"].push_back(std::move(flat));
              superroc::server::ChatRequest chat;
              chat.reasoning.enabled = true;
              Expect(
                  !superroc::server::ParseOpenAiResponseControls(body, &chat),
                  "reasoning marker fixture has valid Responses controls");
              response = superroc::server::CreateOpenAiResponse(
                  Request(body.dump()), backend, chat, 4096, {}, stream);
            } else {
              response = superroc::server::HandleOpenAiChat(
                  Request(body.dump()), backend);
            }
            Expect(response.status == 200, "reasoning marker fixture succeeds");
            std::vector<Value> events;
            if (stream)
              response.streaming_body([&](std::string_view chunk) {
                const auto pos = chunk.find("data: ");
                if (pos != std::string_view::npos &&
                    !chunk.substr(pos + 6).starts_with("[DONE]"))
                  events.push_back(
                      superroc::json::parse(chunk.substr(pos + 6)));
                return true;
              });
            else
              events.push_back(superroc::json::parse(response.body));
            std::string content, thought, emitted_arguments;
            std::string streamed_content, streamed_thought;
            std::size_t calls = 0;
            bool terminal = false;
            for (const auto& event : events) {
              if (responses) {
                if (event.member_str("type") == "response.output_text.delta")
                  streamed_content += event.member_str("delta");
                if (event.member_str("type") ==
                    "response.reasoning_summary_text.delta")
                  streamed_thought += event.member_str("delta");
                // Terminal Responses items are authoritative in both modes.
                const auto* result = stream ? event.find("response") : &event;
                if (result && result->member_str("status") ==
                                  (truncated ? "incomplete" : "completed")) {
                  terminal = true;
                  for (const auto& item : result->find("output")->items()) {
                    if (item.member_str("type") == "function_call") {
                      ++calls;
                      emitted_arguments = item.member_str("arguments");
                    } else if (item.member_str("type") == "reasoning") {
                      for (const auto& part : item.find("summary")->items())
                        thought += part.member_str("text");
                    } else if (item.member_str("type") == "message") {
                      for (const auto& part : item.find("content")->items())
                        content += part.member_str("text");
                    }
                  }
                }
              } else if (const auto* choices = event.find("choices")) {
                for (const auto& choice : choices->items()) {
                  if (!choice.member_str("finish_reason").empty()) {
                    terminal = true;
                    Expect(choice.member_str("finish_reason") ==
                               (truncated ? "length" : "tool_calls"),
                           "reasoning limits retain the correct finish reason");
                  }
                  const auto* message =
                      choice.find(stream ? "delta" : "message");
                  if (!message)
                    continue;
                  thought += message->member_str("reasoning_content");
                  content += message->member_str("content");
                  if (const auto* tools = message->find("tool_calls"))
                    for (const auto& tool : tools->items()) {
                      calls += !stream || !tool.member_str("id").empty();
                      emitted_arguments +=
                          tool.find("function")->member_str("arguments");
                    }
                }
              }
            }
            Expect(terminal, "reasoning marker fixture has a terminal result");
            Expect(
                thought == expected_reasoning,
                "literal tool openers cannot terminate constrained reasoning");
            Expect(
                content == expected_content,
                "reasoning text and closing think tags never leak as content");
            Expect(truncated
                       ? calls == 0 && emitted_arguments.empty()
                       : calls == 1 && emitted_arguments == arguments.dump(),
                   "the edit preserves exact file data without protocol "
                   "pollution");
            if (responses && stream)
              Expect(
                  streamed_content == expected_content &&
                      streamed_thought == expected_reasoning,
                  "Responses deltas agree with the buffered phase boundaries");
          }
}

void TestToolMarkersWhenToolsDisabled() {
  using superroc::json::Value;
  const std::string thought =
      "Quoted <tool_call> and <｜DSML｜tool_calls> are reasoning data.";
  const std::string answer =
      "Literal <tool_call><function=f></function></tool_call> end.";
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const bool declared : {false, true})
        for (const int phase : {0, 1, 2}) {
          auto body = superroc::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"Explain syntax"}],
            "tool_choice":"none"})");
          body["stream"] = stream;
          body["chat_template_kwargs"]["enable_thinking"] = phase != 0;
          if (declared)
            body["tools"] =
                superroc::json::parse(R"([{"type":"function","function":{
              "name":"f","parameters":{"type":"object","properties":{},"additionalProperties":false}}}])");
          const bool incomplete = phase == 2;
          const auto expected_thought = phase ? thought : std::string{};
          const auto expected_answer = incomplete ? std::string{} : answer;
          const auto raw = expected_thought + (phase == 1 ? "</think>" : "") +
                           expected_answer;
          FakeBackend backend;
          backend.finish_reason =
              incomplete ? superroc::server::TextGenerationBackend::
                               FinishReason::kLength
                         : superroc::server::TextGenerationBackend::
                               FinishReason::kStop;
          for (char byte : raw)
            backend.pieces.emplace_back(1, byte);
          superroc::server::HttpResponse response;
          if (responses) {
            if (declared) {
              auto tool = *body["tools"].items()[0].find("function");
              tool["type"] = "function";
              body["tools"] = Value::array();
              body["tools"].push_back(std::move(tool));
            }
            superroc::server::ChatRequest chat;
            chat.reasoning.enabled = phase != 0;
            Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
                   "disabled tools have valid Responses controls");
            response = superroc::server::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 4096, {}, stream);
          } else
            response = superroc::server::HandleOpenAiChat(Request(body.dump()),
                                                          backend);
          std::string text, reasoning;
          const auto inspect = [&](const Value& event) {
            if (responses) {
              if (stream) {
                if (event.member_str("type") == "response.output_text.delta")
                  text += event.member_str("delta");
                if (event.member_str("type") ==
                    "response.reasoning_summary_text.delta")
                  reasoning += event.member_str("delta");
              } else
                for (const auto& item : event.find("output")->items()) {
                  Expect(item.member_str("type") != "function_call",
                         "disabled tools never become API calls");
                  for (const auto* field : {"content", "summary"})
                    if (const auto* parts = item.find(field))
                      for (const auto& part : parts->items())
                        (std::string_view(field) == "content" ? text
                                                              : reasoning) +=
                            part.member_str("text");
                }
            } else
              for (const auto& choice : event.find("choices")->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                if (!message)
                  continue;
                Expect(!message->contains("tool_calls"),
                       "disabled tools never become API calls");
                text += message->member_str("content");
                reasoning += message->member_str("reasoning_content");
              }
          };
          Expect(response.status == 200,
                 "disabled tool marker request succeeds");
          if (stream)
            response.streaming_body([&](std::string_view chunk) {
              const auto pos = chunk.find("data: ");
              if (pos != std::string_view::npos &&
                  !chunk.substr(pos + 6).starts_with("[DONE]"))
                inspect(superroc::json::parse(chunk.substr(pos + 6)));
              return true;
            });
          else
            inspect(superroc::json::parse(response.body));
          Expect(text == expected_answer && reasoning == expected_thought,
                 "disabled tool markers preserve content and reasoning phases");
        }
}

void TestNativeToolTransports() {
  using superroc::json::Value;
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  const std::string literal =
      " <think>literal</think><tool_call></tool_call>"
      "<tool_call>{\"name\":\"f\",\"arguments\":{\"text\":\"nested\"}}</"
      "tool_call>"
      "<｜DSML｜tool_calls><｜DSML｜invoke name=\"f\"></｜DSML｜invoke>"
      "</｜DSML｜tool_calls>"
      "</function></｜DSML｜invoke> \"42\" \\\nπ🦉\n \r";
  auto args = Value::object();
  args["text"] = literal;
  const std::vector<std::string> calls{
      "<tool_call>\n<function=f>\n<parameter=text>\n" + literal +
          "\n</parameter>\n</function>\n</tool_call>",
      "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n"
      "<｜DSML｜parameter name=\"text\" string=\"true\">" +
          literal +
          "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
          "</｜DSML｜tool_calls>",
      "<tool_call>{\"name\":\"f\",\"arguments\":" + args.dump() +
          "}</tool_call>"};
  for (const auto& call : calls)
    for (bool thinking : {false, true})
      for (bool stream : {false, true})
        for (bool parallel : {false, true})
          for (bool responses : {false, true})
            for (bool constrained : {false, true}) {
              auto body = superroc::json::parse(R"({
              "model":"test-model","messages":[{"role":"user","content":"call f"}],
              "tools":[{"type":"function","function":{"name":"f","strict":false,
                "parameters":{"type":"object","properties":{"text":{"type":"string"}},
                "required":["text"],"additionalProperties":false}}}],
              "tool_choice":"required"})");
              body["stream"] = stream;
              body["parallel_tool_calls"] = parallel;
              body["tool_choice"] = constrained ? "required" : "auto";
              body["chat_template_kwargs"]["enable_thinking"] = thinking;
              FakeBackend backend;
              if (constrained)
                backend.tool_format =
                    call.starts_with("<｜DSML｜tool_calls>")
                        ? superroc::sampling::JsonConstraint::ToolFormat::
                              kDeepSeek
                        : superroc::sampling::JsonConstraint::ToolFormat::kQwen;
              const auto raw =
                  (thinking ? "Reasoning.</think>" : "") + call + " \n";
              for (char byte : raw)
                backend.pieces.emplace_back(1, byte);
              superroc::server::HttpResponse response;
              if (responses) {
                // Exercise the actual flat Responses function shape.
                auto flat = *body["tools"].items()[0].find("function");
                flat["type"] = "function";
                body["tools"] = Value::array();
                body["tools"].push_back(std::move(flat));
                superroc::server::ChatRequest chat;
                chat.reasoning.enabled = thinking;
                Expect(
                    !superroc::server::ParseOpenAiResponseControls(body, &chat),
                    "Responses shares tool controls");
                response = superroc::server::CreateOpenAiResponse(
                    Request(body.dump()), backend, chat, 256, {}, stream);
              } else {
                response = superroc::server::HandleOpenAiChat(
                    Request(body.dump()), backend);
              }
              Expect(response.status == 200, "native tool request succeeds");
              std::vector<Value> output;
              if (stream) {
                response.streaming_body([&](std::string_view chunk) {
                  auto pos = chunk.find("data: ");
                  if (pos != std::string_view::npos &&
                      !chunk.substr(pos + 6).starts_with("[DONE]"))
                    output.push_back(
                        superroc::json::parse(chunk.substr(pos + 6)));
                  return true;
                });
              } else {
                output.push_back(superroc::json::parse(response.body));
              }
              std::string arguments, reasoning;
              std::size_t call_count = 0;
              for (const auto& event : output) {
                if (responses) {
                  if (event.member_str("type") ==
                      "response.function_call_arguments.done")
                    Expect(event.member_str("name") == "f" &&
                               event.member_str("arguments") == args.dump(),
                           "Responses argument completion identifies the "
                           "function");
                  const auto* result = stream ? event.find("response") : &event;
                  if (result && result->member_str("status") == "completed")
                    for (const auto& item : result->find("output")->items())
                      if (item.member_str("type") == "function_call") {
                        ++call_count;
                        arguments = item.member_str("arguments");
                      }
                } else if (const auto* choices = event.find("choices")) {
                  for (const auto& choice : choices->items()) {
                    const auto* message =
                        choice.find(stream ? "delta" : "message");
                    if (!message)
                      continue;
                    reasoning += message->member_str("reasoning_content");
                    if (const auto* tools = message->find("tool_calls"))
                      for (const auto& tool : tools->items()) {
                        call_count += !stream || !tool.member_str("id").empty();
                        arguments +=
                            tool.find("function")->member_str("arguments");
                      }
                  }
                }
              }
              Expect(call_count == 1 && arguments == args.dump(),
                     "native and JSON arguments survive both API transports");
              Expect(
                  backend.last_request.constrained_tools,
                  "automatic non-strict tools also bind decoding constraints");
              Expect(reasoning.find("literal") == std::string::npos,
                     "argument tags never enter reasoning");
            }
  for (const auto& call : calls)
    for (const auto finish : {Finish::kLength, Finish::kStopSequence})
      for (std::size_t length = 0; length < call.size(); ++length) {
        FakeBackend backend;
        backend.pieces = {call.substr(0, length)};
        backend.finish_reason = finish;
        auto body = superroc::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "tool_choice":"required","tools":[{"type":"function","function":{
          "name":"f","parameters":{}}}]})");
        const auto result =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(result.status == 200, "tool truncation terminates successfully");
        const auto output = superroc::json::parse(result.body);
        const auto* emitted =
            output.find("choices")->items()[0].find("message")->find(
                "tool_calls");
        // A DSML invocation may finish before its outer list closes. Never
        // recover a nested literal call from a truncated argument.
        if (emitted)
          Expect(emitted->size() == 1 &&
                     emitted->items()[0]
                             .find("function")
                             ->member_str("arguments") == args.dump(),
                 "every native truncation preserves complete arguments only");
      }
}

void TestJsonToolStringOwnership() {
  using superroc::json::Value;
  using Constraint = superroc::sampling::JsonConstraint;
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  const auto schema = superroc::json::parse(R"({
    "type":"object","properties":{"content":{"type":"string","pattern":".*"}},
    "required":["content"],"additionalProperties":false
  })");
  // Native runners keep raw text for a pattern, as llama.cpp; the JSON
  // envelope below is the syntax of runners without a native format.
  Expect(Constraint::ToolParameters(schema, false,
                                    Constraint::ToolFormat::kQwen) != nullptr,
         "string patterns keep native tool framing");
  const auto grammar = Constraint::WithTools(
      nullptr, {{"write", Constraint::Compile(schema, false)}}, false, true);
  auto request = superroc::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"write"}],
    "tools":[]
  })");
  auto tool = Value::object();
  tool["type"] = "function";
  tool["function"]["name"] = "write";
  tool["function"]["parameters"] = schema;
  request["tools"].push_back(std::move(tool));
  // Complete @aarononeal's write example from #383 as JSON string data.
  std::string literal =
      "<tool_call>\n<function=write>\n<parameter=content>\nAAAA\n"
      "</parameter>\n</function>\n</tool_call>";
  std::erase(literal, '\n');
  for (const auto* prefix : {"", "quoted \"text\" and \\ "}) {
    Value arguments = Value::object();
    arguments["content"] = std::string(prefix) + literal;
    const std::string complete =
        "<tool_call>{\"name\":\"write\",\"arguments\":" + arguments.dump() +
        "}</tool_call>";
    const auto truncated =
        complete.substr(0, complete.find(literal) + literal.size());
    for (const bool partial : {false, true}) {
      const auto& raw = partial ? truncated : complete;
      auto state = grammar->Start();
      for (const unsigned char byte : raw)
        state = grammar->Advance(state, byte);
      Expect(!state.empty() && grammar->Complete(state) == !partial,
             "literal XML is an admitted JSON call or an unfinished prefix");
      for (const auto finish : {Finish::kLength, Finish::kStopSequence}) {
        for (const bool stream : {false, true}) {
          auto body = request;
          body["stream"] = stream;
          FakeBackend backend;
          backend.finish_reason = finish;
          if (finish == Finish::kStopSequence)
            backend.stop_sequence = "STOP";
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
          const auto response =
              superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
          Expect(response.status == 200,
                 "JSON tool ownership request succeeds");
          std::vector<Value> calls;
          std::string content;
          const auto inspect = [&](const Value& event) {
            if (const auto* choices = event.find("choices"))
              for (const auto& choice : choices->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                if (!message)
                  continue;
                content += message->member_str("content");
                if (const auto* found = message->find("tool_calls"))
                  AppendToolDeltas(calls, *found, stream);
              }
          };
          if (stream) {
            response.streaming_body([&](std::string_view chunk) {
              const auto pos = chunk.find("data: ");
              if (pos != std::string_view::npos &&
                  !chunk.substr(pos + 6).starts_with("[DONE]"))
                inspect(superroc::json::parse(chunk.substr(pos + 6)));
              return true;
            });
          } else {
            inspect(superroc::json::parse(response.body));
          }
          if (partial && !calls.empty())
            std::cerr << "Truncated JSON produced: " << calls.front().dump()
                      << '\n';
          Expect(calls.size() == (partial ? 0 : 1),
                 "an unfinished JSON string cannot invoke its literal XML");
          Expect(content.empty(), "JSON tool framing stays out of content");
          if (!partial)
            Expect(calls.front().find("function")->member_str("arguments") ==
                       arguments.dump(),
                   "a complete JSON call preserves its literal XML argument");
        }
      }
    }
    for (const int rejected_shape : {0, 1, 2}) {
      auto rejected = Value::object();
      rejected["name"] = rejected_shape == 0 ? "undeclared" : "write";
      rejected["arguments"] = arguments;
      if (rejected_shape == 1)
        rejected["name"] = "";
      if (rejected_shape == 2) {
        rejected["arguments"] = Value::array();
        rejected["arguments"].push_back(std::string(prefix) + literal);
      }
      FakeBackend backend;
      backend.pieces = {"<tool_call>" + rejected.dump() + "</tool_call>" +
                        complete};
      const auto response =
          superroc::server::HandleOpenAiChat(Request(request.dump()), backend);
      Expect(response.status == 200,
             "rejected JSON calls permit later recovery");
      const auto output = superroc::json::parse(response.body);
      const auto* calls =
          output.find("choices")->items()[0].find("message")->find(
              "tool_calls");
      if (rejected_shape == 0) {
        Expect(
            calls && calls->size() == 2 &&
                calls->items()[0].find("function")->member_str("name") ==
                    "undeclared" &&
                calls->items()[1].find("function")->member_str("arguments") ==
                    arguments.dump(),
            "an undeclared JSON name is a call with auto, then recovery");
      } else {
        Expect(
            calls && calls->size() == 1 &&
                calls->items()[0].find("function")->member_str("arguments") ==
                    arguments.dump(),
            "rejected JSON envelopes cannot invoke quoted XML during recovery");
      }
    }
  }
}

void TestNativeToolDialectSelection() {
  using superroc::json::Value;
  using superroc::sampling::JsonConstraint;
  using Format = JsonConstraint::ToolFormat;
  const auto native_call = [](Format format, std::string_view path) {
    if (format == Format::kDeepSeek)
      return "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read\">\n"
             "<｜DSML｜parameter name=\"path\" string=\"true\">" +
             std::string(path) +
             "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
             "</｜DSML｜tool_calls>";
    return "<tool_call>\n<function=read>\n<parameter=path>\n" +
           std::string(path) + "\n</parameter>\n</function>\n</tool_call>";
  };
  // The JSON fallback leaves text before <tool_call> unconstrained. A native
  // DeepSeek call written there remains a call, as before this change.
  {
    auto schema = superroc::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string","pattern":"^[a-z.]+$"}},
    "required":["path"],"additionalProperties":false})");
    // A native runner keeps DSML for this schema; the JSON-envelope runner
    // below is the remaining fallback syntax.
    Expect(JsonConstraint::ToolParameters(schema, false, Format::kDeepSeek) !=
               nullptr,
           "patterned string keeps native tool framing");
    auto body = superroc::json::parse(R"({
    "model":"test-model","reasoning_effort":"none",
    "messages":[{"role":"user","content":"Read fixture.xml."}],
    "tool_choice":"auto","tools":[{"type":"function","function":{
      "name":"read","strict":false}}]})");
    auto tool = body["tools"].items()[0];
    tool["function"]["parameters"] = schema;
    body["tools"] = Value::array();
    body["tools"].push_back(std::move(tool));
    for (const bool stream : {false, true}) {
      body["stream"] = stream;
      FakeBackend backend;
      backend.tool_format = Format::kJson;
      backend.pieces = {native_call(Format::kDeepSeek, "fixture.xml")};
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "JSON fallback request succeeds");
      std::string content;
      std::vector<std::string> arguments;
      const auto collect = [&](const Value& event) {
        for (const auto& choice : event.find("choices")->items()) {
          const auto* message = choice.find(stream ? "delta" : "message");
          content += message->member_str("content");
          if (const auto* calls = message->find("tool_calls"))
            for (const auto& item : calls->items())
              arguments.push_back(
                  item.find("function")->member_str("arguments"));
        }
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          const auto payload = chunk.substr(chunk.find("data: ") + 6);
          if (!payload.starts_with("[DONE]"))
            collect(superroc::json::parse(payload));
          return true;
        });
      } else {
        collect(superroc::json::parse(response.body));
      }
      Expect(arguments == std::vector<std::string>{R"({"path":"fixture.xml"})"},
             "a native call written under the JSON fallback is returned");
      Expect(content.find("DSML") == std::string::npos,
             "the recognized native call is not visible content");
    }
  }
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const auto schema = superroc::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string"}},
    "required":["path"],"additionalProperties":false})");
    const auto parameters =
        JsonConstraint::ToolParameters(schema, false, format);
    Expect(parameters != nullptr, "file tool has a supported wire format");
    const auto grammar = JsonConstraint::WithTools(
        nullptr, {{"read", parameters}}, false, true, format);
    const std::string call = native_call(format, "fixture.xml");
    const auto foreign =
        format == Format::kDeepSeek ? Format::kQwen : Format::kDeepSeek;
    // As in llama.cpp, calls end the output in both formats.
    const std::string suffix;
    for (const std::string& prefix :
         {std::string{"The XML root is `<tool_calls></tool_calls>`.\n"},
          std::string{"The foreign wrapper is `"} +
              (foreign == Format::kQwen ? "<tool_call>"
                                        : "<｜DSML｜tool_calls>") +
              "`.\n",
          "Example syntax:\n" + native_call(foreign, "example.xml") +
              "\nNow inspect the fixture.\n"}) {
      const auto raw = prefix + call + suffix;
      auto state = grammar->Start();
      for (const unsigned char byte : raw)
        state = grammar->Advance(state, byte);
      Expect(grammar->Complete(state),
             "foreign visible literals and the actual call satisfy the "
             "production tool grammar");
      for (const bool responses : {false, true}) {
        for (const bool stream : {false, true}) {
          auto body = superroc::json::parse(R"({
          "model":"test-model","reasoning_effort":"none",
          "messages":[{"role":"user","content":"Inspect fixture.xml and its tool_calls root element."}],
          "tool_choice":"auto","tools":[{"type":"function","function":{
            "name":"read","strict":false}}]})");
          auto tool = body["tools"].items()[0];
          tool["function"]["parameters"] = schema;
          body["tools"] = Value::array();
          body["tools"].push_back(std::move(tool));
          body["stream"] = stream;
          FakeBackend backend;
          backend.tool_format = format;
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
          superroc::server::HttpResponse response;
          if (responses) {
            superroc::server::ChatRequest chat;
            chat.reasoning.enabled = false;
            Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
                   "Responses accepts the file tool");
            response = superroc::server::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 256, {}, stream);
          } else {
            response = superroc::server::HandleOpenAiChat(Request(body.dump()),
                                                          backend);
          }
          Expect(response.status == 200, "native file tool request succeeds");
          // A later backend configuration must not change an admitted stream's
          // format. The fake snapshots this metadata on its GenerationRequest.
          backend.tool_format.reset();
          std::string content;
          std::vector<std::string> arguments;
          const auto collect = [&](const Value& event) {
            if (responses) {
              const auto* result = stream ? event.find("response") : &event;
              if (!result || result->member_str("status") != "completed")
                return;
              for (const auto& item : result->find("output")->items()) {
                if (item.member_str("type") == "function_call")
                  arguments.push_back(item.member_str("arguments"));
                else if (item.member_str("type") == "message")
                  for (const auto& part : item.find("content")->items())
                    content += part.member_str("text");
              }
            } else {
              for (const auto& choice : event.find("choices")->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                content += message->member_str("content");
                if (const auto* calls = message->find("tool_calls"))
                  for (const auto& item : calls->items()) {
                    const auto index =
                        stream ? item.member_size("index") : arguments.size();
                    if (index == arguments.size())
                      arguments.emplace_back();
                    Expect(index < arguments.size(), "tool index is stable");
                    arguments[index] +=
                        item.find("function")->member_str("arguments");
                  }
              }
            }
          };
          if (stream) {
            response.streaming_body([&](std::string_view chunk) {
              const auto payload = chunk.substr(chunk.find("data: ") + 6);
              if (!payload.starts_with("[DONE]"))
                collect(superroc::json::parse(payload));
              return true;
            });
          } else {
            collect(superroc::json::parse(response.body));
          }
          Expect(arguments ==
                     std::vector<std::string>{R"({"path":"fixture.xml"})"},
                 "only the actual selected-dialect call reaches the client");
          Expect(content == prefix + suffix,
                 "foreign tool syntax remains literal visible content");
        }
      }
    }
  }
  // DeepSeek's template writes "\n\n" before its call block. That separator
  // is framing, as in llama.cpp's parser; returned as content, the replayed
  // history would carry it twice and miss the generated continuation.
  for (const std::string prose : {"", "Reading the fixture."}) {
    for (const bool stream : {false, true}) {
      auto body = superroc::json::parse(R"({
      "model":"test-model","reasoning_effort":"none",
      "messages":[{"role":"user","content":"Read fixture.xml."}],
      "tool_choice":"auto","tools":[{"type":"function","function":{
        "name":"read","parameters":{"type":"object",
        "properties":{"path":{"type":"string"}},"required":["path"]}}}]})");
      body["stream"] = stream;
      FakeBackend backend;
      backend.tool_format = Format::kDeepSeek;
      for (const char byte :
           prose + "\n\n" + native_call(Format::kDeepSeek, "fixture.xml"))
        backend.pieces.emplace_back(1, byte);
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      std::string content;
      std::size_t calls = 0;
      const auto collect = [&](const Value& event) {
        for (const auto& choice : event.find("choices")->items()) {
          const auto* message = choice.find(stream ? "delta" : "message");
          content += message->member_str("content");
          if (const auto* found = message->find("tool_calls"))
            for (const auto& call : found->items())
              calls += !stream || !call.member_str("id").empty();
        }
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          const auto payload = chunk.substr(chunk.find("data: ") + 6);
          if (!payload.starts_with("[DONE]"))
            collect(superroc::json::parse(payload));
          return true;
        });
      } else {
        collect(superroc::json::parse(response.body));
      }
      Expect(response.status == 200 && calls == 1 && content == prose,
             "the separator before a DeepSeek call block is not content");
    }
  }
}

void TestNativeToolTextOutsideEnvelopes() {
  using superroc::json::Value;
  using superroc::sampling::JsonConstraint;
  using Format = JsonConstraint::ToolFormat;
  using Finish = superroc::server::TextGenerationBackend::FinishReason;
  const auto schema = superroc::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string"}},
    "required":["path"],"additionalProperties":false})");
  const auto invoke = [](std::string_view path) {
    return "\n<｜DSML｜invoke name=\"read\">\n"
           "<｜DSML｜parameter name=\"path\" string=\"true\">" +
           std::string(path) + "</｜DSML｜parameter>\n</｜DSML｜invoke>";
  };
  const auto envelope = [](const std::string& calls) {
    return "<｜DSML｜tool_calls>" + calls + "\n</｜DSML｜tool_calls>";
  };
  const std::string suffix = "\nNo edits are requested.";
  const auto first = envelope(invoke("fixture.txt"));
  const auto legacy =
      "<tool_calls>" + invoke("example.txt") + "\n</tool_calls>";
  const std::string literal = "Keep </｜DSML｜tool_calls> as argument data.";
  struct Fixture {
    Format format;
    std::string raw;
    std::string text;
    std::vector<std::string> paths;
    bool complete{true};
    bool canonical{true};
    Finish finish{Finish::kStop};
    bool required{false};
    std::optional<Format> admitted_format{};
  };
  const std::vector<Fixture> fixtures{
      {Format::kQwen,
       "<tool_call>\n<function=read>\n<parameter=path>\nfixture.txt\n"
       "</parameter>\n</function>\n</tool_call>" +
           suffix,
       suffix,
       {"fixture.txt"}},
      {Format::kJson,
       R"(<tool_call>{"name":"read","arguments":{"path":"fixture.txt"}}</tool_call>)" +
           suffix,
       suffix,
       {"fixture.txt"}},
      {Format::kDeepSeek, first + suffix, suffix, {"fixture.txt"}},
      // Native framing may be part of the admitted opener, not its tag name.
      {.format = Format::kDeepSeek,
       .raw = "\n\n" + first + suffix,
       .text = suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
      {Format::kDeepSeek,
       "Before.\n" + envelope(invoke("fixture.txt") + invoke("second.txt")) +
           suffix,
       "Before.\n" + suffix,
       {"fixture.txt", "second.txt"}},
      {Format::kDeepSeek,
       first + "\nBetween.\n" + envelope(invoke("second.txt")) + suffix,
       "\nBetween.\n" + suffix,
       {"fixture.txt", "second.txt"}},
      {Format::kDeepSeek,
       envelope(invoke(literal)) + suffix,
       suffix,
       {literal}},
      // Interrupted output may keep a complete invocation even before its
      // outer list closes, but must not expose any unfinished markup.
      {Format::kDeepSeek,
       first + "\nBetween.\n<｜DSML｜tool_calls>" + invoke("second.txt"),
       "\nBetween.\n",
       {"fixture.txt", "second.txt"},
       false},
      {Format::kDeepSeek,
       first + "\nBetween.\n<｜DSML｜tool_calls>\n"
               "<｜DSML｜invoke name=\"read\">\n"
               "<｜DSML｜parameter name=\"path\" string=\"true\">partial",
       "\nBetween.\n",
       {"fixture.txt"},
       false},
      // Existing compatibility spelling is accepted by extraction, rather
      // than generated by the canonical native grammar.
      {Format::kDeepSeek,
       "<｜DSML｜tool_calls｜>" + invoke("fixture.txt") +
           "\n</｜DSML｜tool_calls｜>" + suffix,
       suffix,
       {"fixture.txt"},
       true,
       false},
      // The token limit cut the opener of a second call block: its first
      // bytes are framing, not prose, whatever the tool choice. Required
      // tools also hold them back at an explicit stop.
      {.format = Format::kDeepSeek,
       .raw = first + "\nBetween.\n<｜DSML｜tool_calls",
       .text = "\nBetween.\n",
       .paths = {"fixture.txt"},
       .finish = Finish::kLength},
      {.format = Format::kDeepSeek,
       .raw = first + "\nBetween.\n<｜DSML｜tool_calls",
       .text = "\nBetween.\n",
       .paths = {"fixture.txt"},
       .finish = Finish::kLength,
       .required = true},
      {.format = Format::kDeepSeek,
       .raw = first + "\nBetween.\n<｜DSML｜tool_calls",
       .text = "\nBetween.\n",
       .paths = {"fixture.txt"},
       .finish = Finish::kStopSequence,
       .required = true},
      // Only an outer envelope starts DSML calls. Bare invocation examples
      // outside it are ordinary text, even before another real envelope.
      {Format::kDeepSeek,
       first + invoke("example.txt") + suffix,
       invoke("example.txt") + suffix,
       {"fixture.txt"}},
      {Format::kDeepSeek,
       first + invoke("example.txt") + envelope(invoke("second.txt")) + suffix,
       invoke("example.txt") + suffix,
       {"fixture.txt", "second.txt"}},
      {.format = Format::kDeepSeek,
       .raw = first + suffix,
       .text = suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
      // A known native grammar owns only its canonical envelope. Foreign
      // wrapper examples remain prose, including native-looking invocations.
      {.format = Format::kDeepSeek,
       .raw = first + "\n<tool_calls></tool_calls>" + suffix,
       .text = "\n<tool_calls></tool_calls>" + suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
      {.format = Format::kDeepSeek,
       .raw = first + legacy + suffix,
       .text = legacy + suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
      // Unknown metadata and JSON fallback deliberately retain legacy native
      // recognition. Both wrapped calls still belong to the tool output.
      {.format = Format::kDeepSeek,
       .raw = first + legacy + suffix,
       .text = suffix,
       .paths = {"fixture.txt", "example.txt"}},
      {.format = Format::kJson,
       .raw = first + legacy + suffix,
       .text = suffix,
       .paths = {"fixture.txt", "example.txt"},
       .admitted_format = Format::kJson},
  };
  for (const auto& fixture : fixtures) {
    auto parameters_schema = schema;
    if (fixture.format == Format::kJson) {
      parameters_schema["enum"] = superroc::json::parse(
          R"([{"path":"fixture.txt"},{"path":"example.txt"}])");
      // A native runner keeps DSML for finite objects too; this fixture
      // covers runners whose only call syntax is the JSON envelope.
      Expect(JsonConstraint::ToolParameters(parameters_schema, false,
                                            Format::kDeepSeek) != nullptr,
             "finite object parameters keep native tool framing");
    }
    if (fixture.canonical) {
      const auto parameters = JsonConstraint::ToolParameters(
          parameters_schema, false, fixture.format);
      Expect(parameters != nullptr, "native tool schema is supported");
      const auto grammar =
          JsonConstraint::WithTools(nullptr, {{"read", parameters}},
                                    fixture.required, true, fixture.format);
      // As in llama.cpp, native calls end the output (Qwen may add the
      // whitespace llama.cpp's `space` admits). Text after them is reachable
      // only without that grammar, e.g. the JSON envelope runners use.
      std::string_view admitted = fixture.raw;
      if (fixture.format == Format::kDeepSeek) {
        constexpr std::string_view kClose = "\n</｜DSML｜tool_calls>";
        admitted = admitted.substr(0, admitted.find(kClose) + kClose.size());
      } else if (fixture.format == Format::kQwen) {
        constexpr std::string_view kClose = "</tool_call>";
        auto end = admitted.find(kClose) + kClose.size();
        while (end < admitted.size() && admitted[end] == '\n')
          ++end;
        admitted = admitted.substr(0, end);
      }
      auto state = grammar->Start();
      for (const unsigned char byte : admitted) {
        state = grammar->Advance(state, byte);
        Expect(!state.empty(), "fixture is admitted by the production grammar");
      }
      Expect(grammar->Complete(state) ==
                 (fixture.complete || admitted.size() < fixture.raw.size()),
             "only complete fixture may terminate normally");
      if (admitted.size() < fixture.raw.size())
        Expect(grammar
                   ->Advance(state, static_cast<unsigned char>(
                                        fixture.raw[admitted.size()]))
                   .empty(),
               "native output ends after its calls");
    }
    for (const bool responses : {false, true})
      for (const bool stream : {false, true})
        for (const bool fragmented : {false, true}) {
          auto body = superroc::json::parse(R"({"model":"test-model",
            "reasoning_effort":"none","tool_choice":"auto",
            "messages":[{"role":"user","content":"Read the fixtures."}],
            "tools":[{"type":"function","function":{"name":"read",
              "strict":false}}]})");
          auto tool = body["tools"].items()[0];
          tool["function"]["parameters"] = parameters_schema;
          body["tools"] = Value::array();
          body["tools"].push_back(responses ? *tool.find("function") : tool);
          if (responses) {
            auto flat = body["tools"].items()[0];
            flat["type"] = "function";
            body["tools"] = Value::array();
            body["tools"].push_back(std::move(flat));
          }
          body["stream"] = stream;
          body["tool_choice"] = fixture.required ? "required" : "auto";
          FakeBackend backend;
          backend.tool_format = fixture.admitted_format;
          backend.finish_reason =
              fixture.complete ? fixture.finish : Finish::kLength;
          if (fragmented)
            for (const char byte : fixture.raw)
              backend.pieces.emplace_back(1, byte);
          else
            backend.pieces = {fixture.raw};
          superroc::server::HttpResponse response;
          if (responses) {
            superroc::server::ChatRequest chat;
            chat.reasoning.enabled = false;
            Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
                   "Responses accepts tool controls");
            response = superroc::server::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 512, {}, stream);
          } else {
            response = superroc::server::HandleOpenAiChat(Request(body.dump()),
                                                          backend);
          }
          Expect(response.status == 200, "native tool request succeeds");
          backend.tool_format.reset();
          std::string text, deltas;
          std::vector<std::string> paths;
          std::vector<Value> chat_calls;
          const auto call = [&](const Value& function) {
            Expect(function.member_str("name") == "read",
                   "only the declared intended call is returned");
            const auto arguments =
                superroc::json::parse(function.member_str("arguments"));
            Expect(arguments.size() == 1, "call has exactly its path argument");
            paths.push_back(arguments.member_str("path"));
          };
          const auto collect = [&](const Value& event) {
            if (responses) {
              if (event.member_str("type") == "response.output_text.delta")
                deltas += event.member_str("delta");
              const auto* result = stream ? event.find("response") : &event;
              if (!result ||
                  (stream && event.member_str("type") != "response.completed" &&
                   event.member_str("type") != "response.incomplete"))
                return;
              for (const auto& item : result->find("output")->items())
                if (item.member_str("type") == "function_call")
                  call(item);
                else if (item.member_str("type") == "message")
                  for (const auto& part : item.find("content")->items())
                    text += part.member_str("text");
            } else {
              for (const auto& choice : event.find("choices")->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                text += message->member_str("content");
                if (const auto* calls = message->find("tool_calls"))
                  AppendToolDeltas(chat_calls, *calls, stream);
              }
            }
          };
          if (stream)
            response.streaming_body([&](std::string_view chunk) {
              const auto data = chunk.find("data: ");
              Expect(data != std::string_view::npos, "stream uses SSE framing");
              const auto payload = chunk.substr(data + 6);
              if (!payload.starts_with("[DONE]"))
                collect(superroc::json::parse(payload));
              return true;
            });
          else
            collect(superroc::json::parse(response.body));
          for (const auto& tool : chat_calls)
            call(*tool.find("function"));
          Expect(backend.last_request.constrained_tools && backend.completed,
                 "tool request uses constrained generation");
          Expect(paths == fixture.paths,
                 "complete calls and literal arguments retain ownership");
          Expect(text == fixture.text,
                 "ordinary text outside complete tool envelopes survives");
          if (responses && stream)
            Expect(deltas == text,
                   "Responses text deltas agree with the final output");
        }
  }
}

void TestNativeReferencedArgumentTypes() {
  using superroc::json::Value;
  const auto arguments = superroc::json::parse(
      R"({"n":42,"b":true,"a":[1],"o":{"x":2},"s":"42","z":null})");
  const auto schema = superroc::json::parse(R"({
    "type":"object","properties":{
      "n":{"$ref":"#/$defs/number~1type~0"},
      "b":{"$ref":"#/$defs/boolean"},"a":{"$ref":"#/$defs/array"},
      "o":{"$ref":"#/$defs/object"},"s":{"$ref":"#/$defs/string"},
      "z":{"$ref":"#/$defs/null"}},
    "required":["n","b","a","o","s","z"],"additionalProperties":false,
    "$defs":{"number/type~":{"type":"integer"},"boolean":{"type":"boolean"},
      "array":{"type":"array","items":{"type":"integer"}},
      "object":{"type":"object","properties":{"x":{"type":"integer"}},
                "required":["x"],"additionalProperties":false},
      "string":{"type":"string"},"null":{"type":"null"}}})");
  for (const bool root_reference : {false, true})
    for (const bool responses : {false, true}) {
      auto parameters = schema;
      if (root_reference) {
        parameters = Value::object();
        parameters["$ref"] = "#/$defs/Arguments";
        parameters["$defs"] = *schema.find("$defs");
        auto object = Value::object();
        for (const auto& [key, value] : schema.members())
          if (key != "$defs")
            object[key] = value;
        parameters["$defs"]["Arguments"] = std::move(object);
      }
      auto body = superroc::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "tools":[{"type":"function","function":{"name":"f","strict":true}}],
        "tool_choice":"required"})");
      auto tool = body["tools"].items()[0];
      tool["function"]["parameters"] = parameters;
      body["tools"] = Value::array();
      body["tools"].push_back(std::move(tool));
      FakeBackend backend;
      std::string call = "<tool_call>\n<function=f>\n";
      for (const auto& [name, value] : arguments.members())
        call += "<parameter=" + name + ">\n" +
                (value.is_string() ? value.str() : value.dump()) +
                "\n</parameter>\n";
      backend.pieces = {call + "</function>\n</tool_call>"};
      superroc::server::HttpResponse response;
      if (responses) {
        superroc::server::ChatRequest chat;
        Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
               "referenced Responses tool schema is accepted");
        response = superroc::server::CreateOpenAiResponse(
            Request(body.dump()), backend, chat, 256, {}, false);
      } else {
        response =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      }
      Expect(response.status == 200, "referenced native tool succeeds");
      const auto output = superroc::json::parse(response.body);
      const auto encoded =
          responses
              ? output.find("output")->items().back().member_str("arguments")
              : output.find("choices")
                    ->items()[0]
                    .find("message")
                    ->find("tool_calls")
                    ->items()[0]
                    .find("function")
                    ->member_str("arguments");
      Expect(encoded == arguments.dump(),
             "native argument types follow property and root references");
    }
}

// A definition that refers to itself through several allOf branches fans
// out at every level. Typing the native argument, on every re-parse of a
// streamed call, and compiling its grammar must stay bounded rather than visit
// width^depth schema nodes. The handler runs on a worker thread so a hang
// fails the test instead of stalling it.
void TestSelfReferencingToolSchemaIsBounded() {
  for (const unsigned width : {3U, 16U})
    for (const bool stream : {false, true}) {
      auto parameters = superroc::json::parse(R"({
        "type":"object","properties":{"v":{"$ref":"#/$defs/a"}},
        "required":["v"],"$defs":{"a":{"allOf":[]}}})");
      for (unsigned i = 0; i < width; ++i)
        parameters["$defs"]["a"]["allOf"].push_back(
            superroc::json::parse(R"({"$ref":"#/$defs/a"})"));
      auto body = superroc::json::parse(R"({"model":"test-model",
        "messages":[{"role":"user","content":"call record"}],
        "tools":[],"tool_choice":"required"})");
      auto tool = superroc::json::Value::object();
      tool["type"] = "function";
      tool["function"]["name"] = "record";
      tool["function"]["parameters"] = parameters;
      body["tools"].push_back(std::move(tool));
      body["stream"] = stream;
      auto run = std::async(std::launch::async, [text = body.dump(), stream] {
        FakeBackend backend;
        backend.tool_format =
            superroc::sampling::JsonConstraint::ToolFormat::kQwen;
        const std::string raw =
            "<tool_call>\n<function=record>\n<parameter=v>\n5\n"
            "</parameter>\n</function>\n</tool_call>";
        if (stream)
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces = {raw};
        const auto response =
            superroc::server::HandleOpenAiChat(Request(text), backend);
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        return response.status;
      });
      if (run.wait_for(5s) != std::future_status::ready) {
        // The stuck worker would block a normal exit; leave at once.
        std::cerr << "Assertion failed: a self-referencing tool schema is "
                     "handled within 5 seconds (width="
                  << width << " stream=" << stream << ")\n";
        std::_Exit(1);
      }
      (void)run.get();
    }
}

// Schemas that used to force a JSON envelope now stay native (#438). Their raw
// values are typed as llama.cpp's qwen3-coder parser types them: a schema that
// admits other JSON types tries them first, an exact string stays text.
void TestNativeArgumentTypingMatrix() {
  struct Case {
    const char* schema;
    const char* raw;
    const char* expected;
  };
  const std::vector<Case> cases{
      {R"({"type":"string","pattern":"^[0-9]+$"})", "42", R"("42")"},
      {R"({"type":"string","format":"uri"})", "https://a.b",
       R"("https://a.b")"},
      {R"({"type":"string","default":"x","examples":["y"]})", "true",
       R"("true")"},
      {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", "42", "42"},
      {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", "forty",
       R"("forty")"},
      {R"({"allOf":[{"type":"string"},{"minLength":1}]})", "42", R"("42")"},
      {R"({"allOf":[{"type":"integer"},{"minimum":1}]})", "42", "42"},
      {R"({"const":"42"})", "42", R"("42")"},
      {R"({"enum":["true","false"]})", "true", R"("true")"},
      {R"({"enum":["null","42"]})", "null", R"("null")"},
      {R"({"anyOf":[{"const":"42"},{"type":"null"}]})", "42", R"("42")"},
      {R"({"enum":["42",17]})", "17", "17"},
      {R"({"type":"boolean"})", "True", "true"},
      {R"({"minLength":1})", "42", R"("42")"},
      {R"({"pattern":".*"})", "true", R"("true")"},
      {R"({"not":{"type":"null"}})", "plain", R"("plain")"},
      {R"({"type":["string","null"]})", "null", "null"},
      {R"({"anyOf":[{"type":"integer"},{"type":"null"}]})", "null", "null"},
      {R"({"type":"integer","exclusiveMinimum":0,"maximum":9007199254740991})",
       "240000", "240000"},
      {R"({"type":"object","properties":{"x":{"type":"integer"}}})",
       R"({"x": 1})", R"({"x":1})"},
      {R"({"type":"array","items":{"type":"object"}})", R"([{"k": "v"}])",
       R"([{"k":"v"}])"},
      // A recursive schema the grammar cannot enforce keeps its JSON value.
      {R"({"$ref":"#"})", "5", "5"},
      {R"({"type":"string"})", "line 1\n<b>\"q\"</b>",
       R"("line 1\n<b>\"q\"</b>")"},
      {R"({"type":"string"})", "line\n</parameter> is literal\nend",
       R"("line\n</parameter> is literal\nend")"},
      {R"({"type":"string"})",
       "line\n</parameter> <parameter=other>literal\nend",
       R"("line\n</parameter> <parameter=other>literal\nend")"},
      {R"({"type":"string"})", "line\n</parameter> </function>literal\nend",
       R"("line\n</parameter> </function>literal\nend")"},
  };
  for (const auto& item : cases) {
    for (
        const auto* root :
        {R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object"})",
         R"({"type":"object","additionalProperties":true})"}) {
      for (const bool stream : {false, true}) {
        auto parameters = superroc::json::parse(root);
        parameters["properties"]["v"] = superroc::json::parse(item.schema);
        parameters["required"] = superroc::json::parse(R"(["v"])");
        auto body = superroc::json::parse(R"({"model":"test-model",
          "messages":[{"role":"user","content":"call record"}],
          "tools":[],"tool_choice":"required"})");
        auto tool = superroc::json::Value::object();
        tool["type"] = "function";
        tool["function"]["name"] = "record";
        tool["function"]["parameters"] = parameters;
        body["tools"].push_back(std::move(tool));
        body["stream"] = stream;
        FakeBackend backend;
        backend.tool_format =
            superroc::sampling::JsonConstraint::ToolFormat::kQwen;
        const auto raw = std::string(
                             "<tool_call>\n<function=record>\n"
                             "<parameter=v>\n") +
                         item.raw + "\n</parameter>\n</function>\n</tool_call>";
        if (stream)
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces = {raw};
        const auto response =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        if (response.status != 200)
          std::cerr << "native schema=" << item.schema << " raw=" << item.raw
                    << " status=" << response.status
                    << " body=" << response.body << '\n';
        Expect(response.status == 200, "native typed call succeeds");
        std::string arguments;
        std::string content;
        if (stream) {
          response.streaming_body([&](std::string_view part) {
            if (part == "data: [DONE]\n\n")
              return true;
            const auto event = superroc::json::parse(part.substr(6));
            for (const auto& choice : event.find("choices")->items())
              if (const auto* delta = choice.find("delta")) {
                content += delta->member_str("content");
                if (const auto* calls = delta->find("tool_calls"))
                  for (const auto& call : calls->items())
                    arguments += call.find("function")->member_str("arguments");
              }
            return true;
          });
        } else {
          const auto output = superroc::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          content = message.member_str("content");
          if (const auto* calls = message.find("tool_calls"))
            arguments =
                calls->items()[0].find("function")->member_str("arguments");
        }
        const auto expected = std::string(R"({"v":)") + item.expected + "}";
        if (arguments.empty() || superroc::json::parse(arguments).dump() !=
                                     superroc::json::parse(expected).dump())
          std::cerr << "typing schema=" << item.schema << " raw=" << item.raw
                    << " stream=" << stream << " got=" << arguments << '\n';
        Expect(!arguments.empty() && superroc::json::parse(arguments).dump() ==
                                         superroc::json::parse(expected).dump(),
               "native arguments are typed as llama.cpp types them");
        Expect(content.empty(), "a native call leaves no visible framing");
      }
    }
  }
  // Parseable JSON and Python-literal recovery must both respect a known
  // argument type. A malformed call must not invoke a tool with another type.
  for (const auto& [type, raw] :
       std::vector<std::pair<std::string, std::string>>{{"integer", "true"},
                                                        {"integer", "True"},
                                                        {"boolean", "1"},
                                                        {"array", "{}"},
                                                        {"object", "null"}}) {
    auto body = superroc::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"call record"}],
      "tools":[{"type":"function","function":{"name":"record",
        "parameters":{"type":"object","properties":{"v":{"type":"integer"}},
        "required":["v"],"additionalProperties":false}}}]})");
    auto tool = body["tools"].items()[0];
    tool["function"]["parameters"]["properties"]["v"]["type"] = type;
    body["tools"] = superroc::json::Value::array();
    body["tools"].push_back(std::move(tool));
    FakeBackend backend;
    backend.tool_format = superroc::sampling::JsonConstraint::ToolFormat::kQwen;
    backend.pieces = {"<tool_call>\n<function=record>\n<parameter=v>\n" + raw +
                      "\n</parameter>\n</function>\n</tool_call>"};
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "invalid native output is handled safely");
    const auto output = superroc::json::parse(response.body);
    const auto& message = *output.find("choices")->items()[0].find("message");
    Expect(!message.find("tool_calls"),
           "a value with the wrong declared type is not invoked");
  }
  // A declared name with surrounding spaces remains exact. llama.cpp's
  // JSON mapper trims it despite matching the exact key in its PEG grammar.
  for (const bool stream : {false, true}) {
    auto body = superroc::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"call record"}],
      "tools":[{"type":"function","function":{"name":"record","strict":true,
        "parameters":{"type":"object","properties":{" value ":{"type":"string"}},
        "required":[" value "],"additionalProperties":false}}}],
      "tool_choice":"required"})");
    body["stream"] = stream;
    FakeBackend backend;
    backend.tool_format = superroc::sampling::JsonConstraint::ToolFormat::kQwen;
    backend.pieces = {
        "<tool_call>\n<function=record>\n<parameter= value >\nx\n</parameter>\n"
        "</function>\n</tool_call>"};
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "spaced parameter call succeeds");
    std::string arguments;
    if (stream) {
      response.streaming_body([&](std::string_view part) {
        if (part == "data: [DONE]\n\n")
          return true;
        const auto event = superroc::json::parse(part.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            if (const auto* calls = delta->find("tool_calls"))
              for (const auto& call : calls->items())
                arguments += call.find("function")->member_str("arguments");
        return true;
      });
    } else {
      const auto output = superroc::json::parse(response.body);
      arguments = output.find("choices")
                      ->items()[0]
                      .find("message")
                      ->find("tool_calls")
                      ->items()[0]
                      .find("function")
                      ->member_str("arguments");
    }
    Expect(arguments == R"({" value ":"x"})",
           "a declared spaced name keeps its exact spelling");
  }
}

void TestNativeUnionToolTypes() {
  // Non-strict unions stay in Qwen's native syntax (#383). The parser tries
  // their typed alternatives first, as llama.cpp's qwen3-coder parser does,
  // while plain strings keep quotes and literal JSON text.
  auto body = superroc::json::parse(R"({"model":"test-model",
    "messages":[{"role":"user","content":"call record"}],
    "tools":[{"type":"function","function":{"name":"record","parameters":{
      "type":"object","properties":{
        "content":{"type":"string"},
        "provider":{"anyOf":[{"type":"string","const":"brave"},
                             {"type":"string","const":"exa"}]},
        "args":{"anyOf":[{"type":"string"},
                         {"type":"object","additionalProperties":true}]},
        "label":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "note":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "limit":{"anyOf":[{"type":"integer"},{"type":"null"}]}},
      "required":["content"]}}}],
    "tool_choice":"auto"})");
  FakeBackend backend;
  backend.pieces = {
      "<tool_call>\n<function=record>\n"
      "<parameter=content>\n#include \"a.h\"\n42\n</parameter>\n"
      "<parameter=provider>\nexa\n</parameter>\n"
      "<parameter=args>\n{\"key\": 1}\n</parameter>\n"
      "<parameter=label>\nnull\n</parameter>\n"
      "<parameter=note>\nplain text\n</parameter>\n"
      "<parameter=limit>\n3\n</parameter>\n"
      "</function>\n</tool_call>"};
  const auto response =
      superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200, "native union call succeeds");
  const auto output = superroc::json::parse(response.body);
  const auto arguments = superroc::json::parse(output.find("choices")
                                                   ->items()[0]
                                                   .find("message")
                                                   ->find("tool_calls")
                                                   ->items()[0]
                                                   .find("function")
                                                   ->member_str("arguments"));
  Expect(arguments.dump() ==
             superroc::json::parse(R"({"content":"#include \"a.h\"\n42",
               "provider":"exa","args":{"key":1},"label":null,
               "note":"plain text","limit":3})")
                 .dump(),
         "native union arguments try typed alternatives before text");
}

void TestWildcardToolTypes() {
  using superroc::json::Value;
  using Constraint = superroc::sampling::JsonConstraint;
  using Format = Constraint::ToolFormat;
  const auto schema = superroc::json::parse(R"({"type":"object",
    "properties":{"value":{"type":"string"}},"required":["value"],
    "patternProperties":{"^x_":{"type":"integer"}}})");
  const auto arguments = superroc::json::parse(
      R"({"value":"alpha","x_n":1,"x_b":true,"x_z":null,"x_a":[1],"x_o":{"n":1},"x_s":"1"})");
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const auto parameters = Constraint::ToolParameters(schema, false, format);
    Expect(parameters != nullptr, "wildcard tools keep native framing");
    const auto grammar = Constraint::WithTools(
        nullptr, {{"record", parameters}}, true, false, format);
    // Qwen tags carry no type flag, so as in llama.cpp only declared
    // parameters are generated; DeepSeek's flag keeps typed wildcards.
    const auto expected = format == Format::kQwen
                              ? superroc::json::parse(R"({"value":"alpha"})")
                              : arguments;
    std::string call;
    if (format == Format::kQwen) {
      std::string extras;
      for (const auto& [name, value] : arguments.members())
        if (name != "value")
          extras += "<parameter=" + name + ">\n" +
                    (value.is_string() ? value.str() : value.dump()) +
                    "\n</parameter>\n";
      const std::string head =
          "<tool_call>\n<function=record>\n<parameter=value>\nalpha\n"
          "</parameter>\n";
      const std::string tail = "</function>\n</tool_call>";
      auto rejected = grammar->Start();
      for (unsigned char byte : head + extras + tail)
        rejected = grammar->Advance(rejected, byte);
      Expect(rejected.empty() || !grammar->Complete(rejected),
             "undeclared Qwen wildcards are not generated");
      call = head + tail;
    } else {
      call = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n";
      for (const auto& [name, value] : arguments.members())
        call += "<｜DSML｜parameter name=\"" + name + "\" string=\"" +
                (value.is_string() ? "true" : "false") + "\">" +
                (value.is_string() ? value.str() : value.dump()) +
                "</｜DSML｜parameter>\n";
      call += "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    }
    auto state = grammar->Start();
    for (unsigned char byte : call)
      state = grammar->Advance(state, byte);
    Expect(grammar->Complete(state), "round-trip call is grammar-admissible");
    for (bool responses : {false, true}) {
      auto body = superroc::json::parse(R"({"model":"test-model",
        "messages":[{"role":"user","content":"call record"}],
        "tools":[{"type":"function","function":{"name":"record","strict":false}}],
        "tool_choice":"auto"})");
      auto tool = body["tools"].items()[0];
      tool["function"]["parameters"] = schema;
      body["tools"] = Value::array();
      body["tools"].push_back(std::move(tool));
      FakeBackend backend;
      backend.pieces = {call};
      superroc::server::HttpResponse response;
      if (responses) {
        superroc::server::ChatRequest chat;
        Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
               "wildcard Responses controls are accepted");
        response = superroc::server::CreateOpenAiResponse(
            Request(body.dump()), backend, chat, 256, {}, false);
      } else {
        response =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      }
      Expect(response.status == 200, "wildcard call succeeds");
      const auto output = superroc::json::parse(response.body);
      const auto encoded =
          responses
              ? output.find("output")->items().back().member_str("arguments")
              : output.find("choices")
                    ->items()[0]
                    .find("message")
                    ->find("tool_calls")
                    ->items()[0]
                    .find("function")
                    ->member_str("arguments");
      Expect(encoded == expected.dump(),
             "wildcard JSON types survive transport");
    }
  }
}

void TestToolMetadataAndFraming() {
  using superroc::json::Value;
  auto body = superroc::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"call f"}],
    "tools":[{"type":"function","function":{"name":"f","strict":true,
      "parameters":{"type":"object","properties":{"text":{"type":"string"}},
        "required":["text"],"additionalProperties":false}}}],
    "tool_choice":{"type":"function","name":"f"},
    "parallel_tool_calls":null})");
  for (const bool stream : {false, true}) {
    superroc::server::ChatRequest chat;
    Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts nullable parallel_tool_calls");
    Expect(chat.forced_tool_name == "f" && !chat.parallel_tool_calls,
           "named tools retain their identity and single-call semantics");
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>\n<function=f>\n<parameter=text>\r\nliteral\r\r\n"
        "</parameter>\n</function>\n</tool_call>"};
    const auto response = superroc::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 256, {}, stream);
    const auto inspect = [&](const Value& result) {
      const auto* choice = result.find("tool_choice");
      Expect(choice && choice->member_str("type") == "function" &&
                 choice->member_str("name") == "f",
             "Responses echoes named function choices, including lifecycle "
             "events");
      if (result.member_str("status") == "completed") {
        const auto arguments = superroc::json::parse(
            result.find("output")->items().back().member_str("arguments"));
        Expect(arguments.member_str("text") == "literal\r",
               "CRLF framing retains a literal trailing carriage return");
      }
    };
    if (stream)
      response.streaming_body([&](std::string_view chunk) {
        const auto event =
            superroc::json::parse(chunk.substr(chunk.find("data: ") + 6));
        if (const auto* result = event.find("response"))
          inspect(*result);
        return true;
      });
    else
      inspect(superroc::json::parse(response.body));
  }
  body["tool_choice"] = "auto";
  superroc::server::ChatRequest chat;
  Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat) &&
             chat.parallel_tool_calls && chat.forced_tool_name.empty(),
         "null Responses parallel control retains default");
  chat.forced_tool_name = "f";
  Expect(
      !superroc::server::ParseOpenAiResponseControls(
          superroc::json::parse(R"({"tool_choice":"none"})"), &chat) &&
          chat.forced_tool_name.empty() &&
          chat.tool_choice == superroc::server::ChatRequest::ToolChoice::kNone,
      "an explicit choice clears inherited named-tool metadata");
  FakeBackend backend;
  Expect(superroc::server::HandleOpenAiChat(Request(body.dump()), backend)
                 .status == 400,
         "Chat Completions parallel control still requires a boolean");
}

void TestResponsesOutput() {
  using Backend = superroc::server::TextGenerationBackend;
  for (const bool reasoning : {false, true}) {
    for (const bool limited : {false, true}) {
      FakeBackend backend;
      backend.pieces =
          reasoning ? std::vector<std::string>{"Check ", "\xE2\x94",
                                               "\x8C</think>", "\nAnswer"}
                    : std::vector<std::string>{"Answer ", "\xE2\x94", "\x8C"};
      backend.finish_reason = limited ? Backend::FinishReason::kLength
                                      : Backend::FinishReason::kStop;
      backend.reasoning_tokens = reasoning ? 3 : 0;
      superroc::server::ChatRequest chat;
      chat.reasoning.enabled = reasoning;
      const auto buffered = superroc::server::CreateOpenAiResponse(
          Request("{}"), backend, chat, 0, {}, false);
      const auto body = superroc::json::parse(buffered.body);
      const auto stream = superroc::server::CreateOpenAiResponse(
          Request("{}"), backend, chat, 0, {}, true);
      std::vector<superroc::json::Value> events;
      std::string text, thought;
      stream.streaming_body([&](std::string_view chunk) {
        const auto begin = chunk.find("\ndata: ");
        Expect(begin != std::string::npos, "Responses SSE has event and data");
        auto event = superroc::json::parse(chunk.substr(begin + 7));
        const auto type = event.member_str("type");
        Expect(chunk.starts_with("event: " + type + "\n"),
               "SSE name matches the semantic event type");
        Expect(event.member_size("sequence_number") == events.size(),
               "Responses events have consecutive sequence numbers");
        if (type == "response.output_text.delta")
          text += event.member_str("delta");
        if (type == "response.reasoning_summary_text.delta")
          thought += event.member_str("delta");
        if (const auto* response = event.find("response")) {
          Expect(response->find("parallel_tool_calls") &&
                     !response->find("parallel_tool_calls")->as_bool() &&
                     response->member_str("tool_choice") == "none" &&
                     response->find("tools")->items().empty(),
                 "Lifecycle events declare the supported tool policy");
        }
        events.push_back(std::move(event));
        return true;
      });
      Expect(events.front().member_str("type") == "response.created" &&
                 events[1].member_str("type") == "response.in_progress",
             "Responses starts with the lifecycle events");
      Expect(events.back().member_str("type") ==
                 (limited ? "response.incomplete" : "response.completed"),
             "Responses reports its terminal status");
      const auto& terminal = *events.back().find("response");
      Expect(text == (reasoning ? "Answer" : "Answer ┌") &&
                 thought == (reasoning ? "Check ┌" : ""),
             "Responses preserves UTF-8 and separates reasoning from text");
      const auto& items = terminal.find("output")->items();
      const auto& buffered_items = body.find("output")->items();
      Expect(items.size() == buffered_items.size(),
             "Buffered and streamed Responses have the same output items");
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto field =
            items[i].member_str("type") == "reasoning" ? "summary" : "content";
        Expect(items[i].find(field)->dump() ==
                   buffered_items[i].find(field)->dump(),
               "Buffered and streamed text/reasoning agree");
      }
      Expect(terminal.find("usage")
                     ->find("input_tokens_details")
                     ->member_size("cached_tokens") == 5,
             "Responses retains prompt-cache usage");
      for (const auto* response : {&body, &terminal}) {
        Expect(response->find("parallel_tool_calls") &&
                   !response->find("parallel_tool_calls")->as_bool() &&
                   response->member_str("tool_choice") == "none" &&
                   response->find("tools")->items().empty(),
               "Responses includes SDK-required tool fields");
        const auto& usage = *response->find("usage");
        Expect(usage.find("input_tokens_details")
                           ->member_size("cache_write_tokens") == 2 &&
                   usage.find("output_tokens_details")
                           ->member_size("reasoning_tokens") ==
                       backend.reasoning_tokens &&
                   usage.member_size("output_tokens") == backend.pieces.size(),
               "Responses includes new-cache and actual reasoning usage");
      }
    }
  }
}

void TestThinkingTokensInUsage() {
  // Chat and Messages say how many of the generated tokens were thinking, each
  // in its own field, buffered and at the end of a stream.
  for (const std::size_t thinking : {std::size_t{0}, std::size_t{2}}) {
    FakeBackend backend;
    backend.pieces = {"plan", " it</think>", "Answer"};
    backend.reasoning_tokens = thinking;
    const auto chat = superroc::json::parse(
        superroc::server::HandleOpenAiChat(Request(R"({"model":"test-model",
                "messages":[{"role":"user","content":"hi"}]})"),
                                           backend)
            .body);
    const auto* details = chat.find("usage")->find("completion_tokens_details");
    Expect(details != nullptr &&
               details->member_size("reasoning_tokens") == thinking,
           "a chat reply counts its thinking tokens");
    const auto streamed = superroc::server::HandleOpenAiChat(
        Request(R"({"model":"test-model","stream":true,
            "stream_options":{"include_usage":true},
            "messages":[{"role":"user","content":"hi"}]})"),
        backend);
    std::string body;
    streamed.streaming_body([&](std::string_view chunk) {
      body += chunk;
      return true;
    });
    Expect(body.find("\"completion_tokens_details\":{\"reasoning_tokens\":" +
                     std::to_string(thinking) + "}") != std::string::npos,
           "the usage chunk counts the thinking tokens");
    superroc::server::ChatRequest request;
    request.reasoning.enabled = true;
    const auto messages = superroc::json::parse(
        superroc::server::CreateAnthropicMessage(Request("{}"), backend,
                                                 request, 20, {}, false)
            .body);
    const auto* output = messages.find("usage")->find("output_tokens_details");
    Expect(
        output != nullptr && output->member_size("thinking_tokens") == thinking,
        "a Messages reply counts its thinking tokens");
  }
}

void TestResponsesLiveAndCancellation() {
  FakeBackend backend;
  backend.pieces = {"<tool_call>first", "second"};
  backend.block_after_first_piece = true;
  auto response = superroc::server::CreateOpenAiResponse(Request("{}"), backend,
                                                         {}, 0, {}, true);
  std::atomic<bool> first{false};
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view chunk) {
      if (chunk.find("event: response.output_text.delta") != std::string::npos)
        first = true;
      return true;
    });
  });
  Expect(backend.WaitForFirstPiece() && first && !backend.completed,
         "Responses sends text before generation completes");
  backend.Release();
  writer.join();

  backend.block_after_first_piece = false;
  backend.completed = false;
  auto cancelled = superroc::server::CreateOpenAiResponse(
      Request("{}"), backend, {}, 0, {}, true);
  bool terminal = false;
  cancelled.streaming_body([&](std::string_view chunk) {
    terminal |= chunk.find("event: response.completed") != std::string::npos;
    return chunk.find("event: response.output_text.delta") == std::string::npos;
  });
  Expect(!terminal && !backend.completed,
         "Responses disconnect cancels generation without a completed event");
}

// A buffered reply whose generation was cancelled (the client went away or
// the server shut down) must not look like a complete answer: the text is
// cut short, so each route answers 499 with code request_cancelled.
void TestCancelledBufferedReplyIsAnError() {
  const auto cancelled_error =
      [](const superroc::server::HttpResponse& response) {
        if (response.status != 499)
          return false;
        const auto body = superroc::json::parse(response.body);
        const auto* error = body.find("error");
        return error != nullptr &&
               error->member_str("code", "") == "request_cancelled" &&
               error->member_str("type", "") == "server_error" &&
               error->member_str("message", "") == "request cancelled";
      };

  FakeBackend chat_backend;
  chat_backend.pieces = {"Hello", " world"};
  auto chat_request = Request(
      R"({"model":"test-model","messages":[{"role":"user","content":"hi"}]})");
  chat_request.is_cancelled = [] { return true; };
  const auto chat =
      superroc::server::HandleOpenAiChat(chat_request, chat_backend);
  Expect(cancelled_error(chat),
         "cancelled buffered Chat Completions answers 499 request_cancelled");
  Expect(chat.body.find("finish_reason") == std::string::npos,
         "cancelled buffered Chat Completions sends no success body");

  FakeBackend responses_backend;
  responses_backend.pieces = {"Hello", " world"};
  auto responses_request = Request("{}");
  responses_request.is_cancelled = [] { return true; };
  const auto responses = superroc::server::CreateOpenAiResponse(
      responses_request, responses_backend, {}, 0, {}, false);
  Expect(cancelled_error(responses),
         "cancelled buffered Responses answers 499, not a null body");
}

}  // namespace

void TestStreamingPromptProgress() {
  FakeBackend backend;
  backend.pieces = {"Hel", "lo"};
  backend.progress = {{.total = 7, .cache = 5, .processed = 5, .time_ms = 0},
                      {.total = 7, .cache = 5, .processed = 7, .time_ms = 3}};
  const auto stream = [&](std::string_view options) {
    auto response = superroc::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],)"
            R"("stream":true)" +
            std::string(options) + "}"),
        backend);
    Expect(response.status == 200 && response.streaming_body,
           "progress request streams");
    std::string output;
    response.streaming_body([&](std::string_view chunk) {
      output.append(chunk);
      return true;
    });
    return output;
  };

  const auto output = stream(R"(,"return_progress":true)");
  const auto first = output.find(
      R"("delta":{},"finish_reason":null}],)"
      R"("prompt_progress":{"total":7,"cache":5,"processed":5,"time_ms":0}})");
  const auto last = output.find(
      R"("delta":{},"finish_reason":null}],)"
      R"("prompt_progress":{"total":7,"cache":5,"processed":7,"time_ms":3}})");
  const auto content = output.find(R"("content":"Hel")");
  Expect(first != std::string::npos && last != std::string::npos &&
             first < last && last < content,
         "empty-delta prompt progress chunks precede streamed content");

  for (const auto* options :
       {"", R"(,"return_progress":false)", R"(,"return_progress":null)"}) {
    Expect(stream(options).find("prompt_progress") == std::string::npos,
           "prompt progress is opt-in");
  }

  const auto invalid = superroc::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],)"
          R"("stream":true,"return_progress":"yes"})"),
      backend);
  Expect(invalid.status == 400 &&
             invalid.body.find("invalid_return_progress") != std::string::npos,
         "return_progress must be a boolean");
}

void TestResponsesPromptProgress() {
  FakeBackend backend;
  backend.pieces = {"Hel", "lo"};
  backend.progress = {{.total = 7, .cache = 5, .processed = 5, .time_ms = 0},
                      {.total = 7, .cache = 5, .processed = 7, .time_ms = 3}};
  for (const auto* setting : {"true", "false", "null"}) {
    superroc::server::ChatRequest chat;
    const auto body = superroc::json::parse(
        std::string(R"({"return_progress":)") + setting + "}");
    Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts boolean and null progress settings");
    const auto response = superroc::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 8, {}, true);
    std::size_t sequence = 0, progress_count = 0;
    bool content_seen = false;
    response.streaming_body([&](std::string_view chunk) {
      const auto offset = chunk.find("data: ");
      Expect(offset != std::string_view::npos, "Responses SSE contains data");
      const auto event = superroc::json::parse(chunk.substr(offset + 6));
      Expect(event.member_size("sequence_number") == sequence++,
             "progress preserves contiguous Responses sequence numbers");
      if (const auto* progress = event.find("prompt_progress")) {
        Expect(
            !content_seen &&
                event.member_str("type") == "response.in_progress" &&
                event.find("response")->member_str("status") == "in_progress",
            "Responses progress precedes content in an in_progress event");
        Expect(
            progress->member_size("processed") == (progress_count == 0 ? 5 : 7),
            "Responses progress preserves cached and processed counts");
        ++progress_count;
      }
      content_seen |= event.member_str("type") == "response.output_text.delta";
      return true;
    });
    Expect(content_seen && progress_count == (chat.return_progress ? 2 : 0),
           "Responses progress is opt-in and preserves content");
  }
  superroc::server::ChatRequest chat;
  Expect(superroc::server::ParseOpenAiResponseControls(
             superroc::json::parse(R"({"return_progress":1})"), &chat)
             .has_value(),
         "Responses rejects non-boolean progress settings");
}

// Issue #383: the model repeats the closing framing of a call it just made, and
// a client that stores assistant content replays that markup as history on
// every later turn. Issue #266: the same framing folded into an argument value
// or an unfinished call silently dropped. Both are parse-path defects, so they
// are covered here for buffered and streamed transports.
void TestToolClosingFraming() {
  using superroc::json::Value;
  const auto schema = superroc::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"}},
      "required":["text"],"additionalProperties":false}}}]
  })");
  const std::string call =
      "<tool_call><function=f><parameter=text>\n42\n</parameter></function></"
      "tool_call>";
  const std::string inline_call =
      "<tool_call><function=f><parameter=text>42</parameter></function></"
      "tool_call>";
  const std::string envelope =
      "<invoke name=\"f\"><parameter name=\"text\">x</parameter></invoke>";
  const std::string raw_xml =
      "<invoke name=\"documentation\"><parameter "
      "name=\"text\">x</parameter></invoke>";
  struct Case {
    std::string text;
    std::size_t calls;
    std::string argument;
    std::string content;
  };
  const std::vector<Case> qwen_cases{
      {"I'll update `config.py\n" + call, 1, R"({"text":"42"})",
       "I'll update `config.py\n"},
      {"Let`s write it.\n" + call, 1, R"({"text":"42"})", "Let`s write it.\n"},
      {"looks like `" + call + "` and no call.", 0, "",
       "looks like `" + call + "` and no call."},
      {"looks like ``" + call + "`` and no call.", 0, "",
       "looks like ``" + call + "`` and no call."},
      {"looks like `" + call, 1, R"({"text":"42"})", "looks like `"},
      {"looks like ``" + call, 1, R"({"text":"42"})", "looks like ``"},
      {"`example\n\n" + call, 1, R"({"text":"42"})", "`example\n\n"},
      {"looks like `literal <think>\n" + call + "`", 0, "",
       "looks like `literal <think>\n" + call + "`"},
      {call + "\n</invoke>\n</parameter>\n</function>\n", 1, R"({"text":"42"})",
       ""},
      {call + "\n</function>\n" + call, 2, R"({"text":"42"})", ""},
      {call + "\n" + envelope, 1, R"({"text":"42"})", ""},
      {call + "\n</invoke>\n<|im_end|>", 1, R"({"text":"42"})",
       std::string(kImEnd)},
      {"</invoke>\n" + call, 1, R"({"text":"42"})", "</invoke>\n"},
      {"</invoke>", 0, "", "</invoke>"},
      {"Text </parameter>", 0, "", "Text </parameter>"},
      {"The token is <|im_end|>", 0, "", "The token is <|im_end|>"},
      {"<parameter>x</parameter>", 0, "", "<parameter>x</parameter>"},
      {raw_xml, 0, "", raw_xml},
      {"Raw XML: " + raw_xml, 0, "", "Raw XML: " + raw_xml},
      {envelope, 0, "", ""},
      {"Planning.\n" + envelope, 0, "", "Planning."},
      {"<invoke name=\"f\"><parameter name=\"text\">x", 0, "", ""},
      {"Planning.\n<parameter=text>\nx\n</parameter>\n</function>\n</"
       "tool_call>",
       0, "",
       "Planning.\n<parameter=text>\nx\n</parameter>\n</function>\n</"
       "tool_call>"},
      {"<function=f><parameter=text>x</parameter></function>", 0, "",
       "<function=f><parameter=text>x</parameter></function>"},
      {"```xml\n" + envelope + "\n```", 0, "", "```xml\n" + envelope + "\n```"},
      {"`" + envelope + "` and prose", 0, "", "`" + envelope + "` and prose"},
      {"```python\nprint(1)\n" + call, 1, R"({"text":"42"})",
       "```python\nprint(1)\n"},
      {"```xml\n" + call + "\n```", 0, "", "```xml\n" + call + "\n```"},
      {"```xml\n" + call + "\n```\n" + call, 1, R"({"text":"42"})",
       "```xml\n" + call + "\n```\n"},
      // A tag glued to the closing run ends the block: the call after it is
      // real, and the example inside the block stays quoted text.
      {"```python\nprint(1)\n```" + call, 1, R"({"text":"42"})",
       "```python\nprint(1)\n```"},
      {"```xml\n" + call + "\n```" + call, 1, R"({"text":"42"})",
       "```xml\n" + call + "\n```"},
      {"`" + inline_call + "`", 0, "", "`" + inline_call + "`"},
      {"``" + inline_call + "``", 0, "", "``" + inline_call + "``"},
      {"```xml\n<tool_call><function=unknown></function></tool_call>", 0, "",
       "```xml\n<tool_call><function=unknown></function></tool_call>"},
      {"```xml\n<tool_call><function=f></function></tool_call>", 0, "",
       "```xml\n<tool_call><function=f></function></tool_call>"},
      {"```xml\n<tool_call><function=f><parameter=extra>x</parameter></"
       "function></tool_call>",
       0, "",
       "```xml\n<tool_call><function=f><parameter=extra>x</parameter></"
       "function></tool_call>"},
      {"<tool_call><function=f><parameter=text>\nEOS = "
       "\"<|im_end|>\"\n</parameter></function></tool_call>",
       1, R"({"text":"EOS = \"<|im_end|>\""})", ""},
      {"<tool_call><function=f><parameter=text>\n<|im_start|><|endoftext|>"
       "<|not_a_vocab_entry|>\n</parameter></function></tool_call>",
       1, R"({"text":"<|im_start|><|endoftext|><|not_a_vocab_entry|>"})", ""},
      {"<tool_call><function=f><parameter=text>\n</invoke>\n</parameter></"
       "function></tool_call>",
       1, R"({"text":"</invoke>"})", ""},
  };
  // As in llama.cpp, DeepSeek output is content outside its native block,
  // which ends the output: client envelopes and closers are never removed.
  const std::string dsml =
      "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"f\">\n"
      "<｜DSML｜parameter name=\"text\" string=\"true\">42"
      "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
  const std::vector<Case> deepseek_cases{
      {envelope, 0, "", envelope},
      {"Planning.\n" + envelope, 0, "", "Planning.\n" + envelope},
      {"<invoke name=\"f\"><parameter name=\"text\">x", 0, "",
       "<invoke name=\"f\"><parameter name=\"text\">x"},
      {"</invoke>\n</parameter>", 0, "", "</invoke>\n</parameter>"},
      {call, 0, "", call},
      {"</invoke>" + dsml, 1, R"({"text":"42"})", "</invoke>"},
      {"Planning.\n" + envelope + dsml, 1, R"({"text":"42"})",
       "Planning.\n" + envelope},
  };
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  for (const auto& [format, cases] :
       {std::pair{Format::kQwen, &qwen_cases},
        std::pair{Format::kDeepSeek, &deepseek_cases}})
    for (const auto& item : *cases) {
      for (bool stream : {false, true}) {
        for (bool bytewise : {false, true}) {
          auto body = schema;
          body["stream"] = stream;
          body["tool_choice"] = "auto";
          FakeBackend backend;
          backend.tool_format = format;
          if (bytewise)
            for (const char byte : item.text)
              backend.pieces.emplace_back(1, byte);
          else
            backend.pieces.push_back(item.text);
          const auto response =
              superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
          Expect(response.status == 200, "framing request succeeds");
          std::vector<Value> calls;
          std::string content;
          std::string finish;
          if (!stream) {
            const auto output = superroc::json::parse(response.body);
            const auto& choice = output.find("choices")->items()[0];
            const auto& message = *choice.find("message");
            content = message.member_str("content");
            finish = choice.member_str("finish_reason");
            if (const auto* found = message.find("tool_calls"))
              calls.assign(found->items().begin(), found->items().end());
          } else {
            response.streaming_body([&](std::string_view part) {
              if (part == "data: [DONE]\n\n")
                return true;
              const auto event = superroc::json::parse(part.substr(6));
              if (event.contains("error"))
                std::cerr << "Framing input: " << item.text
                          << "\nStream error: " << event.dump() << '\n';
              Expect(!event.contains("error"),
                     "quoted examples do not start tentative tool calls");
              for (const auto& choice : event.find("choices")->items()) {
                finish += choice.member_str("finish_reason");
                if (const auto* delta = choice.find("delta")) {
                  content += delta->member_str("content");
                  if (const auto* found = delta->find("tool_calls"))
                    AppendToolDeltas(calls, *found, stream);
                }
              }
              return true;
            });
          }
          if (calls.size() != item.calls || content != item.content) {
            std::cerr << "Framing input: " << item.text << "\nstream=" << stream
                      << " bytewise=" << bytewise
                      << "\nExpected content: " << item.content
                      << "\nActual content: " << content
                      << "\nExpected calls: " << item.calls
                      << ", actual: " << calls.size() << '\n';
          }
          Expect(calls.size() == item.calls,
                 "only complete declared calls are emitted");
          Expect(content == item.content,
                 "literal content and framing are distinguished using request "
                 "context");
          Expect(finish == (item.calls ? "tool_calls" : "stop"),
                 "finish reason agrees with parsed calls");
          if (!calls.empty())
            Expect(calls.back().find("function")->member_str("arguments") ==
                       item.argument,
                   "literal arguments survive exactly");
        }
      }
    }
}

void TestUnconstrainedQuoteFallbackChecksSchema() {
  const std::string prefix = "```python\nprint(1)\n";
  const std::string valid =
      "<tool_call>\n<function=f>\n<parameter=text>42</parameter>\n</"
      "function>\n</tool_call>";
  const std::string wrong =
      "<tool_call><function=f><parameter=text>43</parameter></function></"
      "tool_call>";
  const std::string missing = "<tool_call><function=f></function></tool_call>";
  struct Case {
    std::string text;
    bool call;
    std::string content;
  };
  for (const auto& item : std::vector<Case>{
           {prefix + valid, true, prefix},
           {prefix + wrong, false, prefix + wrong},
           {prefix + missing, false, prefix + missing},
           {"looks like `" + valid + "`", false, "looks like `" + valid + "`"},
           {"looks like ``" + valid + "``", false,
            "looks like ``" + valid + "``"},
           {"looks like `" + valid, true, "looks like `"},
           {"I'll update `config.py\n" + valid, true,
            "I'll update `config.py\n"},
           {"Let`s write it.\n" + valid, true, "Let`s write it.\n"},
           {"looks like ``" + valid, true, "looks like ``"},
           {"looks like `" + wrong, false, "looks like `" + wrong},
           {"looks like `" + missing, false, "looks like `" + missing},
           {"looks like `" + wrong + "\n\n", false,
            "looks like `" + wrong + "\n\n"},
       }) {
    for (const bool constrained : {false, true}) {
      for (const bool stream : {false, true}) {
        for (const bool bytewise : {false, true}) {
          superroc::server::ChatRequest chat;
          chat.reasoning.enabled = false;
          Expect(
              !superroc::server::ParseOpenAiResponseControls(
                  superroc::json::parse(
                      R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"text":{"type":"string","const":"42"}},"required":["text"],"additionalProperties":false}}]})"),
                  &chat),
              "fallback fixture has valid tool controls");
          chat.constrained_tools = constrained;
          FakeBackend backend;
          backend.tool_format =
              superroc::sampling::JsonConstraint::ToolFormat::kQwen;
          if (bytewise)
            for (const char byte : item.text)
              backend.pieces.emplace_back(1, byte);
          else
            backend.pieces.push_back(item.text);
          const auto response = superroc::server::CreateOpenAiResponse(
              Request("{}"), backend, chat, 512, {}, stream);
          superroc::json::Value output;
          std::string streamed;
          if (!stream)
            output = superroc::json::parse(response.body);
          else
            response.streaming_body([&](std::string_view chunk) {
              const auto offset = chunk.find("data: ");
              const auto event =
                  superroc::json::parse(chunk.substr(offset + 6));
              if (event.member_str("type") == "response.output_text.delta")
                streamed += event.member_str("delta");
              if (event.member_str("type") == "response.completed")
                output = *event.find("response");
              return true;
            });
          std::string content;
          std::size_t calls = 0;
          for (const auto& part : output.find("output")->items()) {
            if (part.member_str("type") == "function_call") {
              ++calls;
              Expect(part.member_str("name") == "f" &&
                         part.member_str("arguments") == R"({"text":"42"})",
                     "fallback emits exactly the declared schema-valid call");
            }
            if (part.member_str("type") == "message") {
              for (const auto& text : part.find("content")->items())
                content += text.member_str("text");
            }
          }
          Expect(calls == (item.call ? 1u : 0u),
                 "both parser paths apply unfinished-quote schema checks and "
                 "protect "
                 "inline quotations");
          Expect(content == item.content,
                 "quoted documentation and invalid fence examples stay "
                 "byte-exact");
          if (stream)
            Expect(streamed == content,
                   "streamed documentation agrees with the final response");
        }
      }
    }
  }
}

void TestUnfinishedInlineReasoningFallback() {
  const std::string prefix = "Check `foo then\n";
  const std::string valid =
      "<tool_call><function=f><parameter=text>42</parameter></function></"
      "tool_call>";
  const std::string wrong =
      "<tool_call><function=f><parameter=text>43</parameter></function></"
      "tool_call>";
  const std::string missing = "<tool_call><function=f></function></tool_call>";
  struct Case {
    std::string text;
    bool call;
    std::string reasoning;
    std::string content;
  };
  for (const auto& item : std::vector<Case>{
           {prefix + valid, true, prefix, ""},
           {prefix + valid + "</think>", true, prefix, ""},
           {prefix + wrong, false, prefix + wrong, ""},
           {prefix + missing, false, prefix + missing, ""},
           {prefix + wrong + "</think>Answer", false, prefix + wrong, "Answer"},
           {prefix + valid + "`</think>Answer", false, prefix + valid + "`",
            "Answer"},
           {prefix + valid + "`</think>" + valid, true, prefix + valid + "`",
            ""},
       }) {
    for (const bool stream : {false, true})
      for (const bool bytewise : {false, true}) {
        superroc::server::ChatRequest chat;
        chat.reasoning.enabled = true;
        Expect(
            !superroc::server::ParseOpenAiResponseControls(
                superroc::json::parse(
                    R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"text":{"type":"string","const":"42"}},"required":["text"],"additionalProperties":false}}]})"),
                &chat),
            "reasoning fallback fixture has valid controls");
        // Exercise the legacy implicit transition before </think>. Constrained
        // reasoning deliberately requires the explicit phase delimiter.
        chat.constrained_tools = false;
        FakeBackend backend;
        backend.tool_format =
            superroc::sampling::JsonConstraint::ToolFormat::kQwen;
        const auto& raw = item.text;
        if (bytewise)
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces = {raw};
        const auto response = superroc::server::CreateOpenAiResponse(
            Request("{}"), backend, chat, 512, {}, stream);
        superroc::json::Value output;
        std::string streamed_content, streamed_reasoning;
        if (!stream)
          output = superroc::json::parse(response.body);
        else
          response.streaming_body([&](std::string_view chunk) {
            const auto event =
                superroc::json::parse(chunk.substr(chunk.find("data: ") + 6));
            if (event.member_str("type") == "response.output_text.delta")
              streamed_content += event.member_str("delta");
            if (event.member_str("type") ==
                "response.reasoning_summary_text.delta")
              streamed_reasoning += event.member_str("delta");
            if (event.member_str("type") == "response.completed")
              output = *event.find("response");
            return true;
          });
        std::string content, reasoning;
        std::size_t calls = 0;
        for (const auto& part : output.find("output")->items()) {
          if (part.member_str("type") == "function_call") {
            ++calls;
            Expect(part.member_str("name") == "f" &&
                       part.member_str("arguments") == R"({"text":"42"})",
                   "recovered reasoning call satisfies its complete schema");
          }
          for (const auto* field : {"content", "summary"})
            if (const auto* parts = part.find(field)) {
              for (const auto& text : parts->items())
                (std::string_view(field) == "summary" ? reasoning : content) +=
                    text.member_str("text");
            }
        }
        if (calls != (item.call ? 1u : 0u) || content != item.content ||
            Trimmed(reasoning) != Trimmed(item.reasoning)) {
          std::cerr << "Reasoning fallback: " << raw << "\nstream=" << stream
                    << " bytewise=" << bytewise << "\ncontent=" << content
                    << "\nreasoning=" << reasoning << "\ncalls=" << calls
                    << '\n';
        }
        Expect(calls == (item.call ? 1u : 0u),
               "an unfinished reasoning quote recovers only a declared "
               "schema-valid call");
        Expect(content == item.content &&
                   Trimmed(reasoning) == Trimmed(item.reasoning),
               "quoted or rejected examples remain in their original phase");
        if (stream)
          Expect(streamed_content == content &&
                     Trimmed(streamed_reasoning) == Trimmed(reasoning),
                 "held reasoning and content agree with final output");
      }
  }
}

// Issue #383 follow-up: a model answering *about* the dialect names its tags,
// and that prose must survive as content. Captured from the live session whose
// reply was truncated at the first inline mention (assistant row 103597) while
// a phantom `terminal` call carrying "..." reached the client and ran.
void TestProseAboutTheDialectIsNotACall() {
  using superroc::json::Value;
  const auto schema = superroc::json::parse(R"({
    "model":"test-model",
    "messages":[{"role":"user","content":"why was it a bug"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"}},
      "required":["text"]}}}]
  })");
  const std::string message =
      "Got it — no comment posted. Here's the explanation, just for you.\n"
      "\n"
      "## Why it was a bug\n"
      "\n"
      "**The setup.** The Qwen chat model was trained to signal tool calls "
      "with special markup: `<tool_call>`. The server's job is to act as a "
      "**translator**: it watches the raw token stream, converts that markup "
      "into the structured tool_calls field of the OpenAI API, and makes sure "
      "the *rest* of the markup never appears as text.\n"
      "\n"
      "1. **Closing tags escaped into content.** When the call parsed, "
      "superroc "
      "removed the opening envelope but let the tail — `</parameter>`, "
      "`</invoke>`, `</function>` — escape into content.\n"
      "\n"
      "The client repeats `<invoke name=\"terminal\">` in history, so the "
      "model mimics that dialect. Quoted, the shape is:\n"
      "\n"
      "```\n"
      "<invoke name=\"f\">\n"
      "<parameter name=\"text\">x</parameter>\n"
      "</invoke>\n"
      "```\n"
      "\n"
      "The same holds for `<|tool_call|>` and for `<function=f>`. Nothing "
      "above is a call being made, and none of it may be cut.";
  for (bool stream : {false, true}) {
    for (bool bytewise : {false, true}) {
      auto body = schema;
      body["stream"] = stream;
      body["tool_choice"] = "auto";
      FakeBackend backend;
      if (bytewise) {
        for (char byte : message)
          backend.pieces.emplace_back(1, byte);
      } else {
        backend.pieces.push_back(message);
      }
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "an answer about the dialect is served");
      std::vector<Value> calls;
      std::string content;
      if (!stream) {
        const auto output = superroc::json::parse(response.body);
        const auto& choice =
            *output.find("choices")->items()[0].find("message");
        if (const auto* text = choice.find("content");
            text && text->is_string())
          content = text->get_str();
        if (const auto* found = choice.find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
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
          const auto event = superroc::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto* delta = choices->items()[0].find("delta");
          if (!delta)
            continue;
          content += delta->member_str("content");
          if (const auto* found = delta->find("tool_calls"))
            AppendToolDeltas(calls, *found, stream);
        }
      }
      if (calls.empty() && Trimmed(content) != Trimmed(message))
        std::cerr << "Prose about the dialect, stream=" << stream
                  << " bytewise=" << bytewise
                  << "\nExpected content: " << message
                  << "\nActual content: " << content << '\n';
      Expect(calls.empty(), "prose that names the dialect is not a call");
      Expect(Trimmed(content) == Trimmed(message),
             "an answer about the dialect survives in full");
    }
  }
}

/// A bracket-dense line, in units that never split across pieces.
std::string AngleUnits(std::size_t units) {
  std::string text;
  text.reserve(units * 3);
  for (std::size_t i = 0; i < units; ++i)
    text += "<a>";
  return text;
}

/// Bracket-dense content is ordinary text: every '<' in it is one probe for the
/// parser, and a held or dropped run shows up as text that lost its brackets.
///
/// This is the deterministic form of the live case. Asked to repeat such a
/// line, a model runs away into a repetition loop and never stops, so the live
/// case reports a model runaway rather than a framing failure.
void TestBracketDenseContent() {
  constexpr std::size_t kUnits = 2000;
  constexpr std::size_t kUnitsPerPiece = 30;
  const std::string dense = AngleUnits(kUnits);
  // The tail is what the framing rules act on: a pipe-shaped spelling the
  // vocabulary does not own is prose, whether it is complete or still arriving.
  const std::vector<std::string> tails{"", "<|not_a_vocab|>",
                                       "<|not_a_vocab_entry"};
  for (const std::string& tail : tails) {
    FakeBackend backend;
    for (std::size_t offset = 0; offset < dense.size();
         offset += kUnitsPerPiece * 3)
      backend.pieces.push_back(dense.substr(offset, kUnitsPerPiece * 3));
    if (!tail.empty())
      backend.pieces.push_back(tail);

    auto body = superroc::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"echo it"}],)"
        R"("reasoning_effort":"none"})");
    const auto buffered =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    const auto parsed = superroc::json::parse(buffered.body);
    const auto* message = parsed.find("choices")->items()[0].find("message");
    Expect(message->member_str("content") == dense + tail,
           "bracket-dense prose and its tail survive verbatim");

    body["stream"] = true;
    const auto streamed =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string content;
    streamed.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n")
        return true;
      const auto event = superroc::json::parse(chunk.substr(6));
      for (const auto& choice : event.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta)
          content += delta->member_str("content");
      }
      return true;
    });
    Expect(content == dense + tail,
           "the streaming path retains bracket-dense prose and its tail");
  }
}

struct ToolBoundaryOutput {
  std::size_t argument_deltas{0};
  std::string content, reasoning, finish;
  std::vector<std::string> arguments, names;
  bool failed{false};
};

// Exercise public serializers with independent fixtures. Validate event
// ownership too: a delta cannot precede its header or follow its block's close.
ToolBoundaryOutput ToolBoundaryRequest(
    const std::vector<std::string>& pieces,
    superroc::sampling::JsonConstraint::ToolFormat format, int api, bool stream,
    FakeBackend::InitialOutputState initial =
        FakeBackend::InitialOutputState::kContent,
    FakeBackend::FinishReason finish = FakeBackend::FinishReason::kStop) {
  using superroc::json::Value;
  FakeBackend backend;
  backend.pieces = pieces;
  backend.tool_format = format;
  backend.initial_output_state_override = initial;
  backend.finish_reason = finish;
  backend.stop_sequence = "HALT";
  auto body = superroc::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"test framing"}],
    "tool_choice":"auto","tools":[
      {"type":"function","function":{"name":"record","parameters":{
        "type":"object","properties":{"text":{"type":"string"},
          "data":{"type":"object"}},"additionalProperties":false}}},
      {"type":"function","function":{"name":"noop","parameters":{
        "type":"object","properties":{},"additionalProperties":false}}}
    ]})");
  body["stream"] = stream;
  body["reasoning_effort"] =
      initial == FakeBackend::InitialOutputState::kContent ? "none" : "low";
  superroc::server::HttpResponse response;
  if (api == 0)
    response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
  else {
    superroc::server::ChatRequest chat;
    Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
           "tag boundary controls parse");
    response = api == 1 ? superroc::server::CreateOpenAiResponse(
                              Request("{}"), backend, chat, 4096, {}, stream)
                        : superroc::server::CreateAnthropicMessage(
                              Request("{}"), backend, chat, 4096, {}, stream);
  }
  Expect(response.status == 200, "tag boundary request is accepted");
  ToolBoundaryOutput out;
  std::vector<Value> chat_calls;
  std::map<std::size_t, bool> open;
  std::map<std::size_t, std::size_t> tools;
  bool terminal = false;
  const auto header = [&](std::size_t index, const Value& item) {
    Expect(!tools.contains(index), "tool header occurs once");
    Expect(!item.member_str("call_id", item.member_str("id")).empty(),
           "tool header has an ID");
    tools[index] = out.arguments.size();
    out.arguments.emplace_back();
    out.names.push_back(item.member_str("name"));
  };
  const auto item = [&](const Value& value) {
    const auto type = value.member_str("type");
    if (type == "function_call" || type == "tool_use") {
      out.names.push_back(value.member_str("name"));
      out.arguments.push_back(type == "function_call"
                                  ? value.member_str("arguments")
                                  : value.find("input")->dump());
    } else if (type == "thinking")
      out.reasoning += value.member_str("thinking");
    else if (type == "text")
      out.content += value.member_str("text");
    else
      for (const auto* key : {"summary", "content"})
        if (const auto* parts = value.find(key))
          for (const auto& part : parts->items())
            (std::string_view(key) == "summary" ? out.reasoning
                                                : out.content) +=
                part.member_str("text");
  };
  const auto collect = [&](const Value& event) {
    const auto type = event.member_str("type");
    const auto* error = event.find("error");
    if ((error && !error->is_null()) || type == "response.failed") {
      out.failed = true;
      return;
    }
    if (api == 0) {
      for (const auto& choice : event.find("choices")->items()) {
        const auto* message = choice.find(stream ? "delta" : "message");
        out.content += message->member_str("content");
        out.reasoning += message->member_str("reasoning_content");
        if (const auto* calls = message->find("tool_calls")) {
          Expect(!terminal, "tool deltas precede the terminal event");
          if (stream)
            ++out.argument_deltas;
          AppendToolDeltas(chat_calls, *calls, stream);
        }
        if (!choice.member_str("finish_reason").empty()) {
          Expect(!terminal, "one terminal choice");
          terminal = true;
          out.finish = choice.member_str("finish_reason");
        }
      }
    } else if (!stream) {
      for (const auto& value :
           event.find(api == 1 ? "output" : "content")->items())
        item(value);
      out.finish = event.member_str(api == 1 ? "status" : "stop_reason");
      terminal = true;
    } else {
      const auto index = event.member_size(api == 1 ? "output_index" : "index");
      if (type == "response.output_item.added" ||
          type == "content_block_start") {
        if (terminal || open.contains(index)) {
          std::cerr << "duplicate block api=" << api
                    << " event=" << event.dump() << "\nraw=";
          for (const auto& piece : pieces)
            std::cerr << piece;
          std::cerr << '\n';
        }
        Expect(!terminal && !open.contains(index),
               "each output block starts exactly once");
        open[index] = true;
        const auto& value = *event.find(api == 1 ? "item" : "content_block");
        if (value.member_str("type") == "function_call" ||
            value.member_str("type") == "tool_use")
          header(index, value);
      } else if (type == "response.output_item.done" ||
                 type == "content_block_stop") {
        Expect(open.contains(index) && open[index],
               "each output block closes exactly once");
        if (api == 1 && tools.contains(index))
          Expect(event.find("item")->member_str("arguments") ==
                     out.arguments[tools.at(index)],
                 "done tool item equals its accumulated deltas");
        open[index] = false;
      } else if (type == "response.function_call_arguments.delta" ||
                 type == "content_block_delta") {
        Expect(!terminal && open.contains(index) && open[index],
               "deltas belong to an open block");
        const auto* delta = event.find("delta");
        if (api == 1 || delta->member_str("type") == "input_json_delta") {
          Expect(tools.contains(index), "arguments follow their tool header");
          ++out.argument_deltas;
          out.arguments[tools.at(index)] +=
              api == 1 ? event.member_str("delta")
                       : delta->member_str("partial_json");
        } else if (delta->member_str("type") == "thinking_delta")
          out.reasoning += delta->member_str("thinking");
        else if (delta->member_str("type") == "text_delta")
          out.content += delta->member_str("text");
      } else if (type == "response.function_call_arguments.done") {
        Expect(
            open.contains(index) && open[index] && tools.contains(index) &&
                event.member_str("arguments") == out.arguments[tools.at(index)],
            "argument done event matches its live tool");
      } else if (type == "response.output_text.delta")
        out.content += event.member_str("delta");
      else if (type == "response.reasoning_summary_text.delta")
        out.reasoning += event.member_str("delta");
      else if (type == "response.completed" || type == "response.incomplete" ||
               type == "message_delta") {
        Expect(!terminal, "one terminal event");
        terminal = true;
        for (const auto& [_, active] : open)
          Expect(!active, "all blocks close before the terminal event");
        out.finish = api == 1 ? event.find("response")->member_str("status")
                              : event.find("delta")->member_str("stop_reason");
      }
    }
  };
  if (stream)
    response.streaming_body([&](std::string_view chunk) {
      if (chunk != "data: [DONE]\n\n")
        collect(superroc::json::parse(chunk.substr(chunk.find("data: ") + 6)));
      return true;
    });
  else
    collect(superroc::json::parse(response.body));
  for (const auto& call : chat_calls) {
    Expect(!call.member_str("id").empty(), "Chat tools have stable identities");
    out.names.push_back(call.find("function")->member_str("name"));
    out.arguments.push_back(call.find("function")->member_str("arguments"));
  }
  Expect(terminal || out.failed, "stream terminates or reports its error");
  return out;
}

void TestFlintStreamsStringArguments() {
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  const auto format = Format::kFlint;
  const auto split = [](std::string_view text, std::size_t size) {
    std::vector<std::string> pieces;
    for (std::size_t i = 0; i < text.size(); i += size)
      pieces.emplace_back(text.substr(i, size));
    return pieces;
  };
  const std::string start =
      "<tool_call>record<arg_key>data</arg_key><arg_value>";
  const auto value =
      std::string(360, 'x') + "\n\"quote\" \\ </arg_va <b>\xC3\xAB\n";
  const auto open = start +
                    "{\"n\":1}</arg_value>"
                    "<arg_key>text</arg_key><arg_value>" +
                    value;
  const auto full = open + "</arg_value></tool_call>";
  auto expected = superroc::json::parse(R"({"data":{"n":1}})");
  expected["text"] = value;
  for (const int api : {0, 1, 2}) {
    const auto whole = ToolBoundaryRequest({full}, format, api, false);
    Expect(!whole.failed &&
               whole.arguments == std::vector<std::string>{expected.dump()},
           "buffered Flint arguments keep typed values and text");
    for (const int size : {1, 7, 19}) {
      const auto streamed =
          ToolBoundaryRequest(split(full, size), format, api, true);
      Expect(!streamed.failed && streamed.content.empty() &&
                 streamed.names == std::vector<std::string>{"record"} &&
                 streamed.arguments == whole.arguments &&
                 streamed.argument_deltas > 8,
             "Flint split arguments stream before the envelope closes");
    }
    const auto interrupted = [&](const std::string& raw) {
      return ToolBoundaryRequest(split(raw, 7), format, api, true,
                                 FakeBackend::InitialOutputState::kContent,
                                 FakeBackend::FinishReason::kLength);
    };
    const auto cut = interrupted(open + "</arg_val");
    Expect(!cut.failed && cut.argument_deltas > 8 &&
               cut.arguments.size() == 1 &&
               expected.dump().starts_with(cut.arguments.front()),
           "Flint withholds a fragmented closing tag on interruption");
    bool invalid = false;
    try {
      (void)superroc::json::parse(cut.arguments.front());
    } catch (const std::exception&) {
      invalid = true;
    }
    Expect(invalid, "a cut Flint call is not executable JSON");
    const auto typed =
        interrupted(start + "{\"field\":\"" + std::string(300, 'x'));
    Expect(!typed.failed && typed.arguments.empty(),
           "incomplete typed JSON waits for the full Flint call");
    const auto envelope = interrupted(
        R"(<tool_call>{"name":"record","arguments":{"text":")" + value);
    const auto unknown = interrupted(
        "<tool_call>record<arg_key>other</arg_key><arg_value>" + value);
    Expect(!envelope.failed && envelope.arguments.empty() && !unknown.failed &&
               unknown.arguments.empty(),
           "Flint leaves fallback JSON and unknown keys buffered");
  }
}

void TestHy4StreamsStringArguments() {
  // Hy4.1 Flash renders the Flint wire shape (<tool_call>NAME<arg_key>K
  // </arg_key><arg_value>V</arg_value>...</tool_call>) and reports that
  // dialect, so a long argument streams while it is written instead of
  // arriving in one piece at the end.
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  const auto format = Format::kFlint;
  const auto split = [](std::string_view text, std::size_t size) {
    std::vector<std::string> pieces;
    for (std::size_t i = 0; i < text.size(); i += size)
      pieces.emplace_back(text.substr(i, size));
    return pieces;
  };
  // About 300 tokens of argument text: words with spaces, no tag bytes.
  std::string value;
  for (int w = 0; w < 300; ++w) {
    value += "token" + std::to_string(w % 97) + (w % 9 == 8 ? ". " : " ");
  }
  const std::string start =
      "<tool_call>record<arg_key>text</arg_key><arg_value>";
  const std::string full = start + value + "</arg_value></tool_call>";
  auto expected = superroc::json::Value::object();
  expected["text"] = value;
  for (const int api : {0, 1, 2}) {
    const auto whole = ToolBoundaryRequest({full}, format, api, false);
    Expect(!whole.failed &&
               whole.arguments == std::vector<std::string>{expected.dump()},
           "buffered Hy4 arguments keep the whole text");
    for (const int size : {1, 7, 19}) {
      const auto streamed =
          ToolBoundaryRequest(split(full, size), format, api, true);
      Expect(!streamed.failed && streamed.content.empty() &&
                 streamed.names == std::vector<std::string>{"record"} &&
                 streamed.arguments == whole.arguments &&
                 streamed.argument_deltas > 20,
             "Hy4 split arguments stream while they are written");
    }
  }
  // The model writes an outer tag first, with no line breaks between the
  // framing tokens (the template strips them with {{- -}}):
  // <tool_calls><tool_call>record<arg_key>text</arg_key><arg_value>V
  // </arg_value></tool_call></tool_calls>
  const std::string outer_open = "<tool_calls>";
  const std::string outer_close = "</tool_calls>";
  const std::string full_outer =
      outer_open + start + value + "</arg_value></tool_call>" + outer_close;
  const auto no_tag_text = [](const std::string& content) {
    return content.find("<tool_calls>") == std::string::npos &&
           content.find("</tool_calls>") == std::string::npos &&
           content.find("<tool_call>") == std::string::npos &&
           content.find("</tool_call>") == std::string::npos &&
           content.find("<arg_key>") == std::string::npos &&
           content.find("<arg_value>") == std::string::npos;
  };
  for (const int api : {0, 1, 2}) {
    const auto whole = ToolBoundaryRequest({full_outer}, format, api, false);
    Expect(!whole.failed &&
               whole.arguments == std::vector<std::string>{expected.dump()} &&
               whole.content.empty() && no_tag_text(whole.content),
           "buffered Hy4 outer tag keeps the whole text");
    for (const int size : {1, 7, 19}) {
      const auto streamed =
          ToolBoundaryRequest(split(full_outer, size), format, api, true);
      Expect(!streamed.failed && streamed.content.empty() &&
                 no_tag_text(streamed.content) &&
                 streamed.names == std::vector<std::string>{"record"} &&
                 streamed.arguments == whole.arguments &&
                 streamed.argument_deltas > 20,
             "Hy4 outer tag streams while it is written");
    }
  }
  // By default the model thinks first: <think>...</think> stands before (a).
  const std::string thought = "<think>Let me run that.</think>";
  const std::string full_thought = thought + full_outer;
  using Initial = FakeBackend::InitialOutputState;
  for (const int api : {0, 1, 2}) {
    const auto whole = ToolBoundaryRequest({full_thought}, format, api, false,
                                           Initial::kReasoning);
    Expect(!whole.failed &&
               whole.arguments == std::vector<std::string>{expected.dump()} &&
               whole.content.empty() && no_tag_text(whole.content) &&
               whole.content.find("<think>") == std::string::npos,
           "buffered Hy4 thought plus outer tag keeps the whole text");
    for (const int size : {1, 7, 19}) {
      const auto streamed = ToolBoundaryRequest(
          split(full_thought, size), format, api, true, Initial::kReasoning);
      Expect(!streamed.failed && streamed.content.empty() &&
                 no_tag_text(streamed.content) &&
                 streamed.content.find("<think>") == std::string::npos &&
                 streamed.names == std::vector<std::string>{"record"} &&
                 streamed.arguments == whole.arguments &&
                 streamed.argument_deltas > 20,
             "Hy4 thought plus outer tag streams while it is written");
    }
  }
  // Outer tag with two calls: the long call plus a bare noop.
  const std::string full_two = outer_open + start + value +
                               "</arg_value></tool_call>" +
                               "<tool_call>noop</tool_call>" + outer_close;
  for (const int api : {0, 1, 2}) {
    const auto whole = ToolBoundaryRequest({full_two}, format, api, false);
    Expect(!whole.failed &&
               whole.names == std::vector<std::string>{"record", "noop"} &&
               whole.arguments ==
                   std::vector<std::string>{expected.dump(), "{}"} &&
               whole.content.empty() && no_tag_text(whole.content),
           "buffered Hy4 outer tag keeps both calls");
    for (const int size : {1, 7, 19}) {
      const auto streamed =
          ToolBoundaryRequest(split(full_two, size), format, api, true);
      Expect(!streamed.failed && streamed.content.empty() &&
                 no_tag_text(streamed.content) &&
                 streamed.names == whole.names &&
                 streamed.arguments == whole.arguments &&
                 streamed.argument_deltas > 20,
             "Hy4 outer tag streams both calls while they are written");
    }
  }
  // A sentence in front of the outer tag stays, the tag goes with the call.
  const std::string prose = "I will write that down now.";
  // An outer tag without a call is text, also when it ends the reply.
  const std::string lone = "The tag <tool_calls> opens a list.";
  for (const int api : {0, 1, 2}) {
    const auto whole =
        ToolBoundaryRequest({prose + full_outer}, format, api, false);
    Expect(!whole.failed && whole.content == prose &&
               whole.arguments == std::vector<std::string>{expected.dump()},
           "buffered Hy4 call behind a sentence keeps the sentence alone");
    const auto inside =
        ToolBoundaryRequest({"<think>I call it." + full_outer}, format, api,
                            false, Initial::kReasoning);
    Expect(!inside.failed && inside.content.empty() &&
               inside.arguments == std::vector<std::string>{expected.dump()},
           "buffered Hy4 call inside an open thought is a call");
    const auto text = ToolBoundaryRequest({lone}, format, api, false);
    Expect(!text.failed && text.names.empty() && text.content == lone,
           "buffered Hy4 outer tag without a call is text");
    for (const int size : {1, 7, 19}) {
      const auto streamed = ToolBoundaryRequest(split(prose + full_outer, size),
                                                format, api, true);
      Expect(!streamed.failed && streamed.content == prose &&
                 streamed.names == std::vector<std::string>{"record"} &&
                 streamed.arguments == whole.arguments &&
                 streamed.argument_deltas > 20,
             "Hy4 call behind a sentence streams without tag text");
      const auto thought_call =
          ToolBoundaryRequest(split("<think>I call it." + full_outer, size),
                              format, api, true, Initial::kReasoning);
      Expect(!thought_call.failed && thought_call.content.empty() &&
                 thought_call.arguments == whole.arguments,
             "Hy4 call inside an open thought streams as a call");
      const auto plain =
          ToolBoundaryRequest(split(lone, size), format, api, true);
      Expect(!plain.failed && plain.names.empty() && plain.content == lone,
             "Hy4 outer tag without a call streams as text");
    }
  }
}

void TestFlintCallMarkersInsideStringArguments() {
  using Constraint = superroc::sampling::JsonConstraint;
  const auto format = Constraint::ToolFormat::kFlint;
  const auto record = Constraint::ToolParameters(
      superroc::json::parse(
          R"({"type":"object","properties":{"text":{"type":"string"},"data":{"type":"object"}},"additionalProperties":false})"),
      false, format);
  const auto noop = Constraint::ToolParameters(
      superroc::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false, format);
  const auto grammar = Constraint::WithTools(
      nullptr, {{"record", record}, {"noop", noop}}, false, true, format);
  const std::string open =
      "<tool_call>record<arg_key>text</arg_key><arg_value>";
  const std::string next = "<tool_call>noop</tool_call>";
  for (const std::size_t size : {0, 141}) {
    const auto text = std::string(size, 'x') + "\"</tool_call>\",\"猫☕\"" +
                      next + " | </arg_val \\\n";
    auto expected = superroc::json::Value::object();
    expected["text"] = text;
    const auto prefix = open + text;
    const auto reply = prefix + "</arg_value></tool_call>" + next;
    Expect(Accepts(*grammar, reply), "Flint permits markers inside data");
    std::vector<std::string> bytes;
    for (char c : reply)
      bytes.emplace_back(1, c);
    for (int api : {0, 1, 2}) {
      const auto full = ToolBoundaryRequest({reply}, format, api, false);
      const auto stream = ToolBoundaryRequest(bytes, format, api, true);
      Expect(!full.failed && !stream.failed && full.content.empty() &&
                 stream.content.empty() &&
                 full.names == std::vector<std::string>{"record", "noop"} &&
                 full.arguments ==
                     std::vector<std::string>{expected.dump(), "{}"} &&
                 stream.names == full.names &&
                 stream.arguments == full.arguments,
             "Flint reads through the real argument close and keeps the next "
             "call");
      const auto cut =
          ToolBoundaryRequest({prefix}, format, api, true,
                              FakeBackend::InitialOutputState::kContent,
                              FakeBackend::FinishReason::kLength);
      Expect(!cut.failed && cut.content.empty() && cut.names.size() <= 1 &&
                 (cut.names.empty() ||
                  (cut.names.front() == "record" &&
                   expected.dump().starts_with(cut.arguments.front()) &&
                   cut.arguments.front().size() < expected.dump().size())),
             "a nested example cannot complete a truncated call");
    }
  }

  const std::string object =
      R"({"nested":["escaped \" \\ </arg_value>","</arg_value>猫"]})";
  const auto typed =
      "<tool_call>record<arg_key>data</arg_key><arg_value>" + object;
  const auto reply = typed + "</arg_value></tool_call>" + next;
  Expect(Accepts(*grammar, reply), "Flint permits literal tags in JSON");
  const std::vector<std::string> arguments = {"{\"data\":" + object + "}",
                                              "{}"};
  std::vector<std::string> pieces;
  for (char c : reply)
    pieces.emplace_back(1, c);
  for (int api : {0, 1, 2}) {
    const auto full = ToolBoundaryRequest({reply}, format, api, false);
    const auto stream = ToolBoundaryRequest(pieces, format, api, true);
    Expect(!full.failed && !stream.failed && full.content.empty() &&
               stream.content.empty() &&
               full.names == std::vector<std::string>{"record", "noop"} &&
               stream.names == full.names && full.arguments == arguments &&
               stream.arguments == arguments,
           "Flint only closes typed JSON outside quoted strings");
    constexpr std::string_view close = "</arg_value>";
    const auto cut = ToolBoundaryRequest(
        {typed.substr(0, typed.rfind(close) + close.size())}, format, api, true,
        FakeBackend::InitialOutputState::kContent,
        FakeBackend::FinishReason::kLength);
    Expect(!cut.failed && cut.content.empty() && cut.arguments.empty(),
           "a literal JSON tag never completes the interrupted argument");
  }
}

void TestToolTagBoundaries() {
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  const auto bytewise = [](const std::string& raw) {
    std::vector<std::string> pieces;
    for (const char byte : raw)
      pieces.emplace_back(1, byte);
    return pieces;
  };
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    for (const auto initial : {Initial::kReasoning, Initial::kAuto})
      for (const auto finish : {Finish::kLength, Finish::kStopSequence}) {
        const std::string phase = "<think>Check.</think>\n";
        for (const int api : {0, 1, 2})
          for (std::size_t cut = 0; cut <= phase.size(); ++cut) {
            const auto raw = phase.substr(0, cut);
            const auto buffered =
                ToolBoundaryRequest({raw}, format, api, false, initial, finish);
            const auto streamed = ToolBoundaryRequest(
                bytewise(raw), format, api, true, initial, finish);
            Expect(
                !streamed.failed && !buffered.failed &&
                    streamed.arguments.empty() &&
                    streamed.content == buffered.content &&
                    streamed.reasoning == buffered.reasoning &&
                    streamed.reasoning.find("<think>") == std::string::npos &&
                    streamed.reasoning.find("</think>") == std::string::npos,
                "interruption within a thinking tag preserves the admitted "
                "phase without opening a tool");
          }
      }
    for (const std::string frame : {"\n", "\r\n"}) {
      if (!qwen && frame == "\r\n")
        continue;
      const std::string opening =
          qwen ? "<tool_call>\n<function=record>\n<parameter=text>" + frame
               : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n"
                 "<｜DSML｜parameter name=\"text\" string=\"true\">";
      const std::string closing =
          qwen ? frame + "</parameter>" + frame + "</function>\n</tool_call>"
               : "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</"
                 "｜DSML｜tool_calls>";
      for (const std::string value :
           {"", "\r", "\n", " \t\r\n", "café 🍵 \"quoted\" \\",
            "literal <think></think> <tool_call></tool_call> <|im_end|>",
            "line\n</parameter> is data\n</parameter>\rX\nlast"}) {
        const auto raw = opening + value + closing;
        auto expected = superroc::json::Value::object();
        expected["text"] = value;
        for (const int api : {0, 1, 2}) {
          const auto buffered = ToolBoundaryRequest({raw}, format, api, false);
          if (buffered.failed ||
              buffered.arguments != std::vector<std::string>{expected.dump()} ||
              !buffered.content.empty() || !buffered.reasoning.empty()) {
            std::cerr << "buffered boundary api=" << api << " raw=" << raw
                      << " content=" << buffered.content
                      << " reasoning=" << buffered.reasoning << '\n';
            for (const auto& argument : buffered.arguments)
              std::cerr << "arguments=" << argument << '\n';
          }
          Expect(!buffered.failed &&
                     buffered.arguments ==
                         std::vector<std::string>{expected.dump()} &&
                     buffered.content.empty() && buffered.reasoning.empty(),
                 "buffered fixture retains the independent literal value");
          // Every two-piece split, plus a stream that splits every byte.
          for (std::size_t cut = 0; cut <= raw.size() + 1; ++cut) {
            const auto streamed = ToolBoundaryRequest(
                cut > raw.size() ? bytewise(raw)
                                 : std::vector<std::string>{raw.substr(0, cut),
                                                            raw.substr(cut)},
                format, api, true);
            if (streamed.failed || streamed.arguments != buffered.arguments)
              std::cerr << "tag split format=" << qwen << " api=" << api
                        << " cut=" << cut << " raw=" << raw << '\n';
            Expect(!streamed.failed &&
                       streamed.arguments == buffered.arguments &&
                       streamed.names == buffered.names &&
                       streamed.content.empty() && streamed.reasoning.empty(),
                   "all tag splits preserve values and hide native framing");
          }
        }
      }
      const std::string call = opening + "value" + closing;
      const std::string noop =
          qwen ? "<tool_call>\n<function=noop>\n</function>\n</tool_call>"
               : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"noop\">\n"
                 "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
      for (const auto initial :
           {Initial::kContent, Initial::kReasoning, Initial::kAuto})
        for (const bool implicit : {false, true}) {
          if (implicit && initial != Initial::kReasoning)
            continue;
          const auto prefix =
              initial == Initial::kContent ? std::string{}
              : implicit                   ? std::string("Check tags.\n\n")
                         : (initial == Initial::kAuto ? "<think>" : "") +
                               std::string("Check tags.</think>\n");
          const auto raw = prefix + call + "\n" + noop;
          for (const int api : {0, 1, 2}) {
            const auto buffered =
                ToolBoundaryRequest({raw}, format, api, false, initial);
            for (std::size_t cut = 0; cut <= raw.size(); ++cut) {
              const auto streamed =
                  ToolBoundaryRequest({raw.substr(0, cut), raw.substr(cut)},
                                      format, api, true, initial);
              if (streamed.failed || streamed.arguments != buffered.arguments ||
                  Trimmed(streamed.reasoning) != Trimmed(buffered.reasoning))
                std::cerr << "phase split api=" << api << " cut=" << cut
                          << " initial=" << static_cast<int>(initial)
                          << " implicit=" << implicit << " raw=" << raw
                          << "\nstreamed reasoning=" << streamed.reasoning
                          << "\nbuffered reasoning=" << buffered.reasoning
                          << '\n';
              Expect(
                  !streamed.failed && !buffered.failed &&
                      streamed.arguments == buffered.arguments &&
                      streamed.names ==
                          std::vector<std::string>{"record", "noop"} &&
                      Trimmed(streamed.reasoning) ==
                          Trimmed(buffered.reasoning) &&
                      Trimmed(streamed.reasoning) ==
                          (initial == Initial::kContent ? "" : "Check tags.") &&
                      streamed.content == buffered.content &&
                      Trimmed(streamed.content).empty(),
                  "reasoning boundaries and successive calls agree across "
                  "transports");
            }
          }
        }
      for (const int api : {0, 1, 2})
        for (const bool enabled : {false, true}) {
          const auto raw = "<think>Check tags.</think>\n" + call;
          const auto initial =
              enabled ? Initial::kReasoning : Initial::kContent;
          for (const bool stream : {false, true}) {
            const auto output = ToolBoundaryRequest(bytewise(raw), format, api,
                                                    stream, initial);
            Expect(!output.failed &&
                       Trimmed(output.reasoning) ==
                           (enabled ? "Check tags." : "") &&
                       output.content ==
                           (enabled ? "" : "<think>Check tags.</think>\n") &&
                       output.arguments ==
                           std::vector<std::string>{R"({"text":"value"})"},
                   "an opening think tag follows the admitted initial phase");
          }
        }
      // Stop/length at every byte of both calls, including their opening and
      // closing tags. A partial JSON prefix must never be repaired into a call.
      for (const auto finish : {Finish::kLength, Finish::kStopSequence})
        for (const int api : {0, 1, 2})
          for (std::size_t cut = 0; cut <= call.size(); ++cut) {
            const auto raw =
                "Check.</think>\n" + noop + "\n" + call.substr(0, cut);
            const auto buffered = ToolBoundaryRequest(
                {raw}, format, api, false, Initial::kReasoning, finish);
            const auto streamed = ToolBoundaryRequest(
                bytewise(raw), format, api, true, Initial::kReasoning, finish);
            Expect(!streamed.failed && !buffered.failed &&
                       streamed.arguments.size() >= buffered.arguments.size() &&
                       streamed.arguments.size() <=
                           buffered.arguments.size() + 1 &&
                       streamed.content == buffered.content &&
                       Trimmed(streamed.reasoning) == "Check.",
                   "interrupted tags retain preceding calls and reasoning");
            for (std::size_t i = 0; i < buffered.arguments.size(); ++i)
              Expect(streamed.arguments[i] == buffered.arguments[i],
                     "calls completed before interruption remain unchanged");
            if (streamed.arguments.size() > buffered.arguments.size()) {
              bool invalid = false;
              try {
                (void)superroc::json::parse(streamed.arguments.back());
              } catch (const std::exception&) {
                invalid = true;
              }
              Expect(invalid, "an interrupted prefix is not executable JSON");
            }
          }
    }
  }
}

void TestStreamingQuotedAndMalformedTools() {
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    const std::string opening =
        qwen ? "<tool_call>\n<function=record>\n"
             : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n";
    const auto parameter = [&](const std::string& value) {
      return qwen ? "<parameter=text>\n" + value + "\n</parameter>\n"
                  : "<｜DSML｜parameter name=\"text\" string=\"true\">" +
                        value + "</｜DSML｜parameter>\n";
    };
    const std::string closing =
        qwen ? "</function>\n</tool_call>"
             : "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    const auto call = opening + parameter("value") + closing;
    for (const int api : {0, 1, 2}) {
      {
        const std::string data =
            R"({"literal":"</parameter></｜DSML｜parameter>","phase":"<think></think>","nested":"<tool_call><function=noop>"})";
        const auto raw =
            opening +
            (qwen ? "<parameter=data>\n" + data + "\n</parameter>\n"
                  : "<｜DSML｜parameter name=\"data\" string=\"false\">" +
                        data + "</｜DSML｜parameter>\n") +
            closing;
        std::vector<std::string> pieces;
        for (const char byte : raw)
          pieces.emplace_back(1, byte);
        const auto output = ToolBoundaryRequest(pieces, format, api, true);
        auto expected = superroc::json::Value::object();
        expected["data"] = superroc::json::parse(data);
        Expect(
            !output.failed &&
                output.arguments == std::vector<std::string>{expected.dump()} &&
                output.content.empty() && output.reasoning.empty(),
            "JSON string delimiters inside typed parameters remain argument "
            "data");
      }
      {
        const auto raw = opening + parameter("unmatched ` in data") + closing +
                         "\n" + opening + parameter("later ` in data") +
                         closing;
        std::vector<std::string> pieces;
        for (const char byte : raw)
          pieces.emplace_back(1, byte);
        for (const bool stream : {false, true}) {
          const auto output = ToolBoundaryRequest(pieces, format, api, stream);
          Expect(
              !output.failed && Trimmed(output.content).empty() &&
                  output.reasoning.empty() &&
                  output.arguments ==
                      std::vector<std::string>{
                          R"({"text":"unmatched ` in data"})",
                          R"({"text":"later ` in data"})"},
              "backticks inside arguments cannot quote a subsequent tool call");
        }
      }
      for (const auto& quote : {std::string("`"), std::string("```\n")}) {
        const auto example = "Example: " + quote + call + quote + "\n";
        for (const bool reasoning : {false, true}) {
          const auto raw = example + (reasoning ? "</think>\n" : "") + call;
          std::vector<std::string> pieces;
          for (const char byte : raw)
            pieces.emplace_back(1, byte);
          const auto initial = reasoning
                                   ? FakeBackend::InitialOutputState::kReasoning
                                   : FakeBackend::InitialOutputState::kContent;
          const auto buffered =
              ToolBoundaryRequest({raw}, format, api, false, initial);
          const auto streamed =
              ToolBoundaryRequest(pieces, format, api, true, initial);
          Expect(!streamed.failed && !buffered.failed &&
                     streamed.names == std::vector<std::string>{"record"} &&
                     streamed.arguments ==
                         std::vector<std::string>{R"({"text":"value"})"} &&
                     streamed.content == buffered.content &&
                     Trimmed(streamed.reasoning) == Trimmed(buffered.reasoning),
                 "closing quotes never turn a streamed example into a phantom "
                 "call");
        }
      }
      // Keep existing duplicate-parameter semantics. Once conflicting bytes
      // have been streamed, report failure instead of completing an unsafe
      // call.
      for (const bool conflicting : {false, true}) {
        const auto raw = opening + parameter("value") +
                         parameter(conflicting ? "changed" : "value") + closing;
        std::vector<std::string> pieces;
        for (const char byte : raw)
          pieces.emplace_back(1, byte);
        const auto streamed = ToolBoundaryRequest(pieces, format, api, true);
        if (!conflicting) {
          Expect(!streamed.failed &&
                     streamed.arguments ==
                         std::vector<std::string>{R"({"text":"value"})"},
                 "identical duplicate parameters do not duplicate argument "
                 "deltas");
        } else {
          Expect(streamed.failed && streamed.finish.empty() &&
                     !streamed.arguments.empty(),
                 "conflicting parameters fail without a successful terminal "
                 "event");
          bool invalid = false;
          try {
            (void)superroc::json::parse(streamed.arguments.back());
          } catch (const std::exception&) {
            invalid = true;
          }
          Expect(
              invalid,
              "conflicting tool data is never completed into executable JSON");
        }
      }
    }
  }
}

// A parameter the schema rejects ends a streamed call's arguments; neither the
// rejected parameter nor a later unfinished value is published.
void TestStreamingStopsAtRejectedParameter() {
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const std::string raw =
        format == Format::kQwen
            ? "<tool_call>\n<function=record>\n<parameter=data>\nnot json\n"
              "</parameter>\n<parameter=text>\nlater value\n</parameter>\n"
              "</function>\n</tool_call>"
            : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n"
              "<｜DSML｜parameter name=\"data\" string=\"false\">[]"
              "</｜DSML｜parameter>\n"
              "<｜DSML｜parameter name=\"text\" string=\"true\">later value"
              "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
              "</｜DSML｜tool_calls>";
    std::vector<std::string> bytewise;
    for (const char byte : raw)
      bytewise.emplace_back(1, byte);
    for (const auto& pieces : {std::vector<std::string>{raw}, bytewise}) {
      for (const int api : {0, 1, 2}) {
        const auto output = ToolBoundaryRequest(pieces, format, api, true);
        Expect(output.failed, "a rejected streamed call fails safely");
        for (const auto& arguments : output.arguments) {
          Expect(arguments.find("data") == std::string::npos,
                 "a schema-rejected parameter is not streamed");
          Expect(arguments.find("later") == std::string::npos,
                 "arguments after a rejected parameter are not streamed");
        }
      }
    }
  }
}

void TestIncrementalToolArguments() {
  using superroc::json::Value;
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  const std::string value =
      "first line\nliteral </parameter> is data\n"
      "<tool_call> and <|im_end|> stay literal; \"quoted\" \\ café";
  for (const auto format : {Format::kQwen, Format::kDeepSeek})
    for (const int api : {0, 1, 2})
      for (const bool reasoning : {false, true}) {
        FakeBackend backend;
        backend.tool_format = format;
        backend.block_after_first_piece = true;
        const bool qwen = format == Format::kQwen;
        const std::string opening =
            qwen ? "<tool_call>\n<function=record>\n<parameter=text>\n"
                 : "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"record\">\n"
                   "<｜DSML｜parameter name=\"text\" string=\"true\">";
        const std::string closing =
            qwen ? "\n</parameter>\n</function>\n</tool_call>"
                 : "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
                   "</｜DSML｜tool_calls>";
        backend.pieces = {(reasoning ? "Check briefly.</think>\n" : "") +
                          opening + value.substr(0, 10)};
        // Exercise every byte boundary, including UTF-8 and escaped JSON.
        for (const char byte : value.substr(10) + closing)
          backend.pieces.emplace_back(1, byte);
        auto body = superroc::json::parse(R"({
          "model":"test-model","stream":true,
          "messages":[{"role":"user","content":"record the literal text"}],
          "tools":[{"type":"function","function":{"name":"record",
            "parameters":{"type":"object","properties":{"text":{"type":"string"}},
              "required":["text"],"additionalProperties":false}}}],
          "tool_choice":"required"})");
        if (reasoning)
          body["reasoning_effort"] = "low";
        superroc::server::HttpResponse response;
        if (api == 0) {
          response =
              superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        } else {
          superroc::server::ChatRequest chat;
          Expect(!superroc::server::ParseOpenAiResponseControls(body, &chat),
                 "stream fixture controls parse");
          chat.reasoning.enabled = reasoning;
          response = api == 1
                         ? superroc::server::CreateOpenAiResponse(
                               Request("{}"), backend, chat, 512, {}, true)
                         : superroc::server::CreateAnthropicMessage(
                               Request("{}"), backend, chat, 512, {}, true);
        }
        std::mutex mutex;
        std::condition_variable condition;
        std::string arguments, name, id, content;
        std::size_t fragments = 0, headers = 0;
        bool failed = false;
        std::jthread writer([&] {
          response.streaming_body([&](std::string_view chunk) {
            if (chunk == "data: [DONE]\n\n")
              return true;
            const auto event =
                superroc::json::parse(chunk.substr(chunk.find("data: ") + 6));
            const std::lock_guard lock(mutex);
            failed |= event.contains("error") ||
                      event.member_str("type") == "response.failed";
            const auto append = [&](std::string piece) {
              if (!piece.empty()) {
                arguments += piece;
                ++fragments;
              }
            };
            const auto header = [&](const Value& item) {
              name = item.member_str("name");
              id = item.member_str("call_id", item.member_str("id"));
              ++headers;
            };
            if (api == 0) {
              if (const auto* choices = event.find("choices"))
                for (const auto& choice : choices->items()) {
                  const auto* delta = choice.find("delta");
                  content += delta->member_str("content");
                  if (const auto* calls = delta->find("tool_calls"))
                    for (const auto& call : calls->items()) {
                      Expect(call.member_size("index") == 0,
                             "argument deltas keep their tool index");
                      if (!call.member_str("id").empty()) {
                        id = call.member_str("id");
                        name = call.find("function")->member_str("name");
                        ++headers;
                      }
                      append(call.find("function")->member_str("arguments"));
                    }
                }
            } else if (api == 1) {
              if (event.member_str("type") == "response.output_item.added" &&
                  event.find("item")->member_str("type") == "function_call")
                header(*event.find("item"));
              if (event.member_str("type") ==
                  "response.function_call_arguments.delta")
                append(event.member_str("delta"));
              if (event.member_str("type") == "response.output_text.delta")
                content += event.member_str("delta");
            } else {
              if (event.member_str("type") == "content_block_start" &&
                  event.find("content_block")->member_str("type") == "tool_use")
                header(*event.find("content_block"));
              if (const auto* delta = event.find("delta")) {
                if (delta->member_str("type") == "input_json_delta")
                  append(delta->member_str("partial_json"));
                if (delta->member_str("type") == "text_delta")
                  content += delta->member_str("text");
              }
            }
            condition.notify_all();
            return true;
          });
        });
        Expect(backend.WaitForFirstPiece(), "model reaches the partial call");
        bool live = false;
        {
          std::unique_lock lock(mutex);
          live = condition.wait_for(lock, 2s, [&] {
            return arguments.find("first line") != std::string::npos;
          });
          Expect(!backend.completed, "generation is still blocked");
        }
        backend.Release();
        writer.join();
        Expect(live, "tool argument bytes arrive before generation completes");
        Expect(!failed, "fragmented tool stream completes without an error");
        Expect(headers == 1 && !id.empty() && name == "record",
               "one stable tool header is emitted");
        Expect(fragments > 2, "arguments arrive incrementally");
        Expect(superroc::json::parse(arguments).member_str("text") == value,
               "fragment assembly preserves literal argument bytes");
        Expect(content.empty(), "tool markup does not leak into content");
        // Disconnect while the same backend is still producing arguments.
        // The compatibility serializers must propagate a failed writer too.
        backend.completed = false;
        backend.block_after_first_piece = false;
        superroc::server::ChatRequest cancelled_chat;
        Expect(!superroc::server::ParseOpenAiResponseControls(body,
                                                              &cancelled_chat),
               "cancelled tool controls parse");
        cancelled_chat.reasoning.enabled = reasoning;
        auto cancelled_response =
            api == 0 ? superroc::server::HandleOpenAiChat(Request(body.dump()),
                                                          backend)
            : api == 1
                ? superroc::server::CreateOpenAiResponse(
                      Request("{}"), backend, cancelled_chat, 512, {}, true)
                : superroc::server::CreateAnthropicMessage(
                      Request("{}"), backend, cancelled_chat, 512, {}, true);
        bool disconnected = false;
        cancelled_response.streaming_body([&](std::string_view chunk) {
          if (chunk == "data: [DONE]\n\n")
            return true;
          const auto event =
              superroc::json::parse(chunk.substr(chunk.find("data: ") + 6));
          if (const auto* choices = event.find("choices"))
            for (const auto& choice : choices->items())
              disconnected |= choice.find("delta")->contains("tool_calls");
          disconnected |= event.member_str("type") ==
                          "response.function_call_arguments.delta";
          if (const auto* delta = event.find("delta");
              delta && delta->is_object())
            disconnected |= delta->member_str("type") == "input_json_delta";
          return !disconnected;
        });
        Expect(disconnected && !backend.completed,
               "disconnecting a partial tool cancels backend generation");
      }
}

void TestParallelCallSeparatorIsNotContent() {
  // Qwen writes a newline between parallel calls and may end with one. That
  // layout is not a reply: the turn has null content, as with one call (#673).
  const std::string alpha =
      "<tool_call>\n<function=get_alpha>\n</function>\n</tool_call>";
  const std::string beta =
      "<tool_call>\n<function=get_beta>\n</function>\n</tool_call>";
  for (const bool thinking : {false, true})
    for (const bool stream : {false, true})
      for (const bool constrained : {false, true})
        for (const std::string separator : {"\n", "\n\n", " \n"}) {
          auto body = superroc::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"both"}],
            "parallel_tool_calls":true,"tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"get_alpha",
              "parameters":{"type":"object","properties":{}}}},
             {"type":"function","function":{"name":"get_beta",
              "parameters":{"type":"object","properties":{}}}}]})");
          body["stream"] = stream;
          body["chat_template_kwargs"]["enable_thinking"] = thinking;
          FakeBackend backend;
          if (constrained)
            backend.tool_format =
                superroc::sampling::JsonConstraint::ToolFormat::kQwen;
          const std::string raw = (thinking ? "Plan.</think>\n\n" : "") +
                                  alpha + separator + beta + "\n";
          for (char byte : raw)
            backend.pieces.emplace_back(1, byte);
          const auto response =
              superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
          std::string content;
          std::set<std::string> names;
          bool null_content = false;
          if (stream) {
            response.streaming_body([&](std::string_view chunk) {
              if (chunk == "data: [DONE]\n\n")
                return true;
              const auto event = superroc::json::parse(chunk.substr(6));
              for (const auto& choice : event.find("choices")->items())
                if (const auto* delta = choice.find("delta")) {
                  content += delta->member_str("content");
                  if (const auto* calls = delta->find("tool_calls"))
                    for (const auto& call : calls->items())
                      if (const auto* function = call.find("function"))
                        if (!function->member_str("name").empty())
                          names.insert(function->member_str("name"));
                }
              return true;
            });
          } else {
            const auto parsed = superroc::json::parse(response.body);
            const auto& message =
                *parsed.find("choices")->items()[0].find("message");
            null_content = message.find("content")->is_null();
            for (const auto& call : message.find("tool_calls")->items())
              names.insert(call.find("function")->member_str("name"));
          }
          Expect(names == std::set<std::string>{"get_alpha", "get_beta"},
                 "both parallel calls are returned");
          Expect(stream ? content.empty() : null_content,
                 "whitespace between parallel calls is not content");
        }
  // Responses and Messages share the parser; neither reports a text item.
  const std::string noop =
      "<tool_call>\n<function=noop>\n</function>\n</tool_call>";
  std::vector<std::string> pieces;
  for (char byte : noop + "\n" + noop + "\n")
    pieces.emplace_back(1, byte);
  for (const int api : {1, 2})
    for (const bool stream : {false, true}) {
      const auto out = ToolBoundaryRequest(
          pieces, superroc::sampling::JsonConstraint::ToolFormat::kQwen, api,
          stream);
      Expect(!out.failed && out.names.size() == 2 && out.content.empty(),
             "Responses and Messages omit whitespace between parallel calls");
    }
}

void TestNemochonkStreamedReasoningSplit() {
  using Initial = FakeBackend::InitialOutputState;
  const auto run = [](std::vector<std::string> pieces, Initial initial,
                      std::string expected_reasoning,
                      std::string expected_content) {
    FakeBackend backend;
    backend.nemochonk = true;
    backend.initial_output_state_override = initial;
    backend.pieces = std::move(pieces);
    auto response = superroc::server::HandleOpenAiChat(Request(R"({
          "model":"test-model",
          "messages":[{"role":"user","content":"hi"}],
          "reasoning_effort":"high",
          "stream":true
        })"),
                                                       backend);
    Expect(response.status == 200, "NemoChonk stream is accepted");
    Expect(static_cast<bool>(response.streaming_body),
           "NemoChonk stream returns a streaming body");
    std::string content, reasoning, order;
    response.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n")
        return true;
      const auto event = superroc::json::parse(chunk.substr(6));
      for (const auto& choice : event.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta == nullptr)
          continue;
        const auto* reasoning_delta = delta->find("reasoning_content");
        if (reasoning_delta != nullptr && reasoning_delta->is_string() &&
            !reasoning_delta->str().empty()) {
          reasoning += reasoning_delta->str();
          order.push_back('R');
        }
        const auto* content_delta = delta->find("content");
        if (content_delta != nullptr && content_delta->is_string() &&
            !content_delta->str().empty()) {
          content += content_delta->str();
          order.push_back('C');
        }
      }
      return true;
    });
    Expect(reasoning == expected_reasoning,
           "NemoChonk reasoning streams as reasoning_content deltas");
    Expect(content == expected_content,
           "NemoChonk answer streams as content deltas");
    Expect(order.find('R') != std::string::npos &&
               order.find('C') != std::string::npos &&
               order.find_first_of('C') > order.find_last_of('R'),
           "NemoChonk reasoning deltas precede content deltas");
  };
  // Default thinking: the reply opens its own thought block, though the
  // prompt has not opened a reasoning phase.
  run({"[THINK]reasoning[/THINK]answer"}, Initial::kContent, "reasoning",
      "answer");
  run({"[THINK]rea", "soning[/TH", "INK]ans", "wer"}, Initial::kContent,
      "reasoning", "answer");
  // Reasoning-first state (a token budget armed the thought block): the
  // closer still splits the reasoning from the answer.
  run({"...[/TH", "INK]ans", "wer"}, Initial::kReasoning, "...", "answer");
}

// A constrained Gemma 4 turn (response_format) still splits the thought
// channel into reasoning_content, but its content channel is the JSON alone:
// the markers the JSON spells are data, so it comes back byte for byte in
// both transports, and without thinking there is no reasoning at all.
void TestGemma4StructuredReplyKeepsItsChannels() {
  using State = superroc::server::TextGenerationBackend::InitialOutputState;
  const std::string thought = "plan the answer";
  const std::string json =
      R"({"answer":"a \"b\" <.>",)"
      R"("note":"a <|channel> and a <|tool_call> stay as data","n":-12.5,)"
      R"("example":"<|tool_call>call:ping{}<tool_call|>"})";
  const std::string reply =
      "<|channel>thought\n" + thought + "\n<channel|>" + json + "\n";
  struct Seen {
    std::string content;
    std::string reasoning;
    std::size_t content_deltas{0};
    std::size_t reasoning_deltas{0};
    bool reasoning_first{false};
    bool has_reasoning{false};
  };
  // Offered tools change nothing: the grammar leaves no room for a call.
  bool tools = false;
  const auto read = [&](bool stream, std::vector<std::string> pieces,
                        State state) {
    FakeBackend backend;
    backend.gemma4_channels = true;
    backend.initial_output_state_override = state;
    backend.pieces = std::move(pieces);
    const std::string body =
        R"({"model":"test-model",)"
        R"("messages":[{"role":"user","content":"hi"}],)"
        R"("response_format":{"type":"json_object"},)" +
        std::string(tools ? R"("parallel_tool_calls":false,"tools":[{"type":)"
                            R"("function","function":{"name":"ping",)"
                            R"("parameters":{"type":"object",)"
                            R"("properties":{}}}}],)"
                          : "") +
        std::string(stream ? R"("stream":true})" : R"("stream":false})");
    auto response = superroc::server::HandleOpenAiChat(Request(body), backend);
    Expect(response.status == 200, "a constrained Gemma turn is accepted");
    Seen seen;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      const auto& message = *output.find("choices")->items()[0].find("message");
      seen.content = message.member_str("content");
      seen.has_reasoning = message.find("reasoning_content") != nullptr;
      seen.reasoning = message.member_str("reasoning_content");
      Expect(message.find("tool_calls") == nullptr,
             "a constrained Gemma turn completes no call");
      return seen;
    }
    std::size_t reasoning_deltas = 0;
    std::size_t content_deltas = 0;
    for (const auto& chunk : CollectChunks(response)) {
      for (const auto& choice : chunk.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta == nullptr)
          continue;
        Expect(delta->find("tool_calls") == nullptr,
               "a constrained Gemma stream completes no call");
        if (const auto* content = delta->find("content");
            content != nullptr && content->is_string()) {
          seen.content += content->get_str();
          if (++content_deltas == 1)
            seen.reasoning_first = reasoning_deltas > 0;
        }
        if (const auto* reasoning = delta->find("reasoning_content");
            reasoning != nullptr && reasoning->is_string()) {
          seen.reasoning += reasoning->get_str();
          if (++reasoning_deltas == 1 && seen.content_deltas == 0)
            seen.reasoning_first = true;
        }
      }
    }
    seen.content_deltas = content_deltas;
    seen.reasoning_deltas = reasoning_deltas;
    seen.has_reasoning = reasoning_deltas > 0;
    return seen;
  };
  // One byte per piece: every marker splits, the channels still add up.
  std::vector<std::string> bytes;
  for (const char character : reply)
    bytes.emplace_back(1, character);
  for (const int turn : {0, 1, 2, 3}) {
    const bool stream = turn % 2 != 0;
    tools = turn >= 2;
    const auto seen = read(stream, {reply}, State::kReasoning);
    Expect(seen.content == json, std::string(stream ? "streamed" : "plain") +
                                     " content is the JSON alone: [" +
                                     seen.content + "]");
    Expect(seen.has_reasoning && seen.reasoning == thought,
           std::string(stream ? "streamed" : "plain") +
               " thought stands in reasoning_content: [" + seen.reasoning +
               "]");
    if (stream) {
      // The thought reaches the client first, and both channels stream.
      Expect(seen.reasoning_deltas > 0 && seen.content_deltas > 0,
             "both channels of a Gemma turn stream as deltas");
      Expect(seen.reasoning_first,
             "the thought of a Gemma turn streams before its answer");
    }
    const auto split = read(stream, bytes, State::kReasoning);
    Expect(split.content == json && split.reasoning == thought,
           std::string(stream ? "streamed" : "plain") +
               " pieces keep the channels byte for byte");
    // Thinking off: the prompt closes the thought itself, the reply carries
    // no channel and the JSON alone is content.
    const auto plain = read(stream, {json}, State::kContent);
    Expect(plain.content == json && !plain.has_reasoning,
           std::string(stream ? "streamed" : "plain") +
               " content without thinking is the JSON and nothing else");
  }
}

// Gemma 4 and NemoChonk have no grammar for their calls. A call that opens with
// the template's own token is reported while the model writes it.
void TestOwnCallsStreamWhileWritten() {
  struct Seen {
    std::vector<std::string> names;
    std::vector<std::string> arguments;
    std::string content;
    std::string finish;
    std::size_t deltas{0};
    std::string first_arguments;
    bool failed{false};
  };
  // `control` stays one piece, every other byte is one of its own.
  const auto split = [](std::string_view raw,
                        std::initializer_list<std::string_view> control) {
    std::vector<std::string> pieces;
    while (!raw.empty()) {
      std::size_t size = 1;
      for (const auto token : control)
        if (raw.starts_with(token))
          size = token.size();
      // A character of several bytes comes whole.
      while (size < raw.size() &&
             (static_cast<unsigned char>(raw[size]) & 0xC0U) == 0x80U)
        ++size;
      pieces.emplace_back(raw.substr(0, size));
      raw.remove_prefix(size);
    }
    return pieces;
  };
  bool nemochonk = false;
  const auto run = [&](std::vector<std::string> pieces,
                       std::string_view extra = "") {
    FakeBackend backend;
    backend.gemma4_channels = !nemochonk;
    backend.nemochonk = nemochonk;
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kContent;
    backend.pieces = std::move(pieces);
    auto response = superroc::server::HandleOpenAiChat(
        Request(std::string(R"({"model":"test-model",)") + std::string(extra) +
                R"("messages":[{"role":"user","content":"hi"}],"stream":true,
          "tools":[{"type":"function","function":{"name":"write",
            "parameters":{"type":"object","properties":{
              "path":{"type":"string"},"text":{"type":"string"},
              "mode":{"type":"integer"},"tags":{"type":"array"}}}}}]})"),
        backend);
    Expect(response.status == 200 && static_cast<bool>(response.streaming_body),
           "a request with a tool streams");
    Seen seen;
    response.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n" || !chunk.starts_with("data: "))
        return true;
      const auto event = superroc::json::parse(chunk.substr(6));
      if (event.find("error") != nullptr) {
        seen.failed = true;
        return true;
      }
      for (const auto& choice : event.find("choices")->items()) {
        if (const auto* finish = choice.find("finish_reason");
            finish != nullptr && finish->is_string())
          seen.finish = finish->get_str();
        const auto* delta = choice.find("delta");
        if (delta == nullptr)
          continue;
        if (const auto* content = delta->find("content");
            content != nullptr && content->is_string())
          seen.content += content->get_str();
        const auto* calls = delta->find("tool_calls");
        if (calls == nullptr)
          continue;
        for (const auto& call : calls->items()) {
          const auto index = call.member_size("index");
          const auto* function = call.find("function");
          if (const auto* name = function->find("name")) {
            Expect(index == seen.names.size(), "calls open in order");
            seen.names.push_back(name->get_str());
            seen.arguments.emplace_back();
            if (index == 0)
              seen.first_arguments = function->member_str("arguments");
          }
          seen.arguments.at(index) += function->member_str("arguments");
          ++seen.deltas;
        }
      }
      return true;
    });
    return seen;
  };
  const std::initializer_list<std::string_view> control = {
      "<|tool_call>", "<tool_call|>", "<|\"|>"};

  const std::string expected =
      R"({"path":"a \"b\".txt","mode":-12.5,"tags":["x",{"y":"}"}],"text":"one\ntwo: 😀 {,}"})";
  const std::string raw =
      "<|tool_call>call:write{path:<|\"|>a \"b\".txt<|\"|>,mode:-12.5,tags:["
      "<|\"|>x<|\"|>,{y:<|\"|>}<|\"|>}],text:<|\"|>one\ntwo: 😀 "
      "{,}<|\"|>}<tool_call|>";
  auto seen = run(split("I write it." + raw, control));
  Expect(seen.names == std::vector<std::string>{"write"} &&
             seen.arguments == std::vector<std::string>{expected},
         "the pieces of a call add up to its arguments");
  Expect(seen.first_arguments == "{" && seen.deltas > 20,
         "a call is reported from its name on and grows");
  Expect(seen.content == "I write it." && seen.finish == "tool_calls",
         "the text in front of it stays the answer");
  // Two calls; one for a client that takes one at a time.
  seen = run(split(raw + raw, control));
  Expect(seen.names.size() == 2 && seen.arguments[0] == expected &&
             seen.arguments[1] == expected,
         "two calls keep their places");
  seen = run(split(raw + raw, control), R"("parallel_tool_calls":false,)");
  Expect(seen.names.size() == 1 && seen.arguments[0] == expected,
         "one call at a time");
  // The same letters as prose, or in one piece with other text: no token of
  // the template opened the call, so it is reported when it is complete.
  seen = run(split(raw, {}));
  Expect(seen.names.size() == 1 && seen.arguments[0] == expected &&
             seen.deltas == 1,
         "a call without its token is reported once it is complete");
  // A tool nobody offered is reported with auto, so the client can answer
  // unknown and the model can fix itself.
  std::string other = raw;
  other.replace(other.find("write"), 5, "erase");
  seen = run(split(other + raw, control));
  Expect(seen.names == std::vector<std::string>{"erase", "write"} &&
             seen.arguments[0] == expected && seen.arguments[1] == expected,
         "a call of an unknown tool is kept with auto");
  // A call that turns out to be none cannot be taken back.
  seen =
      run(split("<|tool_call>call:write{path:<|\"|>a<|\"|> "
                "oops}<tool_call|>",
                control));
  Expect(seen.failed && seen.names.size() == 1,
         "a call that breaks off ends the reply with an error");
  // Ordinary quotes instead of the template's mark: as the model wrote them
  // for a file search, and with everything a string can hold.
  seen = run(split("<|tool_call>call:glob{pattern: \"**/*.py\"}<tool_call|>",
                   control));
  Expect(!seen.failed && seen.names == std::vector<std::string>{"glob"} &&
             seen.arguments ==
                 std::vector<std::string>{R"({"pattern":"**/*.py"})"} &&
             seen.content.empty() && seen.finish == "tool_calls",
         "a call with ordinary quotes is a call");
  seen =
      run(split("<|tool_call>call:write{\"path\": \"a \\\"b\\\".txt\","
                "mode:-12.5,tags:[\"x\",{y:\"}\"}],text:\"one\ntwo: 😀 "
                "{,}\"}<tool_call|>" +
                    raw,
                control));
  Expect(!seen.failed && seen.names.size() == 2 &&
             seen.arguments[0] == expected && seen.arguments[1] == expected,
         "ordinary quotes carry escapes, braces and lines");
  seen = run(
      split("<|tool_call>call:glob{pattern: \"**/*.py\"}'}<tool_call|>" + raw,
            control));
  Expect(!seen.failed && seen.names.size() == 2 && seen.content.empty() &&
             seen.arguments[0] == R"({"pattern":"**/*.py"})" &&
             seen.arguments[1] == expected && seen.finish == "tool_calls",
         "signs too many behind the closing brace do not break the call");
  seen = run(
      split("<|tool_call>call:write{path: \"a\" oops}<tool_call|>", control));
  Expect(seen.failed && seen.names.size() == 1,
         "ordinary quotes do not repair a call that breaks off");

  // NemoChonk: JSON arguments, and no token that ends a call.
  nemochonk = true;
  const std::initializer_list<std::string_view> tags = {
      "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]"};
  const std::string json_arguments =
      R"({"path": "a \"b\".txt", "mode": -12.5, "tags": ["x", {"y": "}"}],)"
      R"( "text": "one\ntwo: \ud83d\ude00 \u00e9 {,} [TOOL_CALLS]write[ARGS]{}"})";
  const std::string json_expected =
      R"({"path":"a \"b\".txt","mode":-12.5,"tags":["x",{"y":"}"}],)"
      R"("text":"one\ntwo: 😀 é {,} [TOOL_CALLS]write[ARGS]{}"})";
  const std::string call = "[TOOL_CALLS]write[ARGS]" + json_arguments;
  seen = run(split("[THINK]I write.[/THINK]I write it." + call, tags));
  Expect(seen.names == std::vector<std::string>{"write"} &&
             seen.arguments == std::vector<std::string>{json_expected},
         "the pieces of a JSON call add up to its arguments");
  Expect(seen.first_arguments == "{" && seen.deltas > 20 && !seen.failed,
         "a JSON call is reported from its name on and grows");
  Expect(seen.content == "I write it." && seen.finish == "tool_calls",
         "the text in front of a JSON call stays the answer");
  seen =
      run(split("[TOOL_CALLS]write[ARGS]{}[TOOL_CALLS]functions.write[ARGS] "
                "{\"text\": \"a\"}\n",
                tags));
  Expect(
      seen.names == std::vector<std::string>{"write", "write"} &&
          seen.arguments == std::vector<std::string>{"{}", R"({"text":"a"})"} &&
          seen.content.empty(),
      "two JSON calls, one without arguments");
  seen = run(split(call + call, tags), R"("parallel_tool_calls":false,)");
  Expect(seen.names.size() == 1 && seen.arguments[0] == json_expected,
         "one JSON call at a time");
  seen = run(split(call + " Done.", tags));
  Expect(seen.names.size() == 1 && seen.arguments[0] == json_expected &&
             seen.content == " Done." && !seen.failed,
         "what the model writes behind a JSON call is the answer's");
  seen = run(split("`" + call + "` writes a file.", {}));
  Expect(seen.names.empty() && seen.content == "`" + call + "` writes a file.",
         "a JSON call in a quotation is an example");
  seen = run(split("`" + call + "` writes a file.", tags));
  Expect(!seen.failed && seen.names.empty() &&
             seen.content == "`" + call + "` writes a file.",
         "also when it opens with the token");
  seen = run(split(call, {}));
  Expect(seen.names.size() == 1 && seen.arguments[0] == json_expected &&
             seen.deltas == 1,
         "a JSON call without its token is reported once it is complete");
  seen = run(split("[TOOL_CALLS]erase[ARGS]{\"path\": \"a\"}" + call, tags));
  Expect(seen.names == std::vector<std::string>{"erase", "write"} &&
             seen.arguments[0] == R"({"path":"a"})" &&
             seen.arguments[1] == json_expected,
         "a JSON call of an unknown tool is kept with auto");
  seen = run(split("[TOOL_CALLS]write[ARGS]{\"path\": \"a\" oops}", tags));
  Expect(seen.failed && seen.names.size() == 1,
         "a JSON call that breaks off ends the reply with an error");
}

void TestMuseCallWithAMissingPieceIsRead() {
  // Glimmer at times leaves out the piece between a tool's name and its first
  // parameter, or writes a control word there. Tool and parameter are both
  // offered, so the call is read; everything else stays as it was.
  const std::string end = "</atem:invoke>\n</atem:function_calls><|eot|>";
  const std::string path =
      "<atem:parameter name=\"path\">/w</atem:parameter>\n";
  struct Case {
    std::string written, name, arguments;  // no name: no call
  };
  const std::vector<Case> cases = {
      {"grep.pattern\">TODO</atem:parameter>\n", "grep",
       R"({"pattern":"TODO"})"},
      {"grep.pattern\">TODO</atem:parameter>\n" + path, "grep",
       R"({"pattern":"TODO","path":"/w"})"},
      {"grep.pattern\">a</atem:parameter>\n<atem:parameter "
       "name=\"grep.path\">/w</atem:parameter>\n<atem:parameter "
       "name=\"grep.-n\">true</atem:parameter>\n",
       "grep", R"({"pattern":"a","path":"/w","-n":true})"},
      {"grep.pattern\">\n" + path, "grep", R"({"path":"/w"})"},
      {"grep<|message|>" + path, "grep", R"({"path":"/w"})"},
      {"grep<|message|>\">\n" + path, "grep", R"({"path":"/w"})"},
      {"grep\">\n" + path, "grep", R"({"path":"/w"})"},
      {"grep.other\">x</atem:parameter>\n", "grep.other", "{}"},
      {"find.pattern\">x</atem:parameter>\n", "find.pattern", "{}"},
      {"grep<|message|>x" + path, "", ""}};
  for (const auto& item : cases)
    for (const int mode : {0, 1, 2}) {  // whole, streamed, letter by letter
      FakeBackend backend;
      backend.muse = true;
      backend.native_tools = true;
      const std::string reply =
          "<atem:function_calls>\n<atem:invoke name=\"" + item.written + end;
      backend.pieces = {"<|start|>assistant to=grep<|message|>"};
      if (mode == 2)
        for (const char letter : reply.substr(0, reply.size() - 7))
          backend.pieces.emplace_back(1, letter);
      else
        backend.pieces.push_back(reply.substr(0, reply.size() - 7));
      backend.pieces.emplace_back("<|eot|>");
      const std::string body =
          std::string(R"({"model":"test-model","stream":)") +
          (mode != 0 ? "true" : "false") +
          R"(,"messages":[{"role":"user","content":"go"}],"tools":[{"type":"function","function":{"name":"grep","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"},"-n":{"type":"boolean"}}}}}]})";
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body), backend);
      Expect(response.status == 200, "the request is accepted");
      std::vector<superroc::json::Value> calls;
      if (mode == 0) {
        const auto output = superroc::json::parse(response.body);
        const auto& message =
            *output.find("choices")->items()[0].find("message");
        if (const auto* found = message.find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
        std::string output;
        response.streaming_body([&](std::string_view part) {
          output += part;
          return true;
        });
        Expect(output.find("\"error\"") == std::string::npos,
               "no error in the stream for " + item.written);
        std::size_t cursor = 0;
        while ((cursor = output.find("data: ", cursor)) != std::string::npos) {
          const auto begin = cursor + 6;
          cursor = output.find('\n', begin);
          const auto payload = output.substr(begin, cursor - begin);
          if (payload == "[DONE]")
            break;
          const auto event = superroc::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto* delta = choices->items()[0].find("delta");
          if (const auto* found = delta ? delta->find("tool_calls") : nullptr)
            AppendToolDeltas(calls, *found, true);
        }
      }
      std::string got;
      for (const auto& call : calls)
        got += call.find("function")->member_str("name") + " " +
               call.find("function")->member_str("arguments");
      Expect(got == (item.name.empty() ? "" : item.name + " " + item.arguments),
             "missing piece, way " + std::to_string(mode) + ": " +
                 item.written + " gave " + got);
    }
}

void TestGemma4OrdinaryQuotes() {
  // Gemma 4 at times writes a string of a call in ordinary quotes instead of
  // the template's mark. Whole replies; TestOwnCallsStreamWhileWritten has the
  // live ones.
  struct Case {
    std::string written, arguments;  // no arguments: the call stays text
    bool closed{true};  // the closing tag follows the closing brace
  };
  const std::vector<Case> cases = {
      {R"({pattern: "**/*.py"})", R"({"pattern":"**/*.py"})"},
      {R"({"pattern": "a", "n": 5})", R"({"pattern":"a","n":5})"},
      {R"({pattern: "\d+\.py$ {2}"})", R"({"pattern":"\\d+\\.py$ {2}"})"},
      {R"({text: "a\nb \u00e9 \\ \u12"})", R"({"text":"a\nb é \\ \\u12"})"},
      {R"({text: "}{", list: ["]", "x"]})",
       R"({"text":"}{","list":["]","x"]})"},
      {R"({a: <|"|>say "hi"<|"|>, b: "c"})", R"({"a":"say \"hi\"","b":"c"})"},
      {R"({a: <|"|>x: "}<|"|>})", R"({"a":"x: \"}"})"},
      {R"({a: ""})", R"({"a":""})"},
      {R"({pattern: "**/*.py"}'})", R"({"pattern":"**/*.py"})"},
      {R"({pattern: "**/*.py"}])", R"({"pattern":"**/*.py"})"},
      {"{pattern: \"**/*.py\"}`\n", R"({"pattern":"**/*.py"})"},
      {R"({pattern: <|"|>a<|"|>}:)", R"({"pattern":"a"})"},
      {R"({pattern: "**/*.py"} x)", "", false},
      {R"({pattern: "**/*.py"}''''''''')", "", false},
      {R"({pattern: "**/*.py})", ""},
      {R"({pattern: "a "b" c"})", ""}};
  for (const auto& item : cases) {
    FakeBackend backend;
    backend.native_tools = true;
    backend.gemma4_channels = true;
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kContent;
    // A well-formed call behind it is read when the first one is closed.
    backend.pieces = {"<|tool_call>call:glob" + item.written +
                      "<tool_call|><|tool_call>call:glob{pattern:<|\"|>z"
                      "<|\"|>}<tool_call|>"};
    const auto response = superroc::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"go"}],"tools":[{"type":"function","function":{"name":"glob","parameters":{"type":"object","properties":{}}}}]})"),
        backend);
    Expect(response.status == 200, "the request is accepted");
    const auto output = superroc::json::parse(response.body);
    const auto& message = *output.find("choices")->items()[0].find("message");
    std::vector<std::string> seen;
    if (const auto* calls = message.find("tool_calls"))
      for (const auto& call : calls->items())
        seen.push_back(call.find("function")->member_str("arguments"));
    std::vector<std::string> expected;
    if (!item.arguments.empty())
      expected.push_back(item.arguments);
    if (item.closed)
      expected.emplace_back(R"({"pattern":"z"})");
    std::string got;
    for (const auto& arguments : seen)
      got += " " + arguments;
    Expect(seen == expected,
           "ordinary quotes: " + item.written + " gave" + got);
  }
}

void TestGemma4StrayDelimiterAndBareValue() {
  // A doubled string delimiter carries no content, and a string value the
  // model leaves without delimiters still reads as a string. Whole reply and
  // streamed in pieces of 1, 7 and all characters.
  const std::string todo_tools =
      R"([{"type":"function","function":{"name":"todo_write","parameters":{"type":"object","properties":{"todos":{"type":"array","items":{"type":"object","properties":{"content":{"type":"string"},"status":{"type":"string"}}}}},"required":["todos"]}}}])";
  const std::string edit_tools =
      R"([{"type":"function","function":{"name":"edit_file","parameters":{"type":"object","properties":{"new_string":{"type":"string"},"old_string":{"type":"string"},"path":{"type":"string"}},"required":["new_string","old_string","path"]}}}])";
  struct Case {
    std::string tools;
    std::string raw;
    std::string name;
    std::string arguments;
  };
  const std::string doubled =
      "<|tool_call>call:todo_write{todos:[{content:<|\"|>Implement "
      "gen_data.py<|\"|>,status:<|\"|>in_progress<|\"|>},{content:<|\"|>"
      "Generate final files and commit to git<|\"|>,status:<|\"|>pending"
      "<|\"|><|\"|>}]}<tool_call|>";
  const std::string doubled_arguments =
      R"({"todos":[{"content":"Implement gen_data.py","status":"in_progress"},{"content":"Generate final files and commit to git","status":"pending"}]})";
  std::vector<Case> cases = {
      {todo_tools, doubled, "todo_write", doubled_arguments}};
  for (const std::string value : {"let x = 1;", "for (let i = 0; i < n; i++) {",
                                  "function f() {}", "try {", "new Map()"}) {
    const std::string raw =
        "<|tool_call>call:edit_file{new_string:" + value +
        ",old_string:<|\"|>a<|\"|>,path:<|\"|>b.js<|\"|>}<tool_call|>";
    const std::string arguments =
        "{\"new_string\":" + superroc::json::Value(value).dump() +
        ",\"old_string\":\"a\",\"path\":\"b.js\"}";
    cases.push_back({edit_tools, raw, "edit_file", arguments});
  }
  const auto split = [](const std::string& raw, std::size_t width) {
    std::vector<std::string> pieces;
    for (std::size_t at = 0; at < raw.size(); at += width)
      pieces.push_back(raw.substr(at, width));
    return pieces;
  };
  for (const auto& item : cases) {
    for (int mode = 0; mode < 4; ++mode) {
      FakeBackend backend;
      backend.native_tools = true;
      backend.gemma4_channels = true;
      backend.initial_output_state_override =
          FakeBackend::InitialOutputState::kContent;
      const bool stream = mode != 0;
      if (mode == 0)
        backend.pieces = {item.raw};
      else if (mode == 1)
        backend.pieces = split(item.raw, 1);
      else if (mode == 2)
        backend.pieces = split(item.raw, 7);
      else
        backend.pieces = {item.raw};
      auto body = superroc::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
      body["tools"] = superroc::json::parse(item.tools);
      body["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "the request is accepted");
      std::string content;
      std::vector<superroc::json::Value> calls;
      std::string finish;
      if (!stream) {
        const auto output = superroc::json::parse(response.body);
        const auto& choice = output.find("choices")->items()[0];
        finish = choice.member_str("finish_reason");
        const auto& message = *choice.find("message");
        content = message.member_str("content");
        if (const auto* found = message.find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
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
          const auto event = superroc::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto& choice = choices->items()[0];
          if (!choice.member_str("finish_reason").empty())
            finish = choice.member_str("finish_reason");
          const auto* delta = choice.find("delta");
          if (!delta)
            continue;
          content += delta->member_str("content");
          if (const auto* found = delta->find("tool_calls"))
            AppendToolDeltas(calls, *found, true);
        }
      }
      const std::string where =
          " mode " + std::to_string(mode) + " raw [" + item.raw + "]";
      Expect(finish == "tool_calls" && calls.size() == 1 && content.empty(),
             "a repaired call is a call, no content:" + where + " finish [" +
                 finish + "] calls " + std::to_string(calls.size()) +
                 " content [" + content + "]");
      if (calls.size() == 1) {
        const auto& function = *calls[0].find("function");
        Expect(function.member_str("name") == item.name,
               "repaired call name:" + where + " gave [" +
                   function.member_str("name") + "]");
        Expect(function.member_str("arguments") == item.arguments,
               "repaired call arguments:" + where + " gave [" +
                   function.member_str("arguments") + "] expected [" +
                   item.arguments + "]");
        Expect(content.find(item.name) == std::string::npos,
               "no call text in content:" + where);
      }
    }
  }
}

void TestGemma4ChannelOpenerAndCloser() {
  // A call that opens with the channel tag or closes with the channel end tag
  // still reads when its name is offered. Whole reply and streamed in pieces
  // of 1, 7 and all characters. An unknown name and an example in a code
  // span stay text.
  const std::string tools =
      R"([{"type":"function","function":{"name":"ask_user_question","parameters":{"type":"object","properties":{"question":{"type":"string"},"options":{"type":"array","items":{"type":"string"}}},"required":["question","options"]}}}])";
  const std::string arguments = R"({"options":["a","b"],"question":"q?"})";
  const std::string opener =
      "Here is your quiz.<|channel>call:ask_user_question{options:["
      "<|\"|>a<|\"|>,<|\"|>b<|\"|>],question:<|\"|>q?<|\"|>}<tool_call|>";
  const std::string closer =
      "<|tool_call>call:ask_user_question{options:[<|\"|>a<|\"|>,"
      "<|\"|>b<|\"|>],question:<|\"|>q?<|\"|>}<channel|>";
  const auto split = [](const std::string& raw, std::size_t width) {
    std::vector<std::string> pieces;
    for (std::size_t at = 0; at < raw.size(); at += width)
      pieces.push_back(raw.substr(at, width));
    return pieces;
  };
  struct Positive {
    std::string raw;
    std::string content;
  };
  for (const auto& item :
       {Positive{opener, "Here is your quiz."}, Positive{closer, ""}}) {
    for (int mode = 0; mode < 4; ++mode) {
      FakeBackend backend;
      backend.native_tools = true;
      backend.gemma4_channels = true;
      backend.initial_output_state_override =
          FakeBackend::InitialOutputState::kContent;
      const bool stream = mode != 0;
      if (mode == 0)
        backend.pieces = {item.raw};
      else if (mode == 1)
        backend.pieces = split(item.raw, 1);
      else if (mode == 2)
        backend.pieces = split(item.raw, 7);
      else
        backend.pieces = {item.raw};
      auto body = superroc::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
      body["tools"] = superroc::json::parse(tools);
      body["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "the request is accepted");
      std::string content;
      std::vector<superroc::json::Value> calls;
      std::string finish;
      if (!stream) {
        const auto output = superroc::json::parse(response.body);
        const auto& choice = output.find("choices")->items()[0];
        finish = choice.member_str("finish_reason");
        const auto& message = *choice.find("message");
        content = message.member_str("content");
        if (const auto* found = message.find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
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
          const auto event = superroc::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto& choice = choices->items()[0];
          if (!choice.member_str("finish_reason").empty())
            finish = choice.member_str("finish_reason");
          const auto* delta = choice.find("delta");
          if (!delta)
            continue;
          content += delta->member_str("content");
          if (const auto* found = delta->find("tool_calls"))
            AppendToolDeltas(calls, *found, true);
        }
      }
      const std::string where =
          " mode " + std::to_string(mode) + " raw [" + item.raw + "]";
      Expect(finish == "tool_calls" && calls.size() == 1 &&
                 content == item.content,
             "a channel call is a call:" + where + " finish [" + finish +
                 "] calls " + std::to_string(calls.size()) + " content [" +
                 content + "]");
      if (calls.size() == 1) {
        const auto& function = *calls[0].find("function");
        Expect(function.member_str("name") == "ask_user_question",
               "channel call name:" + where);
        Expect(function.member_str("arguments") == arguments,
               "channel call arguments:" + where + " gave [" +
                   function.member_str("arguments") + "]");
        Expect(content.find("ask_user_question") == std::string::npos,
               "no call text in content:" + where);
      }
    }
  }
  for (const std::string& raw :
       {"<|channel>call:unknown_tool{question:<|\"|>q?<|\"|>}<tool_call|>",
        "`<|channel>call:ask_user_question{options:[<|\"|>a<|\"|>,"
        "<|\"|>b<|\"|>],question:<|\"|>q?<|\"|>}<tool_call|>`"}) {
    FakeBackend backend;
    backend.native_tools = true;
    backend.gemma4_channels = true;
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kContent;
    backend.pieces = {raw};
    auto body = superroc::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
    body["tools"] = superroc::json::parse(tools);
    body["stream"] = false;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "the request is accepted");
    const auto output = superroc::json::parse(response.body);
    const auto& message = *output.find("choices")->items()[0].find("message");
    const bool has_calls = message.find("tool_calls") != nullptr;
    Expect(!has_calls, "a channel block without an offered name stays text");
  }
}

void TestGemma4ToolCallEnvelopeUnwrap() {
  // `call:tool_call{args:{...},id:REAL}` reads as REAL with the inner args
  // when tool_call is not offered and REAL is. Whole reply and streamed in
  // pieces of 1, 7 and all characters. When tool_call is offered it stays,
  // and an example in a code span stays text.
  const std::string query = "press or legs";
  const std::string inner =
      "{\"query\":" + superroc::json::Value(query).dump() + "}";
  const std::string raw = "<|tool_call>call:tool_call{args:{query:\"" + query +
                          "\"},id:<|\"|>memory_search<|\"|>}<tool_call|>";
  const std::string memory_tools =
      R"([{"type":"function","function":{"name":"memory_search","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}])";
  const std::string both_tools =
      R"([{"type":"function","function":{"name":"memory_search","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}},{"type":"function","function":{"name":"tool_call","parameters":{"type":"object","properties":{"args":{"type":"object"},"id":{"type":"string"}}}}}])";
  const auto split = [](const std::string& text, std::size_t width) {
    std::vector<std::string> pieces;
    for (std::size_t at = 0; at < text.size(); at += width)
      pieces.push_back(text.substr(at, width));
    return pieces;
  };
  for (int mode = 0; mode < 4; ++mode) {
    FakeBackend backend;
    backend.native_tools = true;
    backend.gemma4_channels = true;
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kContent;
    const bool stream = mode != 0;
    if (mode == 0)
      backend.pieces = {raw};
    else if (mode == 1)
      backend.pieces = split(raw, 1);
    else if (mode == 2)
      backend.pieces = split(raw, 7);
    else
      backend.pieces = {raw};
    auto body = superroc::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
    body["tools"] = superroc::json::parse(memory_tools);
    body["stream"] = stream;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "the request is accepted");
    std::string content;
    std::vector<superroc::json::Value> calls;
    std::string finish;
    if (!stream) {
      const auto output = superroc::json::parse(response.body);
      const auto& choice = output.find("choices")->items()[0];
      finish = choice.member_str("finish_reason");
      const auto& message = *choice.find("message");
      content = message.member_str("content");
      if (const auto* found = message.find("tool_calls"))
        calls.assign(found->items().begin(), found->items().end());
    } else {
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
        const auto event = superroc::json::parse(payload);
        const auto* choices = event.find("choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice = choices->items()[0];
        if (!choice.member_str("finish_reason").empty())
          finish = choice.member_str("finish_reason");
        const auto* delta = choice.find("delta");
        if (!delta)
          continue;
        content += delta->member_str("content");
        if (const auto* found = delta->find("tool_calls"))
          AppendToolDeltas(calls, *found, true);
      }
    }
    const std::string where = " mode " + std::to_string(mode);
    Expect(finish == "tool_calls" && calls.size() == 1 && content.empty(),
           "an envelope unwraps:" + where + " finish [" + finish + "] calls " +
               std::to_string(calls.size()) + " content [" + content + "]");
    if (calls.size() == 1) {
      const auto& function = *calls[0].find("function");
      Expect(function.member_str("name") == "memory_search",
             "envelope name:" + where);
      Expect(function.member_str("arguments") == inner,
             "envelope arguments:" + where + " gave [" +
                 function.member_str("arguments") + "] expected [" + inner +
                 "]");
    }
  }
}

void TestQwenQuotedCallsStayInsideValues() {
  // A value on lines of its own may hold a whole quoted call. Whole reply
  // and streamed in pieces of 1, 7 and all characters: the call arrives
  // with the right name and arguments, nothing of the call in `content`.
  const std::string nested_value =
      "example transcript:\n<tool_call>\n<function=write_file>\n"
      "<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>\n"
      "after block";
  const std::string json_value =
      "riga plain iniziale\n</function>\n"
      "<tool_call>{\"name\":\"x\",\"arguments\":{\"a\":1}}</tool_call>\n"
      "<parameter=body>innestato</parameter>\nriga plain finale";
  const std::string quoted_with_tags =
      "<tool_call>\n<function=demo>\n<parameter=x>\n1\n</parameter>\n"
      "</function>\n</tool_call>";
  const std::string quoted_bare =
      "<function=demo>\n<parameter=x>\n1\n</parameter>\n</function>";
  struct Case {
    std::string tools;
    std::string raw;
    std::string name;
    std::string arguments;
  };
  const auto string_tools = [](std::string_view name,
                               std::vector<std::string_view> properties) {
    std::string tools = R"([{"type":"function","function":{"name":")" +
                        std::string(name) +
                        R"(","parameters":{"type":"object","properties":{)";
    bool first = true;
    std::string required;
    for (const auto property : properties) {
      if (!first) {
        tools += ",";
        required += ",";
      }
      first = false;
      tools += "\"" + std::string(property) + R"(":{"type":"string"})";
      required += "\"" + std::string(property) + "\"";
    }
    return tools + R"(},"required":[)" + required + "]}}}]";
  };
  const auto call_for = [](std::string_view name, std::string_view parameter,
                           const std::string& value) {
    return "<tool_call>\n<function=" + std::string(name) +
           ">\n<parameter=" + std::string(parameter) + ">\n" + value +
           "\n</parameter>\n</function>\n</tool_call>";
  };
  const auto arguments_for =
      [](const std::vector<std::pair<std::string, std::string>>& values) {
        std::string arguments = "{";
        bool first = true;
        for (const auto& [name, value] : values) {
          if (!first)
            arguments += ",";
          first = false;
          arguments +=
              "\"" + name + "\":" + superroc::json::Value(value).dump();
        }
        return arguments + "}";
      };
  const std::vector<Case> cases = {
      {string_tools("write_file", {"content"}),
       call_for("write_file", "content", nested_value), "write_file",
       arguments_for({{"content", nested_value}})},
      {string_tools("write", {"path", "content"}),
       "<tool_call>\n<function=write>\n<parameter=path>\n/p\n</parameter>\n"
       "<parameter=content>\n</function></tool_call>\n</parameter>\n"
       "</function>\n</tool_call>",
       "write",
       arguments_for({{"path", "/p"}, {"content", "</function></tool_call>"}})},
      {string_tools("write_fixture", {"body"}),
       call_for("write_fixture", "body", json_value), "write_fixture",
       arguments_for({{"body", json_value}})},
      {string_tools("save", {"text"}),
       call_for(
           "save", "text",
           "# Notes\n\n```xml\n" + quoted_with_tags + "\n```\n\nEnd of notes."),
       "save",
       arguments_for({{"text", "# Notes\n\n```xml\n" + quoted_with_tags +
                                   "\n```\n\nEnd of notes."}})},
      {string_tools("save", {"text"}),
       call_for("save", "text",
                "# Notes\n\n```xml\n" + quoted_bare + "\n```\n\nEnd of notes."),
       "save",
       arguments_for({{"text", "# Notes\n\n```xml\n" + quoted_bare +
                                   "\n```\n\nEnd of notes."}})},
  };
  const auto split = [](const std::string& raw, std::size_t width) {
    std::vector<std::string> pieces;
    for (std::size_t at = 0; at < raw.size(); at += width)
      pieces.push_back(raw.substr(at, width));
    return pieces;
  };
  for (const auto& item : cases) {
    for (int mode = 0; mode < 4; ++mode) {
      {
        FakeBackend backend;
        backend.initial_output_state_override =
            FakeBackend::InitialOutputState::kContent;
        const bool stream = mode != 0;
        if (mode == 0)
          backend.pieces = {item.raw};
        else if (mode == 1)
          backend.pieces = split(item.raw, 1);
        else if (mode == 2)
          backend.pieces = split(item.raw, 7);
        else
          backend.pieces = {item.raw};
        auto body = superroc::json::parse(
            R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
        body["tools"] = superroc::json::parse(item.tools);
        body["stream"] = stream;
        const auto response =
            superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "the request is accepted");
        std::string content;
        std::vector<superroc::json::Value> calls;
        std::string finish;
        if (!stream) {
          const auto output = superroc::json::parse(response.body);
          const auto& choice = output.find("choices")->items()[0];
          finish = choice.member_str("finish_reason");
          const auto& message = *choice.find("message");
          content = message.member_str("content");
          if (const auto* found = message.find("tool_calls"))
            calls.assign(found->items().begin(), found->items().end());
        } else {
          std::string output;
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
          std::size_t cursor = 0;
          while ((cursor = output.find("data: ", cursor)) !=
                 std::string::npos) {
            const auto begin = cursor + 6;
            cursor = output.find('\n', begin);
            const auto payload = output.substr(begin, cursor - begin);
            if (payload == "[DONE]")
              break;
            const auto event = superroc::json::parse(payload);
            const auto* choices = event.find("choices");
            if (!choices || choices->empty())
              continue;
            const auto& choice = choices->items()[0];
            if (!choice.member_str("finish_reason").empty())
              finish = choice.member_str("finish_reason");
            const auto* delta = choice.find("delta");
            if (!delta)
              continue;
            content += delta->member_str("content");
            if (const auto* found = delta->find("tool_calls"))
              AppendToolDeltas(calls, *found, true);
          }
        }
        const std::string where =
            " mode " + std::to_string(mode) + " raw [" + item.raw + "]";
        Expect(finish == "tool_calls" && calls.size() == 1 && content.empty(),
               "a quoted call is a call, no content:" + where + " finish [" +
                   finish + "] calls " + std::to_string(calls.size()) +
                   " content [" + content + "]");
        if (calls.size() == 1) {
          const auto* function = calls[0].find("function");
          Expect(function, "the call has a function");
          if (!function)
            continue;
          Expect(function->member_str("name") == item.name,
                 "quoted call name:" + where + " gave [" +
                     function->member_str("name") + "]");
          Expect(function->member_str("arguments") == item.arguments,
                 "quoted call arguments:" + where + " gave [" +
                     function->member_str("arguments") + "] expected [" +
                     item.arguments + "]");
        }
      }
    }
  }
  // A quoted call that never closes stays open while streaming; on a
  // finished reply the old reading still wins when it gives a complete call.
  {
    FakeBackend backend;
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kContent;
    backend.pieces = {
        "<tool_call>\n<function=f>\n<parameter=a>\n<function=x>\n"
        "<parameter=y>\nz\n</parameter>\n</function>\n</tool_call>"};
    auto body = superroc::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
    body["tools"] = superroc::json::parse(string_tools("f", {"a"}));
    body["stream"] = false;
    const auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "the request is accepted");
    const auto output = superroc::json::parse(response.body);
    const auto& message = *output.find("choices")->items()[0].find("message");
    const auto* found = message.find("tool_calls");
    Expect(found && found->items().size() == 1,
           "an unclosed quoted call reads with the old rule when finished");
    if (found && found->items().size() == 1) {
      const auto& function = *found->items()[0].find("function");
      Expect(function.member_str("name") == "f", "old rule call name");
      Expect(function.member_str("arguments") ==
                 arguments_for({{"a", "<function=x>\n<parameter=y>\nz"}}),
             "old rule call arguments");
    }
  }
}

void TestQwenStrayThinkEnd() {
  // A stray `</think>` at the very start of the answer goes with the blank
  // lines behind it; anywhere else it stays. Thinking off: the reply never
  // opened a thought. Thinking on: the thought already ended at the first
  // tag, so a second one right behind it goes too. Whole reply and streamed
  // in pieces of 1, 7 and all characters.
  struct Case {
    std::string raw;
    bool thinking;
    std::string reasoning;
    std::string content;
  };
  const std::vector<Case> cases = {
      {"</think>\n\nThe tag is here.", false, "", "The tag is here."},
      {"   </think>\n\nThe tag is here.", false, "", "The tag is here."},
      {"\n\t </think>\nThe tag is here.", false, "", "The tag is here."},
      {"0</think>3", false, "", "0</think>3"},
      {"0</think>Wait, let me reconsider.", false, "",
       "0</think>Wait, let me reconsider."},
      {"Answer </think> tail.", false, "", "Answer </think> tail."},
      {"</think>Rest.", false, "", "Rest."},
      {"Some thought</think></think>\n\nThe answer.", true, "Some thought",
       "The answer."},
      {"Some thought</think>   </think>\n\nThe answer.", true, "Some thought",
       "The answer."},
      {"Some thought</think>\n  \n</think>\n\nThe answer.", true,
       "Some thought", "The answer."},
      {"Some thought</think>The answer.", true, "Some thought", "The answer."},
      {"Some thought</think>The answer </think> tail.", true, "Some thought",
       "The answer </think> tail."},
  };
  const auto split = [](const std::string& raw, std::size_t width) {
    std::vector<std::string> pieces;
    for (std::size_t at = 0; at < raw.size(); at += width)
      pieces.push_back(raw.substr(at, width));
    return pieces;
  };
  for (const auto& item : cases) {
    for (int mode = 0; mode < 4; ++mode) {
      FakeBackend backend;
      const bool stream = mode != 0;
      if (mode == 0)
        backend.pieces = {item.raw};
      else if (mode == 1)
        backend.pieces = split(item.raw, 1);
      else if (mode == 2)
        backend.pieces = split(item.raw, 7);
      else
        backend.pieces = {item.raw};
      auto body = superroc::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
      if (item.thinking)
        body["chat_template_kwargs"]["enable_thinking"] = true;
      body["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "the request is accepted");
      std::string reasoning;
      std::string content;
      std::string finish;
      std::vector<superroc::json::Value> calls;
      if (!stream) {
        const auto output = superroc::json::parse(response.body);
        const auto* choices = output.find("choices");
        Expect(choices && !choices->empty(), "the reply has choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice = choices->items()[0];
        finish = choice.member_str("finish_reason");
        const auto* message = choice.find("message");
        Expect(message, "the reply has a message");
        if (!message)
          continue;
        reasoning = message->member_str("reasoning_content");
        content = message->member_str("content");
        if (const auto* found = message->find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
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
          const auto event = superroc::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto& choice = choices->items()[0];
          if (!choice.member_str("finish_reason").empty())
            finish = choice.member_str("finish_reason");
          const auto* delta = choice.find("delta");
          if (!delta)
            continue;
          reasoning += delta->member_str("reasoning_content");
          content += delta->member_str("content");
        }
      }
      const std::string where =
          " mode " + std::to_string(mode) + " raw [" + item.raw + "]";
      Expect(finish == "stop" && calls.empty(), "no call, reply stops" + where);
      Expect(reasoning == item.reasoning, "thought stands as written:" + where +
                                              " gave [" + reasoning + "]");
      Expect(content == item.content, "stray tag handling:" + where +
                                          " gave [" + content + "] expected [" +
                                          item.content + "]");
    }
  }
}

void TestQwenBareFunctionCall() {
  // A `<function=NAME>...</function>` block without the outer opener is a
  // call when it stands at the start of the answer (or right behind the end
  // of the thought), names an offered tool and closes with `</function>`
  // (a `</tool_call>` right behind it is swallowed). Anywhere else, inside
  // a code block or with another name, it stays text. Whole
  // reply and streamed in pieces of 1, 7 and all characters.
  const std::string tools =
      R"([{"type":"function","function":{"name":"look","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])";
  struct Case {
    std::string raw;
    bool thinking;
    std::string reasoning;
    std::string content;
    std::string name;
    std::string arguments;
  };
  const std::string call =
      "<function=look>\n<parameter=city>\nOslo\n</parameter>\n</function>";
  const std::string args = R"({"city":"Oslo"})";
  const std::vector<Case> cases = {
      {call, false, "", "", "look", args},
      {call + "\n</tool_call>", false, "", "", "look", args},
      {"Thinking.</think>\n\n" + call, true, "Thinking.", "", "look", args},
      {"Thinking.</think>\n\n" + call + "\n</tool_call>", true, "Thinking.", "",
       "look", args},
      {"Hello " + call, false, "", "Hello " + call, "", ""},
      {"<function=other>\n<parameter=city>\nOslo\n</parameter>\n</function>",
       false, "",
       "<function=other>\n<parameter=city>\nOslo\n</parameter>\n"
       "</function>",
       "", ""},
      {"```\n" + call + "\n```", false, "", "```\n" + call + "\n```", "", ""},
      {"<function=look><parameter=city>Oslo</parameter></function>", false, "",
       "<function=look><parameter=city>Oslo</parameter></function>", "", ""},
      {"</think>\n\n" + call, false, "", "", "look", args},
      {"Thinking.</think>\n\n</think>\n\n" + call, true, "Thinking.", "",
       "look", args},
      {"</think>\n\nOslo is calm.", false, "", "Oslo is calm.", "", ""},
  };
  const auto split = [](const std::string& raw, std::size_t width) {
    std::vector<std::string> pieces;
    for (std::size_t at = 0; at < raw.size(); at += width)
      pieces.push_back(raw.substr(at, width));
    return pieces;
  };
  for (const auto& item : cases) {
    for (int mode = 0; mode < 4; ++mode) {
      FakeBackend backend;
      const bool stream = mode != 0;
      if (mode == 0)
        backend.pieces = {item.raw};
      else if (mode == 1)
        backend.pieces = split(item.raw, 1);
      else if (mode == 2)
        backend.pieces = split(item.raw, 7);
      else
        backend.pieces = {item.raw};
      auto body = superroc::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
      body["tools"] = superroc::json::parse(tools);
      if (item.thinking)
        body["chat_template_kwargs"]["enable_thinking"] = true;
      body["stream"] = stream;
      const auto response =
          superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "the request is accepted");
      std::string reasoning;
      std::string content;
      std::string finish;
      std::vector<superroc::json::Value> calls;
      if (!stream) {
        const auto output = superroc::json::parse(response.body);
        const auto* choices = output.find("choices");
        Expect(choices && !choices->empty(), "the reply has choices");
        if (!choices || choices->empty())
          continue;
        const auto& choice = choices->items()[0];
        finish = choice.member_str("finish_reason");
        const auto* message = choice.find("message");
        Expect(message, "the reply has a message");
        if (!message)
          continue;
        reasoning = message->member_str("reasoning_content");
        content = message->member_str("content");
        if (const auto* found = message->find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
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
          const auto event = superroc::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto& choice = choices->items()[0];
          if (!choice.member_str("finish_reason").empty())
            finish = choice.member_str("finish_reason");
          const auto* delta = choice.find("delta");
          if (!delta)
            continue;
          reasoning += delta->member_str("reasoning_content");
          content += delta->member_str("content");
          if (const auto* found = delta->find("tool_calls"))
            AppendToolDeltas(calls, *found, true);
        }
      }
      const std::string where =
          " mode " + std::to_string(mode) + " raw [" + item.raw + "]";
      if (item.name.empty()) {
        Expect(finish == "stop" && calls.empty(),
               "no call, reply stops" + where);
        Expect(
            reasoning == item.reasoning,
            "thought stands as written:" + where + " gave [" + reasoning + "]");
        Expect(content == item.content,
               "plain text stays:" + where + " gave [" + content +
                   "] expected [" + item.content + "]");
      } else {
        Expect(finish == "tool_calls" && calls.size() == 1 && content.empty(),
               "a bare block at the start is a call:" + where + " finish [" +
                   finish + "] calls " + std::to_string(calls.size()) +
                   " content [" + content + "]");
        if (calls.size() == 1) {
          const auto* function = calls[0].find("function");
          Expect(function, "the call has a function");
          if (!function)
            continue;
          Expect(function->member_str("name") == item.name,
                 "bare call name:" + where + " gave [" +
                     function->member_str("name") + "]");
          Expect(function->member_str("arguments") == item.arguments,
                 "bare call arguments:" + where + " gave [" +
                     function->member_str("arguments") + "] expected [" +
                     item.arguments + "]");
        }
        Expect(
            reasoning == item.reasoning,
            "thought stands as written:" + where + " gave [" + reasoning + "]");
      }
    }
  }
}

void TestUnknownToolNamesKeptWithAuto() {
  const std::string tools =
      R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])";
  const auto body_for = [&](const char* choice, bool stream) {
    auto body = superroc::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"hi"}]})");
    body["tools"] = superroc::json::parse(tools);
    body["tool_choice"] = choice;
    body["stream"] = stream;
    return body.dump();
  };
  struct Case {
    const char* name;
    std::string call;
    bool muse;
    bool lfm2;
    bool inkling;
    bool gemma4;
    bool nemochonk;
  };
  std::vector<Case> cases = {
      {"qwen-native",
       "<tool_call>\n<function=lookup>\n<parameter=city>\nOslo\n</"
       "parameter>\n</function>\n</tool_call>",
       false, false, false, false, false},
      {"qwen-json",
       "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"Oslo\"}}</"
       "tool_call>",
       false, false, false, false, false},
      {"lfm2", "<|tool_call_start|>[lookup(city='Oslo')]<|tool_call_end|>",
       false, true, false, false, false},
      {"inkling",
       "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":"
       "\"lookup\",\"args\":{\"city\":\"Oslo\"}}<|end_message|>",
       false, false, true, false, false},
      {"gemma4", "<|tool_call>call:lookup{city:<|\"|>Oslo<|\"|>}<tool_call|>",
       false, false, false, true, false},
      {"nemochonk", "[TOOL_CALLS]lookup[ARGS]{\"city\":\"Oslo\"}", false, false,
       false, false, true},
      {"muse",
       "<|start|>assistant "
       "to=lookup<|message|><atem:function_calls>\n<atem:invoke "
       "name=\"lookup\">\n<atem:parameter "
       "name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</"
       "atem:function_calls><|eot|>",
       true, false, false, false, false},
  };
  for (const auto& item : cases) {
    for (bool stream : {false, true}) {
      FakeBackend backend;
      backend.muse = item.muse;
      backend.native_tools = item.muse || item.gemma4;
      backend.lfm2 = item.lfm2;
      backend.inkling = item.inkling;
      backend.gemma4_channels = item.gemma4;
      backend.nemochonk = item.nemochonk;
      if (item.gemma4 || item.nemochonk)
        backend.initial_output_state_override =
            FakeBackend::InitialOutputState::kContent;
      backend.pieces = {item.call};
      auto response = superroc::server::HandleOpenAiChat(
          Request(body_for("auto", stream)), backend);
      Expect(response.status == 200, std::string("unknown kept ") + item.name);
      std::string finish;
      std::string content;
      std::vector<superroc::json::Value> calls;
      if (!stream) {
        const auto output = superroc::json::parse(response.body);
        const auto& choice = output.find("choices")->items()[0];
        finish = choice.member_str("finish_reason");
        const auto& message = *choice.find("message");
        content = message.member_str("content");
        if (const auto* found = message.find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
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
          const auto event = superroc::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto& choice = choices->items()[0];
          if (!choice.member_str("finish_reason").empty())
            finish = choice.member_str("finish_reason");
          const auto* delta = choice.find("delta");
          if (!delta)
            continue;
          content += delta->member_str("content");
          if (const auto* found = delta->find("tool_calls"))
            AppendToolDeltas(calls, *found, true);
        }
      }
      Expect(finish == "tool_calls" && calls.size() == 1 && content.empty(),
             std::string("unknown is a call ") + item.name +
                 (stream ? ", streamed" : ", plain") + ": finish " + finish +
                 ", " + std::to_string(calls.size()) + " calls, content [" +
                 content + "]");
      if (calls.size() == 1) {
        const auto& function = *calls[0].find("function");
        Expect(function.member_str("name") == "lookup",
               std::string("unknown name kept ") + item.name);
        Expect(superroc::json::parse(function.member_str("arguments"))
                       .member_str("city") == "Oslo",
               std::string("unknown args kept ") + item.name);
      }
    }
  }
  {
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"Oslo\"}}</"
        "tool_call>"};
    auto response = superroc::server::HandleOpenAiChat(
        Request(body_for("required", false)), backend);
    Expect(
        response.status == 502 &&
            response.body.find("tool_choice_unsatisfied") != std::string::npos,
        "required drops unknown");
  }
  {
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"bad<name\",\"arguments\":{\"city\":\"Oslo\"}}</"
        "tool_call>"};
    auto response = superroc::server::HandleOpenAiChat(
        Request(body_for("auto", false)), backend);
    const auto output = superroc::json::parse(response.body);
    Expect(output.find("choices")->items()[0].find("message")->find(
               "tool_calls") == nullptr,
           "invalid names are no call");
  }
  {
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"Oslo\"}}</"
        "tool_call>"};
    auto plain = superroc::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"hi"}]})");
    auto response =
        superroc::server::HandleOpenAiChat(Request(plain.dump()), backend);
    const auto output = superroc::json::parse(response.body);
    const auto& choice = output.find("choices")->items()[0];
    Expect(choice.find("message")->find("tool_calls") == nullptr,
           "no tools keeps markup as text");
  }
  {
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"Oslo\"}}</"
        "tool_call>"};
    auto response = superroc::server::HandleOpenAiChat(
        Request(body_for("none", false)), backend);
    const auto output = superroc::json::parse(response.body);
    Expect(output.find("choices")->items()[0].find("message")->find(
               "tool_calls") == nullptr,
           "none keeps no calls test");
  }
  // An offered tool may have any printable name.
  for (const char* choice : {"auto", "required"}) {
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"t+1@b\",\"arguments\":{\"city\":\"Oslo\"}}</"
        "tool_call>"};
    auto body = superroc::json::parse(body_for(choice, false));
    body["tools"] = superroc::json::parse(
        R"([{"type":"function","function":{"name":"t+1@b","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])");
    auto response =
        superroc::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "an offered name with signs is accepted");
    const auto output = superroc::json::parse(response.body);
    const auto* calls =
        output.find("choices")->items()[0].find("message")->find("tool_calls");
    Expect(
        calls != nullptr && calls->items().size() == 1 &&
            calls->items()[0].find("function")->member_str("name") == "t+1@b",
        std::string("an offered name with signs is called, ") + choice);
  }
}

// The time of a long tool list follows its length, not the names in it.
void TestTimeOfLongToolLists() {
  constexpr std::size_t kNames = 10000;
  std::vector<std::string> plain;
  std::unordered_set<std::string> table;
  for (std::size_t i = 0; i < kNames; ++i) {
    plain.push_back(std::to_string(10000000 + i));
    table.insert(plain.back());
  }
  std::vector<std::string> unfavourable;
  for (std::uint64_t number = 0; unfavourable.size() < kNames; ++number) {
    std::string name(8, 'A');
    for (std::size_t i = 0; i < name.size(); ++i)
      name[i] = static_cast<char>('A' + (number >> (4 * i)) % 16);
    if (std::hash<std::string>{}(name) % table.bucket_count() == 0)
      unfavourable.push_back(std::move(name));
  }
  const auto milliseconds = [](const std::vector<std::string>& names) {
    std::string body = R"({"tools":[)";
    for (const std::string& name : names)
      body += (body.ends_with('[') ? R"({"type":"function","name":")"
                                   : R"(,{"type":"function","name":")") +
              name + "\"}";
    const auto parsed = superroc::json::parse(body + "]}");
    superroc::server::ChatRequest request;
    const auto start = std::chrono::steady_clock::now();
    const auto refused =
        superroc::server::ParseOpenAiResponseControls(parsed, &request);
    const std::chrono::duration<double, std::milli> spent =
        std::chrono::steady_clock::now() - start;
    Expect(!refused && request.tools.size() == names.size(),
           "A long tool list is accepted");
    return spent.count();
  };
  const double usual = milliseconds(plain);
  const double chosen = milliseconds(unfavourable);
  if (chosen > 10 * usual + 100)
    std::cerr << kNames << " tools took " << chosen << " ms, others " << usual
              << " ms\n";
  Expect(chosen <= 10 * usual + 100,
         "The names in a tool list do not decide its time");
}

int main() {
  TestQwenQuotedCallsStayInsideValues();
  TestTimeOfLongToolLists();
  TestGemma4StructuredReplyKeepsItsChannels();
  TestGemma4ContinuedReplyKeepsItsFirstSpace();
  TestOwnCallsStreamWhileWritten();
  TestUnknownToolNamesKeptWithAuto();
  TestToolCallRenderParseRoundTrip();
  TestLing3NativeToolCallsParseWithoutGrammar();
  TestInklingBlockStreamServing();
  TestGlmCallRenamesTheOneUnknownKeyToTheMissingRequiredField();
  TestFlintStreamsStringArguments();
  TestHy4StreamsStringArguments();
  TestFlintCallMarkersInsideStringArguments();
  TestToolTagBoundaries();
  TestStreamingQuotedAndMalformedTools();
  TestIncrementalToolArguments();
  TestHistoricalTypedArgumentsUseTojson();
  TestNullableAssistantToolHistory();
  TestStreamingPromptProgress();
  TestResponsesPromptProgress();
  TestToolMarkersInsideConstrainedReasoning();
  TestNativeToolImplicitReasoningEnd();
  TestToolMarkersWhenToolsDisabled();
  TestBracketDenseContent();
  TestStopSequencesAndDefaultFields();
  TestStructuredResponseFormat();
  TestStructuredToolTruncation();
  TestStrictToolSchema();
  TestExplicitStopOutputFraming();
  TestStopInsideToolArguments();
  TestResponsesOutput();
  TestNativeToolTransports();
  TestParallelCallSeparatorIsNotContent();
  TestNemochonkStreamedReasoningSplit();
  TestJsonToolStringOwnership();
  TestNativeToolDialectSelection();
  TestNativeToolTextOutsideEnvelopes();
  TestNativeReferencedArgumentTypes();
  TestSelfReferencingToolSchemaIsBounded();
  TestWildcardToolTypes();
  TestNativeUnionToolTypes();
  TestNativeArgumentTypingMatrix();
  TestToolMetadataAndFraming();
  TestThinkingTokensInUsage();
  TestResponsesLiveAndCancellation();
  TestCancelledBufferedReplyIsAnError();
  TestCachePromptOption();
  TestToolCycleGuard();
  TestToolChoiceEnforcement();
  TestToolRepeatGuard();
  TestStreamingIsLive();
  TestStreamIntervalKeepsTheReply();
  TestStreamBatchStaysSmall();
  TestChatLogprobsValidation();
  TestChatLogprobsNonStreamingShape();
  TestChatLogprobsStreamingShape();
  TestChatStreamingLogprobsHeldMarkerSuffix();
  TestChatStreamingLogprobsFollowHeldWhiteSpace();
  TestChatSupportListIsAccepted();
  TestLessThanProseStreamsBeforeCompletion();
  TestStreamingWithoutUsage();
  TestUtf8Output();
  TestCachedPrefillMetrics();
  TestResponseTimingsAreLlamaCompatible();
  TestBackendSamplingDefaults();
  TestModelSamplingDefaults();
  TestCompleteToolDefinitionsReachTemplate();
  TestFlatToolFieldsReachTemplate();
  TestAllSamplingControlsReachBackend();
  TestUnsupportedSamplingControlsAreRejected();
  TestTextFiles();
  TestLogitBias();
  TestNeutralSamplerFieldsAreAccepted();
  TestSamplingRanges();
  TestAssistantReasoningContentReachesBackend();
  TestPiReasoningControlsAndOutputFraming();
  TestPiNativeDeepSeekThinkingObject();
  TestStreamingPromptOpenedReasoning();
  TestInitialOutputPhases();
  TestReasoningAnswerSeparator();
  TestOffWinsOverAnEffort();
  TestToolCallsAreStructured();
  TestPromptNumbersKeepTheirRendering();
  TestToolArgumentNumbersKeepTheirSpelling();
  TestToolParameterCompatibility();
  TestInvalidToolsFailBeforeGeneration();
  TestManyFunctionToolsAreAccepted();
  TestResponsesToolStrictness();
  TestResponsesClientCompatTolerances();
  TestMidConversationSystemMessagesKeepOrder();
  TestToolNameCharacters();
  TestMalformedHistoricalFunctions();
  TestToolClosingFraming();
  TestUnconstrainedQuoteFallbackChecksSchema();
  TestUnfinishedInlineReasoningFallback();
  TestProseAboutTheDialectIsNotACall();
  TestQwenToolBoundariesAndSchema();
  TestDeepSeekToolCallsAreStructured();
  TestDeepSeekRepeatedToolParameters();
  TestDeepSeekSchemaCheckedArguments();
  TestFlintStructuredToolCalls();
  TestLfm2RequiredCallNeverLeaksAsContent();
  TestMuseToolRecipientMatchesBothTransports();
  TestMuseDoubledToolNameIsReadOnce();
  TestMuseCallWithAMissingPieceIsRead();
  TestGemma4OrdinaryQuotes();
  TestGemma4StrayDelimiterAndBareValue();
  TestGemma4ChannelOpenerAndCloser();
  TestGemma4ToolCallEnvelopeUnwrap();
  TestMuseAtemNamesAreDecoded();
  TestMuseCallsAreSentWhileTheyAreWritten();
  TestMuseSpacedSelfRecipientIsNotATool();
  TestFlintArgValueKeepsDataNewlines();
  TestMiniCpm5StructuredToolCalls();
  TestNorthStructuredToolCalls();
  TestNorthReplyEquality();
  TestStreamingStopsAtRejectedParameter();
  TestWrongModelIsRejected();
  TestARequestWithoutAModelNameMeansTheLoadedOne();
  TestAnyModelNameAcceptedWhenAllowed();
  TestClientIdentityReachesBackend();
  TestStreamingOverloadIsRejectedBeforeHeaders();
  TestImagePartsRetainOrderAndIdentity();
  TestImageDetailAcceptsStandardValues();
  TestQuotedThoughtEnd();
  TestShownCallInThought();
  TestTextOnlyBackendRefusesImagesBeforeReading();
  TestImageCountAndByteBudget();
  TestToolImagesRetainOrderAndIdentity();
  TestQwenStrayThinkEnd();
  TestQwenBareFunctionCall();
  std::cout << "All OpenAI chat protocol tests passed\n";
  return 0;
}
