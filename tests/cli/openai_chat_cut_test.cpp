// Property test for the reply parsers: a generation may be cut at any byte
// (token limit, stop sequence) and a stream may split it at any position.
// For every model family's recorded generation this checks, at every cut:
//   1. the streamed deltas joined equal the buffered parse of the same bytes;
//   2. content never carries framing: it is a prefix of what the complete
//      generation parses to. Reasoning is such a prefix too, except that a cut
//      inside the tag that would end it leaves that tag's first bytes at the
//      end of the reasoning text (kept as written; openai_chat_test pins it);
//   3. no call is exposed that the complete generation does not contain, and
//      a buffered reply never holds a call with cut-off arguments;
//   4. a buffered /v1/responses reply is the same with and without log
//      probabilities, which make the server read the reply piece by piece.
// Run with --report to list every violation instead of stopping at the first,
// and with --full to try every two-piece split of every cut (quadratic).
// --dump-stop, --dump-stop-sequence and --dump-length print every reply for
// that way of ending, to compare two builds.

#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/openai_chat.hpp"
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"

namespace {

using Backend = superroc::server::TextGenerationBackend;
using ToolFormat = superroc::sampling::JsonConstraint::ToolFormat;

/// Carries the tool format of the served family, as a scheduler request does.
class FormatRequest final : public Backend::GenerationRequest {
public:
  using Format = superroc::sampling::JsonConstraint::ToolFormat;
  FormatRequest(std::shared_ptr<GenerationRequest> inner,
                std::optional<Format> format)
      : inner_(std::move(inner)), format_(format) {}
  Backend::Result Wait(const Backend::TokenCallback& on_token,
                       const Backend::ProgressCallback& on_progress,
                       const Backend::StartCallback& on_start) override {
    return inner_->Wait(on_token, on_progress, on_start);
  }
  void Cancel() noexcept override { inner_->Cancel(); }
  std::optional<Format> ToolFormat() const override { return format_; }

private:
  std::shared_ptr<GenerationRequest> inner_;
  std::optional<Format> format_;
};

/// Replays fixed pieces and ends the way the test asks.
class FakeBackend final : public Backend {
public:
  [[nodiscard]] std::string model_id() const override { return "test-model"; }
  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] InitialOutputState initial_output_state(
      const superroc::server::ChatRequest&) const override {
    return initial;
  }
  Result complete(std::string_view, std::size_t,
                  const superroc::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&,
                  bool) override {
    return {};
  }
  Result chat(const superroc::server::ChatRequest&, std::size_t,
              const superroc::sampling::SamplingConfig&,
              const CancellationCheck&,
              const TokenCallback& on_token) override {
    Result result;
    result.prompt_tokens = 1;
    for (const std::string& piece : pieces) {
      if (on_token && !on_token(piece)) {
        result.cancelled = true;
        result.finish_reason = FinishReason::kCancelled;
        return result;
      }
      result.text += piece;
      result.tokens.push_back(
          static_cast<superroc::tokenization::TokenId>(result.tokens.size()));
    }
    result.completion_tokens = result.tokens.size();
    result.finish_reason = finish;
    return result;
  }
  std::shared_ptr<GenerationRequest> start_chat(
      const superroc::server::ChatRequest& request, std::size_t max_tokens,
      const superroc::sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, bool stream_output) override {
    asked = request;
    return std::make_shared<FormatRequest>(
        Backend::start_chat(request, max_tokens, sampling, is_cancelled,
                            stream_output),
        tool_format);
  }
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  [[nodiscard]] bool muse_channel_parse() const override { return channels; }
  [[nodiscard]] bool lfm2_pythonic_tools() const override { return pythonic; }
  [[nodiscard]] bool inkling_block_parse() const override { return blocks; }
  [[nodiscard]] bool unconstrained_native_tools() const override {
    return native_tools;
  }

  std::vector<std::string> pieces;
  superroc::server::ChatRequest asked;
  FinishReason finish{FinishReason::kStop};
  InitialOutputState initial{InitialOutputState::kContent};
  std::optional<superroc::sampling::JsonConstraint::ToolFormat> tool_format;
  bool channels{false};
  bool pythonic{false};
  bool blocks{false};
  bool native_tools{false};
};

/// One served family: how the backend is set up, what the client asks for and
/// a complete generation recorded from that family's tests.
struct Family {
  std::string name;
  Backend::InitialOutputState initial;
  std::optional<ToolFormat> format;
  bool channels;
  bool pythonic;
  bool blocks;
  bool native_tools;
  bool tools;
  std::string raw;
};

struct Call {
  std::string name;
  std::string arguments;
  auto operator<=>(const Call&) const = default;
};

struct Reply {
  int status{0};
  bool error{false};
  std::string error_text;
  std::string finish;
  std::string content;
  std::string reasoning;
  std::vector<Call> calls;
};

std::string Body(const Family& family, bool stream) {
  auto request = superroc::json::parse(R"({
      "model":"test-model",
      "messages":[{"role":"user","content":"Weather in Rome, and a search?"}]
    })");
  if (family.tools) {
    request["tools"] = superroc::json::parse(R"([
        {"type":"function","function":{"name":"get_weather",
          "description":"Current weather for a city",
          "parameters":{"type":"object","properties":{
            "city":{"type":"string"},"days":{"type":"integer"}},
            "required":["city"]}}},
        {"type":"function","function":{"name":"search_web",
          "description":"Search the web",
          "parameters":{"type":"object","properties":{
            "query":{"type":"string"}},
            "required":["query"]}}}])");
    request["tool_choice"] = "auto";
  }
  request["stream"] = stream;
  return request.dump();
}

superroc::server::HttpRequest Request(std::string body) {
  return {.method = "POST",
          .path = "/v1/chat/completions",
          .query = {},
          .body = std::move(body),
          .headers = {},
          .is_cancelled = {}};
}

Reply Buffered(const superroc::server::HttpResponse& response) {
  Reply reply;
  reply.status = response.status;
  if (response.status != 200) {
    reply.error = true;
    reply.error_text = response.body;
    return reply;
  }
  superroc::json::Value output;
  try {
    output = superroc::json::parse(response.body);
  } catch (const std::exception&) {
  }
  const auto* choices = output.find("choices");
  const auto* choice =
      choices && !choices->empty() ? &choices->items()[0] : nullptr;
  const auto* message = choice ? choice->find("message") : nullptr;
  if (!message) {
    reply.error = true;
    reply.error_text = "no message: " + response.body;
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

Reply Streamed(superroc::server::HttpResponse& response) {
  Reply reply;
  reply.status = response.status;
  if (response.status != 200 || !response.streaming_body) {
    reply.error = true;
    reply.error_text = response.body;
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
    const auto event = superroc::json::parse(payload);
    if (const auto* error = event.find("error")) {
      reply.error = true;
      reply.error_text = error->member_str("message");
      continue;
    }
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

void Serve(const Family& family, std::vector<std::string> pieces,
           Backend::FinishReason finish, FakeBackend* backend) {
  backend->initial = family.initial;
  backend->tool_format = family.format;
  backend->channels = family.channels;
  backend->pythonic = family.pythonic;
  backend->blocks = family.blocks;
  backend->native_tools = family.native_tools;
  backend->pieces = std::move(pieces);
  backend->finish = finish;
}

/// A buffered /v1/responses reply to the request of Body().
Reply RunResponses(const Family& family, const std::vector<std::string>& pieces,
                   Backend::FinishReason finish, bool logprobs) {
  FakeBackend backend;
  Serve(family, pieces, finish, &backend);
  (void)superroc::server::HandleOpenAiChat(Request(Body(family, false)),
                                           backend);
  superroc::sampling::SamplingConfig sampling;
  sampling.logprobs = logprobs;
  Reply reply;
  const auto asked = backend.asked;
  superroc::server::HttpResponse response;
  try {
    response = superroc::server::CreateOpenAiResponse(
        Request("{}"), backend, asked, 1024, sampling, false);
  } catch (const std::exception& error) {
    // The HTTP server answers it with status 500.
    response = {.status = 500, .body = error.what()};
  }
  reply.status = response.status;
  if (response.status != 200) {
    reply.error = true;
    reply.error_text = response.body;
    return reply;
  }
  const auto output = superroc::json::parse(response.body);
  reply.finish = output.member_str("status");
  for (const auto& item : output.find("output")->items()) {
    const auto type = item.member_str("type");
    if (type == "function_call") {
      reply.calls.push_back(
          {item.member_str("name"), item.member_str("arguments")});
      continue;
    }
    const bool reasoning = type == "reasoning";
    for (const auto& part :
         item.find(reasoning ? "summary" : "content")->items())
      (reasoning ? reply.reasoning : reply.content) += part.member_str("text");
  }
  return reply;
}

Reply RunTo(const Family& family, std::vector<std::string> pieces, bool stream,
            Backend::FinishReason finish) {
  FakeBackend backend;
  Serve(family, std::move(pieces), finish, &backend);
  auto response = superroc::server::HandleOpenAiChat(
      Request(Body(family, stream)), backend);
  return stream ? Streamed(response) : Buffered(response);
}

Reply Run(const Family& family, std::vector<std::string> pieces, bool stream,
          bool cut) {
  return RunTo(
      family, std::move(pieces), stream,
      cut ? Backend::FinishReason::kLength : Backend::FinishReason::kStop);
}

std::string_view LeftTrim(std::string_view value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  return first == std::string_view::npos ? std::string_view{}
                                         : value.substr(first);
}

std::string_view Trim(std::string_view value) {
  value = LeftTrim(value);
  const auto last = value.find_last_not_of(" \t\r\n");
  return last == std::string_view::npos ? std::string_view{}
                                        : value.substr(0, last + 1);
}

/// A cut reply's text is the start of the complete reply's text. Whitespace
/// at either end does not count: the transports trim it differently.
bool IsPrefix(std::string_view cut, std::string_view whole) {
  return LeftTrim(whole).starts_with(Trim(cut));
}

bool SameJson(const std::string& a, const std::string& b) {
  if (a == b)
    return true;
  try {
    return superroc::json::parse(a).dump() == superroc::json::parse(b).dump();
  } catch (...) {
    return false;
  }
}

struct Report {
  bool list{false};
  std::map<std::string, std::size_t> counts;
  std::map<std::string, std::string> first;
  std::size_t runs{0};

  void Fail(const Family& family, std::string_view rule, std::size_t cut,
            std::string_view split, const std::string& detail) {
    const std::string key = family.name + " | " + std::string(rule);
    if (++counts[key] == 1) {
      first[key] = "cut=" + std::to_string(cut) +
                   " split=" + std::string(split) + " raw=[" +
                   family.raw.substr(0, cut) + "] " + detail;
      if (!list) {
        std::cerr << "Assertion failed: " << key << " " << first[key] << "\n";
        std::exit(1);
      }
    }
  }
};

// The text without a tag the cut left unfinished at its very end: "<",
// "</thi", "<|en".
std::string_view WithoutCutTag(std::string_view text) {
  const auto open = text.rfind('<');
  if (open == std::string_view::npos ||
      text.find('>', open) != std::string_view::npos || text.size() - open > 32)
    return text;
  return text.substr(0, open);
}

void CheckReply(const Family& family, const Reply& whole, const Reply& reply,
                bool stream, std::size_t cut, std::string_view split,
                Report& report) {
  const char* side = stream ? "stream" : "buffered";
  if (reply.error) {
    report.Fail(family, std::string(side) + " reply is an error", cut, split,
                reply.error_text);
    return;
  }
  const std::string_view finish = cut < family.raw.size() ? "length"
                                  : whole.calls.empty()   ? "stop"
                                                          : "tool_calls";
  if (reply.finish != finish)
    report.Fail(family, std::string(side) + " finish_reason is wrong", cut,
                split,
                "finish=" + reply.finish + " want=" + std::string(finish));
  if (!IsPrefix(reply.content, whole.content))
    report.Fail(family,
                std::string(side) +
                    " content is not a prefix of the "
                    "complete content (framing leak)",
                cut, split, "content=[" + reply.content + "]");
  if (!IsPrefix(WithoutCutTag(reply.reasoning), whole.reasoning))
    report.Fail(family,
                std::string(side) +
                    " reasoning is not a prefix of the complete "
                    "reasoning (framing leak)",
                cut, split, "reasoning=[" + reply.reasoning + "]");
  for (std::size_t i = 0; i < reply.calls.size(); ++i) {
    const auto& call = reply.calls[i];
    if (i >= whole.calls.size() || call.name != whole.calls[i].name) {
      report.Fail(family,
                  std::string(side) +
                      " exposes a call the complete "
                      "generation does not contain",
                  cut, split, "call=" + call.name + " " + call.arguments);
      continue;
    }
    if (SameJson(call.arguments, whole.calls[i].arguments))
      continue;
    // A stream publishes argument text before the call closes, so a cut can
    // leave the last call unfinished. That is allowed only as a prefix of
    // the real arguments, only for the last call, and only when the reply
    // says it was cut.
    const bool unfinished_tail =
        stream && i + 1 == reply.calls.size() && reply.finish == "length" &&
        whole.calls[i].arguments.starts_with(call.arguments);
    if (!unfinished_tail)
      report.Fail(family,
                  std::string(side) +
                      " call arguments differ from "
                      "the complete call",
                  cut, split,
                  "call=" + call.name + " args=[" + call.arguments +
                      "] finish=" + reply.finish);
  }
}

void CheckAgreement(const Family& family, const Reply& buffered,
                    const Reply& streamed, std::size_t cut,
                    std::string_view split, Report& report) {
  if (buffered.error || streamed.error)
    return;
  if (Trim(buffered.content) != Trim(streamed.content))
    report.Fail(family, "stream and buffered content differ", cut, split,
                "buffered=[" + buffered.content + "] stream=[" +
                    streamed.content + "]");
  if (buffered.reasoning != streamed.reasoning)
    report.Fail(family, "stream and buffered reasoning differ", cut, split,
                "buffered=[" + buffered.reasoning + "] stream=[" +
                    streamed.reasoning + "]");
  if (buffered.finish != streamed.finish)
    report.Fail(family, "stream and buffered finish_reason differ", cut, split,
                "buffered=" + buffered.finish + " stream=" + streamed.finish);
  // Every call the buffered reply holds is complete; the stream must hold
  // the same ones first. Its one unfinished tail call is judged above.
  for (std::size_t i = 0; i < buffered.calls.size(); ++i)
    if (i >= streamed.calls.size() ||
        streamed.calls[i].name != buffered.calls[i].name ||
        !SameJson(streamed.calls[i].arguments, buffered.calls[i].arguments)) {
      report.Fail(family, "stream lacks a call the buffered reply has", cut,
                  split, "call=" + buffered.calls[i].name);
      break;
    }
  if (streamed.calls.size() > buffered.calls.size() + 1)
    report.Fail(family,
                "stream has more than one call beyond the buffered "
                "reply",
                cut, split, "");
}

std::vector<std::string> Bytes(std::string_view text) {
  std::vector<std::string> pieces;
  for (const char byte : text)
    pieces.emplace_back(1, byte);
  return pieces;
}

void CheckFamily(const Family& family, bool full, Report& report) {
  const Reply whole = Run(family, {family.raw}, false, false);
  ++report.runs;
  if (whole.error) {
    report.Fail(family, "the complete generation does not parse", 0, "none",
                whole.error_text);
    return;
  }
  for (std::size_t cut = 0; cut <= family.raw.size(); ++cut) {
    const bool is_cut = cut < family.raw.size();
    const std::string text = family.raw.substr(0, cut);
    const Reply buffered = Run(family, {text}, false, is_cut);
    ++report.runs;
    CheckReply(family, whole, buffered, false, cut, "none", report);
    const auto stream_case = [&](std::vector<std::string> pieces,
                                 std::string_view split) {
      const Reply streamed = Run(family, std::move(pieces), true, is_cut);
      ++report.runs;
      CheckReply(family, whole, streamed, true, cut, split, report);
      CheckAgreement(family, buffered, streamed, cut, split, report);
    };
    stream_case({text}, "one piece");
    stream_case(Bytes(text), "every byte");
    // Two pieces: every position near the cut, where a held tail decides, and
    // every position at all for the complete generation and in the full run.
    for (std::size_t at = 1; at < cut; ++at) {
      if (!full && is_cut && cut - at > 12)
        continue;
      stream_case({text.substr(0, at), text.substr(at)},
                  "two pieces at " + std::to_string(at));
    }
  }
}

// Only the token limit makes the end of a reply cut-off framing. A reply
// that ended by itself or at a stop sequence keeps its text as generated:
// here an LFM2 reply that stops inside a call block still shows the block.
void CheckOtherEndingsKeepText(const Family& family, Report& report) {
  constexpr std::string_view kOpen = "<|tool_call_start|>";
  const auto open = family.raw.find(kOpen);
  if (!family.pythonic || open == std::string::npos)
    return;
  for (const std::size_t cut :
       {open + kOpen.size(), open + kOpen.size() + 5, family.raw.size() - 3}) {
    const std::string text = family.raw.substr(0, cut);
    for (const auto finish :
         {Backend::FinishReason::kStop, Backend::FinishReason::kStopSequence}) {
      for (const bool stream : {false, true}) {
        const Reply reply = RunTo(family, {text}, stream, finish);
        ++report.runs;
        if (reply.error || reply.content != text || !reply.calls.empty())
          report.Fail(family,
                      std::string(stream ? "stream" : "buffered") +
                          " reply that ended without the token limit lost "
                          "its unfinished call block",
                      cut, "one piece",
                      "content=[" + reply.content + "] finish=" + reply.finish);
      }
    }
  }
}

void CheckLogprobsChangeNothing(const Family& family, Report& report) {
  for (std::size_t cut = 0; cut <= family.raw.size(); ++cut) {
    const auto pieces = Bytes(family.raw.substr(0, cut));
    for (const auto finish :
         {Backend::FinishReason::kStop, Backend::FinishReason::kStopSequence,
          Backend::FinishReason::kLength}) {
      const Reply plain = RunResponses(family, pieces, finish, false);
      const Reply logged = RunResponses(family, pieces, finish, true);
      ++report.runs;
      if (plain.error || logged.error || logged.finish != plain.finish ||
          logged.content != plain.content ||
          logged.reasoning != plain.reasoning || logged.calls != plain.calls)
        report.Fail(
            family, "log probabilities change a buffered reply", cut, "bytes",
            "ending=" + std::to_string(static_cast<int>(finish)) + " without " +
                std::to_string(plain.status) + " [" + plain.content + "] " +
                std::to_string(plain.calls.size()) + " calls, with " +
                std::to_string(logged.status) + " [" + logged.content + "] " +
                std::to_string(logged.calls.size()) + " calls " +
                logged.error_text);
    }
  }
}

// --dump: every reply of every cut for one way of ending, one line each, to
// compare two builds (the replies of endings other than the token limit must
// not differ between them).
void Dump(const Family& family, Backend::FinishReason finish) {
  for (std::size_t cut = 0; cut <= family.raw.size(); ++cut) {
    const std::string text = family.raw.substr(0, cut);
    for (int mode = 0; mode < 3; ++mode) {
      const Reply reply = RunTo(
          family, mode == 2 ? Bytes(text) : std::vector<std::string>{text},
          mode != 0, finish);
      auto line = superroc::json::Value::object();
      line["family"] = family.name;
      line["cut"] = cut;
      line["mode"] = mode == 0 ? "buffered" : mode == 1 ? "stream" : "bytes";
      line["status"] = reply.status;
      line["finish"] = reply.finish;
      line["content"] = reply.content;
      line["reasoning"] = reply.reasoning;
      line["calls"] = superroc::json::Value::array();
      for (const auto& call : reply.calls) {
        auto item = superroc::json::Value::object();
        item["name"] = call.name;
        item["arguments"] = call.arguments;
        line["calls"].push_back(std::move(item));
      }
      std::cout << line.dump() << "\n";
    }
  }
}

std::vector<Family> Families() {
  using State = Backend::InitialOutputState;
  const std::string zw = "\xE2\x80\x8B";
  const std::string qwen_call =
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"
      "</tool_call>";
  const std::string atem_call =
      "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
      "<atem:parameter name=\"city\">Rome</atem:parameter>\n"
      "<atem:parameter name=\"days\">3</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>";
  return {
      // Qwen-family native calls behind the grammar, reasoning opened by the
      // prompt.
      {"qwen native, reasoning", State::kReasoning, ToolFormat::kQwen, false,
       false, false, false, true,
       "Let me check.\n</think>\n\nI will look it up.\n\n" + qwen_call},
      {"qwen native, content", State::kContent, ToolFormat::kQwen, false, false,
       false, false, true, "I will look it up.\n\n" + qwen_call},
      {"qwen native, two calls", State::kContent, ToolFormat::kQwen, false,
       false, false, false, true,
       qwen_call + "\n<tool_call>\n<function=search_web>\n<parameter=query>\n"
                   "fjords\n</parameter>\n</function>\n</tool_call>"},
      // No tools: only the reasoning split.
      {"reasoning opened by the prompt, no tools", State::kReasoning,
       std::nullopt, false, false, false, false, false,
       "Think it over.\n</think>\n\nThe answer is 4."},
      {"reasoning opened by the model, no tools", State::kAuto, std::nullopt,
       false, false, false, false, false,
       "<think>\nThink it over.\n</think>\n\nThe answer is 4."},
      // Any-dialect fallback (no grammar format reported).
      {"fallback, qwen call", State::kAuto, std::nullopt, false, false, false,
       false, true, "<think>\nPlan.\n</think>\n\nOn it.\n" + qwen_call},
      {"fallback, json call", State::kContent, ToolFormat::kJson, false, false,
       false, false, true,
       "On it.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":"
       "\"Rome\",\"days\":3}}</tool_call>"},
      // DeepSeek block.
      {"deepseek native", State::kReasoning, ToolFormat::kDeepSeek, false,
       false, false, false, true,
       "Check it.</think>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke "
       "name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" "
       "string=\"true\">Rome</｜DSML｜parameter>\n<｜DSML｜parameter "
       "name=\"days\" string=\"false\">3</｜DSML｜parameter>\n"
       "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"},
      // Flint: the name follows the opener, key and value tags.
      {"flint native", State::kAuto, ToolFormat::kFlint, false, false, false,
       false, true,
       "<think>I will look.</think><tool_call>get_weather<arg_key>city"
       "</arg_key><arg_value>Rome</arg_value><arg_key>days</arg_key>"
       "<arg_value>3</arg_value></tool_call>"},
      // Ling-3: the same tags with a zero-width space, no grammar.
      {"ling3 native", State::kContent, std::nullopt, false, false, false, true,
       true,
       "<" + zw +
           "tool_call>get_weather\n<arg_key>city</arg_key>\n"
           "<arg_value>Rome</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3"
           "</arg_value>\n</" +
           zw + "tool_call>\n<" + zw +
           "tool_call>search_web\n<arg_key>query</arg_key>\n<arg_value>"
           "fjords</arg_value>\n</" +
           zw + "tool_call>"},
      // Inkling 2 block stream.
      {"inkling blocks", State::kContent, std::nullopt, false, false, true,
       false, true,
       "<|message_model|><|content_thinking|>Let me check both."
       "<|end_message|><|message_model|><|content_text|>On it."
       "<|end_message|><|message_model|>get_weather"
       "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":"
       "{\"city\":\"Rome\",\"days\":3}}<|end_message|><|message_model|>"
       "search_web<|content_invoke_tool_json|>{\"name\":\"search_web\","
       "\"args\":{\"query\":\"fjords\"}}<|end_message|>"},
      {"inkling blocks, no tools", State::kContent, std::nullopt, false, false,
       true, false, false,
       "<|message_model|><|content_thinking|>Two plus two."
       "<|end_message|><|message_model|><|content_text|>The answer is 4."
       "<|end_message|>"},
      // LFM2 pythonic calls.
      {"lfm2 pythonic", State::kContent, std::nullopt, false, true, false,
       false, true,
       "On it.<|tool_call_start|>[get_weather(city=\"Rome\", days=3)]"
       "<|tool_call_end|>"},
      // Channel stream.
      {"channels, no tools", State::kReasoning, std::nullopt, true, false,
       false, false, false,
       "<|start|>assistant to=self<|message|>Two plus two.<|eom|>"
       "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>"},
      {"channels, calls", State::kReasoning, std::nullopt, true, false, false,
       true, true,
       " to=self<|message|>I look both up.<|eom|><|start|>assistant "
       "to=commentary<|message|>One moment.<|eom|><|start|>assistant "
       "to=get_weather<|message|>" +
           atem_call +
           "<|eom|><|start|>assistant to=search_web<|message|>"
           "<atem:function_calls>\n<atem:invoke name=\"search_web\">\n"
           "<atem:parameter name=\"query\">fjords</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls><|eot|>"},
      {"channels, thinking off", State::kContent, std::nullopt, true, false,
       false, false, false,
       "The answer is 4.<|eom|><|start|>assistant to=self<|message|>Was that "
       "right?<|eom|><|start|>assistant to=user<|message|> It is.<|eot|>"},
      {"channels, thinking off, call", State::kContent, std::nullopt, true,
       false, false, true, true,
       "<|start|>assistant to=get_weather<|message|>" + atem_call + "<|eot|>"},
  };
}

}  // namespace

int main(int argc, char** argv) {
  Report report;
  bool full = false;
  std::string only;
  std::optional<Backend::FinishReason> dump;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--report")
      report.list = true;
    else if (arg == "--full")
      full = true;
    else if (arg == "--dump-stop")
      dump = Backend::FinishReason::kStop;
    else if (arg == "--dump-stop-sequence")
      dump = Backend::FinishReason::kStopSequence;
    else if (arg == "--dump-length")
      dump = Backend::FinishReason::kLength;
    else
      only = std::string(arg);
  }
  if (dump) {
    for (const auto& family : Families())
      if (only.empty() || family.name.find(only) != std::string::npos)
        Dump(family, *dump);
    return 0;
  }
  for (const auto& family : Families()) {
    if (!only.empty() && family.name.find(only) == std::string::npos)
      continue;
    CheckFamily(family, full, report);
    CheckOtherEndingsKeepText(family, report);
    CheckLogprobsChangeNothing(family, report);
    if (report.list)
      std::cout << "family " << family.name << ": bytes=" << family.raw.size()
                << " runs so far=" << report.runs << "\n";
  }
  if (report.list) {
    for (const auto& [key, count] : report.counts)
      std::cout << count << "\t" << key << "\n\tfirst: " << report.first[key]
                << "\n";
    std::cout << "violation kinds=" << report.counts.size()
              << " runs=" << report.runs << "\n";
    return report.counts.empty() ? 0 : 1;
  }
  std::cout << "All reply cut tests passed (" << report.runs << " runs)\n";
  return 0;
}
