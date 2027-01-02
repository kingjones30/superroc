#include "src/cli/serve/openai_chat.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/chat_audio.hpp"
#include "src/cli/serve/generated_history.hpp"
#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/lfm2_tool_parse.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/logprobs_json.hpp"
#include "src/cli/serve/orchestration.hpp"
#include "src/cli/serve/quote_tracker.hpp"
#include "src/cli/serve/response_format.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/spoken_audio.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/stream_output.hpp"
#include "src/cli/serve/team.hpp"
#include "src/cli/serve/text_file_part.hpp"
#include "src/cli/serve/think_when_stuck.hpp"
#include "src/cli/serve/xs_loop.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/core/thought_quotes.hpp"
#include "src/core/utf8.hpp"
#include "src/models/deepseek_v4_flash/chat_template.hpp"
#include "src/models/deepseek_v4_flash/tool_calls.hpp"
#include "src/models/gemma4/reasoning.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/minicpm5/minicpm5_chat.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/north/north_chat.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::tokenization {
// The old Qwen scan, without quoted calls: defined beside ScanQwenToolCall in
// the Qwen chat template. A finished reply whose quoted call never closes
// reads once more with it.
QwenToolCallScan ScanQwenToolCallWithoutQuotedCalls(std::string_view text);
}  // namespace superroc::tokenization

namespace superroc::server {

namespace {
std::atomic<bool> g_accept_any_model_name{false};
std::atomic<const SubagentOptions*> g_team_options{nullptr};
}  // namespace

void SetAcceptAnyModelName(bool accept) {
  g_accept_any_model_name.store(accept, std::memory_order_relaxed);
}

bool AcceptAnyModelName() {
  return g_accept_any_model_name.load(std::memory_order_relaxed);
}

void SetTeamSubagentOptions(const SubagentOptions* options) {
  g_team_options.store(options, std::memory_order_relaxed);
}

void ClearTeamSubagentOptions(const SubagentOptions* options) {
  g_team_options.compare_exchange_strong(options, nullptr,
                                         std::memory_order_relaxed);
}

bool TeamModelEnabled() {
  const auto* options = g_team_options.load(std::memory_order_relaxed);
  return options != nullptr && options->enabled;
}

const SubagentOptions* TeamSubagentOptions() {
  return g_team_options.load(std::memory_order_relaxed);
}

namespace {

struct ParsedChatRequest {
  ChatRequest chat;
  std::string model;
  std::size_t max_tokens{0};
  sampling::SamplingConfig sampling;
  bool stream{false};
  bool include_usage{false};
  bool include_orchestration{false};
};

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::vector<tokenization::ChatMessage::ToolArgument> arguments;
  // An append-only JSON prefix; absent on complete calls.
  std::optional<std::string> partial_arguments;
};

struct ParsedGeneration {
  std::string text;
  std::string reasoning_content;
  std::vector<ParsedToolCall> tool_calls;
  bool hide_tool_markup{false};
};

// A call of an offered tool always counts. With tool_choice auto so does a
// complete call of a tool that was not offered: the client answers that it is
// unknown and the model corrects itself, while dropping the call would leave an
// empty reply. Its name must look like one, for it may be damaged markup.
bool KeepCall(const ParsedToolCall& call,
              std::span<const tokenization::ChatTool> tools,
              ChatRequest::ToolChoice choice) {
  if (tools.empty() || choice == ChatRequest::ToolChoice::kNone)
    return false;
  if (std::ranges::any_of(
          tools, [&](const auto& tool) { return tool.name == call.name; }))
    return true;
  return choice == ChatRequest::ToolChoice::kAuto && !call.name.empty() &&
         !call.partial_arguments && std::ranges::all_of(call.name, [](char c) {
           return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                  (c >= '0' && c <= '9') ||
                  std::string_view("_-.:/").find(c) != std::string_view::npos;
         });
}

// MiniCPM5's grammar opens a call with this exact prefix and closes it with
// </function>. It is not Qwen's <tool_call> and not Flint's <tool_call>NAME.
constexpr std::string_view kMiniCpm5CallOpen = "<function name=\"";
constexpr std::string_view kMiniCpm5CallClose = "</function>";

// North Mini Code writes tool calls as a JSON array inside an action
// block, thinking inside a thinking block and the answer inside a text
// block. The generation prompt opens the thinking block, so a reply
// holds the close tag, never the open one.
constexpr std::string_view kNorthCallOpen = "<|START_ACTION|>";
constexpr std::string_view kNorthCallClose = "<|END_ACTION|>";
constexpr std::string_view kNorthThinkClose = "<|END_THINKING|>";
constexpr std::string_view kNorthTextOpen = "<|START_TEXT|>";
constexpr std::string_view kNorthTextClose = "<|END_TEXT|>";
constexpr std::string_view kBracketCallOpen = "[TOOL_CALLS]";

constexpr std::array<std::string_view, 7> kToolMarkers{
    tokenization::QwenToolSyntax::kCallOpen,
    "<｜DSML｜tool_calls｜>",
    models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpen,
    "<DSML｜tool_calls｜>",
    "<DSML｜tool_calls>",
    "<tool_calls｜>",
    "<tool_calls>",
};
// ATEM hold-back is for Muse Glimmer only. Stock models keep the 7 markers
// above.

// Ling-3.0's chat template shows its tool format with a
// zero-width space inside the tags ("<​tool_call>"), and sampled output
// sometimes copies that or spells the tag with fullwidth bars, with or without
// the closing '>'
// ("<｜tool_call｜>", "<｜tool_call｜get_weather"). Rewrite "<" or "</", an
// optional zero-width space or fullwidth bar, "tool_call" (not "tool_calls"),
// an optional fullwidth bar and an optional ">" to the plain tags before
// anything (tag fix 3 adds the bare "<｜tool｜>" spelling, "tool" followed by a
// fullwidth bar, a zero-width space or ">", and a zero-width space after the
// name) parses or streams them. The streaming form holds back a tail that could
// still grow into one of those spellings.
constexpr std::string_view kZeroWidthSpace = "\xE2\x80\x8B";
constexpr std::string_view kFullwidthBar = "\xEF\xBD\x9C";
constexpr std::string_view kBareToolName = "tool";

// Every spelling NormalizeToolTags rewrites, at its longest: "<" or "</", a
// zero-width space or fullwidth bar, "tool_call" or "tool", a zero-width space
// or fullwidth bar, ">". The streaming form holds back any tail that is a
// proper prefix of one of them.
const std::vector<std::string>& LongestToolTagForms() {
  static const std::vector<std::string> forms = [] {
    std::vector<std::string> v;
    for (const std::string_view open :
         {std::string_view("<"), std::string_view("</")})
      for (const std::string_view pre : {kZeroWidthSpace, kFullwidthBar})
        for (const std::string_view name :
             {std::string_view("tool_call"), kBareToolName})
          for (const std::string_view post : {kZeroWidthSpace, kFullwidthBar})
            v.push_back(std::string(open) + std::string(pre) +
                        std::string(name) + std::string(post) + ">");
    return v;
  }();
  return forms;
}

std::string NormalizeToolTags(std::string_view s) {
  constexpr std::string_view name = "tool_call";
  std::string out;
  out.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    if (s[i] == '<') {
      std::size_t k = i + 1;
      const bool close = k < s.size() && s[k] == '/';
      if (close)
        ++k;
      bool fancy = false;
      if (s.substr(k).starts_with(kZeroWidthSpace)) {
        k += kZeroWidthSpace.size();
        fancy = true;
      } else if (s.substr(k).starts_with(kFullwidthBar)) {
        k += kFullwidthBar.size();
        fancy = true;
      }
      std::size_t e = std::string_view::npos;
      if (fancy && s.substr(k).starts_with(name) &&
          !(k + name.size() < s.size() && s[k + name.size()] == 's')) {
        e = k + name.size();
      } else if (fancy && s.substr(k).starts_with(kBareToolName)) {
        // The bare "<｜tool｜>" spelling. "tool" must be followed by a
        // fullwidth bar, a zero-width space or ">", so "tools", "tool_response"
        // and the like stay as written.
        const std::string_view rest = s.substr(k + kBareToolName.size());
        if (rest.starts_with(kFullwidthBar) ||
            rest.starts_with(kZeroWidthSpace) || rest.starts_with('>'))
          e = k + kBareToolName.size();
      }
      if (e != std::string_view::npos) {
        if (s.substr(e).starts_with(kFullwidthBar))
          e += kFullwidthBar.size();
        else if (s.substr(e).starts_with(kZeroWidthSpace))
          e += kZeroWidthSpace.size();
        if (e < s.size() && s[e] == '>')
          ++e;
        out += close ? "</tool_call>" : "<tool_call>";
        i = e;
        continue;
      }
    }
    out += s[i++];
  }
  return out;
}

class ToolTagNormalizer {
public:
  std::string Push(std::string_view piece, bool final) {
    buf_.append(piece);
    std::size_t hold = 0;
    if (!final)
      for (const std::string_view form : LongestToolTagForms())
        for (std::size_t n = std::min(buf_.size(), form.size() - 1); n > hold;
             --n)
          if (form.starts_with(
                  std::string_view(buf_).substr(buf_.size() - n))) {
            hold = n;
            break;
          }
    std::string out =
        NormalizeToolTags(std::string_view(buf_).substr(0, buf_.size() - hold));
    buf_.erase(0, buf_.size() - hold);
    return out;
  }

private:
  std::string buf_;
};

using ToolMarkerSet = std::span<const std::string_view>;

// Hy4.1 Flash writes Flint's calls inside one <tool_calls> envelope, without
// line breaks. The outer tag directly in front of a call is framing and counts
// as part of the call's opener; anywhere else it is text.
constexpr std::string_view kFlintCallsOpen = "<tool_calls>";
constexpr std::string_view kFlintCallsClose = "</tool_calls>";
constexpr std::string_view kFlintOuterCall = "<tool_calls><tool_call>";

ToolMarkerSet ToolMarkers(
    std::optional<sampling::JsonConstraint::ToolFormat> format) {
  using Format = sampling::JsonConstraint::ToolFormat;
  static constexpr std::array<std::string_view, 1> qwen{
      tokenization::QwenToolSyntax::kCallOpen};
  // The template writes "\n\n" before the call block. As in llama.cpp
  // common/parsers/deepseek.cpp (TC_SEPARATOR + FC_START), that separator is
  // framing: returning it as content would double it when history is replayed.
  static constexpr std::array<std::string_view, 2> deepseek{
      models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpenWithSeparator,
      models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpen};
  // The JSON fallback has no native counterpart in llama.cpp. Its grammar
  // leaves text before <tool_call> unconstrained, where models still write
  // their native call syntax; keep recognizing every opener there.
  if (!format || *format == Format::kJson)
    return kToolMarkers;
  // Match the canonical opener selected by JsonConstraint::WithTools. Other
  // dialects are ordinary prose under that grammar, not additional calls.
  // MiniCPM5's opener is the grammar's "<function name=\"" prefix.
  static constexpr std::array<std::string_view, 1> minicpm5{kMiniCpm5CallOpen};
  if (*format == Format::kMiniCpm5)
    return minicpm5;
  static constexpr std::array<std::string_view, 1> north{kNorthCallOpen};
  if (*format == Format::kCohere2Moe)
    return north;
  // Flint shares Qwen's opener; the name follows it with no "<function=".
  static constexpr std::array<std::string_view, 2> flint{
      kFlintOuterCall, tokenization::QwenToolSyntax::kCallOpen};
  if (*format == Format::kFlint)
    return flint;
  return *format == Format::kDeepSeek ? ToolMarkerSet(deepseek)
                                      : ToolMarkerSet(qwen);
}

// A native function header, rather than a bare marker mentioned in prose,
// permits the implicit reasoning boundary used by llama.cpp's native parsers.
ToolMarkerSet ReasoningToolMarkers(
    ToolMarkerSet markers,
    std::optional<sampling::JsonConstraint::ToolFormat> format = {}) {
  using Format = sampling::JsonConstraint::ToolFormat;
  static constexpr std::array<std::string_view, 1> qwen{
      tokenization::QwenToolSyntax::kNativeCallOpen};
  static constexpr std::array<std::string_view, 2> deepseek{
      models::deepseek_v4_flash::DeepSeekToolSyntax::
          kNativeCallOpenWithSeparator,
      models::deepseek_v4_flash::DeepSeekToolSyntax::kNativeCallOpen};
  // MiniCPM5's opener is the implicit reasoning boundary, as Flint's is:
  // a call can begin before </think> closes.
  static constexpr std::array<std::string_view, 1> minicpm5{kMiniCpm5CallOpen};
  if (format && *format == Format::kMiniCpm5)
    return minicpm5;
  // North Mini Code's action opener is the implicit reasoning boundary:
  // a call can begin before the thinking block closes.
  static constexpr std::array<std::string_view, 1> north{kNorthCallOpen};
  if (format && *format == Format::kCohere2Moe)
    return north;
  // Flint's template puts the name straight after <tool_call>, so the call
  // marker itself is the reasoning boundary (no Qwen "<function=" header).
  static constexpr std::array<std::string_view, 2> flint{
      kFlintOuterCall, tokenization::QwenToolSyntax::kCallOpen};
  if (format && *format == Format::kFlint)
    return flint;
  if (markers.size() == 1 &&
      markers.front() == tokenization::QwenToolSyntax::kCallOpen)
    return qwen;
  if (markers.size() == 2 &&
      markers.back() ==
          models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpen)
    return deepseek;
  return {};
}

// Closers eligible for removal immediately after an accepted call. Standalone
// closers and XML remain literal; the declared-tool envelope rule is separate.
constexpr std::array<std::string_view, 4> kQwenClosers{
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    // The client's envelope, whose block rules already strip it whole.
    "</invoke>",
};
constexpr std::array<std::string_view, 9> kToolClosers{
    // Qwen family.
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    // Envelope dialects the clients and harness prompts render; Qwen models
    // echo these back verbatim, so they are framing here too.
    "</invoke>",
    "</function_results>",
    "</tool_calls>",
    // Model-native dialects, which this fallback admits like any other opener.
    models::deepseek_v4_flash::DeepSeekToolSyntax::kParameterCloses[0],
    models::deepseek_v4_flash::DeepSeekToolSyntax::kInvokeCloses[0],
    models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsClose,
};
using ToolCloserSet = std::span<const std::string_view>;

ToolCloserSet ToolClosers(
    std::optional<sampling::JsonConstraint::ToolFormat> format) {
  using Format = sampling::JsonConstraint::ToolFormat;
  if (!format)
    return kToolClosers;
  // As in llama.cpp, DeepSeek content is everything outside its native call
  // block, which ends the output: there is no echo to strip, and client
  // envelope syntax the model writes stays visible text.
  if (*format == Format::kDeepSeek)
    return {};
  // MiniCPM5's only closer is </function>. Qwen's </tool_call> and
  // </parameter> tags are not part of this dialect.
  static constexpr std::array<std::string_view, 1> minicpm5{kMiniCpm5CallClose};
  if (*format == Format::kMiniCpm5)
    return minicpm5;
  // North Mini Code's only closer is the action block close.
  static constexpr std::array<std::string_view, 1> north{kNorthCallClose};
  if (*format == Format::kCohere2Moe)
    return north;
  // Flint's closers are </tool_call> and Hy4's outer </tool_calls>; the Qwen
  // parameter/function tags are not part of its dialect and stay content.
  static constexpr std::array<std::string_view, 2> flint{
      tokenization::QwenToolSyntax::kCallClose, kFlintCallsClose};
  if (*format == Format::kFlint)
    return flint;
  // Mirror ToolMarkers: stripping follows the dialect the request admitted,
  // and another dialect's closing tags are ordinary prose like its openers —
  // the client's envelope excepted, which no dialect admits and every one of
  // them parses.
  return kQwenClosers;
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

const char* StatusReason(int status) noexcept {
  switch (status) {
    case 400:
      return "Bad Request";
    case 408:
      return "Request Timeout";
    case 429:
      return "Too Many Requests";
    case 503:
      return "Service Unavailable";
    case 502:
      return "Bad Gateway";
    default:
      return "Internal Server Error";
  }
}

HttpResponse GenerationError(const TextGenerationError& exception) {
  json::Value response = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = exception.what();
  error["type"] =
      exception.http_status() == 400 ? "invalid_request_error" : "server_error";
  error["code"] = exception.stable_code();
  response["error"] = std::move(error);
  HttpResponse output{
      .status = exception.http_status(),
      .reason = StatusReason(exception.http_status()),
      .body = response.dump(),
      .headers = {},
      .streaming_body = {},
  };
  if (exception.retryable()) {
    output.headers.emplace_back("Retry-After", "1");
  }
  return output;
}

// A cancelled generation stopped early, so its text is cut short. Buffered
// replies answer with this error instead of a success that looks complete.
// `typed` adds the top-level "type":"error" of the Messages error shape.
HttpResponse CancelledError(bool typed = false) {
  json::Value response = json::Value::object();
  if (typed)
    response["type"] = "error";
  json::Value error = json::Value::object();
  error["message"] = "request cancelled";
  error["type"] = "server_error";
  error["code"] = "request_cancelled";
  response["error"] = std::move(error);
  return {.status = 499,
          .reason = "Client Closed Request",
          .body = response.dump()};
}

bool IsKnownRole(std::string_view role) {
  return role == "system" || role == "developer" || role == "user" ||
         role == "assistant" || role == "tool";
}

tokenization::ChatRole ParseRole(std::string_view role) {
  if (role == "system") {
    return tokenization::ChatRole::kSystem;
  }
  if (role == "developer") {
    return tokenization::ChatRole::kDeveloper;
  }
  if (role == "assistant") {
    return tokenization::ChatRole::kAssistant;
  }
  if (role == "tool") {
    return tokenization::ChatRole::kTool;
  }
  return tokenization::ChatRole::kUser;
}

bool ParseContent(const json::Value* content,
                  tokenization::ChatMessage* message,
                  core::ImageReadBudget& budget, std::string* error) {
  auto* output = &message->content;
  if (content == nullptr || content->is_null()) {
    return true;
  }
  if (content->is_string()) {
    *output = content->get_str();
    return true;
  }
  if (!content->is_array()) {
    *error = "message content must be a string, null, or content-part array";
    return false;
  }

  bool first_part = true;
  for (const auto& part : content->items()) {
    if (!first_part && budget.join_parts_with_newlines)
      output->push_back('\n');
    first_part = false;
    if (!part.is_object()) {
      *error = "message content parts must be objects";
      return false;
    }
    const std::string type = part.member_str("type", "text");
    if (type == "input_audio") {
      if (!ReadChatAudio(part, *message, budget, *error))
        return false;
      continue;
    }
    if (type == "image_url") {
      const auto* image = part.find("image_url");
      const auto* url =
          image != nullptr && image->is_object() ? image->find("url") : nullptr;
      if ((message->role != tokenization::ChatRole::kUser &&
           message->role != tokenization::ChatRole::kTool) ||
          url == nullptr || !url->is_string()) {
        *error = "image_url requires a user or tool message and a string URL";
        return false;
      }
      // Resolution is model-owned: "low" asks for the smaller size of a family
      // that has one, and every other standard value (and "low" for the other
      // families) means the model's one policy; clients send low/high/original
      // routinely. Other values are refused rather than silently ignored.
      const auto* detail = image->find("detail");
      if (detail != nullptr &&
          (!detail->is_string() ||
           (detail->get_str() != "auto" && detail->get_str() != "low" &&
            detail->get_str() != "high" && detail->get_str() != "original"))) {
        *error =
            "image_url.detail supports only 'auto', 'low', 'high' or "
            "'original'";
        return false;
      }
      try {
        message->images.push_back(
            {output->size(),
             std::make_shared<const std::vector<std::uint8_t>>(
                 core::ReadImageUrl(url->get_str(), budget)),
             detail != nullptr && detail->get_str() == "low"});
      } catch (const std::exception& exception) {
        *error = exception.what();
        return false;
      }
      continue;
    }
    if (type == "file") {
      const auto* file = part.find("file");
      if (message->role == tokenization::ChatRole::kAssistant ||
          file == nullptr || !file->is_object()) {
        *error =
            "a file part requires a 'file' object, not in an assistant "
            "message";
        return false;
      }
      if (auto refused = AppendTextFile(*file, output)) {
        *error = std::move(*refused);
        return false;
      }
      continue;
    }
    if (type != "text" && type != "input_text") {
      *error = "message content parts must use text, image_url or input_audio";
      return false;
    }
    const json::Value* text = part.find("text");
    if (text == nullptr || !text->is_string()) {
      *error = "text message content parts require a string 'text'";
      return false;
    }
    output->append(text->get_str());
  }
  return true;
}

// Declared names reach Qwen and DeepSeek unescaped inside "<function=NAME>"
// and "name=\"NAME\"", so the characters that frame a call
// are excluded. The dots, colons and slashes that agent harnesses give bridged
// tool names are data and are kept. Non-ASCII bytes are excluded as well: a
// name is placed in a prompt the model reads and in operator logs, where
// confusable and invisible characters buy a client nothing.
// Historical names reach the same renderers unchanged; they describe past
// output and do not declare a tool the model is allowed to call now.
constexpr std::string_view kToolNameRule =
    "function names require 1-64 printable ASCII characters other than "
    "spaces, '<', '>', '\"' and '\\'";

bool RenderableToolName(std::string_view name) {
  return !name.empty() && name.size() <= 64 &&
         std::ranges::none_of(name, [](unsigned char c) {
           return c <= 0x20 || c >= 0x7F || c == '<' || c == '>' || c == '"' ||
                  c == '\\';
         });
}

bool ParseArguments(std::string_view arguments,
                    std::vector<tokenization::ChatMessage::ToolArgument>* out,
                    std::string* error) {
  json::Value parsed;
  try {
    parsed = json::parse(arguments);
  } catch (const std::exception& exception) {
    *error =
        std::string("tool arguments are not valid JSON: ") + exception.what();
    return false;
  }
  if (!parsed.is_object()) {
    *error = "tool arguments must encode a JSON object";
    return false;
  }
  // Render typed values as the reference chat templates' tojson does (and as
  // llama.cpp's Jinja runtime does), so a replayed call matches the tokens
  // the model generated and its continuation checkpoint is reused.
  for (const auto& [name, value] : parsed.members()) {
    out->push_back({
        .name = name,
        .value = value.is_string() ? value.get_str() : value.tojson(),
        .is_string = value.is_string(),
    });
  }
  return true;
}

bool ParseHistoricalFunction(const json::Value& function,
                             tokenization::ChatMessage::ToolCall* call,
                             std::string* error) {
  const auto* name = function.find("name");
  const auto* arguments = function.find("arguments");
  if (!name || !name->is_string() || name->str().empty() || !arguments ||
      !arguments->is_string()) {
    *error =
        "historical function calls require a non-empty name and string "
        "arguments";
    return false;
  }
  // History is a record, not a declaration of a tool the model may call now.
  // Preserve names as llama.cpp common/chat.cpp does at
  // f1cee9941b0e843ea260bf8dd9a090fbd9711b6a. NUL cannot pass through the
  // DeepSeek tokenizer's C-string interface.
  if (name->str().find('\0') != std::string::npos) {
    *error = "historical function names cannot contain NUL";
    return false;
  }
  call->name = name->str();
  return ParseArguments(arguments->str(), &call->arguments, error);
}

bool ParseMessage(const json::Value& value, tokenization::ChatMessage* message,
                  core::ImageReadBudget& budget, std::string* error) {
  if (!value.is_object()) {
    *error = "each message must be an object";
    return false;
  }
  const std::string role = value.member_str("role");
  if (!IsKnownRole(role)) {
    *error = "message role must be system, developer, user, assistant, or tool";
    return false;
  }
  message->role = ParseRole(role);
  message->name = value.member_str("name");
  message->tool_call_id = value.member_str("tool_call_id");
  if (!ParseContent(value.find("content"), message, budget, error)) {
    return false;
  }
  if (const json::Value* reasoning = value.find("reasoning_content");
      reasoning != nullptr && !reasoning->is_null()) {
    if (message->role != tokenization::ChatRole::kAssistant ||
        !reasoning->is_string()) {
      *error =
          "'reasoning_content' is only valid as a string on assistant "
          "messages";
      return false;
    }
    message->thought = reasoning->get_str();
  }

  const json::Value* tool_calls = value.find("tool_calls");
  // Some clients replay assistant turns with unset optional fields as null.
  if (tool_calls == nullptr ||
      (message->role == tokenization::ChatRole::kAssistant &&
       tool_calls->is_null())) {
    return true;
  }
  if (message->role != tokenization::ChatRole::kAssistant ||
      !tool_calls->is_array()) {
    *error = "'tool_calls' must be an array or null on assistant messages";
    return false;
  }
  for (const auto& item : tool_calls->items()) {
    if (!item.is_object() ||
        item.member_str("type", "function") != "function") {
      *error = "only function tool calls are supported";
      return false;
    }
    const json::Value* function = item.find("function");
    if (function == nullptr || !function->is_object()) {
      *error = "assistant tool calls require a function object";
      return false;
    }
    tokenization::ChatMessage::ToolCall call;
    call.id = item.member_str("id");
    if (!ParseHistoricalFunction(*function, &call, error))
      return false;
    message->tool_calls.push_back(std::move(call));
  }
  return true;
}

bool ParseTools(const json::Value* tools,
                std::vector<tokenization::ChatTool>* output, std::string* error,
                bool allow_non_function = false,
                std::set<std::string>* names = nullptr) {
  if (tools == nullptr || tools->is_null()) {
    return true;
  }
  if (!tools->is_array()) {
    *error = "'tools' must be an array";
    return false;
  }
  // The outermost call owns the set of names seen so far; namespace recursion
  // shares it, so the uniqueness check stays one lookup per function. The set
  // compares the names and does not hash them: a client chooses them.
  std::set<std::string> seen;
  if (names == nullptr) {
    for (const auto& previous : *output)
      seen.insert(previous.name);
    names = &seen;
  }
  for (const auto& item : tools->items()) {
    if (!item.is_object()) {
      *error = "'tools' entries must be objects";
      return false;
    }
    if (allow_non_function && item.member_str("type") == "namespace") {
      // A Responses namespace only groups client-executed function tools for
      // organization; calls replay by the plain function name. Flatten the
      // nested functions and let the uniqueness check reject ambiguous
      // namespaces. Nested hosted tools skip like top-level hosted types.
      const auto* nested = item.find("tools");
      if (nested == nullptr || !nested->is_array()) {
        *error = "namespace tools require a tools array";
        return false;
      }
      if (!ParseTools(nested, output, error, allow_non_function, names))
        return false;
      continue;
    }
    if (item.member_str("type") != "function") {
      // The Responses API declares hosted tool types (web_search, file_search,
      // code_interpreter, mcp, ...) that only the provider can execute.
      // Skip them so the request still reaches the function tools the model can
      // call; Chat Completions declares only functions and keeps its contract.
      if (allow_non_function)
        continue;
      *error = "only function tools are supported";
      return false;
    }

    const json::Value* function = item.find("function");
    if (function != nullptr && !function->is_object()) {
      *error = "'function' must be an object";
      return false;
    }
    const json::Value* src = function != nullptr ? function : &item;
    if (const auto* strict = src->find("strict");
        strict && !strict->is_null() && !strict->is_bool()) {
      *error = "function strict must be a boolean or null";
      return false;
    }
    // OpenAI uses "parameters"; some agent clients send parametersJsonSchema.
    const json::Value* params_src = src->find("parameters");
    if (params_src == nullptr || params_src->is_null()) {
      params_src = src->find("parametersJsonSchema");
    }

    tokenization::ChatTool tool;
    tool.name = src->member_str("name");
    tool.description = src->member_str("description");
    if (!RenderableToolName(tool.name)) {
      *error = std::string(kToolNameRule);
      return false;
    }
    if (!names->insert(tool.name).second) {
      *error = "function names must be unique";
      return false;
    }
    if (params_src != nullptr && !params_src->is_null() &&
        !params_src->is_object()) {
      *error = "function tools require an object parameters schema";
      return false;
    }
    // Preserve nested definitions and their field order. For flat tools, move
    // the complete function body (including strict) under "function".
    json::Value function_obj = json::Value::object();
    for (const auto& [key, value] : src->members()) {
      if (key == "parametersJsonSchema" ||
          (function == nullptr && key == "type")) {
        continue;
      }
      function_obj.append_member(key, value);
    }
    function_obj["parameters"] =
        params_src != nullptr && params_src->is_object()
            ? *params_src
            : json::Value::object();
    if (const auto* strict = function_obj.find("strict");
        strict && strict->as_bool()) {
      // Omitting parameters defines a function with no arguments.
      if (!params_src || params_src->is_null())
        function_obj["parameters"] = json::parse(
            R"({"type":"object","properties":{},"required":[],"additionalProperties":false})");
      try {
        sampling::JsonConstraint::Compile(*function_obj.find("parameters"),
                                          true);
      } catch (const std::exception& exception) {
        *error = exception.what();
        return false;
      }
    }
    tool.parameters_json = function_obj.find("parameters")->dump();
    json::Value definition = function != nullptr ? item : json::Value::object();
    definition["type"] = "function";
    definition["function"] = std::move(function_obj);
    tool.definition_json = definition.dump();
    output->push_back(std::move(tool));
  }
  return true;
}

bool ParseToolChoice(const json::Value* value, ParsedChatRequest* request,
                     std::string* error) {
  if (value == nullptr || value->is_null()) {
    return true;
  }
  if (value->is_string()) {
    const std::string choice = value->get_str();
    request->chat.forced_tool_name.clear();
    if (choice == "auto") {
      request->chat.tool_choice = ChatRequest::ToolChoice::kAuto;
      return true;
    }
    if (choice == "none") {
      request->chat.tool_choice = ChatRequest::ToolChoice::kNone;
      return true;
    }
    if (choice == "required") {
      request->chat.tool_choice = ChatRequest::ToolChoice::kRequired;
      return true;
    }
  }
  if (value->is_object() && value->member_str("type") == "function") {
    const auto* function = value->find("function");
    const auto name =
        function ? function->member_str("name") : value->member_str("name");
    auto& tools = request->chat.tools;
    const auto found = std::ranges::find_if(
        tools, [&](const auto& tool) { return tool.name == name; });
    if (found != tools.end()) {
      auto tool = *found;
      tools = {std::move(tool)};
      request->chat.tool_choice = ChatRequest::ToolChoice::kRequired;
      request->chat.forced_tool_name = name;
      return true;
    }
    *error = "'tool_choice' must name a declared function";
    return false;
  }
  *error = "'tool_choice' must be auto, none, required, or a declared function";
  return false;
}

// The model goes on with the text of the last message instead of beginning a
// reply. What the prompt cannot hold open is refused, never read as a new turn.
std::optional<HttpResponse> ParseContinueFinalMessage(const json::Value& body,
                                                      ChatRequest* chat) {
  const auto refuse = [](std::string message) {
    return Error(400, "Bad Request",
                 "'continue_final_message' " + std::move(message),
                 "invalid_continue_final_message");
  };
  const auto* field = body.find("continue_final_message");
  if (field == nullptr || field->is_null())
    return std::nullopt;
  if (!field->is_bool())
    return refuse("must be a boolean");
  if (!field->as_bool())
    return std::nullopt;
  const auto& last = chat->messages.back();
  if (last.role != tokenization::ChatRole::kAssistant)
    return refuse("needs an assistant message at the end of 'messages'");
  if (!last.tool_calls.empty())
    return refuse("cannot go on with a message that has tool calls");
  if (last.content.find_first_not_of(" \t\r\n") == std::string::npos)
    return refuse("needs text in the last assistant message");
  if (chat->response_format)
    return refuse(
        "cannot be used with 'response_format': the format would hold only the "
        "new part of the message");
  if (chat->tool_choice == ChatRequest::ToolChoice::kRequired)
    return refuse("cannot be used with a required tool call");
  if (chat->team)
    return refuse("is not supported with a ':team' model");
  chat->continue_final_message = true;
  return std::nullopt;
}

std::optional<HttpResponse> ParseToolControls(const json::Value& body,
                                              ParsedChatRequest* output,
                                              bool nullable_parallel = false,
                                              bool allow_non_function = false) {
  std::string parse_error;
  if (!ParseTools(body.find("tools"), &output->chat.tools, &parse_error,
                  allow_non_function) ||
      !ParseToolChoice(body.find("tool_choice"), output, &parse_error)) {
    return Error(400, "Bad Request", std::move(parse_error), "invalid_tools");
  }
  if (output->chat.tool_choice == ChatRequest::ToolChoice::kRequired &&
      output->chat.tools.empty()) {
    return Error(400, "Bad Request",
                 "'tool_choice' cannot be required without tools",
                 "invalid_tool_choice");
  }
  if (const auto* parallel = body.find("parallel_tool_calls");
      parallel && !(nullable_parallel && parallel->is_null())) {
    if (!parallel->is_bool())
      return Error(400, "Bad Request",
                   "'parallel_tool_calls' must be a boolean", "invalid_tools");
    output->chat.parallel_tool_calls = parallel->as_bool();
  }
  if (const auto* choice = body.find("tool_choice");
      choice && choice->is_object())
    output->chat.parallel_tool_calls =
        false;  // Forced functions execute exactly once.
  output->chat.constrained_tools =
      !output->chat.tools.empty() &&
      output->chat.tool_choice != ChatRequest::ToolChoice::kNone;

  return {};
}

/// `top_logprobs`, the number of alternatives for each token. Leaves `count`
/// alone when the field is not given.
std::optional<HttpResponse> ReadTopLogprobs(
    const json::Value& body, std::optional<std::uint32_t>* count) {
  const auto* top = body.find("top_logprobs");
  if (top == nullptr || top->is_null())
    return std::nullopt;
  if (!top->is_number() || !std::isfinite(top->as_double()) ||
      std::floor(top->as_double()) != top->as_double() ||
      top->as_double() < 0.0 || top->as_double() > 20.0) {
    return Error(400, "Bad Request",
                 "'top_logprobs' must be an integer between 0 and 20",
                 "invalid_top_logprobs");
  }
  *count = static_cast<std::uint32_t>(top->as_double());
  return std::nullopt;
}

// ParseContent joins text parts. Distinct results such as ["1","23"] and
// ["12","3"] render identically. Check the original part boundaries too.
bool SameTextParts(const json::Value& first, const json::Value& next) {
  const auto* a = first.find("content");
  const auto* b = next.find("content");
  // XsRepeatedToolRounds already compared the flattened text and excluded
  // images. Missing and null assistant content both mean no text.
  if (!a || !a->is_array())
    return !b || !b->is_array();
  return b && b->is_array() &&
         std::ranges::equal(
             a->items(), b->items(), [](const auto& x, const auto& y) {
               // Rendered files can lose the BOM or a trailing newline.
               // Only compare actual text parts, never a file's extra fields.
               const auto type = x.member_str("type", "text");
               if ((type != "text" && type != "input_text") ||
                   type != y.member_str("type", "text"))
                 return false;
               const auto* left = x.find("text");
               const auto* right = y.find("text");
               return left && right && left->is_string() &&
                      right->is_string() && left->str() == right->str();
             });
}

// ParseArguments renders numbers for prompt reuse. Compare the original
// JSON too so rounding a decimal never hides a change in the requested work.
bool SameCallArguments(const json::Value& first, const json::Value& next) {
  const auto arguments = [](const json::Value& message) -> std::string_view {
    const auto* calls = message.find("tool_calls");
    if (!calls || calls->items().size() != 1)
      return {};
    const auto* function = calls->items().front().find("function");
    const auto* args = function ? function->find("arguments") : nullptr;
    return args ? std::string_view(args->str()) : std::string_view{};
  };
  const auto a = arguments(first);
  const auto b = arguments(next);
  if (a.empty() || b.empty())
    return false;
  if (a == b)
    return true;
  // Reparse only differently formatted, previously validated arguments.
  // Bound extra work even for heavily escaped or whitespace-padded inputs.
  constexpr std::size_t kMaxReparseBytes = 128 * 1024;
  if (a.size() > kMaxReparseBytes || b.size() > kMaxReparseBytes)
    return false;
  return json::parse_as_written(a).dump() == json::parse_as_written(b).dump();
}

// Compare the complete alternating suffix. Reordering adjacent tool results
// cannot affect a suffix in which every assistant makes exactly one call.
bool RepeatedToolResult(const ChatRequest& chat, const json::Value& names,
                        const json::Value& messages, std::size_t period) {
  constexpr std::size_t repeats = 3;
  constexpr std::size_t max_period = 3;
  if (period == 0 || period > max_period ||
      messages.size() != chat.messages.size() ||
      messages.size() < 2 * period * repeats)
    return false;
  const auto tail = std::span(chat.messages).last(2 * period * repeats);
  const auto wire = std::span(messages.items()).last(tail.size());
  for (std::size_t phase = 0; phase < period; ++phase) {
    const auto history = tail.first(tail.size() - 2 * phase);
    if (XsRepeatedToolRoundsAtStride(history, period) != repeats)
      return false;
    const auto& name = history[history.size() - 2].tool_calls.front().name;
    if (!std::ranges::any_of(
            names.items(),
            [&](const auto& entry) { return entry.str() == name; }) ||
        !std::ranges::any_of(
            chat.tools, [&](const auto& tool) { return tool.name == name; }))
      return false;
  }
  // Distinct linked IDs across all phases. Check original part boundaries
  // and exact numeric spellings as well as the parsed action and result.
  std::array<std::string_view, repeats * max_period> ids{};
  for (std::size_t i = 0; i < repeats * period; ++i) {
    const auto& id = tail[2 * i].tool_calls.front().id;
    if (id.empty() || std::ranges::find(ids, id) != ids.end())
      return false;
    ids[i] = id;
    const auto ref = 2 * (i % period);
    if (i >= period && (!SameTextParts(wire[ref], wire[2 * i]) ||
                        !SameTextParts(wire[ref + 1], wire[2 * i + 1]) ||
                        !SameCallArguments(wire[ref], wire[2 * i])))
      return false;
  }
  return true;
}

std::optional<HttpResponse> ApplyToolRepeatGuard(const json::Value& body,
                                                 ChatRequest& chat) {
  const auto* names = body.find("tool_repeat_guard");
  const auto* cycles = body.find("tool_cycle_guard");
  if (!names && !cycles)
    return {};
  const auto invalid = [](const json::Value* list) {
    return list && !list->is_null() &&
           (!list->is_array() ||
            std::ranges::any_of(list->items(), [](const auto& entry) {
              return !entry.is_string() || !RenderableToolName(entry.str());
            }));
  };
  if (invalid(names))
    return Error(400, "Bad Request",
                 "'tool_repeat_guard' must be an array of function names",
                 "invalid_tool_repeat_guard");
  if (invalid(cycles))
    return Error(400, "Bad Request",
                 "'tool_cycle_guard' must be an array of function names",
                 "invalid_tool_cycle_guard");
  const auto* parallel = body.find("parallel_tool_calls");
  const auto* messages = body.find("messages");
  if (chat.team || chat.response_format ||
      chat.tool_choice != ChatRequest::ToolChoice::kAuto ||
      chat.tools.empty() || (parallel && parallel->as_bool()) || !messages)
    return {};
  if (names && names->is_array() && !names->empty() &&
      RepeatedToolResult(chat, *names, *messages, 1)) {
    // Preserve the original single-call opt-in and its one-turn suppression.
    chat.tools.clear();
    chat.tool_choice = ChatRequest::ToolChoice::kNone;
    chat.constrained_tools = false;
  } else if (cycles && cycles->is_array() && !cycles->empty() &&
             messages->size() >= 12 &&
             XsRepeatedToolRounds(chat.messages) != 3) {
    // Longer cycles get a prompt-only reminder. Keep all tools available.
    chat.tool_cycle_reminder =
        RepeatedToolResult(chat, *cycles, *messages, 2) ||
        RepeatedToolResult(chat, *cycles, *messages, 3);
  }
  return {};
}

std::optional<HttpResponse> ParseRequest(const HttpRequest& request,
                                         TextGenerationBackend& backend,
                                         ParsedChatRequest* output) {
  json::Value body;
  try {
    body = json::parse(request.body);
  } catch (const std::exception& exception) {
    return Error(400, "Bad Request", exception.what(), "parse_error");
  }
  if (!body.is_object()) {
    return Error(400, "Bad Request", "request body must be a JSON object",
                 "invalid_body");
  }

  if (const auto* model = body.find("model");
      model != nullptr && !model->is_null() && !model->is_string()) {
    return Error(400, "Bad Request", "'model' must be a string",
                 "invalid_model");
  }
  output->model = body.member_str("model");
  // One text model is loaded: a request that names none means that one, as on
  // the other text endpoints.
  if (output->model.empty()) {
    output->model = backend.model_id();
  }
  {
    std::string team_base = output->model;
    if (team::StripTeamSuffix(&team_base)) {
      // `:team` with --no-orchestrator is unknown, like any other model.
      if (!TeamModelEnabled()) {
        return Error(
            404, "Not Found",
            "model '" + output->model + "' is not served by this process",
            "model_not_found");
      }
      output->chat.team = true;
      output->model = std::move(team_base);
      if (!AcceptAnyModelName() && output->model != backend.model_id()) {
        return Error(404, "Not Found",
                     "model '" + body.member_str("model") +
                         "' is not served by this process",
                     "model_not_found");
      }
    } else if (!AcceptAnyModelName() && output->model != backend.model_id()) {
      return Error(
          404, "Not Found",
          "model '" + output->model + "' is not served by this process",
          "model_not_found");
    }
  }

  if (const auto* modes = body.find("modalities");
      modes && modes->is_array() && modes->size() == 2) {
    if (auto reason =
            ReadSpokenAudio(body, backend.voices(), output->chat.spoken);
        !reason.empty())
      return Error(400, "Bad Request", reason, "invalid_audio");
    if (output->chat.team)
      return Error(400, "Bad Request", "Spoken answers cannot use tools.",
                   "invalid_audio");
    output->chat.spoken->id = RandomId("audio_");
  }
  try {
    output->chat.response_format =
        ParseResponseFormat(body.find("response_format"));
    if (output->chat.response_format) {
      if (const auto* specification =
              body.find("response_format")->find("json_schema"))
        output->chat.response_format_description =
            specification->member_str("description");
    }
  } catch (const std::exception& error) {
    return Error(400, "Bad Request", error.what(), "invalid_response_format");
  }
  output->chat.client_id = request.client_id;
  output->chat.subagent = request.subagent;
  // As in llama-server, null keeps the default.
  if (const auto* cache_prompt = body.find("cache_prompt");
      cache_prompt != nullptr && !cache_prompt->is_null()) {
    if (!cache_prompt->is_bool()) {
      return Error(400, "Bad Request", "'cache_prompt' must be a boolean",
                   "invalid_cache_prompt");
    }
    output->chat.cache_prompt = cache_prompt->as_bool();
  }
  if (const auto error =
          ParseStopSequences(body.find("stop"), StopSequenceFormat::kOpenAi,
                             &output->chat.stop_sequences)) {
    return Error(400, "Bad Request", *error, "invalid_stop");
  }

  const json::Value* messages = body.find("messages");
  if (messages == nullptr || !messages->is_array() || messages->empty()) {
    return Error(400, "Bad Request", "'messages' must be a non-empty array",
                 "missing_messages");
  }
  core::ImageReadBudget image_budget;
  image_budget.accepts_images = backend.supports_images();
  image_budget.accepts_audio = backend.supports_audio_input();
  image_budget.join_parts_with_newlines = backend.joins_chat_parts();
  for (const auto& item : messages->items()) {
    tokenization::ChatMessage message;
    std::string parse_error;
    if (!ParseMessage(item, &message, image_budget, &parse_error)) {
      return Error(400, "Bad Request", std::move(parse_error),
                   "invalid_messages");
    }
    output->chat.messages.push_back(std::move(message));
  }
  tokenization::OrderToolResults(&output->chat.messages);

  if (auto error = ParseToolControls(body, output))
    return error;
  if (auto error = ApplyToolRepeatGuard(body, output->chat))
    return error;
  if (auto error =
          ParseReasoningControls(body, ReasoningFormat::kChat,
                                 backend.reasoning_defaults(), &output->chat))
    return error;

  if (auto error = ParseContinueFinalMessage(body, &output->chat))
    return error;

  if (const json::Value* stream = body.find("stream");
      stream != nullptr && !stream->is_null()) {
    if (!stream->is_bool()) {
      return Error(400, "Bad Request", "'stream' must be a boolean",
                   "invalid_stream");
    }
    output->stream = stream->as_bool();
  }
  if (!ReadStreamInterval(body, &output->chat.stream_interval)) {
    return Error(400, "Bad Request", std::string(kStreamIntervalError),
                 "invalid_stream_interval");
  }
  if (const json::Value* progress = body.find("return_progress");
      progress != nullptr && !progress->is_null()) {
    if (!progress->is_bool()) {
      return Error(400, "Bad Request", "'return_progress' must be a boolean",
                   "invalid_return_progress");
    }
    output->chat.return_progress = progress->as_bool();
  }
  if (const json::Value* options = body.find("stream_options");
      options != nullptr && !options->is_null()) {
    if (!options->is_object()) {
      return Error(400, "Bad Request", "'stream_options' must be an object",
                   "invalid_stream_options");
    }
    if (const json::Value* include_usage = options->find("include_usage")) {
      if (!include_usage->is_bool()) {
        return Error(400, "Bad Request",
                     "'stream_options.include_usage' must be a boolean",
                     "invalid_stream_options");
      }
      output->include_usage = include_usage->as_bool();
    }
    if (const json::Value* include_orchestration =
            options->find("include_orchestration")) {
      if (!include_orchestration->is_bool()) {
        return Error(400, "Bad Request",
                     "'stream_options.include_orchestration' must be a boolean",
                     "invalid_stream_options");
      }
      output->include_orchestration = include_orchestration->as_bool();
    }
  }

  const char* max_tokens_field = "max_completion_tokens";
  const json::Value* max_tokens = body.find(max_tokens_field);
  if (max_tokens == nullptr || max_tokens->is_null()) {
    max_tokens_field = "max_tokens";
    max_tokens = body.find(max_tokens_field);
  }
  if (max_tokens != nullptr && !max_tokens->is_null()) {
    const double value =
        max_tokens->is_number() ? max_tokens->as_double() : 0.0;
    if (!max_tokens->is_number() || !std::isfinite(value) ||
        std::floor(value) != value || value < 1.0 ||
        value >
            static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
      return Error(
          400, "Bad Request",
          "'" + std::string(max_tokens_field) + "' must be a positive integer",
          "invalid_max_tokens");
    }
    output->max_tokens = max_tokens->as_size();
  }
  LeaveRoomForAnswer(output->max_tokens, &output->chat.reasoning);
  LeaveRoomForFormat(backend, output->max_tokens, &output->chat);

  sampling::SamplingConfig parsed_sampling;
  if (const auto sampling_error = ParseSamplingConfig(
          body,
          backend.sampling_defaults().Resolve(output->chat.reasoning.enabled),
          &parsed_sampling)) {
    return Error(400, "Bad Request", sampling_error->message,
                 sampling_error->code.c_str());
  }
  output->sampling = parsed_sampling;
  output->sampling.logprobs = false;
  output->sampling.logprobs_top_n = 0;
  if (const auto* logprobs = body.find("logprobs");
      logprobs != nullptr && !logprobs->is_null()) {
    if (!logprobs->is_bool()) {
      return Error(400, "Bad Request", "'logprobs' must be a boolean",
                   "invalid_logprobs");
    }
    output->sampling.logprobs = logprobs->as_bool();
  }
  std::optional<std::uint32_t> top_logprobs;
  if (auto error = ReadTopLogprobs(body, &top_logprobs))
    return error;
  if (top_logprobs) {
    if (!output->sampling.logprobs) {
      return Error(400, "Bad Request",
                   "'top_logprobs' requires 'logprobs' to be true",
                   "invalid_top_logprobs");
    }
    output->sampling.logprobs_top_n = *top_logprobs;
  }

  if (const json::Value* choices = body.find("n");
      choices != nullptr && !choices->is_null() &&
      (!choices->is_number() || choices->as_double() != 1.0)) {
    return Error(400, "Bad Request", "only n=1 is supported", "unsupported_n");
  }
  // Raw Completions owns the fixed-length benchmark contract. Rejecting the
  // field here keeps a harness from measuring silently shortened runs.
  if (const auto* value = body.find("ignore_eos");
      value != nullptr && !value->is_null()) {
    return Error(400, "Bad Request",
                 "request field 'ignore_eos' is not supported on this endpoint",
                 "unsupported_field");
  }
  // `logprobs` and `top_logprobs` are parsed above; a false `logprobs` keeps
  // today's behaviour exactly.
  if (output->chat.spoken) {
    output->chat.reasoning = {};
    output->chat.reasoning.enabled = false;
    return std::nullopt;
  }
  for (const std::string_view unsupported : {"modalities", "audio"}) {
    if (const auto* value = body.find(std::string(unsupported));
        value != nullptr && !value->is_null()) {
      if (unsupported == "modalities" && value->is_array() &&
          value->size() == 1 && value->items().front().is_string() &&
          value->items().front().str() == "text")
        continue;
      return Error(
          400, "Bad Request",
          "request field '" + std::string(unsupported) + "' is not implemented",
          "unsupported_field");
    }
  }
  return std::nullopt;
}

// `value` without its trailing whitespace.
std::string_view TrimTrailing(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back())) != 0) {
    value.remove_suffix(1);
  }
  return value;
}

std::string_view TrimLeading(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front())) != 0) {
    value.remove_prefix(1);
  }
  return value;
}

std::string_view Trim(std::string_view value) {
  return TrimTrailing(TrimLeading(value));
}

// Qwen writes a parameter as "<parameter=name>\nVALUE\n</parameter>": one
// newline on each side is framing, everything else (a file's final newline,
// indentation, blank lines) belongs to the value.
std::string_view StripFramingNewlines(std::string_view value) {
  // Match the opening frame: a literal final CR before an LF frame is data.
  const std::string_view frame = value.starts_with("\r\n") ? "\r\n" : "\n";
  if (value.starts_with(frame)) {
    value.remove_prefix(frame.size());
    if (value.ends_with(frame))
      value.remove_suffix(frame.size());
  }
  return value;
}

std::string_view AfterReasoningSeparator(std::string_view value,
                                         ToolMarkerSet markers) {
  // Qwen's llama.cpp PEG uses `reasoning << content`: `<<` consumes space().
  // Keep other dialects' existing line-break rule. Only the boundary after an
  // explicit </think> is framing; answer and argument interiors are untouched.
  const bool qwen = markers.size() == 1 &&
                    markers.front() == tokenization::QwenToolSyntax::kCallOpen;
  const auto first = value.find_first_not_of(qwen ? " \t\r\n\f\v" : "\r\n");
  return first == std::string_view::npos ? std::string_view{}
                                         : value.substr(first);
}

// A stray `</think>` at the very start of an answer is framing, not content:
// the model closed a thought it never opened (thinking off), or closed the
// thought twice (thinking on). It goes with the blank lines behind it, each a
// run of spaces or tabs ended by a line break; a tag anywhere else stays, as
// does the indent of the first content line.
struct StrayThinkEnd {
  std::size_t drop{0};  ///< Bytes to leave out at the front.
  bool wait{false};     ///< More text decides.
};
StrayThinkEnd ReadStrayThinkEnd(std::string_view text, bool final) {
  constexpr std::string_view kEnd = "</think>";
  std::size_t lead = 0;
  while (lead < text.size() && (text[lead] == ' ' || text[lead] == '\t' ||
                                text[lead] == '\r' || text[lead] == '\n'))
    ++lead;
  if (lead == text.size())
    return {.drop = 0, .wait = !final};
  const std::string_view rest = text.substr(lead);
  if (rest.size() < kEnd.size())
    return {.drop = 0, .wait = !final && kEnd.starts_with(rest)};
  if (!rest.starts_with(kEnd))
    return {.drop = 0, .wait = false};
  std::size_t pos = lead + kEnd.size();
  while (true) {
    std::size_t spaces = pos;
    while (spaces < text.size() &&
           (text[spaces] == ' ' || text[spaces] == '\t'))
      ++spaces;
    if (spaces == text.size())
      return {.drop = 0, .wait = !final};
    std::size_t stop = spaces;
    if (stop < text.size() && text[stop] == '\r') {
      ++stop;
      if (stop == text.size())
        return {.drop = 0, .wait = !final};
    }
    if (stop < text.size() && text[stop] == '\n') {
      pos = stop + 1;
      continue;
    }
    break;
  }
  return {.drop = pos, .wait = false};
}

// Qwen's XML-like calls look like Python keyword arguments, and the models
// sometimes write Python's True, False and None where the schema asks for a
// JSON boolean or null. Rewrites those words outside JSON string literals.
std::string PythonLiteralsToJson(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  bool in_string = false;
  for (std::size_t i = 0; i < value.size();) {
    const char c = value[i];
    if (in_string) {
      const std::size_t length = c == '\\' && i + 1 < value.size() ? 2 : 1;
      out += value.substr(i, length);
      in_string = c != '"';
      i += length;
      continue;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) == 0) {
      out += c;
      in_string = c == '"';
      ++i;
      continue;
    }
    std::size_t word_end = i;
    while (word_end < value.size() &&
           (std::isalnum(static_cast<unsigned char>(value[word_end])) != 0 ||
            value[word_end] == '_')) {
      ++word_end;
    }
    const auto word = value.substr(i, word_end - i);
    out += word == "True"    ? std::string_view{"true"}
           : word == "False" ? std::string_view{"false"}
           : word == "None"  ? std::string_view{"null"}
                             : word;
    i = word_end;
  }
  return out;
}

// JSON the model generated. Its numbers keep the model's spelling, so a call
// reaches the client with the digits that were generated: written from the
// double, 9007199254740993 came back as ...992 and 1.0 as 1.
std::optional<json::Value> TryParseJson(std::string_view value) noexcept {
  try {
    return json::parse_as_written(value);
  } catch (...) {
    return std::nullopt;
  }
}

// Earliest call marker at or after `from` that is not quoted prose. A marker
// the model writes inside a backtick span or a code fence is the model
// *explaining* the format; an answer that names its tags must not be parsed
// or cut at them (#383). `full` is the whole response so the surrounding
// lines are visible.
std::size_t EarliestMarker(std::string_view full, ToolMarkerSet markers,
                           QuoteTracker& quotes, std::size_t from = 0) {
  for (std::size_t position = from; position < full.size();) {
    const std::size_t next = full.find('<', position);
    if (next == std::string_view::npos) {
      break;
    }
    // The cheap question first: only a position that carries a marker is worth
    // asking about quoting, which is what keeps a line full of '<' linear.
    for (const auto marker : markers) {
      const auto tag_offset = marker.find('<');
      if (tag_offset != std::string_view::npos && next - from >= tag_offset &&
          full.substr(next - tag_offset).starts_with(marker) &&
          !quotes.QuotedAt(next)) {
        return next - tag_offset;
      }
    }
    position = next + 1;
  }
  return std::string_view::npos;
}

std::size_t ReasoningToolMarker(std::string_view full, ToolMarkerSet markers,
                                QuoteTracker& quotes, std::size_t from = 0) {
  auto found = EarliestMarker(full, markers, quotes, from);
  while (found != std::string_view::npos && quotes.UnclosedAt(found))
    found = EarliestMarker(full, markers, quotes, found + 1);
  return found;
}

// Bytes at the end of [0, end) that could still open a call marker. A marker
// that would open inside quoted prose is prose, so it is not held back.
std::size_t HeldMarkerPrefix(std::string_view full, std::size_t end,
                             ToolMarkerSet markers, QuoteTracker& quotes) {
  std::size_t maximum_marker = 0;
  for (const auto marker : markers) {
    maximum_marker = std::max(maximum_marker, marker.size());
  }
  const std::size_t maximum =
      std::min(end, maximum_marker > 0 ? maximum_marker - 1 : 0);
  for (std::size_t length = maximum; length > 0; --length) {
    const std::string_view suffix = full.substr(end - length, length);
    if (std::ranges::any_of(markers,
                            [&](std::string_view marker) {
                              return marker.starts_with(suffix);
                            }) &&
        !quotes.QuotedAt(end - length)) {
      return length;
    }
  }
  return 0;
}

bool ToolMarkerPrefix(std::string_view text, ToolMarkerSet markers) {
  return std::ranges::any_of(
      markers, [&](auto marker) { return marker.starts_with(text); });
}

// Client envelope syntax is removed only when it names a declared tool, or
// immediately echoes a call the parser accepted. Other XML stays content.
constexpr std::array<std::string_view, 1> kEnvelopeHeads{"<invoke name="};
constexpr std::array<std::string_view, 1> kEnvelopeParameters{
    "<parameter name="};
constexpr std::array<std::string_view, 2> kEnvelopeClosers{"</invoke>",
                                                           "</parameter>"};
// The last of `tags` at or before `stop`, or npos when there is none or the
// last one sits in quoted prose.
template<std::size_t N>
std::size_t LastUnquotedTag(std::string_view full, std::size_t stop,
                            std::size_t floor,
                            const std::array<std::string_view, N>& tags,
                            QuoteTracker& quotes) {
  if (stop <= floor) {
    return std::string_view::npos;
  }
  // Search only what the caller can use: a tag starting before `floor` is
  // discarded there, and these tags hold no `<`, so none can straddle a marker
  // or a closer and be missed.
  const std::string_view window = full.substr(floor, stop - floor);
  std::size_t last = std::string_view::npos;
  for (const auto tag : tags) {
    const auto found = window.rfind(tag);
    if (found == std::string_view::npos) {
      continue;
    }
    if (last == std::string_view::npos || found > last) {
      last = found;
    }
  }
  if (last == std::string_view::npos || quotes.QuotedAt(floor + last)) {
    return std::string_view::npos;
  }
  return floor + last;
}

bool DeclaredEnvelope(std::string_view tag,
                      std::span<const tokenization::ChatTool> tools) {
  const auto value = tag.substr(kEnvelopeHeads.front().size());
  if (value.empty() || (value.front() != '\"' && value.front() != '\''))
    return false;
  const auto end = value.find(value.front(), 1);
  return end != std::string_view::npos &&
         std::ranges::any_of(tools, [&](const auto& tool) {
           return tool.name == value.substr(1, end - 1);
         });
}

// Find a closed or truncated client envelope whose request context identifies
// a tool attempt. A bare parameter block is not enough evidence.
std::size_t EnvelopeBlockStart(std::string_view full, std::size_t stop,
                               std::size_t floor, ToolCloserSet closers,
                               std::span<const tokenization::ChatTool> tools,
                               bool after_call, QuoteTracker& quotes) {
  const auto opening =
      LastUnquotedTag(full, stop, floor, kEnvelopeHeads, quotes);
  if (opening == std::string_view::npos) {
    return std::string_view::npos;
  }
  const auto tag_end = full.find('>', opening);
  if (!after_call) {
    if (tag_end == std::string_view::npos || tag_end >= stop) {
      return std::string_view::npos;
    }
    if (!DeclaredEnvelope(full.substr(opening, tag_end - opening), tools)) {
      return std::string_view::npos;
    }
  }
  const auto region = TrimTrailing(full.substr(opening, stop - opening));
  for (const auto closer : kEnvelopeClosers) {
    if (region.ends_with(closer)) {
      return opening;
    }
  }
  if (region.find(kEnvelopeParameters.front()) == std::string_view::npos) {
    return std::string_view::npos;
  }
  for (const auto closer : closers) {
    if (region.find(closer) != std::string_view::npos) {
      return std::string_view::npos;
    }
  }
  return opening;
}

// Remove framing only with request context: a closer echo directly after a
// parsed call, or a client envelope naming a declared tool. Other XML is data.
// A dialect without closers removes nothing.
std::string_view ContentBefore(std::string_view full, std::size_t begin,
                               std::size_t end, ToolCloserSet closers,
                               QuoteTracker& quotes,
                               std::span<const tokenization::ChatTool> tools,
                               bool after_call = false) {
  const auto stop = std::min(end, full.size());
  if (stop <= begin)
    return {};
  if (closers.empty())
    return full.substr(begin, stop - begin);
  if (after_call) {
    auto cursor = begin;
    bool removed = false;
    while (cursor < stop) {
      while (cursor < stop &&
             std::isspace(static_cast<unsigned char>(full[cursor])))
        ++cursor;
      const auto tag = std::ranges::find_if(closers, [&](auto closer) {
        return full.substr(cursor, stop - cursor).starts_with(closer);
      });
      if (tag == closers.end() || quotes.QuotedAt(cursor))
        break;
      cursor += tag->size();
      removed = true;
    }
    if (removed)
      begin = cursor;
  }
  const auto slice = full.substr(begin, stop - begin);
  // The newline a model writes between or after its calls is layout, not a
  // reply: a turn of parallel calls would otherwise carry content "\n" (#673).
  if (after_call && Trim(slice).empty())
    return {};
  const bool adjacent_envelope =
      after_call && Trim(slice).starts_with(kEnvelopeHeads.front());
  if (const auto block = EnvelopeBlockStart(full, stop, begin, closers, tools,
                                            adjacent_envelope, quotes);
      block != std::string_view::npos) {
    return TrimTrailing(full.substr(begin, block - begin));
  }
  return slice;
}

// Hold only a possible client envelope. A declared-tool head must stay pending
// until final parsing decides whether it is quoted documentation or framing.
std::size_t FramingHold(std::string_view full, std::size_t end,
                        std::size_t floor, ToolCloserSet closers,
                        QuoteTracker& quotes,
                        std::span<const tokenization::ChatTool> tools) {
  if (closers.empty())
    return 0;
  std::size_t hold = 0;
  if (end > 0) {
    // Hold only a suffix that can still become admitted framing. A bare
    // comparison such as "3 < 5" is already prose once the space arrives.
    const auto open = full.find_last_of('<', end - 1);
    if (open != std::string_view::npos && open >= floor &&
        !quotes.QuotedAt(open)) {
      const auto suffix = full.substr(open, end - open);
      const auto prefix = [&](auto tags) {
        return std::ranges::any_of(
            tags, [&](auto tag) { return tag.starts_with(suffix); });
      };
      if (prefix(kEnvelopeHeads)) {
        hold = suffix.size();
      }
    }
  }
  if (const auto opening =
          LastUnquotedTag(full, end, floor, kEnvelopeHeads, quotes);
      opening != std::string_view::npos) {
    const auto tag_end = full.find('>', opening);
    if (tag_end == std::string_view::npos || tag_end >= end ||
        DeclaredEnvelope(full.substr(opening, tag_end - opening), tools)) {
      hold = std::max(hold, end - opening);
    }
  }
  // The separator before framing is removed with it. Keep trailing whitespace
  // undecided until the next piece establishes whether it introduces prose or
  // a held tag, rather than streaming a separator we cannot retract later.
  const auto ready = full.substr(floor, end - hold - floor);
  hold += ready.size() - TrimTrailing(ready).size();
  return hold;
}

std::string ArgumentsJson(
    std::span<const tokenization::ChatMessage::ToolArgument> arguments) {
  json::Value object = json::Value::object();
  for (const auto& argument : arguments) {
    if (argument.is_string) {
      object[argument.name] = argument.value;
      continue;
    }
    try {
      object[argument.name] = json::parse_as_written(argument.value);
    } catch (...) {
      object[argument.name] = argument.value;
    }
  }
  return object.dump();
}

// Qwen's XML-like arguments carry no type marker. The advertised schema is
// needed to distinguish a string such as 42 from the JSON number 42.
const json::Value* ResolveToolSchema(const json::Value& root,
                                     const json::Value& schema) {
  const auto* target = &schema;
  std::vector<const json::Value*> seen;
  while (const auto* reference = target->find("$ref")) {
    if (std::ranges::find(seen, target) != seen.end())
      return nullptr;
    seen.push_back(target);
    try {
      target = sampling::JsonConstraint::ResolveReference(root, *reference);
      // A parameter pointing to its containing tool schema is recursive.
      // Native best-effort grammar cannot enforce that recursion; do not
      // infer a definite scalar type from the outer parameter container.
      if (target == &root)
        return nullptr;
    } catch (const std::invalid_argument&) {
      return nullptr;  // Non-strict schemas may not be compilable.
    }
  }
  return target;
}

// A definition that refers to itself through several allOf or anyOf branches
// fans out at every level, so the depth caps alone still allow 3^depth
// visits. One count of visited schema nodes is shared by a whole check.
constexpr std::size_t kSchemaVisitBudget = 4096;

bool SchemaAccepts(const json::Value& root, const json::Value& original,
                   const json::Value& value, std::size_t depth = 0,
                   std::size_t* budget = nullptr) {
  std::size_t visits = kSchemaVisitBudget;
  if (!budget)
    budget = &visits;
  // An exhausted budget is undecided, as the depth cap: retain the text.
  if (*budget == 0)
    return true;
  --*budget;
  const auto* resolved = ResolveToolSchema(root, original);
  if (!resolved || depth > 16)
    return true;  // Retain text for unknown non-strict argument types.
  const auto& schema = *resolved;
  // Match value kinds, as llama.cpp's value_types(), rather than guessing
  // from the lexeme. {"const":"42"} is text even without an explicit type.
  const auto same_kind = [&](const json::Value& candidate) {
    return (candidate.is_string() && value.is_string()) ||
           (candidate.is_number() && value.is_number()) ||
           (candidate.is_bool() && value.is_bool()) ||
           (candidate.is_null() && value.is_null()) ||
           (candidate.is_array() && value.is_array()) ||
           (candidate.is_object() && value.is_object());
  };
  if (const auto* constant = schema.find("const"))
    return same_kind(*constant);
  if (const auto* values = schema.find("enum"); values && values->is_array())
    return std::ranges::any_of(values->items(), same_kind);
  const auto matches = [&](std::string_view type) {
    return (type == "string" && value.is_string()) ||
           (type == "number" && value.is_number()) ||
           (type == "integer" && value.is_number() &&
            std::floor(value.as_double()) == value.as_double()) ||
           (type == "boolean" && value.is_bool()) ||
           (type == "null" && value.is_null()) ||
           (type == "array" && value.is_array()) ||
           (type == "object" && value.is_object());
  };
  if (const auto* type = schema.find("type")) {
    if (type->is_string())
      return matches(type->get_str());
    if (type->is_array())
      return std::ranges::any_of(type->items(), [&](const auto& item) {
        return item.is_string() && matches(item.get_str());
      });
    return false;
  }
  for (const auto* name : {"anyOf", "oneOf"}) {
    if (const auto* choices = schema.find(name); choices && choices->is_array())
      return std::ranges::any_of(choices->items(), [&](const auto& item) {
        return SchemaAccepts(root, item, value, depth + 1, budget);
      });
  }
  if (schema.contains("properties") ||
      (schema.contains("additionalProperties") &&
       !(schema.find("additionalProperties")->is_bool() &&
         schema.find("additionalProperties")->as_bool())))
    return value.is_object();
  if (const auto* parts = schema.find("allOf"); parts && parts->is_array())
    return std::ranges::all_of(parts->items(), [&](const auto& item) {
      return SchemaAccepts(root, item, value, depth + 1, budget);
    });
  if (schema.contains("items") || schema.contains("prefixItems"))
    return value.is_array();
  if (schema.contains("pattern") || schema.contains("minLength") ||
      schema.contains("maxLength"))
    return value.is_string();
  return true;
}

bool StringOnly(const json::Value& root, const json::Value& schema,
                unsigned depth = 0, std::size_t* budget = nullptr) {
  std::size_t visits = kSchemaVisitBudget;
  if (!budget)
    budget = &visits;
  // An exhausted budget answers as the depth cap: not known to be text.
  if (depth > 32 || *budget == 0)
    return false;
  --*budget;
  const auto* resolved = ResolveToolSchema(root, schema);
  if (!resolved)
    return false;
  if (resolved != &schema)
    return StringOnly(root, *resolved, depth + 1, budget);
  if (const auto* type = schema.find("type"); type && type->is_string())
    return type->get_str() == "string";
  if (const auto* value = schema.find("const"))
    return value->is_string();
  if (const auto* values = schema.find("enum"); values && values->is_array())
    return !values->items().empty() &&
           std::ranges::all_of(values->items(), [](const auto& value) {
             return value.is_string();
           });
  for (const auto* key : {"anyOf", "oneOf"})
    if (const auto* values = schema.find(key); values && values->is_array())
      return !values->items().empty() &&
             std::ranges::all_of(values->items(), [&](const auto& value) {
               return StringOnly(root, value, depth + 1, budget);
             });
  return false;
}

// Only typed Flint JSON may contain an argument delimiter inside quotes.
// Skip complete JSON strings and leave an unfinished string buffered.
std::size_t FlintJsonClose(std::string_view body, std::size_t close) {
  std::size_t at = 0;
  while (close != std::string_view::npos) {
    const auto quote = body.substr(0, close).find('"', at);
    if (quote == std::string_view::npos)
      break;
    const auto length = tokenization::JsonValueEnd(body.substr(quote));
    if (length == std::string_view::npos)
      return length;
    at = quote + length;
    if (at > close)
      close = body.find("</arg_value>", at);
  }
  return close;
}

std::string ArgumentsPrefix(const ParsedToolCall& call) {
  auto prefix = ArgumentsJson(call.arguments);
  prefix.pop_back();
  return prefix;
}

void PartialStringArgument(ParsedToolCall& call, std::string_view name,
                           std::string_view value) {
  if (std::ranges::any_of(call.arguments, [&](const auto& argument) {
        return argument.name == name;
      }))
    return;  // Identical repeated parameters are discarded by the full parser.
  auto prefix = ArgumentsPrefix(call);
  if (!call.arguments.empty())
    prefix += ',';
  prefix += json::Value(std::string(name)).dump() + ":";
  auto quoted = json::Value(std::string(value)).dump();
  quoted.pop_back();
  call.partial_arguments = prefix + quoted;
}

// Resolves the schema's exact key. A declared key with surrounding spaces is
// preserved; otherwise the spelled name is trimmed, as llama.cpp's mapper
// does.
std::string QwenParameterName(const json::Value* properties,
                              std::string_view spelled) {
  return properties && properties->is_object() &&
                 properties->contains(std::string(spelled))
             ? std::string(spelled)
             : std::string(Trim(spelled));
}

// Interprets one scanned Qwen parameter against the advertised schema. Qwen's
// XML-like arguments carry no type marker, so the schema decides whether the
// value is a string or JSON; without one the raw text is kept.
bool InterpretQwenParameter(
    const std::optional<json::Value>& schema, const json::Value* properties,
    const tokenization::QwenToolCallParameter& parameter,
    tokenization::ChatMessage::ToolArgument* argument) {
  const std::string name = QwenParameterName(properties, parameter.name);
  if (name.empty())
    return false;
  const auto* property = properties ? properties->find(name) : nullptr;
  const bool string_allowed =
      !property || SchemaAccepts(*schema, *property,
                                 json::Value(std::string(parameter.value)));
  // Prefer text if the schema permits it; parsing ambiguous scalars as JSON
  // would silently change a caller's declared string type. A union also
  // admitting other types tries those first, as llama.cpp's qwen3-coder
  // parser does.
  std::optional<json::Value> typed;
  if (string_allowed && property) {
    typed = TryParseJson(Trim(parameter.value));
    if (!typed || typed->is_string() ||
        !SchemaAccepts(*schema, *property, *typed))
      typed.reset();
  }
  const bool is_string = string_allowed && !typed;
  std::string raw(is_string ? parameter.value : Trim(parameter.value));
  if (!is_string && !typed) {
    auto parsed = TryParseJson(raw);
    if (parsed && !SchemaAccepts(*schema, *property, *parsed))
      parsed.reset();
    if (!parsed) {
      auto converted = PythonLiteralsToJson(raw);
      auto alternative = TryParseJson(converted);
      if (alternative && SchemaAccepts(*schema, *property, *alternative)) {
        raw = std::move(converted);
        parsed = std::move(alternative);
      }
    }
    // As in llama.cpp, a value the grammar admitted is kept when its schema
    // cannot be enforced natively (e.g. a recursive or empty one). Recovery
    // without a grammar checks the whole call below.
    if (!parsed)
      return false;
  }
  *argument = {.name = name, .value = std::move(raw), .is_string = is_string};
  return true;
}

std::size_t HeldLiteralPrefix(std::string_view text, std::string_view literal);

void ParseQwenCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr,
    bool require_schema = false, bool partial = false,
    std::optional<sampling::JsonConstraint::ToolFormat> format = {},
    ChatRequest::ToolChoice choice = ChatRequest::ToolChoice::kAuto) {
  using Format = sampling::JsonConstraint::ToolFormat;
  // MiniCPM5 writes <function name="NAME"><param name="P">VALUE</param>...
  // </function>, not <tool_call>. Same acceptance rules as Flint: the name
  // must be a declared tool, every required parameter must be present, and
  // a scan that has not closed is partial rather than complete.
  if (format && *format == Format::kMiniCpm5) {
    QuoteTracker call_quotes;
    call_quotes.Reset(text);
    std::size_t cursor = 0;
    while ((cursor = text.find(kMiniCpm5CallOpen, cursor)) !=
           std::string_view::npos) {
      if (call_quotes.QuotedAt(cursor) ||
          (partial && call_quotes.UnclosedAt(cursor))) {
        cursor += kMiniCpm5CallOpen.size();
        continue;
      }
      const auto marker_begin = cursor;
      auto scan = tokenization::ScanMiniCpm5ToolCall(text.substr(marker_begin));
      if (!scan.matched) {
        cursor = marker_begin + kMiniCpm5CallOpen.size();
        continue;
      }
      const auto tool =
          std::ranges::find(tools, scan.name, &tokenization::ChatTool::name);
      ParsedToolCall probe;
      probe.name = scan.name;
      if (!KeepCall(probe, tools, choice)) {
        cursor = scan.complete ? marker_begin + scan.end
                               : marker_begin + kMiniCpm5CallOpen.size();
        if (cursor <= marker_begin)
          cursor = marker_begin + kMiniCpm5CallOpen.size();
        continue;
      }
      const bool declared = tool != tools.end();
      if (declared)
        tokenization::TypeMiniCpm5Arguments(scan, tool->parameters_json);
      bool required_present = true;
      if (scan.complete && declared) {
        if (const auto schema = TryParseJson(tool->parameters_json)) {
          if (const auto* required = schema->find("required");
              required != nullptr && required->is_array()) {
            for (const auto& key : required->items()) {
              if (!key.is_string())
                continue;
              const std::string name = key.get_str();
              if (std::ranges::none_of(scan.arguments, [&](const auto& arg) {
                    return arg.name == name;
                  })) {
                required_present = false;
                break;
              }
            }
          }
        }
      }
      const bool complete = scan.complete && required_present;
      if (complete || (partial && !scan.complete)) {
        ParsedToolCall call;
        call.id = RandomId("call_");
        call.name = std::move(scan.name);
        call.arguments = std::move(scan.arguments);
        if (!complete)
          call.partial_arguments = ArgumentsPrefix(call);
        calls->push_back(std::move(call));
        if (!complete)
          break;
        cursor = marker_begin + scan.end;
        call_quotes.Reset(text, cursor);
        if (spans)
          spans->emplace_back(marker_begin, cursor);
        continue;
      }
      cursor = scan.complete ? marker_begin + scan.end
                             : marker_begin + kMiniCpm5CallOpen.size();
      if (cursor <= marker_begin)
        cursor = marker_begin + kMiniCpm5CallOpen.size();
    }
    return;
  }
  QuoteTracker call_quotes;
  call_quotes.Reset(text);
  std::size_t cursor = 0;
  while ((cursor = text.find(tokenization::QwenToolSyntax::kCallOpen,
                             cursor)) != std::string_view::npos) {
    if (call_quotes.QuotedAt(cursor) ||
        (partial && call_quotes.UnclosedAt(cursor))) {
      cursor += tokenization::QwenToolSyntax::kCallOpen.size();
      continue;
    }
    const auto marker_begin = cursor;
    auto scan = tokenization::ScanQwenToolCall(text.substr(marker_begin));
    if (!partial && (!scan.call || !scan.call->complete)) {
      // A value holding a quoted call that never closes stays open; on a
      // finished reply the old reading still wins when it completes.
      const auto legacy = tokenization::ScanQwenToolCallWithoutQuotedCalls(
          text.substr(marker_begin));
      if (legacy.call && legacy.call->complete)
        scan = legacy;
      // A reply that ends behind `</function>` lacks nothing of the call.
      if (scan.call && scan.lacks_last_line) {
        scan.call->complete = true;
        scan.end = text.size() - marker_begin;
      }
    }
    if (!scan.matched || !scan.call) {
      cursor = marker_begin + scan.progress;
      if (cursor == marker_begin)
        cursor += tokenization::QwenToolSyntax::kCallOpen.size();
      continue;
    }
    cursor = marker_begin + scan.progress;
    const auto& syntax = *scan.call;
    ParsedToolCall call;
    call.name = syntax.name;
    std::optional<json::Value> schema;
    for (const auto& tool : tools) {
      if (tool.name == call.name) {
        schema = TryParseJson(tool.parameters_json);
        break;
      }
    }
    const auto* object = schema ? ResolveToolSchema(*schema, *schema) : nullptr;
    const auto* properties = object ? object->find("properties") : nullptr;
    bool valid = true;
    bool complete = false;
    // An implicit end of reasoning is only tentative while the call is
    // unfinished: a declared call under the native grammar may still complete.
    const bool tentative = partial && syntax.canonical_header && schema &&
                           !require_schema &&
                           !call_quotes.UnclosedAt(marker_begin);
    constexpr std::string_view start = "<tool_call>";
    constexpr std::string_view end = "</tool_call>";
    auto body = text.substr(marker_begin + start.size());
    const auto consume = [&](std::string_view tag) {
      body = Trim(body);
      if (!body.starts_with(tag))
        return false;
      body.remove_prefix(tag.size());
      return true;
    };
    body = Trim(body);
    // Flint values end at </arg_value>. A tool marker in a file body
    // is data, so the generic scanner's first marker can be too early.
    const bool native_flint = format == Format::kFlint && !require_schema &&
                              !body.empty() && body.front() != '<' &&
                              body.front() != '{';
    auto call_end = marker_begin + scan.end;
    if (syntax.native && !native_flint) {
      for (const auto& parameter : syntax.parameters) {
        // Recovery resumes after the rejected parameter, not after the call.
        tokenization::ChatMessage::ToolArgument argument;
        if (!InterpretQwenParameter(schema, properties, parameter, &argument)) {
          cursor = marker_begin + parameter.progress;
          valid = false;
          break;
        }
        // Models sometimes repeat a parameter. An identical copy is harmless;
        // conflicting copies leave no safe choice.
        const auto previous =
            std::ranges::find(call.arguments, argument.name,
                              [](const auto& arg) { return arg.name; });
        if (previous == call.arguments.end()) {
          call.arguments.push_back(std::move(argument));
        } else if (previous->value != argument.value ||
                   previous->is_string != argument.is_string) {
          cursor = marker_begin + parameter.progress;
          valid = false;
          break;
        }
      }
      if (valid && syntax.complete)
        complete = true;
      // Arguments after a rejected parameter are never streamed.
      if (!complete && tentative && valid && syntax.unfinished) {
        const std::string name =
            QwenParameterName(properties, syntax.unfinished->name);
        const auto* property = properties ? properties->find(name) : nullptr;
        if (syntax.unfinished->framed && !name.empty() &&
            (!property || StringOnly(*schema, *property)))
          PartialStringArgument(call, name, syntax.unfinished->value);
      }
    } else if (!body.empty() && body.front() != '{') {
      // GLM-style calls, which the Ling-3.0 chat template asks
      // for:
      //   <tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n...</tool_call>
      // Without this branch Ling's correct calls came back as plain `content`
      // and OpenAI clients saw no tool_calls.
      const auto name_end = std::min(body.find("<arg_key>"), body.find(end));
      if (name_end == std::string_view::npos)
        continue;
      call.name = std::string(Trim(body.substr(0, name_end)));
      body.remove_prefix(name_end);
      std::optional<json::Value> schema;
      for (const auto& tool : tools) {
        if (tool.name == call.name) {
          schema = TryParseJson(tool.parameters_json);
          break;
        }
      }
      if (!KeepCall(call, tools, choice))
        continue;
      bool valid = true;
      while (consume("<arg_key>")) {
        const auto key_end = body.find("</arg_key>");
        if (key_end == std::string_view::npos) {
          valid = false;
          break;
        }
        const std::string name(Trim(body.substr(0, key_end)));
        body.remove_prefix(key_end + std::string_view{"</arg_key>"}.size());
        if (!consume("<arg_value>")) {
          valid = false;
          break;
        }
        auto close = body.find("</arg_value>");
        const auto* properties = schema ? schema->find("properties") : nullptr;
        const auto* property = properties ? properties->find(name) : nullptr;
        const bool is_string =
            !property || close == std::string_view::npos ||
            SchemaAccepts(*schema, *property,
                          json::Value(std::string(body.substr(0, close))));
        if (native_flint && !is_string)
          close = FlintJsonClose(body, close);
        // Leave short calls buffered, as for Muse and Inkling.
        constexpr std::size_t kMinFlintValueBytes = 128;
        if (native_flint && partial && close == std::string_view::npos &&
            schema && !name.empty() && body.size() >= kMinFlintValueBytes) {
          // Only stream stable text. An unknown key can be renamed below,
          // and a typed value can change spelling when parsed as JSON.
          if (property && StringOnly(*schema, *property) &&
              std::ranges::all_of(call.arguments, [&](const auto& arg) {
                return properties->contains(arg.name);
              })) {
            body.remove_suffix(HeldLiteralPrefix(body, "</arg_value>"));
            PartialStringArgument(call, name, body);
            if (call.partial_arguments) {
              call.id = RandomId("call_");
              calls->push_back(std::move(call));
              return;
            }
          }
        }
        // Never recover a nested example from an unfinished Flint value.
        if (native_flint)
          cursor = close == std::string_view::npos
                       ? text.size()
                       : static_cast<std::size_t>(body.data() - text.data()) +
                             close + std::string_view{"</arg_value>"}.size();
        if (close == std::string_view::npos ||
            (!native_flint && body.find(start) < close) || name.empty()) {
          valid = false;
          break;
        }
        // The Flint and Ling templates frame a value with no newline
        // (<arg_key>K</arg_key><arg_value>V</arg_value>), so a value that
        // begins or ends with one is data, not framing.
        const auto value = body.substr(0, close);
        std::string raw(is_string ? value : Trim(value));
        if (!is_string) {
          auto parsed = TryParseJson(raw);
          if (!parsed || !SchemaAccepts(*schema, *property, *parsed)) {
            raw = PythonLiteralsToJson(raw);
            parsed = TryParseJson(raw);
          }
          if (!parsed || !SchemaAccepts(*schema, *property, *parsed)) {
            valid = false;
            break;
          }
        }
        const auto previous = std::ranges::find(
            call.arguments, name, [](const auto& arg) { return arg.name; });
        if (previous == call.arguments.end()) {
          call.arguments.push_back(
              {.name = name, .value = std::move(raw), .is_string = is_string});
        } else if (previous->value != raw || previous->is_string != is_string) {
          valid = false;
          break;
        }
        body.remove_prefix(close + std::string_view{"</arg_value>"}.size());
      }
      // An unconstrained model can write its trained
      // argument name instead of the schema's (Flint: "command" for a shell
      // tool whose schema says "cmd"; LLM Fight Club then re-prompted 25 turns
      // in a row). When exactly one key is outside the schema and exactly one
      // required property is missing, the key is that property.
      if (valid && schema) {
        const auto* properties = schema->find("properties");
        const auto* required = schema->find("required");
        if (properties != nullptr && required != nullptr &&
            required->is_array()) {
          std::vector<std::size_t> unknown;
          for (std::size_t i = 0; i < call.arguments.size(); ++i)
            if (properties->find(call.arguments[i].name) == nullptr)
              unknown.push_back(i);
          std::vector<std::string> missing;
          for (const auto& key : required->items())
            if (key.is_string() &&
                std::ranges::none_of(call.arguments, [&](const auto& arg) {
                  return arg.name == key.get_str();
                }))
              missing.push_back(key.get_str());
          if (unknown.size() == 1 && missing.size() == 1) {
            auto& arg = call.arguments[unknown.front()];
            const auto* property = properties->find(missing.front());
            const bool accepts =
                property != nullptr &&
                (arg.is_string
                     ? SchemaAccepts(*schema, *property, json::Value(arg.value))
                     : TryParseJson(arg.value).has_value() &&
                           SchemaAccepts(*schema, *property,
                                         *TryParseJson(arg.value)));
            if (accepts)
              arg.name = missing.front();
          }
        }
      }
      complete = valid && consume(end);
      if (complete && native_flint)
        call_end = static_cast<std::size_t>(body.data() - text.data());
    } else if (syntax.complete) {
      const auto parsed = TryParseJson(syntax.json_payload);
      if (parsed && parsed->is_object()) {
        call.name = parsed->member_str("name");
        const auto* arguments = parsed->find("arguments");
        if (!call.name.empty() && arguments && arguments->is_object()) {
          for (const auto& [name, value] : arguments->members())
            call.arguments.push_back(
                {.name = name,
                 .value = value.is_string() ? value.get_str() : value.dump(),
                 .is_string = value.is_string()});
          complete = true;
        }
      }
    }
    if (complete && !KeepCall(call, tools, choice))
      complete = false;
    if (complete && (require_schema || call_quotes.UnclosedAt(marker_begin))) {
      // An unfinished quotation is ambiguous. Restore the legacy fallback only
      // for a declared call whose complete arguments satisfy its schema.
      const auto tool =
          std::ranges::find(tools, call.name, &tokenization::ChatTool::name);
      if (tool == tools.end()) {
        complete = false;
      } else {
        try {
          const auto grammar = sampling::JsonConstraint::Compile(
              json::parse(tool->parameters_json), false);
          // The schema is checked on values, so on the one spelling a
          // default parse writes: 1.0 satisfies an integer as before.
          auto state = grammar->Start();
          for (const unsigned char byte :
               json::parse(ArgumentsJson(call.arguments)).dump())
            state = grammar->Advance(state, byte);
          complete = grammar->Complete(state);
        } catch (const std::exception&) {
          complete = false;
        }
      }
    }
    if (complete || tentative) {
      call.id = RandomId("call_");
      if (!complete && !call.partial_arguments)
        call.partial_arguments = ArgumentsPrefix(call);
      calls->push_back(std::move(call));
      if (!complete)
        break;
      cursor = call_end;
      // Parameter bytes belong to the call, not to prose quotation state.
      // An unmatched backtick in a file write must not quote the next call.
      call_quotes.Reset(text, cursor);
      if (spans)
        spans->emplace_back(marker_begin, cursor);
    }
  }
}

// Qwen's models now and then leave out the line `<tool_call>` in front of a
// call. A block that begins the answer with the line `<function=NAME>`, NAME an
// offered tool, is a call all the same: with the line put back, it reads like
// any other. In one line with its arguments it is an example.
constexpr std::string_view kCallLine = "<tool_call>\n";
enum class BareCall { kNo, kWait, kYes };
BareCall ReadBareCall(std::string_view answer,
                      std::span<const tokenization::ChatTool> tools,
                      bool final) {
  constexpr auto kOpen = tokenization::QwenToolSyntax::kFunctionOpen;
  constexpr std::size_t kLongestName = 256;
  if (answer.size() < kOpen.size())
    return !final && kOpen.starts_with(answer) ? BareCall::kWait
                                               : BareCall::kNo;
  if (!answer.starts_with(kOpen))
    return BareCall::kNo;
  const auto end = answer.find_first_of(">\n", kOpen.size());
  if (end == std::string_view::npos ||
      (answer[end] == '>' && end + 1 == answer.size()))
    return !final && answer.size() < kOpen.size() + kLongestName
               ? BareCall::kWait
               : BareCall::kNo;
  const auto name = Trim(answer.substr(kOpen.size(), end - kOpen.size()));
  return answer.substr(end).starts_with(">\n") &&
                 std::ranges::any_of(
                     tools, [&](const auto& tool) { return tool.name == name; })
             ? BareCall::kYes
             : BareCall::kNo;
}

// Counts the argument prefix accepted by the advertised schema. A
// `string="false"` value that fails its declared type rejects the call, as for
// Qwen. Streaming keeps only the arguments before that rejection; strings and
// unknown parameters stay as the dialect wrote them.
std::size_t DeepSeekAcceptedArgumentCount(
    std::span<const tokenization::ChatTool> tools, std::string_view name,
    std::span<const models::deepseek_v4_flash::ChatMessage::ToolArgument>
        arguments) {
  const auto tool =
      std::ranges::find(tools, name, &tokenization::ChatTool::name);
  if (tool == tools.end())
    return arguments.size();
  const auto schema = TryParseJson(tool->parameters_json);
  if (!schema)
    return arguments.size();
  const auto* object = ResolveToolSchema(*schema, *schema);
  const auto* properties = object ? object->find("properties") : nullptr;
  if (!properties || !properties->is_object())
    return arguments.size();
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const auto& argument = arguments[index];
    if (argument.is_string)
      continue;
    const auto* property = properties->find(argument.name);
    if (!property)
      continue;
    const auto parsed = TryParseJson(Trim(argument.value));
    if (!parsed || !SchemaAccepts(*schema, *property, *parsed))
      return index;
  }
  return arguments.size();
}

// Converts a scanned DeepSeek argument list to the shared API form.
std::vector<tokenization::ChatMessage::ToolArgument> DeepSeekArguments(
    std::span<const models::deepseek_v4_flash::ChatMessage::ToolArgument>
        arguments) {
  std::vector<tokenization::ChatMessage::ToolArgument> converted;
  converted.reserve(arguments.size());
  for (const auto& argument : arguments)
    converted.push_back({.name = argument.name,
                         .value = argument.value,
                         .is_string = argument.is_string});
  return converted;
}

void ParseDsmlCalls(
    std::string_view text, ToolMarkerSet markers,
    std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr,
    bool partial = false) {
  // The Qwen opener is not an envelope for this dialect even when the JSON
  // fallback grammar admits both.
  std::vector<std::string_view> dialect_markers;
  dialect_markers.reserve(markers.size());
  for (const auto marker : markers) {
    if (marker != tokenization::QwenToolSyntax::kCallOpen)
      dialect_markers.push_back(marker);
  }
  std::vector<models::deepseek_v4_flash::ScannedToolCall> scanned;
  models::deepseek_v4_flash::ScanDeepSeekToolCalls(text, dialect_markers,
                                                   &scanned, spans, partial);
  for (auto& invocation : scanned) {
    const auto accepted = DeepSeekAcceptedArgumentCount(tools, invocation.name,
                                                        invocation.arguments);
    const auto arguments = std::span(invocation.arguments).first(accepted);
    const bool schema_valid = accepted == invocation.arguments.size();
    const bool valid = invocation.valid && schema_valid;
    if (valid && invocation.complete) {
      ParsedToolCall call;
      call.id = RandomId("call_");
      call.name = std::move(invocation.name);
      call.arguments = DeepSeekArguments(arguments);
      calls->push_back(std::move(call));
      continue;
    }
    if (!partial || invocation.name.empty())
      continue;
    ParsedToolCall call;
    call.id = RandomId("call_");
    call.name = std::move(invocation.name);
    call.arguments = DeepSeekArguments(arguments);
    if (invocation.unfinished && schema_valid)
      PartialStringArgument(call, invocation.unfinished->name,
                            invocation.unfinished->value);
    if (!call.partial_arguments)
      call.partial_arguments = ArgumentsPrefix(call);
    calls->push_back(std::move(call));
    break;
  }
}

// LFM2: defined after ParseGeneration; forward-declared for the flag branch.
ParsedGeneration ParseLfm2Generation(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial);

// Inkling 2: defined after ParseGeneration; forward-declared for the flag
// branch. The block tags need no markers, closers or quote tracking.
ParsedGeneration ParseInklingGeneration(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required, bool partial = false,
    bool json = false);

// North Mini Code: defined after ParseGeneration; forward-declared for the
// flag branch. The block tags need no markers, closers or quote tracking.
ParsedGeneration ParseNorthGeneration(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    bool partial = false);
// Gemma 4: defined after ParseGeneration; forward-declared for the flag
// branch. The thought channel needs no markers, closers or quote tracking;
// tool calls are read from the content channel by the family parse below.
ParsedGeneration ParseGemma4Generation(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    bool starts_in_thought, bool partial = false, bool structured = false,
    bool continued = false);

// The end of a thought where the thought only quotes it: the scheduler marks
// it in the text of the reply (see sampling::ThoughtQuotes).
const std::string& QuotedThinkEnd() {
  static const std::string end = sampling::ThoughtQuotes::Marked(kThinkEnd);
  return end;
}

// A reply that stopped by itself has an answer. Without an end of its thought
// the last quoted one was meant.
std::size_t LastQuotedEnd(std::string_view reply) {
  return reply.rfind(QuotedThinkEnd());
}

// What a thought holds where it quotes a tag: the mark and the end of the tag.
constexpr std::string_view kMarkedTagEnd = "\xE2\x80\x8B>";
static_assert(kMarkedTagEnd.starts_with(sampling::ThoughtQuotes::kMark));

// A client reads the thought apart from the answer and needs no marks in it.
std::string WithoutMarks(std::string_view thought) {
  std::string text(thought);
  for (std::size_t at = 0;
       (at = text.find(kMarkedTagEnd, at)) != std::string::npos; ++at)
    text.erase(at, kMarkedTagEnd.size() - 1);
  return text;
}

std::string ThoughtText(std::string_view thought) {
  return WithoutMarks(Trim(thought));
}

ParsedGeneration ParseGeneration(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial = false, bool lfm2_pythonic = false, bool inkling = false,
    bool north = false, bool gemma4_channels = false) {
  if (gemma4_channels) {
    // Gemma 4 thought channel (see ParseGemma4Generation): the reply splits
    // into the two channels and the template's `<|tool_call>` blocks in the
    // content channel become tool_calls. Thinking on opens the channel in
    // the prompt, so the reply starts inside the reasoning phase.
    // Not a constrained turn: both callers reach this branch only when the
    // request carries neither response_format nor constrained_tools, so the
    // content channel is framing here and keeps its markers stripped.
    return ParseGemma4Generation(
        raw, tools, choice, enforce_required,
        initial_output_state ==
            TextGenerationBackend::InitialOutputState::kReasoning,
        partial);
  }
  if (lfm2_pythonic) {
    return ParseLfm2Generation(raw, initial_output_state, tools, choice,
                               enforce_required, markers, closers, quotes,
                               partial);
  }
  if (inkling) {
    return ParseInklingGeneration(raw, tools, choice, enforce_required,
                                  partial);
  }
  if (north) {
    return ParseNorthGeneration(raw, initial_output_state, tools, choice,
                                enforce_required, partial);
  }
  quotes.Reset(raw);
  ParsedGeneration parsed;
  std::string_view content = raw;
  std::string_view reasoning_call_context;
  bool unfinished_reasoning_quote = false;
  const bool recognize_tools =
      !tools.empty() && choice != ChatRequest::ToolChoice::kNone;
  const auto tool_marker = [recognize_tools, markers,
                            &quotes](std::string_view text) {
    quotes.Reset(text);
    return recognize_tools ? EarliestMarker(text, markers, quotes)
                           : std::string_view::npos;
  };

  if (initial_output_state ==
      TextGenerationBackend::InitialOutputState::kReasoning) {
    if (content.starts_with(kThinkStart)) {
      content.remove_prefix(kThinkStart.size());
    }
    std::size_t think_end = content.find(kThinkEnd);
    std::size_t end_size = kThinkEnd.size();
    if (tool_marker(content) < think_end)
      think_end = std::string_view::npos;
    if (think_end == std::string_view::npos) {
      const auto marker = tool_marker(content);
      if (marker == std::string_view::npos && enforce_required) {
        think_end = LastQuotedEnd(content);
        end_size = QuotedThinkEnd().size();
      }
    }
    if (think_end == std::string_view::npos) {
      const auto marker = tool_marker(content);
      parsed.reasoning_content = ThoughtText(content.substr(0, marker));
      if (marker == std::string_view::npos) {
        if (enforce_required && choice == ChatRequest::ToolChoice::kRequired)
          throw TextGenerationError(
              TextGenerationErrorCode::kToolChoiceUnsatisfied,
              "model did not produce a declared tool call");
        return parsed;
      }
      reasoning_call_context = content;
      unfinished_reasoning_quote = quotes.UnclosedAt(marker);
      parsed.text = std::string(content.substr(marker));
    } else {
      parsed.reasoning_content = ThoughtText(content.substr(0, think_end));
      content.remove_prefix(think_end + end_size);
      content.remove_prefix(ReadStrayThinkEnd(content, true).drop);
      parsed.text = std::string(AfterReasoningSeparator(content, markers));
    }
  } else if (initial_output_state ==
             TextGenerationBackend::InitialOutputState::kAuto) {
    // Only the initial phase has reasoning markup semantics. A literal tag
    // inside an argument (or quoted ordinary text) must never be stripped.
    const auto leading = content.find_first_not_of(" \t\r\n");
    const std::size_t think_start =
        leading != std::string_view::npos &&
                content.substr(leading).starts_with(kThinkStart)
            ? leading
            : std::string_view::npos;
    if (think_start != std::string_view::npos) {
      const std::size_t think_content_start = think_start + kThinkStart.size();
      std::size_t think_end = content.find(kThinkEnd, think_content_start);
      const auto marker = tool_marker(content.substr(think_content_start));
      if (marker != std::string_view::npos &&
          think_content_start + marker < think_end)
        think_end = std::string_view::npos;
      if (think_end != std::string_view::npos) {
        parsed.reasoning_content = std::string(Trim(content.substr(
            think_content_start, think_end - think_content_start)));
        std::string_view remaining =
            content.substr(think_end + kThinkEnd.size());
        remaining.remove_prefix(ReadStrayThinkEnd(remaining, true).drop);
        remaining = AfterReasoningSeparator(remaining, markers);
        // Blanks in front of the thought are no part of the answer; a stream
        // does not send them either.
        parsed.text = std::string(remaining);
      } else {
        const auto remaining = content.substr(think_content_start);
        const auto marker = tool_marker(remaining);
        parsed.reasoning_content =
            std::string(Trim(remaining.substr(0, marker)));
        if (marker != std::string_view::npos) {
          reasoning_call_context = remaining;
          unfinished_reasoning_quote = quotes.UnclosedAt(marker);
          parsed.text += remaining.substr(marker);
        }
      }
    } else {
      parsed.text =
          std::string(content.substr(ReadStrayThinkEnd(content, true).drop));
    }
  } else {
    parsed.text =
        std::string(content.substr(ReadStrayThinkEnd(content, true).drop));
  }

  if (choice != ChatRequest::ToolChoice::kNone && !tools.empty() &&
      ReadBareCall(parsed.text, tools, true) == BareCall::kYes)
    parsed.text.insert(0, kCallLine);
  quotes.Reset(parsed.text);
  const std::size_t marker = EarliestMarker(parsed.text, markers, quotes);
  if (choice != ChatRequest::ToolChoice::kNone && !tools.empty() &&
      marker != std::string_view::npos) {
    if (partial && (unfinished_reasoning_quote || quotes.UnclosedAt(marker)))
      return parsed;
    const auto text_from_tools = std::string_view(parsed.text).substr(marker);
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    // The outer envelope selects the format, as in llama.cpp's model parsers.
    // Scanning both dialects would turn a literal call inside an argument into
    // an additional API invocation.
    if (text_from_tools.starts_with(tokenization::QwenToolSyntax::kCallOpen))
      ParseQwenCalls(parsed.text, tools, &parsed.tool_calls, nullptr,
                     unfinished_reasoning_quote, partial, {}, choice);
    else
      ParseDsmlCalls(
          text_from_tools, markers, tools, &parsed.tool_calls, &spans,
          partial && !unfinished_reasoning_quote && !quotes.UnclosedAt(marker));
    std::erase_if(parsed.tool_calls, [&](const auto& call) {
      return !KeepCall(call, tools, choice);
    });
    if (parsed.tool_calls.empty() && unfinished_reasoning_quote &&
        choice != ChatRequest::ToolChoice::kRequired) {
      // The tentative implicit end of reasoning was an invalid quoted example.
      // Preserve it in its original phase, including a later explicit boundary.
      const auto end = reasoning_call_context.find(kThinkEnd);
      if (end != std::string_view::npos) {
        parsed = ParseGeneration(
            reasoning_call_context.substr(end + kThinkEnd.size()),
            TextGenerationBackend::InitialOutputState::kContent, tools, choice,
            enforce_required, markers, closers, quotes, partial);
      } else {
        parsed.text.clear();
      }
      parsed.reasoning_content =
          std::string(reasoning_call_context.substr(0, end));
      return parsed;
    }
    if (parsed.tool_calls.empty() && quotes.UnclosedAt(marker) &&
        choice != ChatRequest::ToolChoice::kRequired) {
      return parsed;
    }
    // An explicit stop can interrupt a call before its closing tags. Keep
    // complete calls, but do not expose an unfinished call as ordinary text.
    if (!parsed.tool_calls.empty() || !enforce_required) {
      // Text outside complete envelopes is content. Framing echoed directly
      // after a call is removed, as for Qwen calls (#383).
      const std::string full = std::move(parsed.text);
      std::string text(ContentBefore(full, 0, marker, closers, quotes, tools));
      std::size_t cursor = marker;
      for (const auto& [begin, end] : spans) {
        text += ContentBefore(full, cursor, marker + begin, closers, quotes,
                              tools, cursor > marker);
        cursor = marker + end;
      }
      if (!spans.empty()) {
        auto unfinished = EarliestMarker(full, markers, quotes, cursor);
        if (unfinished == std::string_view::npos && !enforce_required &&
            choice == ChatRequest::ToolChoice::kRequired)
          if (const auto held =
                  HeldMarkerPrefix(full, full.size(), markers, quotes))
            unfinished = full.size() - held;
        text += ContentBefore(full, cursor, unfinished, closers, quotes, tools,
                              true);
      }
      parsed.text = std::move(text);
      parsed.hide_tool_markup = true;
    }
  } else if (recognize_tools) {
    // No marker: the text is content, but the framing it carries still goes.
    // The streamed response drops it as the turn ends, and both transports
    // must report the same content.
    parsed.text = std::string(ContentBefore(parsed.text, 0, parsed.text.size(),
                                            closers, quotes, tools));
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty())
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  return parsed;
}

// Onyx ATEM calls from the pinned muse-glimmer template:
//   <atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="KEY">VALUE</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls>
// The Muse Glimmer 1.5 template writes tool and parameter names through
// esc_attr (&amp; &quot; &#39; &lt; &gt;), and the model copies those names
// as it saw them, so they are decoded back before they reach the client and
// the schema lookup. One pass: "&amp;lt;" decodes to "&lt;", not "<".
std::string DecodeAtemName(std::string_view name) {
  static constexpr std::pair<std::string_view, char> kEntities[] = {
      {"&amp;", '&'},
      {"&quot;", '"'},
      {"&#39;", '\''},
      {"&lt;", '<'},
      {"&gt;", '>'}};
  std::string out;
  out.reserve(name.size());
  for (std::size_t i = 0; i < name.size();) {
    bool decoded = false;
    if (name[i] == '&') {
      for (const auto& [entity, ch] : kEntities) {
        if (name.substr(i, entity.size()) == entity) {
          out.push_back(ch);
          i += entity.size();
          decoded = true;
          break;
        }
      }
    }
    if (!decoded) {
      out.push_back(name[i]);
      ++i;
    }
  }
  return out;
}

// The template's own examples write "tool.function", and Glimmer 1.5 at times
// uses a plain tool's name as its own group: "read.read" for "read". No client
// has a tool of that name. It becomes "read" only when "read" is offered and
// "read.read" is not, alone or as a member of a group.
void UndoubleAtemName(std::string& name,
                      std::span<const tokenization::ChatTool> tools) {
  const std::size_t half = name.size() / 2;
  if (name.size() < 3 || name.size() % 2 == 0 || name[half] != '.')
    return;
  const auto whole = std::string_view(name);
  const auto single = whole.substr(0, half);
  if (single != whole.substr(half + 1))
    return;
  bool offered = false;
  for (const auto& tool : tools) {
    if (tool.name == whole)
      return;
    if (tool.is_namespace) {
      if (tool.name == single)
        for (const auto& member : tool.namespace_tools)
          if (member.name == single)
            return;
    } else if (tool.name == single) {
      offered = true;
    }
  }
  if (offered)
    name.resize(half);
}

// Glimmer at times leaves out what stands between a tool's name and its first
// parameter: "bash.command" for the tool "bash" and its parameter "command".
// The name becomes "bash" and the parameter is returned, only when "bash" is
// offered and declares "command", and nothing offered has the whole name.
std::optional<std::string> SplitAtemName(
    std::string& name, std::span<const tokenization::ChatTool> tools) {
  const auto dot = name.find('.');
  if (dot == std::string::npos || name.find_first_of("&\"<>") != name.npos)
    return std::nullopt;
  const auto whole = std::string_view(name);
  const tokenization::ChatTool* offered = nullptr;
  for (const auto& tool : tools) {
    if (tool.name == whole ||
        (tool.is_namespace && tool.name == whole.substr(0, dot)))
      return std::nullopt;
    if (tool.name == whole.substr(0, dot))
      offered = &tool;
  }
  if (offered == nullptr)
    return std::nullopt;
  const auto schema = TryParseJson(offered->parameters_json);
  const auto* object = schema ? ResolveToolSchema(*schema, *schema) : nullptr;
  const auto* properties = object ? object->find("properties") : nullptr;
  std::string key = name.substr(dot + 1);
  if (properties == nullptr || properties->find(key) == nullptr)
    return std::nullopt;
  name.resize(dot);
  return key;
}

std::size_t HeldLiteralPrefix(std::string_view text, std::string_view literal) {
  if (literal.size() < 2) {
    return 0;
  }
  const std::size_t maximum = std::min(text.size(), literal.size() - 1);
  for (std::size_t length = maximum; length > 0; --length) {
    if (literal.starts_with(text.substr(text.size() - length))) {
      return length;
    }
  }
  return 0;
}

// With `partial` the text goes on: a call that has not closed is reported as
// far as it is written.
void ParseAtemCalls(std::string_view text,
                    std::span<const tokenization::ChatTool> tools,
                    std::vector<ParsedToolCall>* calls, bool partial = false) {
  constexpr std::string_view kInvoke = "<atem:invoke name=\"";
  constexpr std::string_view kInvokeEnd = "</atem:invoke>";
  constexpr std::string_view kParam = "<atem:parameter name=\"";
  constexpr std::string_view kParamEnd = "</atem:parameter>";
  constexpr std::string_view kMessage = "<|message|>";
  // The model at times writes a control word where the name's tag should
  // close: `name="read<|message|><atem:parameter name=`. Returns the last byte
  // in front of the parameter, npos when something else stands there.
  const auto after_message = [&](std::size_t at) {
    if (!text.substr(at).starts_with(kMessage))
      return std::string_view::npos;
    at += kMessage.size();
    if (text.substr(at).starts_with("\">"))
      at += 2;
    const auto next = text.find_first_not_of(" \t\r\n", at);
    return next != std::string_view::npos &&
                   text.substr(next).starts_with(kParam)
               ? at - 1
               : std::string_view::npos;
  };
  std::size_t cursor = 0;
  while ((cursor = text.find(kInvoke, cursor)) != std::string_view::npos) {
    const auto name_begin = cursor + kInvoke.size();
    auto name_end = text.find_first_of("\"<", name_begin);
    auto body_begin = std::string_view::npos;
    if (name_end != std::string_view::npos && text[name_end] == '<') {
      body_begin = after_message(name_end);
      if (body_begin == std::string_view::npos)
        name_end = text.find('"', name_begin);
    }
    if (name_end == std::string_view::npos) {
      break;
    }
    if (body_begin == std::string_view::npos)
      body_begin = text.find('>', name_end);
    const auto close = text.find(kInvokeEnd, name_end);
    const bool open = partial && close == std::string_view::npos;
    const auto body_end = open ? text.size() : close;
    if (body_begin == std::string_view::npos ||
        body_end == std::string_view::npos || body_begin >= body_end) {
      cursor = name_end + 1;
      continue;
    }
    ParsedToolCall call;
    call.id = RandomId("call_");
    call.name = DecodeAtemName(text.substr(name_begin, name_end - name_begin));
    UndoubleAtemName(call.name, tools);
    auto body = text.substr(body_begin + 1, body_end - (body_begin + 1));
    std::string joined;
    if (const auto key = SplitAtemName(call.name, tools)) {
      const auto value_end = body.find(kParamEnd);
      const auto next = body.find(kParam);
      if (open && value_end == next)
        break;  // Neither came yet: the text can still turn out to be both.
      if (value_end < next) {
        joined.append(kParam).append(*key).append("\">").append(body);
        body = joined;
      }
    }
    // ATEM carries no type marker; the declared schema decides whether a
    // value stays a string, as for Qwen's XML-like arguments.
    std::optional<json::Value> schema;
    for (const auto& tool : tools) {
      if (tool.name == call.name) {
        schema = TryParseJson(tool.parameters_json);
        break;
      }
    }
    const auto* object = schema ? ResolveToolSchema(*schema, *schema) : nullptr;
    const auto* properties = object ? object->find("properties") : nullptr;
    // "grep.path" is the parameter "path" of the tool "grep", when that one is
    // declared and the other is not.
    const auto key_of = [&](std::string_view written) {
      std::string key = DecodeAtemName(written);
      const auto own = call.name.size() + 1;
      if (properties != nullptr && key.size() > own &&
          key.starts_with(call.name) && key[own - 1] == '.' &&
          properties->find(key) == nullptr &&
          properties->find(key.substr(own)) != nullptr)
        key.erase(0, own);
      return key;
    };
    std::size_t parameter = 0;
    while ((parameter = body.find(kParam, parameter)) !=
           std::string_view::npos) {
      const auto key_begin = parameter + kParam.size();
      const auto key_end = body.find('"', key_begin);
      const auto value_begin = body.find('>', key_begin);
      const auto value_end = body.find(kParamEnd, key_begin);
      if (key_end == std::string_view::npos ||
          value_begin == std::string_view::npos ||
          value_end == std::string_view::npos || value_begin > value_end) {
        break;
      }
      tokenization::ChatMessage::ToolArgument argument{
          .name = key_of(body.substr(key_begin, key_end - key_begin)),
          .value = std::string(
              body.substr(value_begin + 1, value_end - (value_begin + 1))),
          .is_string = true};
      const tokenization::QwenToolCallParameter scanned{
          .name = argument.name, .value = argument.value};
      tokenization::ChatMessage::ToolArgument typed = argument;
      if (schema &&
          InterpretQwenParameter(schema, properties, scanned, &typed)) {
        argument = std::move(typed);
      }
      // A value the schema rejects keeps its raw text (fail open).
      call.arguments.push_back(std::move(argument));
      parameter = value_end + kParamEnd.size();
    }
    if (open) {
      // The value still being written, if it can only be text.
      const auto key_begin = parameter == std::string_view::npos
                                 ? parameter
                                 : parameter + kParam.size();
      const auto key_end = body.find('"', key_begin);
      const auto value_begin = body.find('>', key_end);
      if (key_begin != std::string_view::npos &&
          key_end != std::string_view::npos &&
          value_begin != std::string_view::npos) {
        std::string name = key_of(body.substr(key_begin, key_end - key_begin));
        if (schema)
          name = QwenParameterName(properties, name);
        const auto* property = properties ? properties->find(name) : nullptr;
        auto value = body.substr(value_begin + 1);
        value.remove_suffix(HeldLiteralPrefix(value, kParamEnd));
        if (!name.empty() && (!property || StringOnly(*schema, *property)))
          PartialStringArgument(call, name, value);
      }
      if (!call.partial_arguments)
        call.partial_arguments = ArgumentsPrefix(call);
    }
    if (!call.name.empty()) {
      calls->push_back(std::move(call));
    }
    if (open)
      break;
    cursor = body_end + kInvokeEnd.size();
  }
}

// Fork channel markers. The generation prompt <|start|>assistant is not
// part of the generated text. <|eom|> continues the turn; <|eot|> ends it.
constexpr std::string_view kMuseStart = "<|start|>assistant";
constexpr std::string_view kMuseMessage = "<|message|>";
constexpr std::string_view kMuseEom = "<|eom|>";
constexpr std::string_view kMuseEot = "<|eot|>";
constexpr std::string_view kMuseTo = " to=";
constexpr std::string_view kAtemMarker = "<atem:function_calls>";

// Gemma 4 thought channel markers (models/gemma4/reasoning.hpp). The reply
// opens `<|channel>thought\n` and closes `<channel|>`; with thinking off the
// template closes an empty block in the prompt itself, so the reply carries
// neither.
constexpr std::string_view kGemma4Open = "<|channel>thought\n";
constexpr std::string_view kGemma4Close = "<channel|>";

// Inkling 2 assistant block stream (llama.cpp's
// common/parsers/inkling.cpp): every block opens with <|message_model|> and
// closes with <|end_message|>. Thinking and text blocks carry their channel
// tag; a tool block carries the bare tool name and the invoke tag with the
// {"name":...,"args":{...}} payload. Tool blocks are the last blocks of the
// turn, exactly as in llama.cpp's grammar.
constexpr std::string_view kInklingHeader = "<|message_model|>";
constexpr std::string_view kInklingThinking = "<|content_thinking|>";
constexpr std::string_view kInklingText = "<|content_text|>";
constexpr std::string_view kInklingInvoke = "<|content_invoke_tool_json|>";
constexpr std::string_view kInklingEnd = "<|end_message|>";

// The start of a channel message: `<|start|>assistant to=NAME<|message|>`.
// The start is optional, because the prompt writes the first one, and so is
// the recipient.
struct MuseHeader {
  enum class Kind : std::uint8_t {
    kNeedMore,   // the text may still grow into a header
    kNotHeader,  // the text is a body that has no header
    kHeader,
    kBroken,  // another control tag ended the header before <|message|>
  };
  Kind kind{Kind::kNeedMore};
  std::size_t consumed{0};
  std::string recipient;
};

MuseHeader ReadMuseHeader(std::string_view text) {
  using Kind = MuseHeader::Kind;
  std::string_view view = text;
  if (view.starts_with(kMuseStart)) {
    view.remove_prefix(kMuseStart.size());
  } else if (kMuseStart.starts_with(text)) {
    return {};
  }
  // " to=NAME", or as much of it as the model wrote.
  std::size_t written = 0;
  while (written < view.size() && written < kMuseTo.size() &&
         view[written] == kMuseTo[written]) {
    ++written;
  }
  std::string recipient;
  if (written == kMuseTo.size()) {
    const auto tag = view.find("<|", written);
    if (tag == std::string_view::npos) {
      return {};
    }
    // The template never writes whitespace around a recipient; a model that
    // does (" self") still names that recipient, not a tool.
    recipient = Trim(view.substr(written, tag - written));
    view.remove_prefix(tag);
  } else {
    view.remove_prefix(written);
  }
  const std::size_t consumed = text.size() - view.size();
  if (view.starts_with(kMuseMessage)) {
    return {.kind = Kind::kHeader,
            .consumed = consumed + kMuseMessage.size(),
            .recipient = std::move(recipient)};
  }
  if (view.starts_with(kMuseEom) || view.starts_with(kMuseEot) ||
      (consumed > 0 && view.starts_with(kMuseStart))) {
    return {.kind = Kind::kBroken, .consumed = consumed};
  }
  for (const auto tag : {kMuseMessage, kMuseEom, kMuseEot, kMuseStart}) {
    if (tag.starts_with(view)) {
      return {};
    }
  }
  return {.kind = Kind::kNotHeader};
}

// Reads a reply that is written as channel messages and says of every byte
// whether it is thought, answer or framing. The buffered parse and the stream
// filter both read replies through it, so they cannot disagree.
//
// to=self is the thought. to=user and a message without a recipient are the
// answer. to=commentary is text for the user beside a call. Any other
// recipient is a tool when tools are offered, else its body is answer text. A
// tool can be named user or commentary: a message to it is a call when it
// begins like one.
// With thinking off a thought is never shown: the reply goes on after it. Only
// when the model addressed the last and only message of its turn to itself is
// that message the answer.
class MuseReader {
public:
  struct Options {
    bool thinking{false};
    bool tools{false};
    /// The answer is a JSON document: no other text may stand in it.
    bool json{false};
    /// The prompt wrote the answer's header, so the reply starts in its body.
    bool answer_opened{false};
    /// Tools of these names are offered.
    bool user_tool{false};
    bool commentary_tool{false};
  };
  /// `emit` bytes at the front of the text are shown as thought or answer,
  /// after `lead`; the `drop` bytes behind them are not shown.
  struct Step {
    std::string_view lead;
    std::size_t emit{0};
    std::size_t drop{0};
    bool thought{false};
    /// The dropped bytes are the message to a tool.
    bool tool{false};
    /// There is nothing more to read until more text comes.
    bool done{false};
  };

  MuseReader() = default;
  explicit MuseReader(const Options& options)
      : options_(options),
        state_(options.answer_opened ? State::kOpened : State::kHeader) {}

  /// Whether the text read last is a shown thought.
  [[nodiscard]] bool in_thought() const {
    return state_ == State::kBody && part_ == Part::kThought;
  }

  /// Reads the front of `text`, everything not consumed so far. The last call
  /// is `final`; `cut` says that the token limit ended the reply there.
  Step Next(std::string_view text, bool final, bool cut) {
    if (state_ == State::kDone) {
      return {.drop = text.size(), .done = true};
    }
    if (state_ == State::kOpened) {
      if (!final && text.size() < kMuseStart.size() &&
          kMuseStart.starts_with(text)) {
        return {.done = true};
      }
      state_ = State::kHeader;
      if (!text.starts_with(kMuseStart)) {
        Open(Part::kAnswer, false);
      }
      return {};
    }
    if (state_ == State::kHeader) {
      auto header = ReadMuseHeader(text);
      using Kind = MuseHeader::Kind;
      if (header.kind == Kind::kNeedMore) {
        if (!final) {
          return {.done = true};
        }
        // A header that never completed is framing. Only a whole reply of a
        // few bytes that merely could have become one is text.
        if (cut || read_ || text.empty() || text.starts_with(kMuseStart) ||
            text.starts_with(kMuseTo)) {
          state_ = State::kDone;
          return {.drop = text.size(), .done = true};
        }
        header.kind = Kind::kNotHeader;
      }
      if (header.kind == Kind::kHeader) {
        OpenFor(header.recipient);
      } else if (header.kind == Kind::kNotHeader) {
        Open(Part::kAnswer, false);
      } else if (!text.substr(header.consumed).starts_with(kMuseStart)) {
        Open(Part::kDropped, false);
      }
      return {.drop = header.consumed};
    }
    if (state_ == State::kCallOrText) {
      constexpr auto start = tokenization::kGlimmerCallStart;
      const bool begins = start.starts_with(text);
      if (begins && !final) {
        return {.done = true};
      }
      if (text.starts_with(start) || (begins && cut && !text.empty())) {
        Open(Part::kTool, false);
      } else {
        OpenText(recipient_);
      }
      return {};
    }
    return Body(text, final, cut);
  }

private:
  enum class State : std::uint8_t {
    kOpened,
    kHeader,
    /// In front of the body of a message to `recipient_`, a tool's name too.
    kCallOrText,
    kBody,
    kDone,
  };
  enum class Part : std::uint8_t {
    kThought,
    kAnswer,
    kTool,
    kDropped,
    /// A thought although thinking is off.
    kHidden,
  };

  void Open(Part part, bool aside) {
    state_ = State::kBody;
    part_ = part;
    aside_ = aside;
    opened_ = false;
    read_ = true;
    if (part == Part::kTool) {
      answered_ = true;
    }
  }

  void OpenFor(std::string_view recipient) {
    if ((options_.user_tool && recipient == "user") ||
        (options_.commentary_tool && recipient == "commentary")) {
      state_ = State::kCallOrText;
      recipient_ = recipient;
    } else {
      OpenText(recipient);
    }
  }

  void OpenText(std::string_view recipient) {
    const bool commentary = recipient == "commentary";
    if (recipient == "self") {
      Open(options_.thinking ? Part::kThought : Part::kHidden, false);
    } else if (recipient.empty() || recipient == "user") {
      Open(Part::kAnswer, false);
    } else if (options_.tools && !commentary) {
      Open(Part::kTool, false);
    } else if (options_.json) {
      Open(options_.thinking ? Part::kThought : Part::kDropped, commentary);
    } else {
      Open(Part::kAnswer, commentary);
    }
  }

  // Shows `size` bytes of the current body. Text for the user beside a call
  // is a paragraph of its own; other bodies follow each other as written.
  void Show(std::size_t size, Step* step) {
    if (size == 0) {
      return;
    }
    const bool thought = part_ == Part::kThought;
    auto& last = thought ? last_thought_ : last_answer_;
    if (!opened_ && last && (aside_ || *last == Shown::kAside)) {
      step->lead = "\n\n";
    }
    opened_ = true;
    last = aside_ ? Shown::kAside : Shown::kPlain;
    answered_ |= !thought;
    step->emit = size;
    step->thought = thought;
  }

  Step Body(std::string_view text, bool final, bool cut) {
    Step step;
    const auto end = std::min(text.find(kMuseEom), text.find(kMuseEot));
    const bool ended = end != std::string_view::npos;
    const bool turn_ends =
        ended ? text.substr(end).starts_with(kMuseEot) : final && !cut;
    if (!ended && !final && part_ == Part::kHidden) {
      return {.done = true};
    }
    if (part_ == Part::kHidden && turn_ends && !answered_) {
      part_ = Part::kAnswer;
    }
    const bool shown = part_ == Part::kThought || part_ == Part::kAnswer;
    std::size_t size = ended ? end : text.size();
    std::size_t held = 0;
    if (!ended) {
      // The tail may still grow into a tag. At the token limit it is the
      // start of one, except in a thought, which keeps its text as written.
      for (const auto tag : {kMuseEom, kMuseEot, kAtemMarker}) {
        held = std::max(held, HeldLiteralPrefix(text, tag));
      }
      if (final && (!cut || part_ == Part::kThought)) {
        held = 0;
      }
      size -= held;
    }
    if (shown) {
      Show(size, &step);
    }
    step.drop = (shown ? 0 : size) + (final ? held : 0);
    step.tool = part_ == Part::kTool;
    if (ended) {
      step.drop += kMuseEom.size();
      static_assert(kMuseEom.size() == kMuseEot.size());
      state_ = turn_ends ? State::kDone : State::kHeader;
      return step;
    }
    step.done = true;
    return step;
  }

  enum class Shown : std::uint8_t { kPlain, kAside };

  Options options_;
  State state_{State::kHeader};
  Part part_{Part::kAnswer};
  std::string recipient_;
  /// The body is text beside a call, and its first byte was shown.
  bool aside_{false};
  bool opened_{false};
  /// A message was read; the reply holds an answer or a call.
  bool read_{false};
  bool answered_{false};
  std::optional<Shown> last_thought_;
  std::optional<Shown> last_answer_;
};

MuseReader::Options MuseReplyOptions(
    TextGenerationBackend::InitialOutputState initial,
    std::span<const tokenization::ChatTool> offered, bool json) {
  const bool tools = !offered.empty();
  const auto has = [&](std::string_view name) {
    return std::ranges::any_of(
        offered, [&](const auto& tool) { return tool.name == name; });
  };
  const bool thinking =
      initial == TextGenerationBackend::InitialOutputState::kReasoning;
  // With tools offered the prompt leaves the recipient to the model, and the
  // server puts the part of the header it wrote back in front of the text.
  return {.thinking = thinking,
          .tools = tools,
          .json = json,
          .answer_opened = !thinking && !tools,
          .user_tool = has("user"),
          .commentary_tool = has("commentary")};
}

// A reply the token limit cut after a call can end in the first bytes of the
// next call's marker or of a closer. The parser recognises whole tags only,
// so it reports those bytes as prose; they are framing. Drops them, and the
// line break between two calls with them.
void DropCutCallFraming(std::string* text,
                        std::span<const std::string_view> markers,
                        std::span<const std::string_view> closers) {
  std::size_t bytes = 0;
  for (const auto marker : markers)
    bytes = std::max(bytes, HeldLiteralPrefix(*text, marker));
  for (const auto closer : closers)
    bytes = std::max(bytes, HeldLiteralPrefix(*text, closer));
  text->resize(text->size() - bytes);
  if (Trim(*text).empty())
    text->clear();
}

// Every <|...|> tag the Inkling template parser knows. At the end of a
// generation that stops for length, a trailing fragment of any of these is a
// cut-off tag, never client prose: the end-of-generation flush drops it,
// never emitting it as content or as tool-call text (streaming and
// non-streaming alike).
constexpr std::string_view kInklingTags[] = {kInklingHeader, kInklingThinking,
                                             kInklingText, kInklingInvoke,
                                             kInklingEnd};

// Length of the longest suffix of `text` that is a proper prefix of an
// Inkling tag: bytes still held as a possible partial special tag.
std::size_t InklingPartialTagHeld(std::string_view text) {
  std::size_t held = 0;
  for (const std::string_view tag : kInklingTags) {
    held = std::max(held, HeldLiteralPrefix(text, tag));
  }
  return held;
}

// Drops a trailing partial Inkling tag, if any.
std::string_view StripInklingPartialTag(std::string_view text) {
  return text.substr(0, text.size() - InklingPartialTagHeld(text));
}

// True when `body` is the whole or the start of an offered tool's name: a
// tool block that was cut before its payload tag. The name is trimmed the
// way ParseInklingToolBlock trims it.
bool IsInklingToolNameStart(std::string_view body,
                            std::span<const tokenization::ChatTool> tools) {
  body = Trim(body);
  return !body.empty() && std::ranges::any_of(tools, [&](const auto& tool) {
    return std::string_view(tool.name).starts_with(body);
  });
}

// Splits a whole channel reply with MuseReader and reads the calls of its tool
// messages. `final` and `cut` as in MuseReader::Next.
ParsedGeneration ParseMuseGeneration(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool json_answer, bool enforce_required,
    bool final, bool cut) {
  ParsedGeneration parsed;
  const auto offered = choice == ChatRequest::ToolChoice::kNone
                           ? std::span<const tokenization::ChatTool>{}
                           : tools;
  MuseReader reader(
      MuseReplyOptions(initial_output_state, offered, json_answer));
  std::string_view rest = raw;
  while (true) {
    const auto step = reader.Next(rest, final, cut);
    auto& shown = step.thought ? parsed.reasoning_content : parsed.text;
    shown.append(step.lead).append(rest.substr(0, step.emit));
    const auto skipped = rest.substr(step.emit, step.drop);
    if (step.tool) {
      ParseAtemCalls(skipped, tools, &parsed.tool_calls);
    }
    rest.remove_prefix(step.emit + step.drop);
    if (step.done) {
      break;
    }
  }
  std::erase_if(parsed.tool_calls, [&](const auto& call) {
    return !KeepCall(call, tools, choice);
  });
  if (!parsed.tool_calls.empty()) {
    parsed.hide_tool_markup = true;
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

constexpr std::string_view kLfm2CallStart = "<|tool_call_start|>";
constexpr std::string_view kLfm2CallEnd = "<|tool_call_end|>";

// LFM2: the token limit ended the reply inside a call block. The parser
// returns an unclosed block as prose, which is right for a reply that ended
// by itself or at a stop sequence; at a token-limit cut it is an unfinished
// call, neither call nor prose. Drops it; the stream has sent the white space
// in front of it.
void DropCutLfm2Block(ParsedGeneration* generated) {
  const auto open = generated->text.rfind(kLfm2CallStart);
  if (open == std::string::npos ||
      generated->text.find(kLfm2CallEnd, open) != std::string::npos) {
    return;
  }
  generated->text.resize(open);
  generated->hide_tool_markup = true;
}

// LFM2: pythonic tool calls from the pinned LFM2.5 template
// (<|tool_call_start|>[f(a='x')]<|tool_call_end|>). Runs the stock content /
// reasoning split with no tool recognition, then converts each well-formed
// block into ParsedToolCalls. A block that does not parse stays in content
// unchanged (fail closed, never a partial call).
ParsedGeneration ParseLfm2Generation(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial) {
  constexpr std::string_view kStart = kLfm2CallStart;
  constexpr std::string_view kEnd = kLfm2CallEnd;
  std::string prefixed;
  std::string_view text = raw;
  if (choice == ChatRequest::ToolChoice::kRequired && !tools.empty()) {
    // LFM2: the render prefills `<|tool_call_start|>` when a call is
    // required (the model writes the "[" and the name itself: the vocabulary
    // merges them, e.g. "[get"); restore it so the post-process sees a
    // complete block.
    prefixed = std::string(kStart);
    prefixed.append(raw);
    text = prefixed;
  }
  ParsedGeneration parsed =
      ParseGeneration(text, initial_output_state, {}, choice, false, markers,
                      closers, quotes, partial);
  const bool tools_offered =
      choice != ChatRequest::ToolChoice::kNone && !tools.empty();
  if (!tools_offered) {
    return parsed;
  }
  // The text in front of a call keeps its white space: the stream has sent it
  // by then. A call inside a quotation is text.
  std::string content;
  content.reserve(parsed.text.size());
  const std::string_view answer = parsed.text;
  QuoteTracker call_quotes;
  call_quotes.Reset(answer);
  std::size_t copied = 0;
  for (std::size_t cursor = 0;;) {
    const std::size_t begin = answer.find(kStart, cursor);
    if (begin == std::string_view::npos)
      break;
    const std::size_t body = begin + kStart.size();
    if (call_quotes.QuotedAt(begin) ||
        (partial && call_quotes.UnclosedAt(begin))) {
      cursor = body;
      continue;
    }
    const std::size_t close = answer.find(kEnd, body);
    if (close == std::string_view::npos)
      break;
    cursor = close + kEnd.size();
    const auto calls =
        ParseLfm2PythonicCalls(answer.substr(body, close - body));
    if (!calls.has_value())
      continue;
    for (const auto& call : *calls) {
      ParsedToolCall tool;
      tool.id = RandomId("call_");
      tool.name = call.name;
      tool.arguments = call.arguments;
      parsed.tool_calls.push_back(std::move(tool));
    }
    content.append(answer.substr(copied, begin - copied));
    // The marks in a call's arguments quote nothing behind it.
    call_quotes.Reset(answer, cursor);
    copied =
        std::min(answer.find_first_not_of(" \t\r\n", cursor), answer.size());
  }
  content.append(answer.substr(copied));
  parsed.text = std::move(content);
  std::erase_if(parsed.tool_calls, [&](const auto& call) {
    return !KeepCall(call, tools, choice);
  });
  if (!parsed.tool_calls.empty()) {
    parsed.hide_tool_markup = true;
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

// Validates one Inkling 2 tool block body (the bytes between <|message_model|>
// and <|end_message|>). Returns true for NAME<|content_invoke_tool_json|> with
// a {"name":string,"args":object} payload and a non-empty name, filling in
// the call name and arguments with string/non-string values split the way
// ArgumentsJson re-serializes them. The payload names the call: the template
// renders the same name in the header, but a model sometimes writes another
// verb there ("read" before {"name":"edit"}), and the payload is the call it
// committed to. Shared by the buffered parse and the streaming filter so both
// transports accept exactly the same blocks.
bool ParseInklingToolBlock(
    std::string_view body, std::string* call_name,
    std::vector<tokenization::ChatMessage::ToolArgument>* arguments) {
  const std::size_t invoke = body.find(kInklingInvoke);
  if (invoke == std::string_view::npos) {
    return false;
  }
  const std::string name(Trim(body.substr(0, invoke)));
  if (name.empty()) {
    return false;
  }
  const auto json = TryParseJson(body.substr(invoke + kInklingInvoke.size()));
  const auto* obj_name = json ? json->find("name") : nullptr;
  const auto* args = json ? json->find("args") : nullptr;
  if (!json || !json->is_object() || !obj_name || !obj_name->is_string() ||
      obj_name->str().empty() || !args || !args->is_object()) {
    return false;
  }
  *call_name = obj_name->get_str();
  arguments->clear();
  for (const auto& [key, value] : args->members()) {
    if (value.is_string()) {
      arguments->push_back(
          {.name = key, .value = value.get_str(), .is_string = true});
    } else {
      arguments->push_back(
          {.name = key, .value = value.dump(), .is_string = false});
    }
  }
  return true;
}

// Where the tag that ends a tool block stands in `payload`, the text behind
// <|content_invoke_tool_json|>, or npos. A tag inside a string of the JSON is
// an argument, such as a file that quotes this model's template, so the one
// behind the object counts. An object that never closes ends at the first tag
// if the reply stops or goes on with another block there; `final` says that no
// more text follows, and before that the block stays open. Shared by the
// buffered parse and the streaming filter.
std::size_t InklingCallEnd(std::string_view payload, bool final) {
  const std::size_t first = payload.find(kInklingEnd);
  if (first == std::string_view::npos || !TrimLeading(payload).starts_with('{'))
    return first;
  std::size_t depth = 0;
  bool quoted = false;
  for (std::size_t i = payload.find('{'); i < payload.size(); ++i) {
    const char c = payload[i];
    if (quoted) {
      if (c == '\\')
        ++i;
      else if (c == '"')
        quoted = false;
    } else if (c == '"') {
      quoted = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}' && --depth == 0) {
      const std::size_t end = payload.find(kInklingEnd, i);
      // A quote too many can hide the end of a broken object, and the scan
      // then runs into the next block.
      return end == std::string_view::npos ||
                     TryParseJson(payload.substr(0, end))
                 ? end
                 : first;
    }
  }
  const auto rest = payload.substr(first + kInklingEnd.size());
  return final && (rest.empty() || rest.starts_with(kInklingHeader))
             ? first
             : std::string_view::npos;
}

// The same for the text behind <|message_model|>, whatever block it opens.
std::size_t InklingBlockEnd(std::string_view body, bool tools_offered,
                            bool final) {
  const std::size_t end = body.find(kInklingEnd);
  const std::size_t invoke = body.find(kInklingInvoke);
  if (!tools_offered || invoke >= end || body.starts_with(kInklingThinking) ||
      body.starts_with(kInklingText))
    return end;
  const std::size_t payload = invoke + kInklingInvoke.size();
  const std::size_t call = InklingCallEnd(body.substr(payload), final);
  return call == std::string_view::npos ? call : payload + call;
}

// Inkling 2 assistant block stream (reference: llama.cpp
// common/parsers/inkling.cpp). Each block opens with <|message_model|> and
// closes with <|end_message|>:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
// Thinking blocks accumulate to reasoning_content, text blocks to content,
// tool blocks to tool_calls (ids like the other families). Several blocks per
// turn are the norm. Tool blocks are the last blocks of the turn: once one is
// accepted, a later thinking/text block ends the turn and the remainder is
// dropped, exactly where llama.cpp's `blocks + optional(tool_calls)` grammar
// stops. Anything else fail-closes to content unchanged (never a partial
// call): prose outside blocks, unknown block kinds, and tool blocks whose
// payload is not {"name":string,"args":object}. A required call with no valid
// call is the same kToolChoiceUnsatisfied error the other families report.
// In partial mode only complete (END-closed) blocks are consumed; the held
// tail is re-parsed when the next piece arrives, so chunk boundaries inside
// tags or JSON never emit a partial block.
// With `json` the grammar ends the reply with the JSON answer, bare or in a
// text block: all of it is the client's data, a tag inside a string too.
ParsedGeneration ParseInklingGeneration(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required, bool partial,
    bool json) {
  ParsedGeneration parsed;
  const bool tools_offered =
      choice != ChatRequest::ToolChoice::kNone && !tools.empty();
  bool tool_seen = false;
  std::size_t pos = 0;
  if (json && !raw.starts_with(kInklingHeader)) {
    if (!partial)
      parsed.text = raw;
    pos = raw.size();
  }
  while (pos < raw.size()) {
    const std::size_t header = raw.find(kInklingHeader, pos);
    if (header == std::string_view::npos) {
      break;
    }
    // Prose outside blocks is content, as in the stock parser. In partial
    // mode it is still emitted by the streaming filter from its own buffer;
    // this function's text is authoritative only on the final parse.
    parsed.text.append(raw.substr(pos, header - pos));
    const std::size_t body_begin = header + kInklingHeader.size();
    if (json && !tool_seen &&
        raw.substr(body_begin).starts_with(kInklingText)) {
      if (partial)
        break;
      auto answer = raw.substr(body_begin + kInklingText.size());
      if (answer.ends_with(kInklingEnd))
        answer.remove_suffix(kInklingEnd.size());
      parsed.text.append(answer);
      pos = raw.size();
      break;
    }
    // A block with no END is a length cut (partial mode holds it instead).
    const std::size_t closed =
        InklingBlockEnd(raw.substr(body_begin), tools_offered, !partial);
    const bool truncated = closed == std::string_view::npos;
    std::size_t end;
    // True only when the unterminated block runs to the end of the
    // generation: cut-off framing and tool-call text are dropped there,
    // never emitted as content or as a call.
    bool block_to_end = false;
    if (!truncated) {
      end = body_begin + closed;
    } else if (partial) {
      // Unterminated block: hold everything from its header for the next
      // piece. The prose above stays, matching the final re-parse.
      break;
    } else if (const std::size_t next = raw.find(kInklingHeader, body_begin);
               next != std::string_view::npos) {
      // Length-cut inside a block, but a later header starts a new block:
      // don't swallow it into this body. Not the end of the generation, so
      // the block fail-closes to content exactly as a closed one does.
      end = next;
    } else {
      // Length-cut at the end of the generation: the rest is the final body.
      end = raw.size();
      block_to_end = true;
    }
    std::string_view body = raw.substr(body_begin, end - body_begin);
    if (truncated) {
      // A trailing partial special tag is cut-off framing, never prose.
      body = StripInklingPartialTag(body);
    }
    const std::size_t block_end = truncated ? end : end + kInklingEnd.size();
    const std::string_view block = raw.substr(header, block_end - header);
    if (body.starts_with(kInklingThinking)) {
      if (tool_seen) {
        pos = raw.size();  // The rest is dropped, never re-read as the tail.
        break;             // The turn ended where llama.cpp's grammar stops.
      }
      parsed.reasoning_content.append(body.substr(kInklingThinking.size()));
    } else if (body.starts_with(kInklingText)) {
      if (tool_seen) {
        pos = raw.size();  // The rest is dropped, never re-read as the tail.
        break;             // The turn ended where llama.cpp's grammar stops.
      }
      parsed.text.append(body.substr(kInklingText.size()));
    } else if (tools_offered &&
               body.find(kInklingInvoke) != std::string_view::npos) {
      std::string call_name;
      std::vector<tokenization::ChatMessage::ToolArgument> arguments;
      if (!ParseInklingToolBlock(body, &call_name, &arguments)) {
        if (block_to_end) {
          // Length-cut inside the tool-call JSON: the payload is incomplete
          // so no call is emitted, and the framing is tool-call text, never
          // client prose, so nothing lands in content either.
        } else {
          // Malformed tool JSON fail-closes to content, never a partial call.
          parsed.text.append(block);
        }
      } else {
        ParsedToolCall call;
        call.id = RandomId("call_");
        call.name = std::move(call_name);
        call.arguments = std::move(arguments);
        parsed.tool_calls.push_back(std::move(call));
        tool_seen = true;
      }
    } else if (block_to_end &&
               (Trim(body).empty() ||
                (tools_offered && IsInklingToolNameStart(body, tools)))) {
      // Length cut on a bare block header, or inside a tool block's name
      // before its payload tag: cut-off framing with no payload, so no call
      // is emitted and nothing lands in content.
    } else {
      // Unknown block kind (or tool syntax with no tools offered): content.
      // A trailing partial tag of a length cut is still cut-off framing.
      parsed.text.append(truncated ? StripInklingPartialTag(block) : block);
    }
    pos = block_end;
  }
  if (pos < raw.size() && !partial) {
    // Trailing text after the last block is prose, and prose is content, as
    // the streaming filter emits it. A trailing partial special tag is
    // cut-off framing. (A block that ended the turn after a tool call has
    // already moved pos to the end, so its remainder is never read here.)
    const std::string_view tail = StripInklingPartialTag(raw.substr(pos));
    if (!tail.empty()) {
      parsed.text.append(tail);
    }
  }
  std::erase_if(parsed.tool_calls, [&](const auto& call) {
    return !KeepCall(call, tools, choice);
  });
  if (!parsed.tool_calls.empty()) {
    parsed.hide_tool_markup = true;
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

// Visible content of a North span: text-block bodies, plus bytes that sit
// outside those blocks (between <|END_TEXT|> and the next tag, and a raw
// tail). Action markup stays in the span when the caller left it there.
std::string NorthTextContent(std::string_view span) {
  std::string out;
  std::size_t pos = 0;
  while (pos < span.size()) {
    const auto open = span.find(kNorthTextOpen, pos);
    const auto close = span.find(kNorthTextClose, pos);
    if (open == std::string_view::npos && close == std::string_view::npos) {
      out.append(span.substr(pos));
      break;
    }
    if (open != std::string_view::npos &&
        (close == std::string_view::npos || open < close)) {
      out.append(span.substr(pos, open - pos));
      pos = open + kNorthTextOpen.size();
      const auto end = span.find(kNorthTextClose, pos);
      if (end == std::string_view::npos) {
        out.append(span.substr(pos));
        break;
      }
      out.append(span.substr(pos, end - pos));
      pos = end + kNorthTextClose.size();
      continue;
    }
    out.append(span.substr(pos, close - pos));
    pos = close + kNorthTextClose.size();
  }
  return out;
}

// North Mini Code (cohere2moe): the reply is thinking text up to the
// thinking close (or to an action opener, which ends thinking without
// one), then either a text block or an action block holding a JSON array
// of calls. A reply cut inside the action block completes no call, and
// its bytes are markup, never content.
ParsedGeneration ParseNorthGeneration(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required, bool partial) {
  ParsedGeneration parsed;
  const bool recognize_tools =
      !tools.empty() && choice != ChatRequest::ToolChoice::kNone;
  std::string_view rest = raw;

  if (initial_output_state ==
      TextGenerationBackend::InitialOutputState::kReasoning) {
    const auto think_end = rest.find(kNorthThinkClose);
    const auto action =
        recognize_tools ? rest.find(kNorthCallOpen) : std::string_view::npos;
    if (action < think_end) {
      parsed.reasoning_content = std::string(Trim(rest.substr(0, action)));
      rest = rest.substr(action);
    } else if (think_end != std::string_view::npos) {
      parsed.reasoning_content = std::string(Trim(rest.substr(0, think_end)));
      rest = rest.substr(think_end + kNorthThinkClose.size());
    } else {
      parsed.reasoning_content = std::string(Trim(rest));
      if (enforce_required && choice == ChatRequest::ToolChoice::kRequired) {
        throw TextGenerationError(
            TextGenerationErrorCode::kToolChoiceUnsatisfied,
            "model did not produce a declared tool call");
      }
      return parsed;
    }
  } else if (initial_output_state ==
             TextGenerationBackend::InitialOutputState::kAuto) {
    const auto leading = rest.find_first_not_of(" \t\r\n");
    if (leading != std::string_view::npos &&
        rest.substr(leading).starts_with("<|START_THINKING|>")) {
      rest =
          rest.substr(leading + std::string_view("<|START_THINKING|>").size());
      const auto think_end = rest.find(kNorthThinkClose);
      if (think_end == std::string_view::npos) {
        parsed.reasoning_content = std::string(Trim(rest));
        return parsed;
      }
      parsed.reasoning_content = std::string(Trim(rest.substr(0, think_end)));
      rest = rest.substr(think_end + kNorthThinkClose.size());
    }
  }

  if (!recognize_tools) {
    parsed.text = NorthTextContent(rest);
  } else {
    std::string_view cursor = rest;
    while (true) {
      const auto action = cursor.find(kNorthCallOpen);
      if (action == std::string_view::npos) {
        parsed.text.append(NorthTextContent(cursor));
        break;
      }
      parsed.text.append(NorthTextContent(cursor.substr(0, action)));
      parsed.hide_tool_markup = true;
      for (auto& scan :
           tokenization::ScanNorthToolCalls(cursor.substr(action))) {
        if (!scan.complete || scan.name.empty()) {
          continue;
        }
        const auto tool =
            std::ranges::find(tools, scan.name, &tokenization::ChatTool::name);
        if (tool == tools.end()) {
          continue;
        }
        bool required_present = true;
        if (const auto schema = TryParseJson(tool->parameters_json)) {
          if (const auto* required = schema->find("required");
              required != nullptr && required->is_array()) {
            const auto parameters = TryParseJson(scan.arguments_json);
            for (const auto& key : required->items()) {
              if (!key.is_string()) {
                continue;
              }
              if (!parameters.has_value() ||
                  parameters->find(key.get_str()) == nullptr) {
                required_present = false;
                break;
              }
            }
          }
        }
        if (!required_present) {
          continue;
        }
        ParsedToolCall call;
        call.id = RandomId("call_");
        call.name = scan.name;
        if (const auto parameters = TryParseJson(scan.arguments_json);
            parameters.has_value() && parameters->is_object()) {
          for (const auto& member : parameters->members()) {
            tokenization::ChatMessage::ToolArgument argument;
            argument.name = member.first;
            if (member.second.is_string()) {
              argument.is_string = true;
              argument.value = member.second.str();
            } else {
              argument.is_string = false;
              argument.value = member.second.dump();
            }
            call.arguments.push_back(std::move(argument));
          }
        }
        parsed.tool_calls.push_back(std::move(call));
      }
      const auto close = tokenization::FindNorthActionClose(
          cursor, action + kNorthCallOpen.size());
      if (close == std::string_view::npos) {
        break;
      }
      cursor = cursor.substr(close + kNorthCallClose.size());
    }
    (void)partial;
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

/// One past the closing quote of the ordinary string that opens at `at`, npos
/// when it does not end in front of the call's closing tag.
std::size_t Gemma4PlainStringEnd(std::string_view text, std::size_t at) {
  for (std::size_t i = at + 1; i < text.size(); ++i) {
    if (text[i] == '\\') {
      ++i;
    } else if (text[i] == '"') {
      return i + 1;
    } else if (text.substr(i).starts_with("<tool_call|>")) {
      break;
    }
  }
  return std::string_view::npos;
}

// Gemma 4 tool-call DSL, the values the template's format_argument writes
// with escape_keys=false: bare keys, `<|"|>`-quoted strings, bare numbers,
// true/false/null and nested {} / []. Strings carry no escape sequence, so
// they run to the next `<|"|>`. Whitespace around the framing is tolerated;
// anything else fails the parse.
bool Gemma4AtValueEnd(std::string_view text, std::size_t pos) {
  if (pos >= text.size()) {
    return true;
  }
  const char c = text[pos];
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',' ||
         c == '}' || c == ']' || c == '<';
}
// A doubled string delimiter carries no content: `<|"|>` right after a value
// that is followed only by closing brackets is framing, not a new string.
bool Gemma4SkipStrayDelimiter(std::string_view text, std::size_t& pos) {
  std::size_t at = pos;
  while (at < text.size() && (text[at] == ' ' || text[at] == '\t' ||
                              text[at] == '\n' || text[at] == '\r')) {
    ++at;
  }
  if (!text.substr(at).starts_with("<|\"|>")) {
    return false;
  }
  std::size_t after = at + 5;
  while (after < text.size() && (text[after] == ' ' || text[after] == '\t' ||
                                 text[after] == '\n' || text[after] == '\r')) {
    ++after;
  }
  if (after >= text.size() || text[after] == '}' || text[after] == ']') {
    pos = at + 5;
    return true;
  }
  return false;
}
struct Gemma4DslCursor {
  std::string_view text;
  std::size_t pos{0};

  void SkipSpace() {
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' ||
                                 text[pos] == '\n' || text[pos] == '\r')) {
      ++pos;
    }
  }
  bool Consume(std::string_view token) {
    SkipSpace();
    if (text.substr(pos).starts_with(token)) {
      pos += token.size();
      return true;
    }
    return false;
  }
  std::optional<std::string> Quoted() {
    if (!Consume("<|\"|>")) {
      return std::nullopt;
    }
    const std::size_t end = text.find("<|\"|>", pos);
    if (end == std::string_view::npos) {
      return std::nullopt;
    }
    std::string value(text.substr(pos, end - pos));
    pos = end + 5;
    return value;
  }
  /// An ordinary JSON string. The template has a mark of its own for strings,
  /// and the model at times writes plain quotes instead. A control character,
  /// and a backslash that starts no JSON escape (`\d` of a search pattern),
  /// count as they are written.
  std::optional<std::string> PlainQuoted() {
    SkipSpace();
    if (pos >= text.size() || text[pos] != '"') {
      return std::nullopt;
    }
    const std::size_t end = Gemma4PlainStringEnd(text, pos);
    if (end == std::string_view::npos) {
      return std::nullopt;
    }
    constexpr std::string_view kHex = "0123456789abcdefABCDEF";
    const std::string_view body = text.substr(pos + 1, end - pos - 2);
    std::string quoted = "\"";
    for (std::size_t i = 0; i < body.size(); ++i) {
      const auto byte = static_cast<unsigned char>(body[i]);
      if (byte < 0x20U) {
        quoted.append("\\u00").append(1, kHex[byte >> 4U]);
        quoted.push_back(kHex[byte & 15U]);
      } else if (body[i] != '\\') {
        quoted.push_back(body[i]);
      } else {
        const std::string_view rest = body.substr(i + 1);
        const bool escape =
            !rest.empty() && (std::string_view("\"\\/bfnrt").find(rest[0]) !=
                                  std::string_view::npos ||
                              (rest[0] == 'u' && rest.size() > 4 &&
                               rest.substr(1, 4).find_first_not_of(kHex) ==
                                   std::string_view::npos));
        quoted.push_back('\\');
        quoted.push_back(escape ? rest[0] : '\\');
        i += escape ? 1U : 0U;
      }
    }
    quoted.push_back('"');
    try {
      std::string value = json::parse(quoted).get_str();
      pos = end;
      return value;
    } catch (const std::exception&) {
      return std::nullopt;
    }
  }
  std::optional<std::string> BareKey() {
    SkipSpace();
    if (const auto quoted = Quoted()) {
      return quoted;
    }
    if (pos < text.size() && text[pos] == '"') {
      return PlainQuoted();
    }
    const std::size_t start = pos;
    while (pos < text.size() && text[pos] != ':' && text[pos] != ',' &&
           text[pos] != '}' && text[pos] != ']' && text[pos] != ' ' &&
           text[pos] != '\t' && text[pos] != '\n' && text[pos] != '\r' &&
           !text.substr(pos).starts_with("<|\"|>")) {
      ++pos;
    }
    if (pos == start) {
      return std::nullopt;
    }
    std::string key(text.substr(start, pos - start));
    SkipSpace();
    return key;
  }
  /// The colon behind a key. The model sometimes leaves it out in front of a
  /// quoted string, whose mark stands nowhere else: the key ends there, too.
  bool Assign() {
    if (Consume(":"))
      return true;
    SkipSpace();
    return text.substr(pos).starts_with("<|\"|>");
  }
  std::optional<json::Value> Number() {
    SkipSpace();
    const std::size_t start = pos;
    if (pos < text.size() && text[pos] == '-') {
      ++pos;
    }
    bool digits = false;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
      ++pos;
      digits = true;
    }
    if (digits && pos < text.size() && text[pos] == '.') {
      ++pos;
      bool fraction = false;
      while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
        ++pos;
        fraction = true;
      }
      if (!fraction) {
        return std::nullopt;
      }
    }
    if (digits && pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
      ++pos;
      if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
        ++pos;
      }
      bool exponent = false;
      while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
        ++pos;
        exponent = true;
      }
      if (!exponent) {
        return std::nullopt;
      }
    }
    if (!digits) {
      pos = start;
      return std::nullopt;
    }
    if (!Gemma4AtValueEnd(text, pos)) {
      pos = start;
      return std::nullopt;
    }
    try {
      return json::parse(text.substr(start, pos - start));
    } catch (const std::exception&) {
      return std::nullopt;
    }
  }

  std::optional<json::Value> Value(int depth) {
    if (depth > 32) {
      return std::nullopt;
    }
    SkipSpace();
    if (text.substr(pos).starts_with("true") &&
        Gemma4AtValueEnd(text, pos + 4)) {
      pos += 4;
      return json::Value(true);
    }
    if (text.substr(pos).starts_with("false") &&
        Gemma4AtValueEnd(text, pos + 5)) {
      pos += 5;
      return json::Value(false);
    }
    if (text.substr(pos).starts_with("null") &&
        Gemma4AtValueEnd(text, pos + 4)) {
      pos += 4;
      return json::Value();
    }
    if (auto quoted = Quoted()) {
      return json::Value(std::move(*quoted));
    }
    if (auto quoted = PlainQuoted()) {
      return json::Value(std::move(*quoted));
    }
    if (Consume("{")) {
      json::Value object = json::Value::object();
      SkipSpace();
      if (Consume("}")) {
        return object;
      }
      while (true) {
        const auto key = BareKey();
        if (!key || !Assign()) {
          return std::nullopt;
        }
        auto value = Value(depth + 1);
        if (!value) {
          return std::nullopt;
        }
        object[*key] = std::move(*value);
        if (Consume(",")) {
          continue;
        }
        if (Consume("}")) {
          return object;
        }
        if (Gemma4SkipStrayDelimiter(text, pos)) {
          if (Consume(",")) {
            continue;
          }
          if (Consume("}")) {
            return object;
          }
        }
        return std::nullopt;
      }
    }
    if (Consume("[")) {
      json::Value array = json::Value::array();
      SkipSpace();
      if (Consume("]")) {
        return array;
      }
      while (true) {
        auto item = Value(depth + 1);
        if (!item) {
          return std::nullopt;
        }
        array.push_back(std::move(*item));
        if (Consume(",")) {
          continue;
        }
        if (Consume("]")) {
          return array;
        }
        if (Gemma4SkipStrayDelimiter(text, pos)) {
          if (Consume(",")) {
            continue;
          }
          if (Consume("]")) {
            return array;
          }
        }
        return std::nullopt;
      }
    }
    return Number();
  }
};

constexpr std::string_view kGemma4CallOpen = "<|tool_call>call:";
constexpr std::string_view kGemma4CallClose = "<tool_call|>";
constexpr std::string_view kGemma4ChannelCallOpen = "<|channel>call:";
constexpr std::string_view kGemma4ChannelCallClose = "<channel|>";

/// The template's tool-RESULT opener. The model writes it after a call when
/// it expects the result next (`<|tool_response>...<tool_response|>` is the
/// frame the caller fills), so it ends the reply: everything from here on is
/// framing for a result the server has not produced.
constexpr std::string_view kGemma4ToolResponseOpen = "<|tool_response>";

/// Longest marker name accepted between the angle bars; a longer run is prose.
constexpr std::size_t kGemma4MarkerNameMax = 32;

bool Gemma4MarkerNameStart(char character) noexcept {
  return (character >= 'a' && character <= 'z') ||
         (character >= 'A' && character <= 'Z') || character == '_';
}

bool Gemma4MarkerNameChar(char character) noexcept {
  return Gemma4MarkerNameStart(character) ||
         (character >= '0' && character <= '9');
}

/// The template's control markers: `<|name>` openers (`<|tool_call>`,
/// `<|tool_response>`, `<|channel>`, `<|turn>`, the `<|"|>` string delimiter)
/// and `<name|>` closers (`<tool_call|>`, `<tool_response|>`, `<channel|>`,
/// `<turn|>`). They are framing and never belong in content or reasoning.
/// Returns the marker's length when one starts at `at`, 0 otherwise; with
/// `*undecided` set when the bytes at `at` could still grow into one (a
/// streaming caller holds them back until the next piece resolves them).
std::size_t Gemma4ControlMarkerAt(std::string_view text, std::size_t at,
                                  bool* undecided) {
  *undecided = false;
  if (at >= text.size() || text[at] != '<') {
    return 0;
  }
  const std::string_view rest = text.substr(at);
  if (rest.starts_with("<|")) {
    for (std::size_t i = 2; i < rest.size() && i - 2 < kGemma4MarkerNameMax;
         ++i) {
      const char character = rest[i];
      if (character == '>') {
        return i + 1;
      }
      if (character == '<' || character == '\n' || character == '\r') {
        return 0;
      }
    }
    *undecided = rest.size() < kGemma4MarkerNameMax + 2;
    return 0;
  }
  if (rest.size() < 2) {
    *undecided = true;  // A bare `<` at the end of the text.
    return 0;
  }
  if (!Gemma4MarkerNameStart(rest[1])) {
    return 0;
  }
  for (std::size_t i = 1; i < rest.size() && i - 1 < kGemma4MarkerNameMax;
       ++i) {
    const char character = rest[i];
    if (character == '|') {
      if (i + 1 >= rest.size()) {
        *undecided = true;  // `|` at the end: `|>` may follow.
        return 0;
      }
      return rest[i + 1] == '>' ? i + 2 : 0;
    }
    if (!Gemma4MarkerNameChar(character)) {
      return 0;
    }
  }
  *undecided = rest.size() < kGemma4MarkerNameMax + 1;
  return 0;
}

/// Drops every control marker from `text` (the buffered rule; the streaming
/// twin is Gemma4ControlFilter).
std::string Gemma4StripControlMarkers(std::string_view text) {
  std::string out;
  std::size_t cursor = 0;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t at = text.find('<', pos);
    if (at == std::string_view::npos) {
      break;
    }
    bool undecided = false;
    const std::size_t length = Gemma4ControlMarkerAt(text, at, &undecided);
    if (length == 0) {
      pos = at + 1;  // Prose, or a run that never became a marker.
      continue;
    }
    out.append(text.substr(cursor, at - cursor));
    cursor = at + length;
    pos = cursor;
  }
  out.append(text.substr(cursor));
  return out;
}

/// Streaming twin of Gemma4StripControlMarkers plus the reply's end at
/// `<|tool_response>`: a marker never reaches the reply, a tail that could
/// still become one is held back until the next piece resolves it, and once
/// the tool-response opener is seen `*cut` is set and every later byte is
/// dropped (both channel filters share the flag, so the reply ends in the
/// reasoning phase exactly as it does in the content phase).
class Gemma4ControlFilter {
public:
  explicit Gemma4ControlFilter(bool* cut) : cut_(cut) {}

  std::string Push(std::string_view text, bool final) {
    std::string emit;
    if (cut_ != nullptr && *cut_) {
      return emit;
    }
    held_.append(text);
    const std::size_t stop = held_.find(kGemma4ToolResponseOpen);
    const bool cut = stop != std::string::npos;
    const std::string_view view =
        cut ? std::string_view(held_).substr(0, stop) : std::string_view(held_);
    // A cut resolves every held byte, like the final flush does.
    const bool decide_all = final || cut;
    std::size_t cursor = 0;
    std::size_t pos = 0;
    std::size_t hold_at = std::string_view::npos;
    while (pos < view.size()) {
      const std::size_t at = view.find('<', pos);
      if (at == std::string_view::npos) {
        break;
      }
      bool undecided = false;
      const std::size_t length = Gemma4ControlMarkerAt(view, at, &undecided);
      if (length != 0) {
        emit.append(view.substr(cursor, at - cursor));
        cursor = at + length;
        pos = cursor;
        continue;
      }
      if (undecided && !decide_all) {
        hold_at = at;
        break;
      }
      pos = at + 1;
    }
    const std::size_t decided =
        hold_at == std::string_view::npos ? view.size() : hold_at;
    emit.append(view.substr(cursor, decided - cursor));
    if (cut) {
      held_.clear();
      if (cut_ != nullptr) {
        *cut_ = true;
      }
    } else {
      held_.erase(0, decided);
    }
    return emit;
  }

private:
  std::string held_;
  bool* cut_{nullptr};
};

/// One complete `<|tool_call>call:NAME{ARGS}<tool_call|>` block of the
/// content channel. `args` spans the DSL text between the braces.
struct Gemma4ToolCallBlock {
  std::size_t start{0};  // at the `<|tool_call>` opener
  std::string_view name;
  std::string_view args;
  std::size_t end{0};  // one past the closing tag
};

std::optional<std::vector<tokenization::ChatMessage::ToolArgument>>
Gemma4Arguments(std::string_view args);
/// Finds the first complete call block at or after `from`. The args braces
/// are matched with `<|"|>` spans and the ordinary strings that open where a
/// key or a value starts skipped, so a quoted `}` never ends the arguments.
/// Nullopt when there is no complete block (the opener may be unterminated or
/// the framing malformed).
std::optional<Gemma4ToolCallBlock> FindGemma4ToolCall(std::string_view content,
                                                      std::size_t from) {
  auto next_open = [&](std::size_t pos) {
    const std::size_t tool = content.find(kGemma4CallOpen, pos);
    const std::size_t channel = content.find(kGemma4ChannelCallOpen, pos);
    return std::min(tool, channel);
  };
  std::size_t at = next_open(from);
  while (at != std::string_view::npos) {
    const bool channel_open =
        content.substr(at, kGemma4ChannelCallOpen.size()) ==
        kGemma4ChannelCallOpen;
    const std::size_t name_start =
        at +
        (channel_open ? kGemma4ChannelCallOpen.size() : kGemma4CallOpen.size());
    const std::size_t brace = content.find('{', name_start);
    if (brace == std::string_view::npos) {
      return std::nullopt;
    }
    std::string_view name = content.substr(name_start, brace - name_start);
    if (name.find_first_of(" \t\r\n") != std::string_view::npos) {
      // Not `call:NAME{`: not a tool call the template would have written.
      at = next_open(at + 1);
      continue;
    }
    std::size_t depth = 0;
    std::size_t close = brace;
    bool in_string = false;
    char before = ' ';  // the last character outside of strings, no space
    for (std::size_t i = brace; i < content.size(); ++i) {
      if (in_string) {
        if (content.substr(i).starts_with("<|\"|>")) {
          in_string = false;
          i += 4;
        }
        continue;
      }
      if (content.substr(i).starts_with("<|\"|>")) {
        in_string = true;
        before = '"';
        i += 4;
        continue;
      }
      if (content[i] == '"' &&
          std::string_view("{[,:").find(before) != std::string_view::npos) {
        const std::size_t end = Gemma4PlainStringEnd(content, i);
        if (end != std::string_view::npos) {
          before = '"';
          i = end - 1;
          continue;
        }
      }
      if (std::string_view(" \t\r\n").find(content[i]) ==
          std::string_view::npos) {
        before = content[i];
      }
      if (content[i] == '{') {
        ++depth;
      } else if (content[i] == '}') {
        --depth;
        if (depth == 0) {
          close = i;
          break;
        }
      }
    }
    if (depth != 0) {
      // A doubled delimiter leaves the scan inside a string, and a bare
      // string value may hold unbalanced braces. Both shapes still end at a
      // `}` in front of the closing tag, so try those closes with the
      // argument reader that repairs them.
      const std::size_t tag_at = content.find(kGemma4CallClose, brace);
      if (tag_at != std::string_view::npos) {
        for (std::size_t c = brace; c < tag_at; ++c) {
          if (content[c] != '}') {
            continue;
          }
          const std::string_view between =
              content.substr(c + 1, tag_at - c - 1);
          constexpr std::string_view kAllowed = " \t\r\n'\"`}]):;,.";

          if (between.size() > 8 ||
              between.find_first_not_of(kAllowed) != std::string_view::npos) {
            continue;
          }
          const std::string_view args =
              content.substr(brace + 1, c - brace - 1);
          if (Gemma4Arguments(args).has_value()) {
            return Gemma4ToolCallBlock{at, name, args,
                                       tag_at + kGemma4CallClose.size()};
          }
        }
      }
      return std::nullopt;  // Unterminated arguments.
    }
    // Behind the brace the model at times writes a sign or two too many
    // (`}'}`, `}]`). The arguments are complete there, so a few signs in
    // front of the closing tag count for nothing. A letter or a digit does.
    constexpr std::size_t kStray = 8;
    const std::string_view behind = content.substr(close + 1);
    const std::size_t tag =
        std::min(behind.find_first_not_of(" \t\r\n'\"`}]):;,."), behind.size());
    std::size_t close_len = 0;
    if (tag <= kStray) {
      if (behind.substr(tag).starts_with(kGemma4CallClose)) {
        close_len = kGemma4CallClose.size();
      } else if (behind.substr(tag).starts_with(kGemma4ChannelCallClose)) {
        close_len = kGemma4ChannelCallClose.size();
      }
    }
    if (close_len == 0) {
      return std::nullopt;
    }
    return Gemma4ToolCallBlock{at, name,
                               content.substr(brace + 1, close - brace - 1),
                               close + 1 + tag + close_len};
  }
  return std::nullopt;
}

/// Where a call begins that `text`, the end of a reply, does not finish, its
/// size when there is none. `text` holds no complete call.
std::size_t Gemma4UnfinishedCall(std::string_view text) {
  constexpr std::string_view kTag = "<|tool_call>";
  if (const auto open = text.find(kGemma4CallOpen);
      open != std::string_view::npos)
    return open;
  const auto held = HeldLiteralPrefix(text, kGemma4CallOpen);
  return text.size() - (held < kTag.size() ? 0 : held);
}

/// The arguments DSL text as OpenAI arguments: the template writes the
/// member list INSIDE the call's braces (`key:VALUE,key:VALUE`, no enclosing
/// braces of its own), so this parses one `key:value` pair per member,
/// strings kept as strings and everything else carried as its JSON text.
std::optional<std::vector<tokenization::ChatMessage::ToolArgument>>
Gemma4Arguments(const std::string_view args) {
  Gemma4DslCursor cursor{args, 0};
  json::Value object = json::Value::object();
  cursor.SkipSpace();
  while (cursor.pos < args.size()) {
    const auto key = cursor.BareKey();
    if (!key.has_value() || !cursor.Assign()) {
      return std::nullopt;
    }
    cursor.SkipSpace();
    const std::size_t value_start = cursor.pos;
    auto value = cursor.Value(1);
    if (!value.has_value()) {
      cursor.pos = value_start;
      std::size_t end = std::string_view::npos;
      for (std::size_t comma = args.find(',', value_start);
           comma != std::string_view::npos; comma = args.find(',', comma + 1)) {
        Gemma4DslCursor probe{args, comma + 1};
        if (const auto next = probe.BareKey();
            next.has_value() && probe.Assign()) {
          end = comma;
          break;
        }
      }
      if (end == std::string_view::npos) {
        const std::string_view raw = Trim(args.substr(value_start));
        if (raw.empty() || raw.find("<|\"|>") != std::string_view::npos ||
            raw[0] == '"' || raw[0] == '<' || raw[0] == '{' || raw[0] == '[') {
          return std::nullopt;
        }
        object[*key] = json::Value(std::string(raw));
        cursor.pos = args.size();
        break;
      }
      const std::string_view raw =
          Trim(args.substr(value_start, end - value_start));
      if (raw.empty() || raw.find("<|\"|>") != std::string_view::npos ||
          raw[0] == '"' || raw[0] == '<' || raw[0] == '{' || raw[0] == '[') {
        return std::nullopt;
      }
      object[*key] = json::Value(std::string(raw));
      cursor.pos = end;
      if (!cursor.Consume(",")) {
        return std::nullopt;
      }
      continue;
    }
    object[*key] = std::move(*value);
    if (cursor.Consume(",")) {
      continue;
    }
    if (Gemma4SkipStrayDelimiter(args, cursor.pos)) {
      if (cursor.Consume(",")) {
        continue;
      }
    }
    break;
  }
  cursor.SkipSpace();
  if (cursor.pos != args.size()) {
    return std::nullopt;
  }
  std::vector<tokenization::ChatMessage::ToolArgument> arguments;
  for (const auto& member : object.members()) {
    tokenization::ChatMessage::ToolArgument argument;
    argument.name = member.first;
    if (member.second.is_string()) {
      argument.value = member.second.str();
      argument.is_string = true;
    } else {
      argument.value = member.second.dump();
      argument.is_string = false;
    }
    arguments.push_back(std::move(argument));
  }
  return arguments;
}

bool Gemma4IsDeclared(std::string_view name,
                      std::span<const tokenization::ChatTool> tools) {
  return std::ranges::any_of(
      tools, [&](const auto& tool) { return tool.name == name; });
}
// `call:tool_call{args:{...},id:REAL}` carries REAL in `id` and its arguments
// in `args`. Only when `tool_call` is not offered and REAL is.
bool Gemma4UnwrapToolCall(
    const std::string& outer,
    const std::vector<tokenization::ChatMessage::ToolArgument>& outer_args,
    std::span<const tokenization::ChatTool> tools, std::string* inner_name,
    std::vector<tokenization::ChatMessage::ToolArgument>* inner_args) {
  if (outer != "tool_call" || Gemma4IsDeclared(outer, tools) ||
      outer_args.size() != 2) {
    return false;
  }
  const tokenization::ChatMessage::ToolArgument* args = nullptr;
  const tokenization::ChatMessage::ToolArgument* id = nullptr;
  for (const auto& argument : outer_args) {
    if (argument.name == "args") {
      args = &argument;
    } else if (argument.name == "id") {
      id = &argument;
    } else {
      return false;
    }
  }
  if (args == nullptr || id == nullptr || args->is_string || !id->is_string ||
      !Gemma4IsDeclared(id->value, tools)) {
    return false;
  }
  json::Value inner_object;
  try {
    inner_object = json::parse(args->value);
  } catch (const std::exception&) {
    return false;
  }
  if (!inner_object.is_object()) {
    return false;
  }
  std::vector<tokenization::ChatMessage::ToolArgument> inner;
  for (const auto& member : inner_object.members()) {
    tokenization::ChatMessage::ToolArgument argument;
    argument.name = member.first;
    if (member.second.is_string()) {
      argument.value = member.second.str();
      argument.is_string = true;
    } else {
      argument.value = member.second.dump();
      argument.is_string = false;
    }
    inner.push_back(std::move(argument));
  }
  *inner_name = id->value;
  *inner_args = std::move(inner);
  return true;
}
// The envelope `call:tool_call{args,id}` unwrapped to the real call: the name
// and arguments in place, true when changed. The whole reply and the stream
// share it.
bool Gemma4UnwrapEnvelope(
    std::string* name,
    std::vector<tokenization::ChatMessage::ToolArgument>* args,
    std::span<const tokenization::ChatTool> tools) {
  if (name == nullptr || args == nullptr) {
    return false;
  }
  std::string inner_name;
  std::vector<tokenization::ChatMessage::ToolArgument> inner_args;
  if (!Gemma4UnwrapToolCall(*name, *args, tools, &inner_name, &inner_args)) {
    return false;
  }
  *name = std::move(inner_name);
  *args = std::move(inner_args);
  return true;
}

// The arguments of a Gemma 4 call that is still being written: `text` begins
// behind the call's opening brace. Members count once what follows them says
// that they ended; a string counts as far as it is written.
void Gemma4OpenArguments(std::string_view text, ParsedToolCall* call) {
  constexpr std::string_view kQuote = "<|\"|>";
  Gemma4DslCursor cursor{text, 0};
  while (true) {
    const auto key = cursor.BareKey();
    if (!key.has_value() || !cursor.Assign() ||
        std::ranges::any_of(call->arguments, [&](const auto& argument) {
          return argument.name == *key;
        }))
      break;
    cursor.SkipSpace();
    const auto rest = text.substr(std::min(cursor.pos, text.size()));
    if (rest.starts_with(kQuote) &&
        rest.find(kQuote, kQuote.size()) == std::string_view::npos) {
      const auto written = rest.substr(kQuote.size());
      PartialStringArgument(
          *call, *key,
          written.substr(0,
                         written.size() - HeldLiteralPrefix(written, kQuote)));
      return;
    }
    const auto value = cursor.Value(1);
    if (!value.has_value())
      break;
    cursor.SkipSpace();
    if (cursor.pos >= text.size() ||
        (text[cursor.pos] != ',' && text[cursor.pos] != '}'))
      break;
    call->arguments.push_back(
        {.name = *key,
         .value = value->is_string() ? value->get_str() : value->dump(),
         .is_string = value->is_string()});
    if (!cursor.Consume(","))
      break;
  }
  call->partial_arguments = ArgumentsPrefix(*call);
}

// Gemma 4 thought channel (see models/gemma4/reasoning.hpp): text before
// `<|channel>thought\n` and after `<channel|>` is content, the block body is
// reasoning. With thinking off the template closes an empty thought block in
// the prompt itself, so the reply carries no channel at all and splits as
// content; with thinking on the prompt OPENS the channel and the reply
// starts inside it (starts_in_thought: the model sometimes re-emits its own
// opening marker, which is skipped). The content channel's
// `<|tool_call>call:NAME{ARGS}<tool_call|>` blocks become OpenAI tool_calls
// (UnconstrainedNativeTools, no grammar); their bytes leave the content,
// everything between them stays content, and a block that never closes stays
// content byte for byte (the framing the model wrote but did not finish).
// Partial mode parses complete blocks only, so a streaming piece never
// reports a call the final parse would reject.
ParsedGeneration ParseGemma4Generation(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    bool starts_in_thought, bool partial, bool structured, bool continued) {
  // A constrained turn (response_format) splits the channels all the same:
  // the thought reaches reasoning_content exactly as in any other turn. Its
  // content channel is JSON the grammar guides, not framing the model
  // writes, so it stands as written, trimmed only: no end at the
  // tool-response opener, no control markers stripped from it and no call
  // scan, also when tools are offered, because the grammar leaves no room for
  // a call. A JSON string that spells `<|channel>` or `<|tool_call>` is data
  // and comes back byte for byte.
  if (!structured) {
    // The reply ends at the tool-response opener (the model asking for the
    // result it expects next): nothing after it is part of the answer.
    if (const std::size_t stop = raw.find(kGemma4ToolResponseOpen);
        stop != std::string_view::npos) {
      raw = raw.substr(0, stop);
    }
  }
  models::gemma4::ReasoningChannelParser parser;
  if (starts_in_thought) {
    parser.StartInThought();
  }
  ParsedGeneration parsed;
  std::string reasoning;
  std::string content;
  const auto classify =
      [&reasoning,
       &content](const models::gemma4::ReasoningChannelParser::Delta& delta) {
        reasoning.append(delta.reasoning);
        content.append(delta.content);
      };
  classify(parser.Push(raw));
  classify(parser.Finish());

  std::string content_text;
  if (structured) {
    // Data the grammar guides: the channel as the model wrote it.
    content_text = std::move(content);
  } else {
    std::size_t scanned = 0;
    while (true) {
      const auto block = FindGemma4ToolCall(content, scanned);
      if (!block.has_value()) {
        // Beside a complete call, one that is not is no text.
        const auto rest = std::string_view(content).substr(scanned);
        content_text.append(rest.substr(0, parsed.tool_calls.empty()
                                               ? rest.size()
                                               : Gemma4UnfinishedCall(rest)));
        break;
      }
      content_text.append(content.substr(scanned, block->start - scanned));
      const bool channel_open =
          block->start + kGemma4ChannelCallOpen.size() <= content.size() &&
          content.substr(block->start, kGemma4ChannelCallOpen.size()) ==
              kGemma4ChannelCallOpen;
      const bool channel_close =
          block->end >= kGemma4ChannelCallClose.size() &&
          content.substr(block->end - kGemma4ChannelCallClose.size(),
                         kGemma4ChannelCallClose.size()) ==
              kGemma4ChannelCallClose;
      if (channel_open || channel_close) {
        const bool declared = std::ranges::any_of(
            tools, [&](const auto& tool) { return tool.name == block->name; });
        QuoteTracker quotes;
        quotes.Reset(content);
        if (!declared || quotes.QuotedAt(block->start) ||
            quotes.UnclosedAt(block->start)) {
          content_text.append(
              content.substr(block->start, block->end - block->start));
          scanned = block->end;
          continue;
        }
      }
      auto arguments = Gemma4Arguments(block->args);
      if (!arguments.has_value()) {
        // Malformed arguments fail closed to content, never a partial call.
        content_text.append(
            content.substr(block->start, block->end - block->start));
        scanned = block->end;
        continue;
      }
      std::string call_name(block->name);
      std::vector<tokenization::ChatMessage::ToolArgument> call_args =
          std::move(*arguments);
      if (Gemma4UnwrapEnvelope(&call_name, &call_args, tools)) {
        QuoteTracker wrapper_quotes;
        wrapper_quotes.Reset(content);
        if (wrapper_quotes.QuotedAt(block->start) ||
            wrapper_quotes.UnclosedAt(block->start)) {
          content_text.append(
              content.substr(block->start, block->end - block->start));
          scanned = block->end;
          continue;
        }
      }
      ParsedToolCall call;
      call.id = RandomId("call_");
      call.name = std::move(call_name);
      call.arguments = std::move(call_args);
      parsed.tool_calls.push_back(std::move(call));
      scanned = block->end;
    }
  }
  // The template's control markers (`<|tool_call>`, `<tool_call|>`,
  // `<|channel>`, `<|"|>` ...) are framing: whatever is left of them after
  // the channel split and the call scan leaves the reply. Under a grammar
  // the content channel is data: it keeps every byte but the white space at
  // its ends.
  parsed.reasoning_content =
      std::string(Trim(Gemma4StripControlMarkers(reasoning)));
  if (!structured)
    content_text = Gemma4StripControlMarkers(content_text);
  // White space in front of a reply is framing, but in front of the rest of a
  // begun message it is the space between two words.
  parsed.text =
      std::string(continued ? TrimTrailing(content_text) : Trim(content_text));

  std::erase_if(parsed.tool_calls, [&](const auto& call) {
    return !KeepCall(call, tools, choice);
  });
  if (!parsed.tool_calls.empty()) {
    parsed.hide_tool_markup = true;
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

// `written`, the beginning of a JSON string, without an escape that is not
// complete yet.
std::string_view WholeJsonEscapes(std::string_view written) {
  std::size_t at = 0;
  while (at < written.size()) {
    if (written[at] != '\\') {
      ++at;
      continue;
    }
    std::size_t size = written.substr(at).starts_with("\\u") ? 6 : 2;
    // The first half of a surrogate pair waits for the second.
    if (size == 6 && written.size() >= at + 4 &&
        (written[at + 2] == 'd' || written[at + 2] == 'D') &&
        std::string_view("89abAB").find(written[at + 3]) !=
            std::string_view::npos)
      size = 12;
    if (written.size() - at < size)
      break;
    at += size;
  }
  return written.substr(0, at);
}

// The arguments of a call whose JSON object is still being written: `text`
// begins with its brace. Members count once what follows them says that they
// ended; a string counts as far as it is written.
void OpenJsonArguments(std::string_view text, ParsedToolCall* call) {
  text = TrimLeading(text.substr(1));
  while (text.starts_with('"')) {
    const auto key_end = tokenization::JsonValueEnd(text);
    if (key_end == std::string_view::npos)
      break;
    const auto key = TryParseJson(text.substr(0, key_end));
    text = TrimLeading(text.substr(key_end));
    if (!key.has_value() || !text.starts_with(':') ||
        std::ranges::any_of(call->arguments, [&](const auto& argument) {
          return argument.name == key->get_str();
        }))
      break;
    text = TrimLeading(text.substr(1));
    const auto end = tokenization::JsonValueEnd(text);
    if (end == std::string_view::npos) {
      if (!text.starts_with('"'))
        break;
      const auto written = TryParseJson(
          "\"" + std::string(WholeJsonEscapes(text.substr(1))) + "\"");
      if (!written.has_value())
        break;
      PartialStringArgument(*call, key->get_str(), written->get_str());
      return;
    }
    const auto value = TryParseJson(text.substr(0, end));
    text = TrimLeading(text.substr(end));
    if (!value.has_value() || !(text.starts_with(',') || text.starts_with('}')))
      break;
    call->arguments.push_back(
        {.name = key->get_str(),
         .value = value->is_string() ? value->get_str() : value->dump(),
         .is_string = value->is_string()});
    if (text.front() == '}')
      break;
    text = TrimLeading(text.substr(1));
  }
  call->partial_arguments = ArgumentsPrefix(*call);
}

// The call in `body`, the text behind the <|message_model|> of a tool block
// that is still being written, as far as it got. Nothing before the payload has
// named an offered tool and opened its arguments: what may still turn out to be
// no call is not sent.
std::optional<ParsedToolCall> OpenInklingCall(
    std::string_view body, std::span<const tokenization::ChatTool> tools) {
  const std::size_t invoke = body.find(kInklingInvoke);
  if (invoke == std::string_view::npos || Trim(body.substr(0, invoke)).empty())
    return std::nullopt;
  std::string_view rest = body.substr(invoke + kInklingInvoke.size());
  const auto take = [&](std::string_view text) {
    rest = TrimLeading(rest);
    if (!rest.starts_with(text))
      return false;
    rest.remove_prefix(text.size());
    return true;
  };
  if (!take("{") || !take("\"name\"") || !take(":"))
    return std::nullopt;
  rest = TrimLeading(rest);
  const auto name_end = tokenization::JsonValueEnd(rest);
  if (!rest.starts_with('"') || name_end == std::string_view::npos)
    return std::nullopt;
  const auto name = TryParseJson(rest.substr(0, name_end));
  rest.remove_prefix(name_end);
  if (!name || !name->is_string() ||
      std::ranges::none_of(
          tools, [&](const auto& tool) { return tool.name == name->str(); }) ||
      !take(",") || !take("\"args\"") || !take(":"))
    return std::nullopt;
  rest = TrimLeading(rest);
  if (!rest.starts_with('{'))
    return std::nullopt;
  // With a quotation mark missing, a string runs through the end of its block.
  // A file that quotes this model's template looks the same and waits too.
  if (rest.find(kInklingEnd) != std::string_view::npos)
    return std::nullopt;
  ParsedToolCall call;
  call.name = name->get_str();
  OpenJsonArguments(StripInklingPartialTag(rest), &call);
  return call;
}

// The offered tool that a NemoChonk call names, empty for none. Now and then
// the model writes `function.` in front of the name, as other formats have it.
std::string_view NemochonkToolName(
    std::string_view name, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice = ChatRequest::ToolChoice::kAuto) {
  const auto declared = [&](std::string_view candidate) {
    return std::ranges::any_of(
        tools, [&](const auto& tool) { return tool.name == candidate; });
  };
  for (const std::string_view space : {"", "function.", "functions."}) {
    if (name.starts_with(space) && declared(name.substr(space.size())))
      return name.substr(space.size());
  }
  if (choice == ChatRequest::ToolChoice::kAuto && !tools.empty()) {
    std::string_view candidate = name;
    for (const std::string_view space : {"functions.", "function."}) {
      if (candidate.starts_with(space)) {
        candidate.remove_prefix(space.size());
        break;
      }
    }
    ParsedToolCall probe;
    probe.name = std::string(candidate);
    if (KeepCall(probe, tools, choice))
      return candidate;
  }
  return {};
}

// A complete NemoChonk call; nothing when it names no offered tool or its
// arguments are no JSON object.
std::optional<ParsedToolCall> CompleteNemochonkCall(
    const tokenization::NemoChonkToolCall& call,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice = ChatRequest::ToolChoice::kAuto) {
  const auto name = NemochonkToolName(call.name, tools, choice);
  if (name.empty())
    return std::nullopt;
  const auto arguments = TryParseJson(call.arguments_json);
  if (!arguments.has_value() || !arguments->is_object())
    return std::nullopt;
  ParsedToolCall tool;
  tool.id = RandomId("call_");
  tool.name = name;
  for (const auto& [key, value] : arguments->members()) {
    tool.arguments.push_back(
        {.name = key,
         .value = value.is_string() ? value.get_str() : value.dump(),
         .is_string = value.is_string()});
  }
  return tool;
}

// The calls of a NemoChonk reply that is still being written, the last one as
// far as it got.
std::vector<ParsedToolCall> OpenNemochonkCalls(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice = ChatRequest::ToolChoice::kAuto) {
  const auto reply = tokenization::ParseNemoChonkText(raw);
  std::vector<ParsedToolCall> calls;
  // A call behind an open quotation mark may turn out to be an example.
  QuoteTracker quotes;
  quotes.Reset(reply.content + std::string(kBracketCallOpen));
  if (quotes.UnclosedAt(reply.content.size()))
    return calls;
  for (const auto& call : reply.tool_calls) {
    const bool last =
        &call == &reply.tool_calls.back() && reply.unfinished.empty();
    if (!last) {
      if (auto complete = CompleteNemochonkCall(call, tools, choice))
        calls.push_back(std::move(*complete));
      continue;
    }
    const auto name = NemochonkToolName(call.name, tools, choice);
    if (name.empty() || !call.arguments_json.starts_with('{'))
      continue;
    ParsedToolCall open;
    open.id = RandomId("call_");
    open.name = name;
    OpenJsonArguments(call.arguments_json, &open);
    calls.push_back(std::move(open));
  }
  return calls;
}

// NemoChonk: the reply's own reader. A turn opens with [THINK]..[/THINK]
// (reasoning_content), then the answer, then zero or more
// [TOOL_CALLS]name[ARGS]{json} blocks. The argument object is the call's
// arguments JSON; a block whose name was not offered, or whose arguments are
// not a JSON object, stays in the answer as the bytes the model wrote (never a
// partial call). Text behind the object is a part of the answer, unless the
// call stands in a quotation: then it is an example. A required call with no
// valid call is the same kToolChoiceUnsatisfied error the other families
// report.
ParsedGeneration ParseNemochonkGeneration(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    bool partial = false) {
  const auto reply = tokenization::ParseNemoChonkText(raw);
  ParsedGeneration parsed;
  parsed.reasoning_content = reply.reasoning_content;
  parsed.text = reply.content;
  // Calls are only completed by the final parse. What is sent before it comes
  // from OpenNemochonkCalls.
  if (partial) {
    parsed.text += reply.unfinished;
    return parsed;
  }
  if (choice == ChatRequest::ToolChoice::kNone)
    tools = {};
  // What only looks like a call is text in front of the first one. Behind it,
  // it is a call that the model got wrong or that the token limit cut.
  std::string kept;
  std::string before = reply.content;
  for (const auto& call : reply.tool_calls) {
    auto tool = CompleteNemochonkCall(call, tools, choice);
    if (tool.has_value() && !call.behind.empty()) {
      QuoteTracker quotes;
      quotes.Reset(before + call.written);
      if (quotes.QuotedAt(before.size()) || quotes.UnclosedAt(before.size()))
        tool.reset();
    }
    before += call.written;
    if (!tool.has_value()) {
      kept += call.written;
      continue;
    }
    if (parsed.tool_calls.empty())
      parsed.text += std::exchange(kept, {});
    parsed.text += call.behind;
    parsed.tool_calls.push_back(std::move(*tool));
  }
  parsed.hide_tool_markup = !parsed.tool_calls.empty();
  if (parsed.tool_calls.empty())
    parsed.text += kept + reply.unfinished;
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

ParsedGeneration ParseStructuredGeneration(
    std::string_view raw, TextGenerationBackend::InitialOutputState initial,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required, bool tool_only,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial = false,
    std::optional<sampling::JsonConstraint::ToolFormat> format = {}) {
  // North Mini Code has its own block parser; the think tags below are
  // Qwen's, not this family's.
  if (format && *format == sampling::JsonConstraint::ToolFormat::kCohere2Moe) {
    return ParseNorthGeneration(raw, initial, tools, choice, enforce_required,
                                partial);
  }
  ParsedGeneration parsed;
  if (initial == TextGenerationBackend::InitialOutputState::kAuto) {
    const auto leading = raw.find_first_not_of(" \t\r\n");
    if (leading != std::string_view::npos &&
        raw.substr(leading).starts_with(kThinkStart)) {
      raw.remove_prefix(leading);
      initial = TextGenerationBackend::InitialOutputState::kReasoning;
    }
  }
  if (initial == TextGenerationBackend::InitialOutputState::kReasoning) {
    if (raw.starts_with("<think>"))
      raw.remove_prefix(7);
    auto end = raw.find(kThinkEnd);
    auto end_size = kThinkEnd.size();
    quotes.Reset(raw);
    const auto call =
        !tools.empty() && choice != ChatRequest::ToolChoice::kNone
            ? ReasoningToolMarker(raw, ReasoningToolMarkers(markers, format),
                                  quotes)
            : std::string_view::npos;
    if (call == std::string_view::npos && end == std::string_view::npos &&
        enforce_required) {
      end = LastQuotedEnd(raw);
      end_size = QuotedThinkEnd().size();
    }
    if (call < end) {
      if (partial && quotes.UnclosedAt(call))
        return parsed;
      parsed.reasoning_content = WithoutMarks(raw.substr(0, call));
      raw.remove_prefix(call);
    } else {
      parsed.reasoning_content = WithoutMarks(raw.substr(0, end));
      if (end == std::string_view::npos)
        return parsed;
      raw.remove_prefix(end + end_size);
      if (tool_only)
        raw.remove_prefix(ReadStrayThinkEnd(raw, true).drop);
      raw = AfterReasoningSeparator(raw, markers);
    }
  } else if (tool_only) {
    raw.remove_prefix(ReadStrayThinkEnd(raw, true).drop);
  }
  std::string with_call_line;
  if (tool_only && choice != ChatRequest::ToolChoice::kNone &&
      ReadBareCall(raw, tools, true) == BareCall::kYes) {
    with_call_line.append(kCallLine).append(raw);
    raw = with_call_line;
  }
  const auto content = tool_only ? raw : Trim(raw);
  quotes.Reset(content);
  if (const auto marker = EarliestMarker(content, markers, quotes);
      !tools.empty() && choice != ChatRequest::ToolChoice::kNone &&
      (tool_only || marker == 0) && marker != std::string_view::npos &&
      !content.substr(marker).starts_with(
          tokenization::QwenToolSyntax::kCallOpen) &&
      // MiniCPM5's opener is not <tool_call>, nor is Flint's with the outer
      // tag. Keep them on the ParseQwenCalls path, which holds their branches;
      // DSML would drop the call.
      !(format && (*format == sampling::JsonConstraint::ToolFormat::kMiniCpm5 ||
                   *format == sampling::JsonConstraint::ToolFormat::kFlint))) {
    auto native = ParseGeneration(
        content, TextGenerationBackend::InitialOutputState::kContent, tools,
        choice, enforce_required, markers, closers, quotes, partial);
    native.reasoning_content = std::move(parsed.reasoning_content);
    return native;
  }
  constexpr std::string_view tool_start =
      tokenization::QwenToolSyntax::kCallOpen;
  auto marker = tool_only ? EarliestMarker(content, markers, quotes) : 0;
  if (tool_only && choice == ChatRequest::ToolChoice::kRequired &&
      marker == std::string_view::npos) {
    if (const auto held =
            HeldMarkerPrefix(content, content.size(), markers, quotes)) {
      marker = content.size() - held;
    }
  }
  if (!tools.empty() && choice != ChatRequest::ToolChoice::kNone &&
      !content.empty() && marker != std::string_view::npos &&
      (tool_only || content.starts_with(tool_start) ||
       ToolMarkerPrefix(content, markers))) {
    ParsedGeneration call;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ParseQwenCalls(content, tools, &call.tool_calls,
                   tool_only ? &spans : nullptr, false, partial, format,
                   choice);
    // An outer tag directly in front of a call belongs to it, as its opener
    // does.
    if (format && *format == sampling::JsonConstraint::ToolFormat::kFlint)
      for (auto& span : spans)
        if (content.substr(0, span.first).ends_with(kFlintCallsOpen))
          span.first -= kFlintCallsOpen.size();
    if (tool_only) {
      std::size_t cursor = 0;
      for (const auto& [begin, end] : spans) {
        call.text += ContentBefore(content, cursor, begin, closers, quotes,
                                   tools, cursor > 0);
        cursor = end;
      }
      const auto tail = content.substr(cursor);
      auto unfinished = EarliestMarker(content, markers, quotes, cursor);
      if (unfinished != std::string_view::npos) {
        unfinished -= cursor;
      } else if (!enforce_required &&
                 choice == ChatRequest::ToolChoice::kRequired) {
        if (const auto held =
                HeldMarkerPrefix(content, content.size(), markers, quotes)) {
          unfinished = tail.size() - held;
        }
      }
      const std::size_t limit = spans.empty() ? marker : unfinished;
      const std::size_t stop = limit == std::string_view::npos
                                   ? content.size()
                                   : std::min(cursor + limit, content.size());
      // The model repeats the framing of the call it just made; that echo is
      // markup, not prose the client should replay on the next turn (#383).
      call.text += ContentBefore(content, cursor, stop, closers, quotes, tools,
                                 cursor > 0);
    }
    if (call.tool_calls.empty() && marker != std::string_view::npos &&
        quotes.UnclosedAt(marker) &&
        choice != ChatRequest::ToolChoice::kRequired) {
      parsed.text = std::string(raw);
      return parsed;
    }
    call.hide_tool_markup = true;
    if (call.tool_calls.empty() && enforce_required &&
        choice == ChatRequest::ToolChoice::kRequired)
      throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                                "model did not complete a declared tool call");
    call.reasoning_content = std::move(parsed.reasoning_content);
    return call;
  }
  // Markers in JSON strings are data. Only the initial reasoning phase has
  // markup semantics; ordinary tool/reasoning parsing must not run here.
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired)
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not complete a declared tool call");
  // A constrained turn that produced no call is still reported without
  // framing: the streamed response drops it as the turn ends, and both
  // transports must report the same content.
  parsed.text = tool_only ? std::string(ContentBefore(raw, 0, raw.size(),
                                                      closers, quotes, tools))
                          : std::string(raw);
  return parsed;
}

const char* FinishReason(const TextGenerationBackend::Result& result,
                         bool has_tool_calls) {
  if (result.finish_reason ==
      TextGenerationBackend::FinishReason::kStopSequence)
    return "stop";
  if (result.finish_reason == TextGenerationBackend::FinishReason::kLength) {
    return "length";
  }
  if (has_tool_calls) {
    return "tool_calls";
  }
  return "stop";
}

json::Value Usage(const TextGenerationBackend::Result& result) {
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = result.prompt_tokens;
  usage["completion_tokens"] = result.completion_tokens;
  usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
  json::Value prompt_details = json::Value::object();
  prompt_details["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_details"] = std::move(prompt_details);
  orchestration::SetThinkingTokens(&usage, result.reasoning_tokens);

  const double prompt_per_second = PrefillTokensPerSecond(result);

  usage["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_per_second"] = prompt_per_second;
  usage["completion_tokens_per_second"] = DecodeTokensPerSecond(result);
  usage["draft_tokens"] = result.draft_tokens;
  usage["draft_tokens_accepted"] = result.draft_accepted_tokens;

  json::Value metrics = json::Value::object();
  if (result.component_cache)
    metrics["component_cache"] = ComponentCacheJson(*result.component_cache);
  metrics["cache_hit"] = result.cache_hit;
  if (!result.cache_miss_reason.empty()) {
    metrics["cache_miss_reason"] = result.cache_miss_reason;
    metrics["cache_common_prefix_tokens"] = result.cache_common_prefix_tokens;
    metrics["cache_checkpoint_tokens"] = result.cache_checkpoint_tokens;
  }
  metrics["cache_restore_bytes"] = result.cache_restore_bytes;
  metrics["cache_snapshot_bytes"] = result.cache_snapshot_bytes;
  metrics["cache_disk_queued_bytes"] = result.cache_disk_queued_bytes;
  metrics["cache_shared_bytes"] = result.cache_shared_bytes;
  metrics["cache_restore_ms"] = result.cache_restore_ms;
  metrics["cache_snapshot_ms"] = result.cache_snapshot_ms;
  metrics["cache_disk_enqueue_ms"] = result.cache_disk_enqueue_ms;
  metrics["cache_disk_hit"] = result.cache_disk_hit;
  metrics["cache_shared_prefix_snapshots"] =
      result.cache_shared_prefix_snapshots;
  metrics["cache_shared_prefix_bytes"] = result.cache_shared_prefix_bytes;
  metrics["cache_shared_prefix_ms"] = result.cache_shared_prefix_ms;
  if (result.multi_token_steps) {
    metrics["multi_token_steps"] = result.multi_token_steps;
    metrics["multi_token_selections"] = result.multi_token_selections;
  }
  metrics["draft_rounds"] = result.draft_rounds;
  metrics["prefill_tokens"] = result.prefill_tokens;
  metrics["prefill_chunks"] = result.prefill_chunks;
  metrics["active_decode_prefill_chunks"] = result.active_decode_prefill_chunks;
  metrics["max_prefill_chunk_tokens"] = result.max_prefill_chunk_tokens;
  metrics["queue_depth_at_submit"] = result.queue_depth_at_submit;
  metrics["client_queue_depth_at_submit"] = result.client_queue_depth_at_submit;
  metrics["resident_requests_at_admission"] =
      result.resident_requests_at_admission;
  metrics["requested_logical_concurrency"] =
      result.requested_logical_concurrency;
  metrics["physical_execution_width"] = result.physical_execution_width;
  metrics["queue_ms"] = result.queue_ms;
  metrics["shared_prefix_wait_ms"] = result.shared_prefix_wait_ms;
  metrics["prefill_ms"] = result.prefill_ms;
  metrics["decode_ms"] = result.decode_ms;
  metrics["ttft_ms"] = result.ttft_ms;
  metrics["mean_inter_token_ms"] = result.mean_inter_token_ms;
  metrics["max_inter_token_ms"] = result.max_inter_token_ms;
  metrics["execution_plan"] = result.execution_plan;
  usage["superroc"] = std::move(metrics);
  return usage;
}

json::Value ToolCallsJson(std::span<const ParsedToolCall> calls) {
  json::Value output = json::Value::array();
  for (const auto& call : calls) {
    json::Value item = json::Value::object();
    item["id"] = call.id;
    item["type"] = "function";
    json::Value function = json::Value::object();
    function["name"] = call.name;
    function["arguments"] = ArgumentsJson(call.arguments);
    item["function"] = std::move(function);
    output.push_back(std::move(item));
  }
  return output;
}

std::string Sse(const json::Value& value) {
  return "data: " + value.dump() + "\n\n";
}

json::Value BaseChunk(std::string_view id, long long created,
                      std::string_view model) {
  json::Value chunk = json::Value::object();
  chunk["id"] = std::string(id);
  chunk["object"] = "chat.completion.chunk";
  chunk["created"] = created;
  chunk["model"] = std::string(model);
  return chunk;
}

json::Value ChoiceChunk(std::string_view id, long long created,
                        std::string_view model, json::Value delta,
                        const char* finish_reason = nullptr,
                        std::optional<json::Value> logprobs = std::nullopt) {
  json::Value chunk = BaseChunk(id, created, model);
  json::Value choices = json::Value::array();
  json::Value choice = json::Value::object();
  choice["index"] = 0;
  choice["delta"] = std::move(delta);
  // OpenAI streams per-choice logprobs as a sibling of `delta`, never inside
  // it. Present only when the request armed logprobs and this chunk's text
  // covers at least one token.
  if (logprobs.has_value()) {
    choice["logprobs"] = std::move(*logprobs);
  }
  if (finish_reason == nullptr) {
    choice["finish_reason"] = json::Value();
  } else {
    choice["finish_reason"] = finish_reason;
  }
  choices.push_back(std::move(choice));
  chunk["choices"] = std::move(choices);
  return chunk;
}

/// The filter's pending text with per-piece logprobs reports alongside.
///
/// Pieces are tracked by normalized length, which is exactly what lands in
/// `pending_`, so the queue stays parallel to the text. Front erases and
/// clears drop the corresponding reports silently (tag consumption, separator
/// trims, tool diverts); emissions move them out explicitly through
/// NoteEmitted, so a chunk carries exactly the reports of the tokens its
/// text covers. A report split across an emission boundary attaches to the
/// emission that completes its token.
class MetaString : public std::string {
public:
  using std::string::string;

  MetaString& operator=(const std::string& other) {
    pieces_.clear();
    last_emitted_.clear();
    std::string::operator=(other);
    return *this;
  }
  MetaString& operator=(std::string&& other) {
    pieces_.clear();
    last_emitted_.clear();
    std::string::operator=(std::move(other));
    return *this;
  }
  void clear() {
    pieces_.clear();
    std::string::clear();
  }
  /// Text no token wrote, in front of the rest.
  void PutInFront(std::string_view text) {
    pieces_.push_front(TrackedPiece{.length = text.size(), .meta = {}});
    std::string::insert(0, text);
  }
  std::string& erase(size_type pos, size_type len) {
    if (pos == 0) {
      DropFront(std::min(len, size()));
    } else {
      // No caller erases mid-buffer; resync rather than misattribute.
      pieces_.clear();
    }
    return std::string::erase(pos, len);
  }

  /// Records one pushed piece (normalized length) with its token's report.
  void NotePiece(std::size_t length,
                 std::optional<TextGenerationBackend::TokenMeta> meta) {
    pieces_.push_back({length, std::move(meta)});
  }
  /// Copies the reports fully covered by the next `length` emitted bytes to
  /// the pending emission. Call before the matching erase/clear, which drops
  /// the queue entries exactly once; this never mutates the queue itself, so
  /// a report split across an emission boundary stays queued until the
  /// emission that completes its token.
  void NoteEmitted(std::size_t length) {
    std::size_t remaining = length;
    for (const auto& piece : pieces_) {
      if (remaining == 0) {
        break;
      }
      if (piece.length > remaining) {
        break;
      }
      remaining -= piece.length;
      if (piece.meta.has_value()) {
        last_emitted_.push_back(piece.meta->logprobs);
      }
    }
  }
  /// Reports moved by the last NoteEmitted, in token order.
  std::vector<sampling::CapturedTokenLogprobs> TakeEmitted() {
    return std::exchange(last_emitted_, {});
  }
  /// Those reports, for a caller that holds some of the text back.
  std::vector<sampling::CapturedTokenLogprobs>& emitted() {
    return last_emitted_;
  }

private:
  struct TrackedPiece {
    std::size_t length{0};
    std::optional<TextGenerationBackend::TokenMeta> meta;
  };
  void DropFront(std::size_t length) {
    std::size_t remaining = length;
    while (!pieces_.empty() && remaining > 0) {
      auto& front = pieces_.front();
      if (front.length > remaining) {
        front.length -= remaining;
        break;
      }
      remaining -= front.length;
      pieces_.pop_front();
    }
  }
  std::deque<TrackedPiece> pieces_;
  std::vector<sampling::CapturedTokenLogprobs> last_emitted_;
};

// Gemma 4 content-channel tool-call hiding (see ParseGemma4Generation and
// PushInkling): a complete, well-formed `<|tool_call>call:...<tool_call|>`
// block leaves the streamed content, a malformed one fail-closes back to
// content byte for byte, and a block that never completes stays content unless
// a call stands in front of it.
// The filter holds back any tail that could still grow into the opener and
// everything from an opener whose block is not closed yet, so a call never
// streams half-parsed; the per-piece and final parses read raw_, which keeps
// every byte.
class Gemma4ToolCallStream {
public:
  /// Returns the bytes of `content` safe to emit now. `final` releases
  /// everything still held as content.
  std::string Push(std::string_view content, bool final) {
    std::string emit;
    held_.append(content);
    std::size_t scanned = 0;
    const auto find_open = [&](std::size_t from) {
      return std::min(held_.find(kGemma4CallOpen, from),
                      held_.find(kGemma4ChannelCallOpen, from));
    };
    while (true) {
      const std::size_t open = find_open(scanned);
      if (open == std::string::npos) {
        // Everything except a tail that could still complete the opener is
        // decided prose.
        const auto rest = std::string_view(held_).substr(scanned);
        std::size_t undecided = 0;
        if (!final) {
          undecided = std::max(TailPrefixLength(rest, kGemma4CallOpen),
                               TailPrefixLength(rest, kGemma4ChannelCallOpen));
        } else if (called_) {
          undecided = rest.size() - Gemma4UnfinishedCall(rest);
        }
        emit.append(held_, scanned, held_.size() - scanned - undecided);
        scanned = held_.size() - undecided;
        break;
      }
      emit.append(held_, scanned, open - scanned);
      const auto block = FindGemma4ToolCall(held_, open);
      if (!block.has_value()) {
        scanned = open;  // Hold from the opener on; final flushes it below.
        break;
      }
      emit.append(held_, open, block->start - open);
      if (Gemma4Arguments(block->args).has_value()) {
        // The block is a call: drop its bytes from the content stream.
        ParsedToolCall call;
        call.name = std::string(block->name);
        call.arguments = *Gemma4Arguments(block->args);
        calls_.push_back(std::move(call));
        scanned = block->end;
        called_ = true;
      } else {
        // Malformed arguments fail closed to content, exactly as the final
        // parse keeps them.
        scanned = block->end;
        emit.append(held_, block->start, block->end - block->start);
      }
    }
    if (final && scanned < held_.size()) {
      if (!called_)
        emit.append(held_, scanned, std::string::npos);
      scanned = held_.size();
    }
    held_.erase(0, scanned);
    return emit;
  }

  /// The calls so far, the one that is being written behind them as far as it
  /// got.
  [[nodiscard]] std::vector<ParsedToolCall> Calls() const {
    auto calls = calls_;
    const std::string_view held = held_;
    const std::size_t brace = held.find('{');
    if (!held.starts_with(kGemma4CallOpen) || brace == std::string_view::npos)
      return calls;
    ParsedToolCall call;
    call.name = std::string(
        held.substr(kGemma4CallOpen.size(), brace - kGemma4CallOpen.size()));
    Gemma4OpenArguments(held.substr(brace + 1), &call);
    calls.push_back(std::move(call));
    return calls;
  }

private:
  /// Length of the longest suffix of `text` that is a proper prefix of
  /// `marker` (the bytes that could still complete it).
  static std::size_t TailPrefixLength(std::string_view text,
                                      std::string_view marker) {
    const std::size_t max = std::min(text.size(), marker.size() - 1);
    for (std::size_t length = max; length > 0; --length) {
      if (marker.starts_with(text.substr(text.size() - length))) {
        return length;
      }
    }
    return 0;
  }

  std::string held_;
  bool called_{false};
  std::vector<ParsedToolCall> calls_;
};

// The calls of a text: how many are complete, and the first as one string.
struct CallsRead {
  std::size_t count{0};
  std::string first;
};
using CallReader = std::function<CallsRead(std::string_view raw)>;

// How a reply writes its calls, as far as the end of the first depends on it.
struct CallForm {
  // The parts of the reply, its calls too, stand in frames of their own.
  bool framed{false};
  // [TOOL_CALLS]NAME[ARGS]{...}: the next opener or the end closes a call.
  bool bracket_tags{false};
  // The openers of all other formats.
  ToolMarkerSet markers;
};

// Whether the model may write what it wants behind the call that `reply` ends
// with, in a format without frames: the call stays the first one. It does not
// in a quotation that is still open, whose closing mark makes it an example,
// nor behind another opener, which may own it as a part of a value.
bool CallStands(std::string_view reply, ToolMarkerSet markers) {
  const auto alone = [&](std::string_view text) {
    QuoteTracker quotes;
    quotes.Reset(text);
    const auto opener = EarliestMarker(text, markers, quotes);
    if (opener == std::string_view::npos)
      return true;
    const auto behind = text.substr(opener).starts_with(kFlintOuterCall)
                            ? opener + kFlintOuterCall.size()
                            : text.find('<', opener) + 1;
    return !quotes.UnclosedAt(opener) &&
           EarliestMarker(text, markers, quotes, behind) ==
               std::string_view::npos;
  };
  // The quotation marks of an answer are read without those of its thought.
  const auto thought = reply.find(kThinkEnd);
  return alone(reply) && (thought == std::string_view::npos ||
                          alone(reply.substr(thought + kThinkEnd.size())));
}

// The first opener of a reply that is there as a whole. One in a quotation is
// an example, also of the call that is made then.
std::size_t FirstOpener(std::string_view reply, ToolMarkerSet markers) {
  QuoteTracker quotes;
  quotes.Reset(reply);
  const auto opener = EarliestMarker(reply, markers, quotes);
  // The quotation marks of an answer are read without those of its thought.
  const auto thought = reply.find(kThinkEnd);
  if (thought >= opener)
    return opener;
  quotes.Reset(reply, thought + kThinkEnd.size());
  return EarliestMarker(reply, markers, quotes, thought + kThinkEnd.size());
}

// "parallel_tool_calls": false: where a reply ends behind its first complete
// call, or npos when all of it stays. `from` is where to start looking. A
// grammar ends the reply there. Where calls are free the model may write on,
// and this is the end, for every family and in both places that need it: in
// the generation, which stops there (OneCallReplyEnd), and in the reader.
//
// With frames around its parts a call is one as soon as it is written. In the
// other formats the text behind it may decide. While the model writes
// (`writing`), only a call that nothing can change any more ends the reply; a
// reader cuts the last token of such a reply at the same place. One that the
// model ended itself is there as a whole: it ends where a second call follows,
// and prose behind a single one stays.
std::size_t FirstCallEnd(std::string_view raw, std::size_t from,
                         const CallReader& read_calls, const CallForm& form,
                         bool writing = false) {
  // The places where a call may be complete, so that only they need a parse.
  constexpr std::array<std::string_view, 8> kClosers{
      "tool_call>",  "tool_calls>",     "function>",     "invoke>",
      "tool_call|>", "tool_call_end|>", "end_message|>", kNorthCallClose};
  if (from >= raw.size())
    return std::string_view::npos;
  const bool compare = !form.framed && !form.bracket_tags && !writing;
  const CallsRead whole = compare ? read_calls(raw) : CallsRead{};
  if (compare && whole.count < 2)
    return std::string_view::npos;
  const auto closes = [&](std::string_view reply) {
    if (!form.bracket_tags)
      return reply.back() == '>' &&
             std::ranges::any_of(kClosers, [&](std::string_view closer) {
               return reply.ends_with(closer);
             });
    // Nothing but another call stands behind the arguments.
    if (writing)
      return reply.ends_with(kBracketCallOpen);
    const auto behind = TrimLeading(raw.substr(reply.size()));
    return reply.back() == '}' &&
           (behind.empty() || behind.starts_with(kBracketCallOpen));
  };
  for (std::size_t end = from + 1; end <= raw.size(); ++end) {
    const auto reply = raw.substr(0, end);
    if (!closes(reply))
      continue;
    const auto calls = read_calls(reply);
    if (calls.count == 0)
      continue;
    if (form.framed || form.bracket_tags ||
        (writing ? CallStands(reply, form.markers)
                 : calls.first == whole.first))
      return end;
  }
  return std::string_view::npos;
}

class StreamingTextFilter {
public:
  using EmitCallback =
      std::function<bool(std::string_view piece, bool is_reasoning)>;

  StreamingTextFilter(
      TextGenerationBackend::InitialOutputState initial_output_state,
      EmitCallback emit_piece, bool structured, bool tool_only,
      bool recognize_tools, ToolMarkerSet markers, ToolCloserSet closers,
      std::span<const tokenization::ChatTool> tools, bool muse_channels = false,
      std::optional<sampling::JsonConstraint::ToolFormat> format = {},
      bool inkling = false, bool start_in_tools = false,
      bool gemma4_channels = false, bool nemochonk = false,
      ChatRequest::ToolChoice tool_choice = ChatRequest::ToolChoice::kAuto)
      : emit_piece_(std::move(emit_piece)),
        raw_content_(structured || tool_only),
        tool_only_(tool_only),
        recognize_tools_(recognize_tools),
        markers_(markers),
        inkling_(inkling),
        inkling_json_(inkling && structured),
        closers_(closers),
        tools_(tools),
        tool_choice_(tool_choice),
        muse_channels_(muse_channels),
        // A constrained Gemma turn reports the channels as written, so its
        // reasoning filter must not end the reply at `<|tool_response>`
        // either (see ParseGemma4Generation): it writes a flag nobody reads.
        gemma4_reasoning_markers_(
            structured && gemma4_channels ? &gemma4_json_cut_ : &gemma4_cut_),
        format_(format),
        extract_reasoning_(
            initial_output_state ==
            TextGenerationBackend::InitialOutputState::kReasoning) {
    gemma4_channels_ = gemma4_channels;
    // A constrained Gemma turn: the content channel is data, not framing, so
    // it keeps every byte the parser classifies as content (see
    // ParseGemma4Generation). A turn that offers no tool has no call block
    // to hide either.
    gemma4_json_ = structured && gemma4_channels;
    nemochonk_ = nemochonk;
    // The buffered parse trims the ends of a thought, and Gemma 4 does it
    // under a grammar too: its channels never run the raw-content path
    // below, so the flag reads only what its parse reports.
    trim_thought_ = (!raw_content_ || gemma4_channels_) && !muse_channels_ &&
                    !inkling_ && !nemochonk_;
    north_ = format_.has_value() &&
             *format_ == sampling::JsonConstraint::ToolFormat::kCohere2Moe;
    if (nemochonk_) {
      // The family's own control tags decide the phase; the prompt's output
      // state only says whether the reply opens inside the thought block.
      state_ = State::kNemochonkStart;
    } else if (start_in_tools) {
      // The prompt already carries the tool opener the markers match (an
      // LFM2 required call is rendered prefilled with it), so the generated
      // text starts inside the call block. Hold every byte until the final
      // parse decides: a parsed call is dropped (Finish sees
      // hide_tool_markup), a failed one is emitted as content together with
      // the restored opener, exactly as the buffered parse reports it.
      state_ = State::kContent;
      tool_mode_ = true;
      hidden_.assign(kLfm2CallStart);
    } else if (gemma4_channels_) {
      // The thought channel decides the phase. Thinking on opens the channel
      // in the prompt (the template's generation prompt, and the
      // after-a-tool-response branch): the reply starts inside it.
      state_ = State::kGemma4Channel;
      if (extract_reasoning_) {
        gemma4_parser_.StartInThought();
      }
    } else if (inkling_) {
      // The block tags decide the channel; the prompt's output state is
      // irrelevant, exactly as for the Muse channels.
      state_ = State::kInklingHeader;
    } else if (north_) {
      state_ = extract_reasoning_ ? State::kNorthReasoning
                                  : State::kNorthContentStart;
    } else if (muse_channels_) {
      const auto offered =
          recognize_tools ? tools : std::span<const tokenization::ChatTool>{};
      muse_ = MuseReader(
          MuseReplyOptions(initial_output_state, offered, structured));
    } else if (initial_output_state ==
               TextGenerationBackend::InitialOutputState::kReasoning) {
      state_ = State::kThinking;
      reasoning_start_ = true;
    } else if (initial_output_state ==
               TextGenerationBackend::InitialOutputState::kContent) {
      state_ = State::kContent;
    }
  }

  /// The reply goes on with a begun message: white space in front of it stays.
  void SetContinued(bool continued) noexcept { held_[0].begun = continued; }

  /// The token limit ended the generation. Outside reasoning, what the filter
  /// still holds back as the possible start of a framing tag is then cut-off
  /// framing, never prose: the last Push does not flush it and Finish drops
  /// it. Reasoning keeps its last bytes as written, and the block stream
  /// has its own rule for a cut block. Set before the last Push, which
  /// carries no bytes.
  void SetCut(bool cut) noexcept {
    cut_ = cut && !inkling_ && !north_ && !gemma4_channels_ && !nemochonk_;
  }

  /// For a cut generation that did not end inside a call: the bytes of
  /// content Finish drops (see SetCut). A buffered reply strips the same
  /// bytes, so both transports agree.
  [[nodiscard]] std::string CutFraming() const {
    if (tool_mode_ || inkling_ || north_ || gemma4_channels_ || nemochonk_)
      return {};
    const std::string_view held = pending_;
    return std::string(held.substr(held.size() - CutFramingBytes()));
  }

  bool Push(std::string_view bytes, bool final = false,
            std::optional<TextGenerationBackend::TokenMeta> meta = {}) {
    // The template's own token opens a call; prose spells the same letters in
    // several pieces. A required call, which the prompt began, comes with its
    // first words.
    if (recognize_tools_ &&
        ((gemma4_channels_ &&
          (bytes == "<|tool_call>" ||
           (raw_.empty() &&
            tool_choice_ == ChatRequest::ToolChoice::kRequired &&
            bytes.starts_with("<|tool_call>")))) ||
         (nemochonk_ && bytes == kBracketCallOpen)))
      call_token_ = true;
    // At a cut outside reasoning, a character the limit split and the start
    // of a tool tag spelling stay behind: they never reach the reply.
    const bool flush = final && !(cut_ && !in_thought());
    auto piece = tag_normalizer_.Push(decoder_.Push(bytes, flush), flush);
    if (ended_) {
      if (!final)
        return true;
      piece.clear();
    }
    raw_.append(piece);
    if (read_calls_ && framed() && !ended_) {
      const std::size_t before = raw_.size() - piece.size();
      const std::size_t end =
          FirstCallEnd(raw_, before, read_calls_, {.framed = true});
      if (end != std::string::npos) {
        ended_ = true;
        raw_.resize(end);
        piece.resize(end - before);
      }
    }
    quotes_.Append(piece);
    if (tool_mode_) {
      hidden_.append(piece);
      if (north_) {
        return PushNorth(final);
      }
      return true;
    }
    pending_.append(piece);
    pending_.NotePiece(piece.size(), std::move(meta));
    if (nemochonk_) {
      return PushNemochonk(final);
    }
    if (muse_channels_) {
      return PushMuse(final);
    }
    if (gemma4_channels_) {
      return PushGemma4(final);
    }
    if (inkling_) {
      return PushInkling(final);
    }
    if (north_) {
      return PushNorth(final);
    }
    if (reasoning_start_) {
      // A prompt-opened reasoning phase may still emit its opening tag.
      // Match the buffered parser without exposing a split opener as thought.
      if (!final && kThinkStart.starts_with(pending_) &&
          pending_.size() < kThinkStart.size())
        return true;
      if (pending_.starts_with(kThinkStart))
        pending_.erase(0, kThinkStart.size());
      reasoning_start_ = false;
    }
    if (raw_content_ && state_ == State::kContent &&
        !trim_reasoning_separator_ && (answer_begun_ || !tool_only_))
      return StructuredContent();

    if (state_ == State::kInitial) {
      constexpr std::string_view kThinkStart = "<think>";
      std::string_view view = pending_;
      while (!view.empty() &&
             std::isspace(static_cast<unsigned char>(view.front())) != 0) {
        view.remove_prefix(1);
      }
      if (view.empty()) {
        return true;
      }
      if (kThinkStart.starts_with(view)) {
        if (view == kThinkStart) {
          state_ = State::kThinking;
          pending_.clear();
        }
        return true;
      }
      if (view.starts_with(kThinkStart)) {
        // A buffered result arrives as one piece: the opening tag together
        // with the reasoning after it.
        state_ = State::kThinking;
        pending_.erase(0, pending_.size() - view.size() + kThinkStart.size());
      } else {
        state_ = State::kContent;
      }
    }

    if (state_ == State::kThinking) {
      constexpr std::string_view kThinkEnd = "</think>";
      const auto offset = pending_offset();
      const auto think_found = raw_.find(kThinkEnd, offset);
      const std::size_t end_pos = think_found == std::string::npos
                                      ? std::string::npos
                                      : think_found - offset;
      const auto thinking_markers =
          raw_content_ ? ReasoningToolMarkers(markers_, format_) : markers_;
      const auto found =
          !recognize_tools_ ? std::string::npos
          : raw_content_
              ? ReasoningToolMarker(raw_, thinking_markers, quotes_, offset)
              : EarliestMarker(raw_, thinking_markers, quotes_, offset);
      const std::size_t marker =
          found == std::string::npos ? std::string::npos : found - offset;
      if (marker < end_pos) {
        pending_.NoteEmitted(marker);
        if (marker > 0 && !Emit(pending_.substr(0, marker), true))
          return false;
        hidden_ = pending_.substr(marker);
        pending_.clear();
        tool_mode_ = true;
        return true;
      }
      if (end_pos != std::string::npos) {
        pending_.NoteEmitted(end_pos);
        if (end_pos > 0 && !Emit(pending_.substr(0, end_pos), true)) {
          return false;
        }
        pending_.erase(0, end_pos + kThinkEnd.size());
        state_ = State::kContent;
        quotes_.Reset(raw_, offset + end_pos + kThinkEnd.size());
        trim_reasoning_separator_ = true;
      } else {
        std::size_t held = !recognize_tools_
                               ? 0
                               : HeldMarkerPrefix(raw_, raw_.size(),
                                                  thinking_markers, quotes_);
        held = std::min(held, pending_.size());
        for (std::size_t len = std::min(pending_.size(), kThinkEnd.size() - 1);
             len > 0; --len) {
          if (kThinkEnd.starts_with(pending_.substr(pending_.size() - len))) {
            held = std::max(held, len);
            break;
          }
        }
        const std::size_t ready = pending_.size() - held;
        pending_.NoteEmitted(ready);
        if (ready > 0 && !Emit(pending_.substr(0, ready), true)) {
          return false;
        }
        pending_.erase(0, ready);
        return true;
      }
    }

    if (state_ == State::kContent) {
      // A JSON document begins as the grammar has it.
      const bool looks = !raw_content_ || tool_only_;
      if (looks && !answer_begun_ && !pending_.empty()) {
        const auto stray = ReadStrayThinkEnd(pending_, final);
        if (stray.wait)
          return true;
        pending_.erase(0, stray.drop);
        if (pending_.empty())
          return true;
      }
      if (trim_reasoning_separator_) {
        const auto content = AfterReasoningSeparator(pending_, markers_);
        if (content.empty()) {
          pending_.clear();
          return true;
        }
        pending_.erase(0, pending_.size() - content.size());
        trim_reasoning_separator_ = false;
      }
      if (looks && !answer_begun_ && !pending_.empty()) {
        const auto bare =
            recognize_tools_ && tool_choice_ != ChatRequest::ToolChoice::kNone
                ? ReadBareCall(pending_, tools_, final)
                : BareCall::kNo;
        if (bare == BareCall::kWait)
          return true;
        answer_begun_ = true;
        if (bare == BareCall::kYes) {
          const auto offset = pending_offset();
          raw_.insert(offset, kCallLine);
          pending_.PutInFront(kCallLine);
          quotes_.Reset(raw_, offset);
        }
      }
      if (raw_content_) {
        return StructuredContent();
      }
      const auto offset = pending_offset();
      const auto found = recognize_tools_
                             ? EarliestMarker(raw_, markers_, quotes_, offset)
                             : std::string_view::npos;
      const std::size_t marker =
          found == std::string::npos ? std::string::npos : found - offset;
      if (marker != std::string::npos) {
        const auto prose =
            recognize_tools_
                ? ContentBefore(raw_, offset, found, closers_, quotes_, tools_)
                : std::string_view(pending_).substr(0, marker);
        pending_.NoteEmitted(marker);
        if (!prose.empty() && !Emit(prose, false)) {
          return false;
        }
        hidden_ = pending_.substr(marker);
        pending_.clear();
        tool_mode_ = true;
        return true;
      }

      const std::size_t held =
          recognize_tools_
              ? std::min(std::max(HeldMarkerPrefix(raw_, raw_.size(), markers_,
                                                   quotes_),
                                  FramingHold(raw_, raw_.size(), offset,
                                              closers_, quotes_, tools_)),
                         pending_.size())
              : 0;
      const std::size_t ready = pending_.size() - held;
      pending_.NoteEmitted(ready);
      if (ready > 0 && !Emit(pending_.substr(0, ready), false)) {
        return false;
      }
      pending_.erase(0, ready);
      return true;
    }

    return true;
  }

  bool Finish(bool hide_tool_markup, std::string_view content = {},
              std::string_view reasoning = {}) {
    if (muse_channels_) {
      // PushMuse(true) already showed or dropped every byte; the final parse
      // drives the call deltas.
      return true;
    }
    if (inkling_) {
      // PushInkling(true) classifies everything incrementally: channel
      // bodies were already emitted, complete tool blocks dropped or
      // fail-closed exactly as the final parse did. Nothing remains to
      // flush; the final tool parse drives the call deltas, as for Muse.
      pending_.clear();
      inkling_block_start_ = std::string_view::npos;
      return true;
    }
    if (north_) {
      // PushNorth(true) already flushed content and reasoning. Drop any
      // held action markup; the final tool parse drives the call deltas.
      pending_.clear();
      hidden_.clear();
      tool_mode_ = false;
      return true;
    }
    if (nemochonk_) {
      // PushNemochonk(true) already split reasoning and content; the only
      // bytes left are the tool blocks held in hidden_.
      pending_.clear();
    }
    if (gemma4_channels_) {
      // PushGemma4(true) already classified every byte: the channels were
      // emitted as the parser decided them, exactly as ParseGemma4Generation
      // reads them from raw_. Nothing remains to flush; there is no tool
      // parse for this family.
      pending_.clear();
      return true;
    }
    if (tool_mode_ && state_ == State::kThinking) {
      held_[1].space.clear();  // The rest of the thought starts with it.
      const auto tail = reasoning.substr(
          std::min(emitted_reasoning_bytes_, reasoning.size()));
      return (tail.empty() || Emit(tail, true)) &&
             (content.empty() || Emit(content, false));
    }
    if (tool_mode_ && hide_tool_markup) {
      // The text in front of the first marker was streamed. The final parse
      // knows what else is text: an example in front of the first call, prose
      // between and behind complete ones, never markup or a partial call.
      const auto offset = std::min(emitted_content_bytes_, content.size());
      const auto tail = content.substr(offset);
      return tail.empty() || Emit(tail, false);
    }
    if (raw_content_ && !structured_started_ && hide_tool_markup) {
      pending_.clear();
      return true;
    }
    if (!tool_mode_) {
      // The start of a framing tag at a token-limit cut is not prose.
      const std::size_t cut_bytes = CutFramingBytes();
      if (pending_.size() > cut_bytes) {
        // With tools declared, the closing tags the model repeats after a call
        // are markup; a client must never store them as assistant prose (#383).
        const auto offset = pending_offset();
        const auto text =
            recognize_tools_ && state_ == State::kContent
                ? ContentBefore(raw_, offset, raw_.size() - cut_bytes, closers_,
                                quotes_, tools_)
                : std::string_view(pending_).substr(
                      0, pending_.size() - cut_bytes);
        const bool is_reasoning = state_ == State::kThinking;
        pending_.NoteEmitted(pending_.size());
        const bool emitted = Emit(text, is_reasoning);
        pending_.clear();
        if (!emitted) {
          return false;
        }
      }
      pending_.clear();
      // The answer of a reply whose thought ended at a quoted tag (see
      // LastQuotedEnd): so far it was sent as thought only.
      if (state_ == State::kThinking && !content.empty())
        return Emit(content, false);
      return true;
    }
    if (!hide_tool_markup && !hidden_.empty()) {
      return Emit(hidden_, false);
    }
    return true;
  }

  /// The client takes one call at a time (see FirstCallEnd).
  void TakeOneCall(CallReader read_calls) {
    read_calls_ = std::move(read_calls);
  }

  /// Whether the reply ended behind its first call, once the generation is
  /// over: it is whole then, wherever that stopped. Ask before SetCut.
  /// `reply_ended`: the generation stopped for that end (Result::reply_ended).
  bool EndedWithCall(bool reply_ended) {
    if (ended_ || !read_calls_ || framed() || !tool_mode_)
      return ended_;
    // Everything from the first opener on is held back until the last Push. One
    // that the prompt wrote stands in front of the reply.
    std::size_t from = raw_.size() - std::min(raw_.size(), hidden_.size());
    if (from > 0 && !nemochonk_)
      from = std::max(from, FirstOpener(raw_, markers_));
    const std::size_t end =
        FirstCallEnd(raw_, from, read_calls_,
                     {.bracket_tags = nemochonk_, .markers = markers_},
                     reply_ended && !nemochonk_);
    if (end == std::string::npos)
      return false;
    hidden_.resize(hidden_.size() - (raw_.size() - end));
    raw_.resize(end);
    ended_ = true;
    return true;
  }

  [[nodiscard]] std::string_view raw() const noexcept { return raw_; }
  [[nodiscard]] bool in_tools() const noexcept { return tool_mode_; }

  /// Gemma 4, NemoChonk, Inkling 2 and Muse, whose replies have readers of
  /// their own: the calls so far once the model opened one with the template's
  /// own token, the last as far as it is written. Null while there is nothing
  /// to report.
  [[nodiscard]] std::optional<std::vector<ParsedToolCall>> OwnCalls() const {
    if (ended_)
      return std::nullopt;
    std::vector<ParsedToolCall> calls;
    if (inkling_) {
      calls = InklingCalls();
      if (calls.empty())
        return std::nullopt;
    } else if (muse_channels_) {
      calls = muse_calls_;
      ParseAtemCalls(muse_message_, tools_, &calls, true);
      if (calls.empty())
        return std::nullopt;
    } else if (!call_token_) {
      return std::nullopt;
    } else {
      calls = nemochonk_ ? OpenNemochonkCalls(raw_, tools_, tool_choice_)
                         : gemma4_tool_stream_.Calls();
      if (!nemochonk_) {
        for (auto& call : calls) {
          if (!call.partial_arguments.has_value()) {
            Gemma4UnwrapEnvelope(&call.name, &call.arguments, tools_);
          }
        }
        std::erase_if(calls, [&](const auto& call) {
          return call.name == "tool_call" &&
                 !Gemma4IsDeclared(call.name, tools_) &&
                 call.partial_arguments.has_value();
        });
      }
    }
    std::erase_if(calls, [&](const auto& call) {
      return !KeepCall(call, tools_, tool_choice_) ||
             ((inkling_ || muse_channels_) && call.partial_arguments &&
              call.partial_arguments->size() < kOpenCallBytes);
    });
    if (read_calls_ && calls.size() > 1)
      calls.resize(1);
    for (auto& call : calls)
      call.id = RandomId("call_");
    return calls;
  }
  /// The token limit ended the generation (see SetCut).
  [[nodiscard]] bool cut() const noexcept { return cut_; }
  /// Logprobs reports for the last emission, in token order.
  std::vector<sampling::CapturedTokenLogprobs> take_emitted_logprobs() {
    return pending_.TakeEmitted();
  }

  // `pending_` always holds a suffix of what the model generated, so the
  // context of a marker inside it is decided against the whole response.
  [[nodiscard]] std::size_t pending_offset() const noexcept {
    return raw_.size() - pending_.size();
  }

private:
  // Inkling 2 and Muse: a call is sent once this much of its arguments is
  // written. What was sent cannot be taken back, and a broken call goes to the
  // client as text; most of those are short, and nobody waits for a short one.
  static constexpr std::size_t kOpenCallBytes = 128;

  // Inkling 2: the calls of the closed blocks and the one in the open block.
  [[nodiscard]] std::vector<ParsedToolCall> InklingCalls() const {
    std::vector<ParsedToolCall> calls;
    if (inkling_tool_seen_)
      calls = ParseInklingGeneration(raw_, tools_, tool_choice_, false, true,
                                     inkling_json_)
                  .tool_calls;
    if (recognize_tools_ && state_ == State::kInklingTool &&
        inkling_block_start_ != std::string_view::npos) {
      const auto body = std::string_view(raw_).substr(inkling_block_start_ +
                                                      kInklingHeader.size());
      if (auto open = OpenInklingCall(body, tools_))
        calls.push_back(std::move(*open));
    }
    return calls;
  }

  // Whether the parts of a reply, its calls too, stand in frames of their own.
  [[nodiscard]] bool framed() const noexcept {
    return muse_channels_ || inkling_ || north_ || gemma4_channels_;
  }

  // How many bytes at the end of pending_ are the cut-off start of a framing
  // tag: none unless the token limit ended the generation. pending_ holds
  // only what the filter kept back as possible framing, so a tail of it that
  // starts a tag and stops is framing the limit cut. Channel replies have
  // their own rule in MuseReader.
  [[nodiscard]] std::size_t CutFramingBytes() const {
    if (!cut_ || state_ == State::kThinking || muse_channels_)
      return 0;
    std::size_t bytes = std::max(HeldLiteralPrefix(pending_, kThinkStart),
                                 HeldLiteralPrefix(pending_, kThinkEnd));
    if (recognize_tools_) {
      for (const auto marker : markers_)
        bytes = std::max(bytes, HeldLiteralPrefix(pending_, marker));
      for (const auto closer : closers_)
        bytes = std::max(bytes, HeldLiteralPrefix(pending_, closer));
    }
    return bytes;
  }

  bool Emit(std::string_view piece, bool reasoning) {
    std::string whole;
    if (reasoning ? trim_thought_ : gemma4_channels_) {
      // White space at the ends of a thought, or of an answer of Gemma 4, is
      // not part of it, as in a buffered reply: none in front, and what may be
      // the last of it waits until more follows. The reports of its tokens
      // stay with it.
      auto& held = held_[reasoning ? 1 : 0];
      auto& reports = pending_.emitted();
      if (!held.begun)
        piece.remove_prefix(piece.size() - TrimLeading(piece).size());
      const auto body = TrimTrailing(piece);
      const auto space = piece.substr(body.size());
      auto first = reports.end();
      for (std::size_t left = space.size();
           left > 0 && first != reports.begin() &&
           std::prev(first)->text.size() <= left;
           --first)
        left -= std::prev(first)->text.size();
      if (body.empty()) {
        // In front of everything it goes, and its reports go with it.
        held.space.append(space);
        if (held.begun)
          held.reports.insert(held.reports.end(), first, reports.end());
        reports.clear();
        return true;
      }
      std::vector<sampling::CapturedTokenLogprobs> later(first, reports.end());
      reports.erase(first, reports.end());
      reports.insert(reports.begin(), held.reports.begin(), held.reports.end());
      held.reports = std::move(later);
      whole = std::exchange(held.space, std::string(space)).append(body);
      held.begun = true;
      piece = whole;
    }
    std::string unmarked;
    if (reasoning && piece.find(kMarkedTagEnd) != std::string_view::npos) {
      unmarked = WithoutMarks(piece);
      piece = unmarked;
    }
    if (!emit_piece_(piece, reasoning))
      return false;
    (reasoning ? emitted_reasoning_bytes_ : emitted_content_bytes_) +=
        piece.size();
    return true;
  }

  bool StructuredContent() {
    if (tool_only_) {
      const auto offset = pending_offset();
      const auto found = EarliestMarker(raw_, markers_, quotes_, offset);
      const auto start =
          found == std::string::npos ? std::string::npos : found - offset;
      if (start != std::string::npos) {
        const auto prose =
            ContentBefore(raw_, offset, found, closers_, quotes_, tools_);
        pending_.NoteEmitted(start);
        if (!prose.empty() && !Emit(prose, false)) {
          return false;
        }
        hidden_ = pending_.substr(start);
        pending_.clear();
        tool_mode_ = true;
        return true;
      }
      const auto held = std::min(
          std::max(HeldMarkerPrefix(raw_, raw_.size(), markers_, quotes_),
                   FramingHold(raw_, raw_.size(), offset, closers_, quotes_,
                               tools_)),
          pending_.size());
      const auto ready = pending_.size() - held;
      if (ready) {
        const auto text = ContentBefore(raw_, offset, offset + ready, closers_,
                                        quotes_, tools_);
        pending_.NoteEmitted(text.size());
        if (!text.empty() && !Emit(text, false)) {
          return false;
        }
      }
      pending_.erase(0, ready);
      return true;
    }
    if (!structured_started_) {
      const auto content = Trim(pending_);
      if (content.empty() || (ToolMarkerPrefix(content, markers_) &&
                              EarliestMarker(content, markers_, quotes_) != 0))
        return true;
      structured_started_ = true;
      if (EarliestMarker(content, markers_, quotes_) == 0) {
        tool_mode_ = true;
        hidden_ = std::exchange(pending_, {});
        return true;
      }
    }
    // The clear below drops the queue, so move this emission's reports out
    // first; the whole tail is content here. Copy the text instead of
    // exchanging: the pending emission's reports must survive on `pending_`
    // until the transport takes them.
    pending_.NoteEmitted(pending_.size());
    std::string text = pending_;
    pending_.clear();
    return text.empty() || Emit(text, false);
  }
  bool PushMuse(bool final) {
    while (true) {
      const auto step = muse_.Next(pending_, final, cut_);
      if (step.emit > 0) {
        if (!step.lead.empty() && !Emit(step.lead, step.thought)) {
          return false;
        }
        pending_.NoteEmitted(step.emit);
        if (!Emit(std::string_view(pending_).substr(0, step.emit),
                  step.thought)) {
          return false;
        }
      }
      if (step.tool) {
        muse_message_.append(
            std::string_view(pending_).substr(step.emit, step.drop));
        if (!step.done) {  // The message to the tool ended.
          ParseAtemCalls(muse_message_, tools_, &muse_calls_);
          muse_message_.clear();
        }
      }
      pending_.erase(0, step.emit + step.drop);
      if (step.done) {
        return true;
      }
    }
  }

  // Whether the text read last is a thought. Its bytes are kept as written.
  [[nodiscard]] bool in_thought() const {
    return muse_channels_ ? muse_.in_thought() : state_ == State::kThinking;
  }

  // Longest suffix of `view` that is a proper prefix of a North tag: those
  // bytes may still grow into the tag, so they are held, never emitted.
  static std::size_t NorthHeldSuffix(std::string_view view) {
    std::size_t held = 0;
    for (const std::string_view tag :
         {kNorthThinkClose, kNorthCallOpen, kNorthTextOpen, kNorthTextClose}) {
      for (std::size_t len = std::min(view.size(), tag.size() - 1); len > 0;
           --len) {
        if (tag.starts_with(view.substr(view.size() - len))) {
          held = std::max(held, len);
          break;
        }
      }
    }
    return held;
  }

  bool EmitNorthReason(std::string_view piece, bool end) {
    north_reason_pending_.append(piece);
    if (!north_reason_started_) {
      std::size_t lead = 0;
      while (lead < north_reason_pending_.size() &&
             std::isspace(static_cast<unsigned char>(
                 north_reason_pending_[lead])) != 0) {
        ++lead;
      }
      if (lead == north_reason_pending_.size()) {
        if (end) {
          north_reason_pending_.clear();
        }
        return true;
      }
      north_reason_pending_.erase(0, lead);
      north_reason_started_ = true;
    }
    std::size_t keep = north_reason_pending_.size();
    while (keep > 0 && std::isspace(static_cast<unsigned char>(
                           north_reason_pending_[keep - 1])) != 0) {
      --keep;
    }
    if (keep > 0 &&
        !Emit(std::string_view(north_reason_pending_).substr(0, keep), true)) {
      return false;
    }
    north_reason_pending_.erase(0, keep);
    if (end) {
      north_reason_pending_.clear();
      north_reason_started_ = false;
    }
    return true;
  }

  bool EnterNorthAction() {
    hidden_.assign(std::string_view(pending_));
    pending_.clear();
    tool_mode_ = true;
    state_ = State::kNorthAction;
    return true;
  }

  // North Mini Code block stream (see ParseNorthGeneration): route the
  // thinking body to reasoning, the text body to content, and hide the
  // action block when tools are recognized. Tags are consumed whole, so
  // chunk boundaries inside a tag never leak; the final parse stays
  // authoritative for the calls.
  bool PushNorth(bool final) {
    while (true) {
      const std::string_view view = std::string_view(pending_);
      if (state_ == State::kNorthReasoning) {
        const auto think_end = view.find(kNorthThinkClose);
        const auto action = recognize_tools_ ? view.find(kNorthCallOpen)
                                             : std::string_view::npos;
        if (action < think_end) {
          pending_.NoteEmitted(action);
          if (!EmitNorthReason(view.substr(0, action), true)) {
            return false;
          }
          pending_.erase(0, action + kNorthCallOpen.size());
          EnterNorthAction();
          continue;
        }
        if (think_end != std::string_view::npos) {
          pending_.NoteEmitted(think_end);
          if (!EmitNorthReason(view.substr(0, think_end), true)) {
            return false;
          }
          pending_.erase(0, think_end + kNorthThinkClose.size());
          state_ = State::kNorthContentStart;
          continue;
        }
        if (final) {
          pending_.NoteEmitted(view.size());
          if (!EmitNorthReason(view, true)) {
            return false;
          }
          pending_.clear();
          return true;
        }
        const std::size_t ready = view.size() - NorthHeldSuffix(view);
        pending_.NoteEmitted(ready);
        if (ready > 0 && !EmitNorthReason(view.substr(0, ready), false)) {
          return false;
        }
        pending_.erase(0, ready);
        return true;
      }
      if (state_ == State::kNorthAction) {
        const auto close = tokenization::FindNorthActionClose(hidden_, 0);
        if (close == std::string_view::npos) {
          if (final) {
            hidden_.clear();
            tool_mode_ = false;
            pending_.clear();
          }
          return true;
        }
        std::string tail = hidden_.substr(close + kNorthCallClose.size());
        hidden_.clear();
        tool_mode_ = false;
        pending_ = tail;
        state_ = State::kNorthContentStart;
        continue;
      }
      if (state_ == State::kNorthContentStart) {
        if (view.empty() && !final) {
          return true;
        }
        if (view.starts_with(kNorthTextOpen)) {
          pending_.erase(0, kNorthTextOpen.size());
          north_in_text_block_ = true;
          state_ = State::kNorthContent;
          continue;
        }
        if (recognize_tools_ && view.starts_with(kNorthCallOpen)) {
          pending_.erase(0, kNorthCallOpen.size());
          EnterNorthAction();
          continue;
        }
        if (!view.empty() && !final &&
            (kNorthTextOpen.starts_with(view) ||
             (recognize_tools_ && kNorthCallOpen.starts_with(view)))) {
          return true;
        }
        north_in_text_block_ = false;
        state_ = State::kNorthContent;
        continue;
      }
      if (state_ == State::kNorthContent) {
        const auto text_end = view.find(kNorthTextClose);
        const auto text_open = north_in_text_block_ ? std::string_view::npos
                                                    : view.find(kNorthTextOpen);
        const auto action = recognize_tools_ ? view.find(kNorthCallOpen)
                                             : std::string_view::npos;
        if (text_open != std::string_view::npos && text_open < text_end &&
            text_open < action) {
          pending_.NoteEmitted(text_open);
          if (text_open > 0 && !Emit(view.substr(0, text_open), false)) {
            return false;
          }
          pending_.erase(0, text_open + kNorthTextOpen.size());
          north_in_text_block_ = true;
          continue;
        }
        if (action < text_end && action < text_open) {
          pending_.NoteEmitted(action);
          if (action > 0 && !Emit(view.substr(0, action), false)) {
            return false;
          }
          pending_.erase(0, action + kNorthCallOpen.size());
          EnterNorthAction();
          continue;
        }
        if (text_end != std::string_view::npos) {
          pending_.NoteEmitted(text_end);
          if (text_end > 0 && !Emit(view.substr(0, text_end), false)) {
            return false;
          }
          pending_.erase(0, text_end + kNorthTextClose.size());
          north_in_text_block_ = false;
          state_ = State::kNorthContentStart;
          continue;
        }
        if (final) {
          pending_.NoteEmitted(view.size());
          if (!view.empty() && !Emit(view, false)) {
            return false;
          }
          pending_.clear();
          return true;
        }
        const std::size_t ready = view.size() - NorthHeldSuffix(view);
        pending_.NoteEmitted(ready);
        if (ready > 0 && !Emit(view.substr(0, ready), false)) {
          return false;
        }
        pending_.erase(0, ready);
        return true;
      }
      if (state_ == State::kNorthDone) {
        state_ = State::kNorthContentStart;
        continue;
      }
      pending_.clear();
      return true;
    }
  }

  // Gemma 4 thought channel (see ParseGemma4Generation): classify the text
  // incrementally through the model's own parser, emit reasoning and content
  // as they are decided. Only bytes that cannot still complete the next
  // channel marker are fed, so a marker never splits across pieces into the
  // reply; the held suffix stays in pending_ with its piece reports and
  // leaves on a later emission. Within one delta the channels keep the
  // parser's phase order: content precedes reasoning only when the block
  // opens inside the chunk. Content goes through the tool-call stream, which
  // drops complete `<|tool_call>` blocks from what the reply streams, and
  // both channels go through their control-marker filter, which drops the
  // template's `<|...>` / `<...|>` markers and ends the reply at
  // `<|tool_response>` exactly as the buffered parse does.
  bool PushGemma4(bool final) {
    const bool in_reasoning = gemma4_parser_.in_reasoning();
    const std::string_view marker = in_reasoning ? kGemma4Close : kGemma4Open;
    const std::size_t hold =
        std::min(models::gemma4::ReasoningChannelParser::HeldBackLength(
                     pending_, marker),
                 pending_.size());
    const std::size_t safe = pending_.size() - hold;
    const auto delta =
        gemma4_parser_.Push(std::string_view(pending_).substr(0, safe));
    pending_.NoteEmitted(safe);
    pending_.erase(0, safe);
    const auto emit_reasoning = [&](std::string_view text) {
      const std::string visible = gemma4_reasoning_markers_.Push(text, false);
      return visible.empty() || Emit(visible, true);
    };
    // The content channel as the reply reports it. Under a grammar it is
    // data and goes out as written. Otherwise the call stream and the marker
    // filter reduce it exactly as the buffered parse does.
    const auto emit_content = [&](std::string_view text, bool last) {
      const std::string visible =
          gemma4_json_ ? std::string(text)
                       : gemma4_content_markers_.Push(
                             gemma4_tool_stream_.Push(text, last), last);
      return visible.empty() || Emit(visible, false);
    };
    if (in_reasoning) {
      if (!delta.reasoning.empty() && !emit_reasoning(delta.reasoning)) {
        return false;
      }
      if (!delta.content.empty() && !emit_content(delta.content, false)) {
        return false;
      }
    } else {
      if (!delta.content.empty() && !emit_content(delta.content, false)) {
        return false;
      }
      if (!delta.reasoning.empty() && !emit_reasoning(delta.reasoning)) {
        return false;
      }
    }
    if (final) {
      if (!pending_.empty()) {
        // The held suffix can no longer complete a marker. Feed it and
        // release whatever the parser still holds back itself.
        const std::size_t rest = pending_.size();
        const auto tail = gemma4_parser_.Push(pending_);
        pending_.NoteEmitted(rest);
        pending_.clear();
        if (!tail.reasoning.empty() && !emit_reasoning(tail.reasoning)) {
          return false;
        }
        if (!tail.content.empty() && !emit_content(tail.content, false)) {
          return false;
        }
        const auto tail_end = gemma4_parser_.Finish();
        if (!tail_end.reasoning.empty() &&
            !emit_reasoning(tail_end.reasoning)) {
          return false;
        }
        if (!tail_end.content.empty() &&
            !emit_content(tail_end.content, false)) {
          return false;
        }
      } else {
        const auto tail_end = gemma4_parser_.Finish();
        if (!tail_end.reasoning.empty() &&
            !emit_reasoning(tail_end.reasoning)) {
          return false;
        }
        if (!tail_end.content.empty() &&
            !emit_content(tail_end.content, false)) {
          return false;
        }
      }
      // The tool-call stream releases what it still holds (an unterminated
      // block is the content the final parse also keeps) and the marker
      // filters release their own undecided tails.
      if (!emit_content({}, true)) {
        return false;
      }
      const std::string flushed_reasoning =
          gemma4_reasoning_markers_.Push({}, true);
      if (!flushed_reasoning.empty() && !Emit(flushed_reasoning, true)) {
        return false;
      }
    }
    return true;
  }

  // NemoChonk reply (see ParseNemoChonkText): the turn opens with literal
  // [THINK]..[/THINK] (its control token spellings), then the answer, then
  // [TOOL_CALLS] blocks. The tags decide the phase; the prompt's output state
  // only decides whether a reply that opens without [THINK] is already inside
  // the thought block. Every emission matches the buffered parse byte for
  // byte; tool blocks are held and settled by the final parse.
  bool PushNemochonk(bool final) {
    constexpr std::string_view kThinkOpen = "[THINK]";
    constexpr std::string_view kThinkClose = "[/THINK]";
    constexpr std::string_view kCallOpen = "[TOOL_CALLS]";
    while (true) {
      const std::string_view view = std::string_view(pending_);
      if (state_ == State::kNemochonkStart) {
        if (!final && ((view.size() < kThinkOpen.size() &&
                        kThinkOpen.starts_with(view)) ||
                       (view.size() < kThinkClose.size() &&
                        kThinkClose.starts_with(view)))) {
          return true;
        }
        if (view.starts_with(kThinkClose)) {
          // The close of a thought that was never opened is framing.
          pending_.erase(0, kThinkClose.size());
          state_ = State::kNemochonkContent;
          continue;
        }
        if (view.starts_with(kThinkOpen)) {
          pending_.erase(0, kThinkOpen.size());
          state_ = State::kNemochonkReasoning;
          continue;
        }
        state_ = extract_reasoning_ ? State::kNemochonkReasoning
                                    : State::kNemochonkContent;
        continue;
      }
      if (state_ == State::kNemochonkReasoning) {
        const std::size_t close = view.find(kThinkClose);
        if (close != std::string_view::npos) {
          pending_.NoteEmitted(close);
          if (close > 0 && !Emit(view.substr(0, close), true)) {
            return false;
          }
          pending_.erase(0, close + kThinkClose.size());
          state_ = State::kNemochonkContent;
          continue;
        }
        if (final) {
          pending_.NoteEmitted(view.size());
          if (!view.empty() && !Emit(view, true)) {
            return false;
          }
          pending_.clear();
          return true;
        }
        const std::size_t held = HeldLiteralPrefix(view, kThinkClose);
        const std::size_t ready = view.size() - held;
        pending_.NoteEmitted(ready);
        if (ready > 0 && !Emit(view.substr(0, ready), true)) {
          return false;
        }
        pending_.erase(0, ready);
        return true;
      }
      // State::kNemochonkContent: answer prose until a tool block.
      const std::size_t call = view.find(kCallOpen);
      if (call != std::string_view::npos) {
        pending_.NoteEmitted(call);
        if (call > 0 && !Emit(view.substr(0, call), false)) {
          return false;
        }
        hidden_.assign(view.substr(call));
        pending_.clear();
        tool_mode_ = true;
        return true;
      }
      if (final) {
        pending_.NoteEmitted(view.size());
        if (!view.empty() && !Emit(view, false)) {
          return false;
        }
        pending_.clear();
        return true;
      }
      const std::size_t held = HeldLiteralPrefix(view, kCallOpen);
      const std::size_t ready = view.size() - held;
      pending_.NoteEmitted(ready);
      if (ready > 0 && !Emit(view.substr(0, ready), false)) {
        return false;
      }
      pending_.erase(0, ready);
      return true;
    }
  }

  // Inkling 2 block stream (see ParseInklingGeneration): strip the framing,
  // route thinking bodies to reasoning and text bodies to content, and hide
  // tool blocks. Only END-closed blocks are consumed, so chunk boundaries
  // inside tags or JSON never emit a partial block; the per-piece tool parse
  // re-reads raw_ and the final parse stays authoritative. Every emission
  // matches the buffered parse byte for byte: valid tool blocks are dropped,
  // everything else fail-closes to content.
  bool PushInkling(bool final) {
    while (true) {
      if (state_ == State::kInklingAnswer) {
        // JSON to the end of the reply, whatever its strings hold. Only the
        // tag that closes its message is no data.
        const std::string_view view = std::string_view(pending_);
        const bool message = inkling_block_start_ != std::string_view::npos;
        std::size_t held = 0;
        if (message)
          held = view.ends_with(kInklingEnd) ? kInklingEnd.size()
                 : final                     ? 0
                         : HeldLiteralPrefix(view, kInklingEnd);
        const std::size_t ready = view.size() - held;
        pending_.NoteEmitted(ready);
        if (ready > 0 && !Emit(view.substr(0, ready), false)) {
          return false;
        }
        pending_.erase(0, ready);
        if (final) {
          pending_.clear();
        }
        return true;
      }
      if (state_ == State::kInklingHeader) {
        const std::string_view view = std::string_view(pending_);
        if (inkling_json_ && raw_.size() == view.size() &&
            !view.starts_with(kInklingHeader)) {
          // A bare JSON answer has no messages, whatever its strings hold.
          if (!final && kInklingHeader.starts_with(view)) {
            return true;
          }
          state_ = State::kInklingAnswer;
          continue;
        }
        const std::size_t header = view.find(kInklingHeader);
        if (header == std::string_view::npos) {
          if (!final) {
            // Prose is content, but a tail that could still grow into a
            // special tag is held back, so a split tag is never leaked
            // before the next piece disambiguates it.
            const std::size_t held = InklingPartialTagHeld(view);
            const std::size_t ready = view.size() - held;
            pending_.NoteEmitted(ready);
            if (ready > 0 && !Emit(view.substr(0, ready), false)) {
              return false;
            }
            pending_.erase(0, ready);
            return true;
          }
          // No header at the end of the turn: prose is content, as in the
          // buffered parse; a trailing partial tag is cut-off framing.
          const std::string_view stripped = StripInklingPartialTag(view);
          if (!stripped.empty() && !Emit(stripped, false)) {
            return false;
          }
          pending_.clear();
          return true;
        }
        pending_.NoteEmitted(header);
        if (header > 0 && !Emit(view.substr(0, header), false)) {
          return false;
        }
        inkling_block_start_ = raw_.size() - view.size() + header;
        pending_.erase(0, header + kInklingHeader.size());
        state_ = State::kInklingBody;
        continue;
      }
      if (state_ == State::kInklingBody) {
        const std::string_view view = std::string_view(pending_);
        if (view.starts_with(kInklingThinking)) {
          pending_.erase(0, kInklingThinking.size());
          state_ =
              inkling_tool_seen_ ? State::kInklingDrop : State::kInklingThink;
          continue;
        }
        if (view.starts_with(kInklingText)) {
          pending_.erase(0, kInklingText.size());
          state_ = inkling_tool_seen_ ? State::kInklingDrop
                   : inkling_json_    ? State::kInklingAnswer
                                      : State::kInklingText;
          continue;
        }
        const std::size_t invoke = view.find(kInklingInvoke);
        const std::size_t end = view.find(kInklingEnd);
        const bool tool_block = recognize_tools_ &&
                                invoke != std::string_view::npos &&
                                (end == std::string_view::npos || invoke < end);
        if (!tool_block) {
          // Unknown block kind (or no tools offered): the raw block is
          // content once it closes; the consumed header is re-emitted
          // verbatim. A tool name still arriving cannot be told apart from
          // a partial tag, so an open block is always held, never guessed.
          if (end == std::string_view::npos) {
            if (!final) {
              return true;
            }
            const std::size_t next = view.find(kInklingHeader);
            if (next == std::string_view::npos) {
              // The block runs to the end of the generation. A bare header,
              // or a tool name cut before its payload tag, is cut-off
              // framing, as in the buffered parse: nothing is emitted.
              const std::string_view body = StripInklingPartialTag(view);
              if (Trim(body).empty() ||
                  (recognize_tools_ && IsInklingToolNameStart(body, tools_))) {
                pending_.clear();
                state_ = State::kInklingHeader;
                return true;
              }
            }
            std::string raw_block = std::string(kInklingHeader) +
                                    std::string(next == std::string_view::npos
                                                    ? view
                                                    : view.substr(0, next));
            // Length-cut: a trailing partial tag is cut-off framing, as in
            // the buffered parse.
            raw_block.erase(raw_block.size() -
                            InklingPartialTagHeld(raw_block));
            if (!Emit(raw_block, false)) {
              return false;
            }
            if (next == std::string_view::npos) {
              pending_.clear();
              state_ = State::kInklingHeader;
              return true;
            }
            // The first block ends where the next header starts, exactly as
            // in the buffered parse; consume that header and classify on.
            pending_.NoteEmitted(next);
            pending_.erase(0, next + kInklingHeader.size());
            continue;
          }
          const std::string raw_block = std::string(kInklingHeader) +
                                        std::string(view.substr(0, end)) +
                                        std::string(kInklingEnd);
          pending_.NoteEmitted(end);
          if (!Emit(raw_block, false)) {
            return false;
          }
          pending_.erase(0, end + kInklingEnd.size());
          state_ = State::kInklingHeader;
          continue;
        }
        pending_.erase(0, invoke + kInklingInvoke.size());
        state_ = State::kInklingTool;
        continue;
      }
      if (state_ == State::kInklingThink || state_ == State::kInklingText) {
        const bool reasoning = state_ == State::kInklingThink;
        const std::string_view view = std::string_view(pending_);
        const std::size_t end = view.find(kInklingEnd);
        if (end != std::string_view::npos) {
          pending_.NoteEmitted(end);
          if (end > 0 && !Emit(view.substr(0, end), reasoning)) {
            return false;
          }
          pending_.erase(0, end + kInklingEnd.size());
          state_ = State::kInklingHeader;
          continue;
        }
        if (final) {
          // Length-cut inside a thinking/text block: the prose stands, but
          // a trailing partial tag is cut-off framing, as in the buffered
          // parse.
          const std::string_view stripped = StripInklingPartialTag(view);
          pending_.NoteEmitted(stripped.size());
          if (!stripped.empty() && !Emit(stripped, reasoning)) {
            return false;
          }
          pending_.clear();
          state_ = State::kInklingHeader;
          return true;
        }
        // A tail that could still grow into a special tag is held back, so
        // a split tag is never emitted before the next piece (or the final
        // flush, which drops it) disambiguates it.
        const std::size_t held = InklingPartialTagHeld(view);
        const std::size_t ready = view.size() - held;
        pending_.NoteEmitted(ready);
        if (ready > 0 && !Emit(view.substr(0, ready), reasoning)) {
          return false;
        }
        pending_.erase(0, ready);
        return true;
      }
      if (state_ == State::kInklingDrop) {
        // Past the first tool block a thinking/text block ends the turn:
        // everything from its header on is dropped, exactly where the
        // buffered parse stops. The state is terminal.
        pending_.clear();
        return true;
      }
      // State::kInklingTool: wait for the block END. Validating only at END
      // is exact: the JSON is complete exactly when END has arrived, so an
      // incomplete payload can never be mistaken for a malformed one.
      const std::size_t pending_off = raw_.size() - pending_.size();
      const std::string_view view = std::string_view(pending_);
      const std::size_t end = InklingCallEnd(view, final);
      if (end == std::string_view::npos && !final) {
        return true;
      }
      std::size_t body_end =
          end == std::string_view::npos ? raw_.size() : pending_off + end;
      bool advance_to_header = false;
      if (end == std::string_view::npos) {
        // Length-cut: a later header starts a new block, exactly as in the
        // buffered parse.
        const std::string after_header_tail =
            raw_.substr(inkling_block_start_ + kInklingHeader.size());
        if (const std::size_t next = after_header_tail.find(kInklingHeader);
            next != std::string_view::npos) {
          body_end = inkling_block_start_ + kInklingHeader.size() + next;
          advance_to_header = true;
        }
      }
      // A copy, not a view: raw_.substr on the std::string member returns a
      // temporary, and the validator reads it after this full-expression.
      std::string after_header = raw_.substr(
          inkling_block_start_ + kInklingHeader.size(),
          body_end - (inkling_block_start_ + kInklingHeader.size()));
      if (end == std::string_view::npos) {
        // Length-cut: a trailing partial tag is cut-off framing, dropped
        // before validation exactly as in the buffered parse.
        after_header.erase(after_header.size() -
                           InklingPartialTagHeld(after_header));
      }
      std::string call_name;
      std::vector<tokenization::ChatMessage::ToolArgument> arguments;
      const bool valid =
          ParseInklingToolBlock(after_header, &call_name, &arguments);
      if (!valid) {
        if (end == std::string_view::npos && !advance_to_header) {
          // Length-cut at the end of the generation: the payload is
          // incomplete so no call is emitted, and the framing is tool-call
          // text, never client prose, so nothing lands in content either
          // (the buffered parse drops it too).
        } else {
          // Fail-closed to content, byte-exact with the buffered parse: a
          // closed block keeps its END tag, as the buffered parse emits it.
          pending_.NoteEmitted(body_end - pending_off);
          const std::size_t block_bytes =
              body_end - inkling_block_start_ +
              (end == std::string_view::npos ? 0 : kInklingEnd.size());
          if (!Emit(raw_.substr(inkling_block_start_, block_bytes), false)) {
            return false;
          }
        }
      }
      if (valid) {
        inkling_tool_seen_ = true;
      }
      pending_.erase(
          0, body_end - pending_off +
                 (end == std::string_view::npos ? 0 : kInklingEnd.size()));
      inkling_block_start_ = std::string_view::npos;
      state_ = State::kInklingHeader;
      if (advance_to_header) {
        continue;
      }
      if (end == std::string_view::npos) {
        return true;
      }
    }
  }

  enum class State : std::uint8_t {
    kInitial,
    kThinking,
    kContent,
    kInklingHeader,
    kInklingBody,
    kInklingThink,
    kInklingText,
    kInklingAnswer,
    kInklingTool,
    kInklingDrop,
    kNorthReasoning,
    kNorthContentStart,
    kNorthContent,
    kNorthAction,
    kNorthDone,
    kGemma4Channel,
    kNemochonkStart,
    kNemochonkReasoning,
    kNemochonkContent,
  };

  EmitCallback emit_piece_;
  bool structured_started_{false};
  core::Utf8Decoder decoder_;
  ToolTagNormalizer tag_normalizer_;
  std::string raw_;
  MetaString pending_;
  std::string hidden_;
  State state_{State::kInitial};
  bool tool_mode_{false};
  bool raw_content_{false};
  bool tool_only_{false};
  bool recognize_tools_{false};
  ToolMarkerSet markers_;
  QuoteTracker quotes_;
  ToolCloserSet closers_;
  std::span<const tokenization::ChatTool> tools_;
  ChatRequest::ToolChoice tool_choice_{ChatRequest::ToolChoice::kAuto};
  bool muse_channels_{false};
  MuseReader muse_;
  bool inkling_{false};
  bool inkling_json_{false};
  // North Mini Code block stream; derived from the tool format, as the
  // markers are. Set in the constructor body.
  bool north_{false};
  std::string north_reason_pending_;
  bool north_reason_started_{false};
  bool north_in_text_block_{false};
  bool gemma4_channels_{false};
  // A constrained turn (response_format): the content channel is data. Set
  // in the constructor body, as the channels flags are.
  bool gemma4_json_{false};
  bool nemochonk_{false};
  // Gemma 4 thought channel: the parser owns the open/closed phase and the
  // held-back marker bytes; pending_ holds the same bytes for their reports.
  models::gemma4::ReasoningChannelParser gemma4_parser_;
  // Hides the content channel's complete tool-call blocks from the streamed
  // content (the parse reads raw_, which keeps them).
  Gemma4ToolCallStream gemma4_tool_stream_;
  bool call_token_{false};
  // Set once `<|tool_response>` has been seen: the reply ends there and both
  // channel filters drop every later byte (the buffered parse cuts the raw
  // reply at the same marker).
  bool gemma4_cut_{false};
  // Written by a reasoning filter that may not end the reply (a constrained
  // Gemma turn); no code reads it.
  bool gemma4_json_cut_{false};
  // Drops the template's control markers from each channel and ends the reply
  // at `<|tool_response>`.
  Gemma4ControlFilter gemma4_content_markers_{&gemma4_cut_};
  Gemma4ControlFilter gemma4_reasoning_markers_{&gemma4_cut_};
  // Offset of the current tool block's header in raw_, for exact re-emission
  // when the final parse fail-closes it to content. npos outside a tool block.
  std::size_t inkling_block_start_{std::string_view::npos};
  // A thinking/text block after the first accepted tool block ends the turn:
  // later channel blocks are dropped, exactly as the buffered parse does.
  bool inkling_tool_seen_{false};
  // Muse: the calls of the messages that ended, and the one being written.
  std::vector<ParsedToolCall> muse_calls_;
  std::string muse_message_;
  std::optional<sampling::JsonConstraint::ToolFormat> format_;
  bool extract_reasoning_{false};
  std::size_t emitted_content_bytes_{0};
  std::size_t emitted_reasoning_bytes_{0};
  // Whether the buffered parse drops the white space at the ends of a thought.
  // It keeps it under a grammar and in the formats with a block per thought.
  bool trim_thought_{true};
  // White space at the end of the answer [0] and of the thought [1] so far, not
  // sent yet, with the reports of its tokens.
  struct Held {
    bool begun{false};
    std::string space;
    std::vector<sampling::CapturedTokenLogprobs> reports;
  };
  std::array<Held, 2> held_;
  bool trim_reasoning_separator_{false};
  /// What the answer begins with has been looked at.
  bool answer_begun_{false};
  bool reasoning_start_{false};
  bool cut_{false};
  // Set for a client that takes one call at a time.
  CallReader read_calls_;
  bool ended_{false};
};

// Like llama.cpp's task_result_state, retain IDs by call index and publish
// only the newly parsed argument suffix. Final parsing remains authoritative.
class StreamingToolCalls {
public:
  using Emit = std::function<bool(const ToolDelta&)>;
  explicit StreamingToolCalls(Emit emit) : emit_(std::move(emit)) {}

  bool Update(const std::vector<ParsedToolCall>& calls) {
    for (std::size_t index = 0; index < calls.size(); ++index) {
      const auto& call = calls[index];
      const auto arguments =
          call.partial_arguments.value_or(ArgumentsJson(call.arguments));
      const bool added = index == calls_.size();
      if (added)
        calls_.push_back({call.id, call.name, {}, false});
      auto& previous = calls_[index];
      if (previous.name != call.name ||
          !arguments.starts_with(previous.arguments)) {
        // A still-unfinished quotation or value can make a partial parse
        // temporarily disappear. Only the final parse may accept the turn.
        continue;
      }
      const bool complete = !call.partial_arguments.has_value();
      const auto delta = arguments.substr(previous.arguments.size());
      if (added || !delta.empty() || (complete && !previous.complete)) {
        if (!emit_({index, added ? previous.id : "", added ? previous.name : "",
                    delta, complete}))
          return false;
      }
      previous.arguments = arguments;
      previous.complete = complete;
    }
    return true;
  }

  bool Finish(const std::vector<ParsedToolCall>& calls, bool interrupted) {
    if (!Update(calls))
      return false;
    for (std::size_t index = 0; index < calls_.size(); ++index) {
      const auto& sent = calls_[index];
      if (index >= calls.size()) {
        if (interrupted && !sent.complete)
          continue;
      } else if (sent.name == calls[index].name &&
                 sent.arguments == ArgumentsJson(calls[index].arguments) &&
                 sent.complete) {
        continue;
      }
      throw std::runtime_error("streamed tool call did not complete safely");
    }
    return true;
  }

private:
  struct Call {
    std::string id;
    std::string name;
    std::string arguments;
    bool complete;
  };
  Emit emit_;
  std::vector<Call> calls_;
};

ParsedGeneration ParseReply(
    std::string_view raw, bool cut, const ChatRequest& chat,
    TextGenerationBackend::InitialOutputState initial, ToolMarkerSet markers,
    ToolCloserSet closers, QuoteTracker& quotes, bool enforce_required,
    bool partial = false, bool muse_channels = false,
    bool lfm2_pythonic = false, bool inkling = false,
    std::optional<sampling::JsonConstraint::ToolFormat> format = {},
    bool north = false, bool gemma4_channels = false, bool nemochonk = false) {
  if (nemochonk) {
    return ParseNemochonkGeneration(raw, chat.tools, chat.tool_choice,
                                    enforce_required, partial);
  }
  if (muse_channels) {
    return ParseMuseGeneration(raw, initial, chat.tools, chat.tool_choice,
                               chat.response_format != nullptr,
                               enforce_required, !partial, cut);
  }
  // Inkling 2 parses complete blocks only, whatever the marker set is; the
  // clamp below is for the marker-driven stock path.
  if (inkling) {
    return ParseInklingGeneration(raw, chat.tools, chat.tool_choice,
                                  enforce_required, partial,
                                  chat.response_format != nullptr);
  }
  if (north) {
    return ParseNorthGeneration(raw, initial, chat.tools, chat.tool_choice,
                                enforce_required, partial);
  }
  // Gemma 4 reads the thought channel from the whole raw text, so the clamp
  // below is for the marker-driven stock path too.
  if (gemma4_channels) {
    return ParseGemma4Generation(
        raw, chat.tools, chat.tool_choice, enforce_required,
        initial == TextGenerationBackend::InitialOutputState::kReasoning,
        partial, chat.response_format != nullptr, chat.continue_final_message);
  }
  // Native grammars establish argument framing before the value completes.
  // Recovery from unconstrained/JSON fallback text still requires a full call.
  partial = partial && markers.size() <= 2;
  return chat.response_format || chat.constrained_tools
             ? ParseStructuredGeneration(
                   raw, initial, chat.tools, chat.tool_choice, enforce_required,
                   chat.constrained_tools && !chat.response_format, markers,
                   closers, quotes, partial, format)
             : ParseGeneration(raw, initial, chat.tools, chat.tool_choice,
                               enforce_required, markers, closers, quotes,
                               partial, lfm2_pythonic, inkling, north,
                               gemma4_channels);
}

// "parallel_tool_calls": false: at most one call, also where a reply holds
// several in one list.
void KeepOneCall(const ChatRequest& chat, ParsedGeneration* generated) {
  auto& calls = generated->tool_calls;
  if (!chat.parallel_tool_calls && calls.size() > 1)
    calls.erase(calls.begin() + 1, calls.end());
}

template<typename... Family>
ParsedGeneration StreamingGeneration(const StreamingTextFilter& filter,
                                     const ChatRequest& chat,
                                     Family&&... family) {
  auto generated = ParseReply(filter.raw(), filter.cut(), chat,
                              std::forward<Family>(family)...);
  KeepOneCall(chat, &generated);
  return generated;
}

// Whether `raw` ends between the last two lines of a Qwen call. A reply may end
// there, one that is still being written goes on.
bool LastCallLineToCome(std::string_view raw) {
  using Syntax = tokenization::QwenToolSyntax;
  const auto open = raw.rfind(Syntax::kCallOpen);
  return open != std::string_view::npos &&
         TrimTrailing(raw).ends_with(Syntax::kFunctionClose) &&
         raw.find(Syntax::kCallClose, open) == std::string_view::npos;
}

// What reads the calls of a reply for a client that takes one at a time, null
// for any other (see FirstCallEnd).
template<typename Initial, typename Markers, typename Closers,
         typename... Family>
CallReader OneCallReader(const ChatRequest& chat, Initial initial,
                         Markers markers, Closers closers, Family... family) {
  if (chat.parallel_tool_calls || chat.tools.empty() ||
      chat.tool_choice == ChatRequest::ToolChoice::kNone)
    return {};
  return [&chat, initial, markers, closers, family...](std::string_view raw) {
    QuoteTracker quotes;
    auto calls = ParseReply(raw, false, chat, initial, markers, closers, quotes,
                            false, false, family...)
                     .tool_calls;
    if (!calls.empty() && LastCallLineToCome(raw))
      calls.pop_back();
    CallsRead read{.count = calls.size(), .first = {}};
    if (!calls.empty())
      read.first = calls.front().name + ArgumentsJson(calls.front().arguments);
    return read;
  };
}

// Ends the generation where such a reader ends the reply: what the model writes
// behind it costs time, and the next turn could not continue from it. Runs on
// the thread that generates and may outlive the request, so it owns what it
// reads with. Null for a client that takes every call.
auto OneCallReplyEnd(const TextGenerationBackend& backend,
                     const ChatRequest& chat,
                     TextGenerationBackend::InitialOutputState initial)
    -> decltype(ChatRequest::reply_end) {
  if (!OneCallReader(chat, initial, ToolMarkerSet{}, ToolCloserSet{}))
    return {};
  // What a reader looks at; never the messages.
  auto asked = std::make_shared<ChatRequest>();
  asked->tools = chat.tools;
  asked->tool_choice = chat.tool_choice;
  asked->constrained_tools = chat.constrained_tools;
  asked->parallel_tool_calls = chat.parallel_tool_calls;
  asked->response_format = chat.response_format;
  return [asked = std::shared_ptr<const ChatRequest>(std::move(asked)), initial,
          muse = backend.muse_channel_parse(),
          lfm2 = backend.lfm2_pythonic_tools(),
          inkling = backend.inkling_block_parse(),
          gemma4 = backend.gemma4_channel_parse(),
          nemochonk = backend.nemochonk_parse()](
             std::optional<sampling::JsonConstraint::ToolFormat> format)
             -> ChatRequest::ReplyEnd {
    static constexpr std::array<std::string_view, 1> kLfm2ToolStart{
        kLfm2CallStart};
    const ToolMarkerSet markers =
        lfm2 ? ToolMarkerSet(kLfm2ToolStart) : ToolMarkers(format);
    const bool north =
        format && *format == sampling::JsonConstraint::ToolFormat::kCohere2Moe;
    return [asked, markers,
            read_calls = OneCallReader(*asked, initial, markers,
                                       ToolClosers(format), muse, lfm2, inkling,
                                       format, north, gemma4, nemochonk),
            framed = muse || inkling || north || gemma4, nemochonk,
            decoder = core::Utf8Decoder(), tags = ToolTagNormalizer(),
            raw = std::string()](std::string_view piece) mutable {
      const std::size_t before = raw.size();
      raw += tags.Push(decoder.Push(piece, false), false);
      return FirstCallEnd(raw, before, read_calls,
                          {.framed = framed,
                           .bracket_tags = nemochonk,
                           .markers = markers},
                          /*writing=*/true) != std::string::npos;
    };
  };
}

// Such a client got what it asked for with the first complete call: it can run
// it, also when the token limit fell in what the model wrote behind it.
void SettleOneCall(const ChatRequest& chat, const ParsedGeneration& generated,
                   TextGenerationBackend::Result* result) {
  if (!chat.parallel_tool_calls && !generated.tool_calls.empty())
    result->finish_reason = TextGenerationBackend::FinishReason::kStop;
}

// Responses uses semantic SSE events, rather than Chat Completions chunks.
// Build the same output items for streaming and buffered responses.
class ResponsesOutput {
public:
  static constexpr bool kTypedErrors = false;

  /// `thinking`: what the reply runs with (AppliedThinking::word).
  ResponsesOutput(std::string model, HttpResponse::BodyWriter writer,
                  const ChatRequest& chat, std::string_view thinking)
      : writer_(std::move(writer)), namespaces_(chat.tool_namespaces) {
    response_ = json::Value::object();
    response_["id"] = RandomId("resp_");
    response_["object"] = "response";
    response_["created_at"] = Now();
    response_["model"] = std::move(model);
    response_["status"] = "in_progress";
    response_["error"] = json::Value();
    response_["incomplete_details"] = json::Value();
    response_["usage"] = json::Value();
    response_["output"] = json::Value::array();
    response_["store"] = false;
    response_["truncation"] = "disabled";
    // Null where this API has no word for it, like a level that is a number.
    json::Value effort;
    if (thinking == "off")
      effort = "none";
    else if (thinking == "none" || thinking == "minimal" || thinking == "low" ||
             thinking == "medium" || thinking == "high" || thinking == "xhigh")
      effort = std::string(thinking);
    response_["reasoning"] = json::Value::object();
    response_["reasoning"]["effort"] = std::move(effort);
    response_["reasoning"]["summary"] = json::Value();
    response_["parallel_tool_calls"] =
        !chat.tools.empty() && chat.parallel_tool_calls;
    response_["tool_choice"] =
        chat.tools.empty() || chat.tool_choice == ChatRequest::ToolChoice::kNone
            ? "none"
        : chat.tool_choice == ChatRequest::ToolChoice::kRequired ? "required"
                                                                 : "auto";
    if (!chat.forced_tool_name.empty()) {
      response_["tool_choice"] = json::Value::object();
      response_["tool_choice"]["type"] = "function";
      response_["tool_choice"]["name"] = chat.forced_tool_name;
    }
    response_["tools"] = json::Value::array();
    for (const auto& tool : chat.tools) {
      const auto definition = json::parse(tool.definition_json);
      auto function = *definition.find("function");
      function["type"] = "function";
      response_["tools"].push_back(std::move(function));
    }
  }

  bool Begin() {
    return Lifecycle("response.created") && Lifecycle("response.in_progress");
  }

  bool Progress(const TextGenerationBackend::PromptProgress& progress) {
    auto event = json::Value::object();
    event["type"] = "response.in_progress";
    event["response"] = response_;
    event["prompt_progress"] = PromptProgressJson(progress);
    return Emit(std::move(event));
  }

  /// `logged` are the log probabilities of the tokens in `text`, when the
  /// request asked for them. The API has a place for those of the answer only.
  bool Append(std::string_view text, bool reasoning,
              const std::vector<sampling::CapturedTokenLogprobs>& logged = {}) {
    if (text.empty())
      return true;
    if (!CloseTool("incomplete"))
      return false;
    if (!active_ || reasoning_ != reasoning) {
      if (!CloseItem("completed"))
        return false;
      reasoning_ = reasoning;
      active_ = true;
      item_ = json::Value::object();
      item_["id"] = RandomId(reasoning ? "rs_" : "msg_");
      item_["type"] = reasoning ? "reasoning" : "message";
      item_["status"] = "in_progress";
      item_[reasoning ? "summary" : "content"] = json::Value::array();
      if (!reasoning)
        item_["role"] = "assistant";
      auto added = IndexedEvent("response.output_item.added");
      added["item"] = item_;
      if (!Emit(std::move(added)))
        return false;
      text_.clear();
      logprobs_ = json::Value::array();
      auto part = PartEvent(reasoning ? "response.reasoning_summary_part.added"
                                      : "response.content_part.added");
      part["part"] = Part();
      if (!Emit(std::move(part)))
        return false;
    }
    text_.append(text);
    auto delta = PartEvent(reasoning ? "response.reasoning_summary_text.delta"
                                     : "response.output_text.delta");
    delta["delta"] = std::string(text);
    if (!reasoning) {
      auto entries = json::Value::array();
      if (!logged.empty())
        entries = *ChatContentLogprobsJson(logged).find("content");
      for (const auto& entry : entries.items())
        logprobs_.push_back(entry);
      delta["logprobs"] = std::move(entries);
    }
    return Emit(std::move(delta));
  }

  bool Tool(const ToolDelta& call) {
    if (!call.id.empty()) {
      if (!CloseItem("completed"))
        return false;
      tool_ = json::Value::object();
      tool_["id"] = RandomId("fc_");
      tool_["type"] = "function_call";
      tool_["call_id"] = call.id;
      tool_["name"] = call.name;
      if (const auto it = namespaces_.find(call.name); it != namespaces_.end())
        tool_["namespace"] = it->second;
      tool_["arguments"] = "";
      tool_["status"] = "in_progress";
      tool_arguments_.clear();
      auto added = IndexedEvent("response.output_item.added");
      added["item"] = tool_;
      if (!Emit(std::move(added)))
        return false;
    }
    tool_arguments_ += call.arguments;
    if (!call.arguments.empty()) {
      auto delta = IndexedEvent("response.function_call_arguments.delta");
      delta["item_id"] = tool_.member_str("id");
      delta["delta"] = call.arguments;
      if (!Emit(std::move(delta)))
        return false;
    }
    return !call.complete || CloseTool("completed");
  }

  bool CloseTool(const char* status) {
    if (tool_.is_null())
      return connected_;
    unfinished_tool_ |= std::string_view(status) == "incomplete";
    auto done = IndexedEvent("response.function_call_arguments.done");
    done["item_id"] = tool_.member_str("id");
    done["name"] = tool_.member_str("name");
    done["arguments"] = tool_arguments_;
    if (!Emit(std::move(done)))
      return false;
    tool_["arguments"] = tool_arguments_;
    tool_["status"] = status;
    auto closed = IndexedEvent("response.output_item.done");
    closed["item"] = tool_;
    response_["output"].push_back(std::move(tool_));
    tool_ = json::Value();
    ++output_index_;
    return Emit(std::move(closed));
  }

  json::Value Complete(const TextGenerationBackend::Result& result) {
    const bool limited =
        result.finish_reason == TextGenerationBackend::FinishReason::kLength;
    CloseTool("incomplete");
    CloseItem(limited ? "incomplete" : "completed");
    response_["status"] =
        limited || unfinished_tool_ ? "incomplete" : "completed";
    if (limited)
      response_["incomplete_details"]["reason"] = "max_output_tokens";
    else if (unfinished_tool_)
      response_["incomplete_details"] = json::Value::object();
    auto usage = json::Value::object();
    usage["input_tokens"] = result.prompt_tokens;
    usage["input_tokens_details"]["cached_tokens"] =
        result.cached_prompt_tokens;
    usage["input_tokens_details"]["cache_write_tokens"] = result.prefill_tokens;
    usage["output_tokens"] = result.completion_tokens;
    usage["output_tokens_details"]["reasoning_tokens"] =
        result.reasoning_tokens;
    usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
    response_["usage"] = std::move(usage);
    response_["timings"] = GenerationTimings(result);
    Lifecycle(limited || unfinished_tool_ ? "response.incomplete"
                                          : "response.completed");
    return response_;
  }

  bool Fail(std::string_view message) {
    response_["status"] = "failed";
    // Responses defines a closed error-code enum. Keep the specific runtime
    // code in the request log, rather than emitting an invalid wire value.
    response_["error"]["code"] = "server_error";
    response_["error"]["message"] = std::string(message);
    return Lifecycle("response.failed");
  }

private:
  json::Value IndexedEvent(std::string_view type) const {
    auto event = json::Value::object();
    event["type"] = std::string(type);
    event["output_index"] = output_index_;
    return event;
  }

  json::Value PartEvent(std::string_view type) const {
    auto event = IndexedEvent(type);
    event["item_id"] = item_.member_str("id");
    event[reasoning_ ? "summary_index" : "content_index"] = 0;
    return event;
  }

  json::Value Part() const {
    auto part = json::Value::object();
    part["type"] = reasoning_ ? "summary_text" : "output_text";
    part["text"] = text_;
    if (!reasoning_) {
      part["annotations"] = json::Value::array();
      part["logprobs"] = logprobs_;
    }
    return part;
  }

  bool CloseItem(const char* status) {
    if (!active_)
      return connected_;
    auto done = PartEvent(reasoning_ ? "response.reasoning_summary_text.done"
                                     : "response.output_text.done");
    done["text"] = text_;
    if (!reasoning_)
      done["logprobs"] = logprobs_;
    if (!Emit(std::move(done)))
      return false;
    auto part = Part();
    auto part_done =
        PartEvent(reasoning_ ? "response.reasoning_summary_part.done"
                             : "response.content_part.done");
    part_done["part"] = part;
    if (!Emit(std::move(part_done)))
      return false;
    item_[reasoning_ ? "summary" : "content"].push_back(std::move(part));
    item_["status"] = status;
    auto item_done = IndexedEvent("response.output_item.done");
    item_done["item"] = item_;
    response_["output"].push_back(item_);
    active_ = false;
    ++output_index_;
    return Emit(std::move(item_done));
  }

  bool Lifecycle(std::string_view type) {
    auto event = json::Value::object();
    event["type"] = std::string(type);
    event["response"] = response_;
    return Emit(std::move(event));
  }

  bool Emit(json::Value event) {
    if (!writer_)
      return true;
    if (!connected_)
      return false;
    event["sequence_number"] = sequence_++;
    connected_ =
        writer_("event: " + event.member_str("type") + "\n" + Sse(event));
    return connected_;
  }

  HttpResponse::BodyWriter writer_;
  std::map<std::string, std::string> namespaces_;
  json::Value response_;
  json::Value item_;
  json::Value tool_;
  std::string tool_arguments_;
  std::string text_;
  /// The log probabilities of `text_`, token by token.
  json::Value logprobs_ = json::Value::array();
  std::size_t sequence_{0};
  std::size_t output_index_{0};
  bool active_{false};
  bool reasoning_{false};
  bool connected_{true};
  bool unfinished_tool_{false};
};

HttpResponse NonStreamingResponse(
    const ParsedChatRequest& request, TextGenerationBackend& backend,
    const std::shared_ptr<TextGenerationBackend::GenerationRequest>& generation,
    TextGenerationBackend::InitialOutputState initial_output_state) {
  auto result = generation->Wait();
  if (result.cancelled) {
    RecordServerMetrics(result);
    auto cancelled = CancelledError();
    cancelled.log_details =
        GenerationLogDetails(result, request.chat.reasoning);
    return cancelled;
  }
  const auto format = generation->ToolFormat();
  const ToolMarkerSet base_markers = ToolMarkers(format);  // LFM2: see below
  const auto closers = ToolClosers(format);
  // LFM2: the pythonic opener is not in ToolMarkers. When the backend serves
  // LFM2.5 pythonic tools and tools are offered, hold streaming back from it
  // so the final parse emits the calls.
  static constexpr std::array<std::string_view, 1> kLfm2ToolStart{
      "<|tool_call_start|>"};
  const bool lfm2 = backend.lfm2_pythonic_tools();
  const bool lfm2_tools_offered =
      lfm2 && !request.chat.tools.empty() &&
      request.chat.tool_choice != ChatRequest::ToolChoice::kNone;
  const ToolMarkerSet markers =
      lfm2_tools_offered ? ToolMarkerSet(kLfm2ToolStart) : base_markers;
  const bool muse = backend.muse_channel_parse();
  const bool inkling = backend.inkling_block_parse();
  const bool north =
      format && *format == sampling::JsonConstraint::ToolFormat::kCohere2Moe;
  const bool gemma4 = backend.gemma4_channel_parse();
  const bool nemochonk = backend.nemochonk_parse();
  const auto log_details = GenerationLogDetails(result, request.chat.reasoning);
  core::Utf8Decoder decoder;
  std::string decoded = NormalizeToolTags(decoder.Push(result.text, true));
  // The token limit can end a reply inside a framing tag, and a client may take
  // one call at a time. The streamed reply never shows what is behind that
  // (StreamingTextFilter::SetCut, EndedWithCall): run the same filter over the
  // text, parse what it kept and drop what it would drop, so both transports
  // report the same reply.
  bool cut =
      result.finish_reason == TextGenerationBackend::FinishReason::kLength &&
      !inkling && !gemma4 && !nemochonk;
  auto read_calls =
      OneCallReader(request.chat, initial_output_state, markers, closers, muse,
                    lfm2, inkling, format, north, gemma4, nemochonk);
  std::optional<StreamingTextFilter> probe;
  if (cut || read_calls) {
    probe.emplace(
        initial_output_state, [](std::string_view, bool) { return true; },
        request.chat.response_format != nullptr,
        request.chat.constrained_tools && !request.chat.response_format,
        !request.chat.tools.empty() &&
            request.chat.tool_choice != ChatRequest::ToolChoice::kNone,
        markers, closers, request.chat.tools, muse, format, inkling,
        /*start_in_tools=*/lfm2_tools_offered &&
            request.chat.tool_choice == ChatRequest::ToolChoice::kRequired,
        gemma4, nemochonk, request.chat.tool_choice);
    probe->TakeOneCall(std::move(read_calls));
    probe->Push(result.text);
    if (probe->EndedWithCall(result.reply_ended)) {
      result.finish_reason = TextGenerationBackend::FinishReason::kStop;
      cut = false;
    }
    probe->SetCut(cut);
    probe->Push({}, true);
    decoded = std::string(probe->raw());
  }
  QuoteTracker quotes;
  ParsedGeneration generated;
  if (nemochonk) {
    generated = ParseNemochonkGeneration(
        decoded, request.chat.tools, request.chat.tool_choice,
        result.finish_reason == TextGenerationBackend::FinishReason::kStop);
  } else if (muse) {
    generated = ParseMuseGeneration(
        decoded, initial_output_state, request.chat.tools,
        request.chat.tool_choice, request.chat.response_format != nullptr,
        result.finish_reason == TextGenerationBackend::FinishReason::kStop,
        true, cut);
  } else if (inkling) {
    generated = ParseInklingGeneration(
        decoded, request.chat.tools, request.chat.tool_choice,
        result.finish_reason == TextGenerationBackend::FinishReason::kStop,
        false, request.chat.response_format != nullptr);
  } else if (gemma4) {
    // The thought channel is framing of its own: it splits before the
    // structured branch reads the reply, exactly as ParseReply does. A
    // constrained turn keeps the channels but hands the content channel
    // over as the grammar wrote it.
    generated = ParseGemma4Generation(
        decoded, request.chat.tools, request.chat.tool_choice,
        result.finish_reason == TextGenerationBackend::FinishReason::kStop,
        initial_output_state ==
            TextGenerationBackend::InitialOutputState::kReasoning,
        /*partial=*/false, request.chat.response_format != nullptr,
        request.chat.continue_final_message);
  } else if (request.chat.response_format || request.chat.constrained_tools) {
    generated = ParseStructuredGeneration(
        decoded, initial_output_state, request.chat.tools,
        request.chat.tool_choice,
        result.finish_reason == TextGenerationBackend::FinishReason::kStop,
        request.chat.constrained_tools && !request.chat.response_format,
        markers, closers, quotes, false, format);
  } else {
    generated = ParseGeneration(
        decoded, initial_output_state, request.chat.tools,
        request.chat.tool_choice,
        result.finish_reason == TextGenerationBackend::FinishReason::kStop,
        markers, closers, quotes, false, lfm2, inkling, north, gemma4);
  }
  KeepOneCall(request.chat, &generated);
  if (cut) {
    const auto tail = probe->CutFraming();
    if (!tail.empty() && generated.text.ends_with(tail))
      generated.text.resize(generated.text.size() - tail.size());
    if (probe->in_tools())
      DropCutCallFraming(&generated.text, markers, closers);
    if (lfm2_tools_offered)
      DropCutLfm2Block(&generated);
  }
  SettleOneCall(request.chat, generated, &result);
  // The reply as returned is what a turn-2 echo must reproduce. Remember it
  // so a client that replays the turn without reasoning_content gets the
  // generated prefix restored (see RestoreGeneratedReasoning).
  if (generated.tool_calls.empty() && !generated.reasoning_content.empty()) {
    GeneratedHistory::Instance().Remember(
        request.chat.messages, request.chat.client_id, generated.text,
        generated.reasoning_content);
  }

  json::Value response = json::Value::object();
  response["id"] = RandomId("chatcmpl-");
  response["object"] = "chat.completion";
  response["created"] = Now();
  response["model"] = backend.model_id();
  json::Value choices = json::Value::array();
  json::Value choice = json::Value::object();
  choice["index"] = 0;
  json::Value message = json::Value::object();
  message["role"] = "assistant";
  if (!generated.reasoning_content.empty()) {
    message["reasoning_content"] = generated.reasoning_content;
  }
  if (request.chat.spoken) {
    message["content"] = json::Value();
    message["audio"] = request.chat.spoken->Message(generated.text, Now());
  } else if (generated.text.empty() && !generated.tool_calls.empty()) {
    message["content"] = json::Value();
  } else {
    message["content"] = generated.text;
  }
  if (!generated.tool_calls.empty()) {
    message["tool_calls"] = ToolCallsJson(generated.tool_calls);
  }
  choice["message"] = std::move(message);
  // One entry per emitted token in order, including reasoning tokens and
  // tokens consumed by tool framing. Omitted when off, so an unarmed
  // request's body is byte-identical to before.
  if (request.sampling.logprobs) {
    choice["logprobs"] = ChatContentLogprobsJson(result.token_logprobs);
  }
  choice["finish_reason"] = FinishReason(result, !generated.tool_calls.empty());
  choices.push_back(std::move(choice));
  response["choices"] = std::move(choices);
  response["usage"] = Usage(result);
  response["timings"] = GenerationTimings(result);
  RecordServerMetrics(result);

  std::ostringstream timing;
  timing << std::fixed << std::setprecision(3) << "ttft;dur=" << result.ttft_ms
         << ", inter_token;dur=" << result.mean_inter_token_ms
         << ", max_inter_token;dur=" << result.max_inter_token_ms;

  return {
      .status = 200,
      .reason = "OK",
      .body = response.dump(),
      .headers = {{"Server-Timing", timing.str()}},
      .streaming_body = {},
      .log_details = log_details,
  };
}

HttpResponse StreamingResponse(
    const ParsedChatRequest& request, TextGenerationBackend& backend,
    std::shared_ptr<TextGenerationBackend::GenerationRequest> generation,
    TextGenerationBackend::InitialOutputState initial_output_state) {
  const std::string id = RandomId("chatcmpl-");
  const long long created = Now();
  const std::string model = backend.model_id();
  const auto format = generation->ToolFormat();
  const ToolMarkerSet base_markers = ToolMarkers(format);  // LFM2: see below
  const auto closers = ToolClosers(format);
  // LFM2: the pythonic opener is not in ToolMarkers. When the backend serves
  // LFM2.5 pythonic tools and tools are offered, hold streaming back from it
  // so the final parse emits the calls.
  static constexpr std::array<std::string_view, 1> kLfm2ToolStart{
      "<|tool_call_start|>"};
  const bool lfm2 = backend.lfm2_pythonic_tools();
  const bool lfm2_tools_offered =
      lfm2 && !request.chat.tools.empty() &&
      request.chat.tool_choice != ChatRequest::ToolChoice::kNone;
  const ToolMarkerSet markers =
      lfm2_tools_offered ? ToolMarkerSet(kLfm2ToolStart) : base_markers;
  const bool north =
      format && *format == sampling::JsonConstraint::ToolFormat::kCohere2Moe;
  const bool nemochonk = backend.nemochonk_parse();
  auto stream_log = std::make_shared<HttpResponse::StreamLog>();
  return {
      .status = 200,
      .reason = "OK",
      .body = {},
      .headers =
          {
              {"Content-Type", "text/event-stream"},
              {"Cache-Control", "no-cache"},
              {"X-Accel-Buffering", "no"},
          },
      .streaming_body =
          [request, generation = std::move(generation), id, created, model,
           initial_output_state, muse = backend.muse_channel_parse(),
           lfm2 = backend.lfm2_pythonic_tools(),
           lfm2_required =
               lfm2_tools_offered &&
               request.chat.tool_choice == ChatRequest::ToolChoice::kRequired,
           inkling = backend.inkling_block_parse(),
           gemma4 = backend.gemma4_channel_parse(),
           nemochonk = backend.nemochonk_parse(), markers, closers, format,
           north, stream_log](const HttpResponse::BodyWriter& writer) {
            const bool drains = generation->reports_drained();
            StreamBatch batch(writer, drains);
            bool connected = true;
            bool started = false;
            const auto begin = [&] {
              if (!started) {
                started = true;
                json::Value role_delta = json::Value::object();
                role_delta["role"] = "assistant";
                connected = batch.Write(Sse(ChoiceChunk(
                                id, created, model, std::move(role_delta)))) &&
                            batch.Flush();
              }
              return connected;
            };
            if (request.chat.return_progress && !begin()) {
              generation->Cancel();
              return;
            }
            QuoteTracker quotes;
            const bool want_logprobs = request.sampling.logprobs;
            const auto& audio = request.chat.spoken;
            const auto send_audio = [&] {
              if (!audio)
                return true;
              auto samples = audio->Take();
              if (samples.empty())
                return true;
              auto pcm = EncodePcm16(samples);
              if (pcm.empty())
                throw std::runtime_error("The voice produced invalid samples.");
              auto delta = json::Value::object();
              delta["audio"] = audio->Delta();
              delta["audio"]["data"] = EncodeAudioBase64(pcm);
              return batch.Write(Sse(
                         ChoiceChunk(id, created, model, std::move(delta)))) &&
                     batch.Flush();
            };
            const auto send_text =
                [&](std::string_view text, bool is_reasoning,
                    const std::vector<sampling::CapturedTokenLogprobs>&
                        emitted) {
                  json::Value delta = json::Value::object();
                  if (audio) {
                    delta["audio"] = audio->Delta();
                    delta["audio"]["transcript"] = std::string(text);
                  } else if (is_reasoning) {
                    delta["reasoning_content"] = std::string(text);
                  } else {
                    delta["content"] = std::string(text);
                  }
                  std::optional<json::Value> choice_logprobs;
                  if (!emitted.empty())
                    choice_logprobs = ChatContentLogprobsJson(emitted);
                  connected = batch.Write(
                      Sse(ChoiceChunk(id, created, model, std::move(delta),
                                      nullptr, std::move(choice_logprobs))));
                  return connected;
                };
            const auto send_call = [&](const ToolDelta& call) {
              // Completion without additional arguments needs no Chat delta.
              if (call.id.empty() && call.arguments.empty())
                return connected;
              auto item = json::Value::object();
              item["index"] = call.index;
              if (!call.id.empty()) {
                item["id"] = call.id;
                item["type"] = "function";
                item["function"]["name"] = call.name;
              }
              item["function"]["arguments"] = call.arguments;
              auto delta = json::Value::object();
              delta["tool_calls"] = json::Value::array();
              delta["tool_calls"].push_back(std::move(item));
              connected = batch.Write(
                  Sse(ChoiceChunk(id, created, model, std::move(delta))));
              return connected;
            };
            // Log probabilities belong to one token each.
            StreamJoin join(
                want_logprobs ? kStreamPerToken
                              : request.chat.stream_interval.value_or(
                                    DefaultStreamInterval()),
                [&](std::string_view text, bool is_reasoning) {
                  return send_text(text, is_reasoning, {});
                },
                send_call);
            const auto end_step = [&] {
              return join.EndStep() && batch.Flush();
            };
            StreamingTextFilter filter(
                initial_output_state,
                [&](std::string_view text, bool is_reasoning) {
                  if (text.empty())
                    return true;
                  return want_logprobs
                             ? send_text(text, is_reasoning,
                                         filter.take_emitted_logprobs())
                             : join.Text(text, is_reasoning);
                },
                request.chat.response_format != nullptr,
                request.chat.constrained_tools && !request.chat.response_format,
                !request.chat.tools.empty() &&
                    request.chat.tool_choice != ChatRequest::ToolChoice::kNone,
                markers, closers, request.chat.tools, muse, format, inkling,
                /*start_in_tools=*/lfm2_required, gemma4, nemochonk,
                request.chat.tool_choice);
            filter.SetContinued(request.chat.continue_final_message);
            StreamingToolCalls tools(
                [&](const ToolDelta& call) { return join.Call(call); });

            TextGenerationBackend::ProgressCallback on_progress;
            if (request.chat.return_progress) {
              on_progress =
                  [&](const TextGenerationBackend::PromptProgress& progress) {
                    auto chunk =
                        ChoiceChunk(id, created, model, json::Value::object());
                    chunk["prompt_progress"] = PromptProgressJson(progress);
                    connected =
                        begin() && batch.Write(Sse(chunk)) && batch.Flush();
                    return connected;
                  };
            }

            std::optional<TextGenerationBackend::TokenMeta> pending_meta;
            if (want_logprobs) {
              generation->SetTokenMetaCallback(
                  [&](const TextGenerationBackend::TokenMeta& meta) {
                    pending_meta = meta;
                    return true;
                  });
            }
            filter.TakeOneCall(OneCallReader(
                request.chat, initial_output_state, markers, closers, muse,
                lfm2, inkling, format, north, gemma4, nemochonk));
            generation->SetDrainedCallback(end_step);
            try {
              auto result = generation->Wait(
                  [&](std::string_view piece) {
                    if (!begin())
                      return false;
                    auto meta = std::move(pending_meta);
                    pending_meta.reset();
                    if (!filter.Push(piece, false, std::move(meta)))
                      return false;
                    const auto own = filter.OwnCalls();
                    if (own ? !tools.Update(*own)
                            : filter.in_tools() && markers.size() <= 2 &&
                                  !tools.Update(StreamingGeneration(
                                                    filter, request.chat,
                                                    initial_output_state,
                                                    markers, closers, quotes,
                                                    false, true, false, lfm2,
                                                    inkling, format, north,
                                                    gemma4, nemochonk)
                                                    .tool_calls))
                      return false;
                    return join.EndToken() && (drains || end_step()) &&
                           send_audio();
                  },
                  on_progress, begin);
              stream_log->details =
                  GenerationLogDetails(result, request.chat.reasoning);
              RecordServerMetrics(result);
              if (!connected || result.cancelled) {
                (void)(join.Send() && batch.Flush());
                return;
              }
              if (!begin())
                return;
              if (filter.EndedWithCall(result.reply_ended)) {
                result.finish_reason =
                    TextGenerationBackend::FinishReason::kStop;
                quotes.Reset();
              }
              filter.SetCut(result.finish_reason ==
                            TextGenerationBackend::FinishReason::kLength);
              if (!filter.Push({}, true))
                return;

              const bool interrupted =
                  result.finish_reason !=
                  TextGenerationBackend::FinishReason::kStop;
              auto generated = StreamingGeneration(
                  filter, request.chat, initial_output_state, markers, closers,
                  quotes, !interrupted, false, muse, lfm2, inkling, format,
                  north, gemma4, nemochonk);
              if (result.finish_reason ==
                      TextGenerationBackend::FinishReason::kLength &&
                  !inkling && !nemochonk && filter.in_tools())
                DropCutCallFraming(&generated.text, markers, closers);
              if (lfm2 && !request.chat.tools.empty() &&
                  request.chat.tool_choice != ChatRequest::ToolChoice::kNone &&
                  result.finish_reason ==
                      TextGenerationBackend::FinishReason::kLength)
                DropCutLfm2Block(&generated);
              if (!tools.Finish(generated.tool_calls, interrupted))
                return;
              if (!filter.Finish(generated.hide_tool_markup, generated.text,
                                 generated.reasoning_content) ||
                  !join.Send()) {
                return;
              }
              SettleOneCall(request.chat, generated, &result);
              // Streaming mirror of NonStreamingResponse's reply memory.
              if (generated.tool_calls.empty() &&
                  !generated.reasoning_content.empty()) {
                GeneratedHistory::Instance().Remember(
                    request.chat.messages, request.chat.client_id,
                    generated.text, generated.reasoning_content);
              }
              json::Value terminal_delta = json::Value::object();
              if (audio) {
                if (!send_audio())
                  return;
                terminal_delta["audio"] = audio->Delta();
                terminal_delta["audio"]["expires_at"] = Now();
              }
              auto terminal_chunk = ChoiceChunk(
                  id, created, model, std::move(terminal_delta),
                  FinishReason(result, !generated.tool_calls.empty()));
              // llama.cpp reports timings on the terminal choice regardless
              // of the optional OpenAI usage chunk. Proxies need these even
              // when a client does not request stream_options.include_usage.
              terminal_chunk["timings"] = GenerationTimings(result);
              if (!batch.Write(Sse(terminal_chunk))) {
                return;
              }
              if (request.include_usage) {
                json::Value usage_chunk = BaseChunk(id, created, model);
                usage_chunk["choices"] = json::Value::array();
                usage_chunk["usage"] = Usage(result);
                usage_chunk["timings"] = GenerationTimings(result);
                if (!batch.Write(Sse(usage_chunk))) {
                  return;
                }
              }
              (void)(batch.Write("data: [DONE]\n\n") && batch.Flush());
            } catch (const TextGenerationError& exception) {
              if (!started)
                throw;
              stream_log->error_code = exception.stable_code();
              json::Value error = json::Value::object();
              json::Value detail = json::Value::object();
              detail["message"] = exception.what();
              detail["type"] = "server_error";
              detail["code"] = exception.stable_code();
              error["error"] = std::move(detail);
              (void)(join.Send() && batch.Write(Sse(error)) &&
                     batch.Write("data: [DONE]\n\n"));
              stream_log->error_event_sent = batch.Flush();
            } catch (const std::exception& error) {
              if (!started)
                throw;
              // Retain the cause in logs alongside the client's stable code.
              Logger::Error("chat", error.what());
              stream_log->error_code = "generation_failed";
              json::Value err = json::Value::object();
              json::Value detail = json::Value::object();
              detail["message"] = "generation failed";
              detail["type"] = "server_error";
              detail["code"] = "generation_failed";
              err["error"] = std::move(detail);
              (void)(join.Send() && batch.Write(Sse(err)) &&
                     batch.Write("data: [DONE]\n\n"));
              stream_log->error_event_sent = batch.Flush();
            }
          },
      .stream_log = std::move(stream_log),
      .defer_stream_headers = !request.chat.return_progress,
      // An empty delta adds no content, reasoning or tool call, so the token
      // stream is unchanged; unlike an SSE comment it survives proxies that
      // forward only data lines during a long prefill.
      .sse_heartbeat_payload =
          Sse(ChoiceChunk(id, created, model, json::Value::object())),
  };
}

}  // namespace

bool ParseOpenAiResponseMessage(const json::Value& item,
                                tokenization::ChatMessage* message,
                                core::ImageReadBudget& budget,
                                std::string* error) {
  auto converted = item;
  const auto kind = item.member_str("type");
  if (kind == "function_call" || kind == "function_call_output" ||
      kind == "custom_tool_call" || kind == "custom_tool_call_output") {
    const auto* id = item.find("call_id");
    if (!id || !id->is_string() || id->str().empty()) {
      *error = "function items require a nonempty call_id";
      return false;
    }
    if (kind == "function_call" || kind == "custom_tool_call") {
      tokenization::ChatMessage::ToolCall call;
      call.id = id->str();
      json::Value custom_function;
      const auto* function = &item;
      if (kind == "custom_tool_call") {
        const auto* input = item.find("input");
        if (!input || !input->is_string()) {
          *error = "historical custom tool calls require string input";
          return false;
        }
        // Custom calls carry one free-form input. Preserve it as literal
        // argument data in the model's native tool-history representation.
        auto arguments = json::Value::object();
        arguments["input"] = *input;
        custom_function = item;
        custom_function["arguments"] = arguments.dump();
        function = &custom_function;
      }
      if (!ParseHistoricalFunction(*function, &call, error))
        return false;
      message->role = tokenization::ChatRole::kAssistant;
      message->tool_calls.push_back(std::move(call));
      return true;
    }
    converted = json::Value::object();
    converted["role"] = "tool";
    converted["tool_call_id"] = id->str();
    const auto* output = item.find("output");
    if (!output || (!output->is_string() && !output->is_array())) {
      *error = "function output requires a string or content array";
      return false;
    }
    converted["content"] = *output;
  }
  if (const auto* parts = converted.find("content");
      parts && parts->is_array()) {
    auto content = json::Value::array();
    for (const auto& part : parts->items()) {
      auto value = part;
      const auto type = part.member_str("type");
      if (type == "input_image") {
        if (!part.find("image_url") || !part.find("image_url")->is_string() ||
            part.contains("file_id")) {
          *error = "input_image requires an image_url";
          return false;
        }
        value = json::Value::object();
        value["type"] = "image_url";
        value["image_url"] = json::Value::object();
        value["image_url"]["url"] = *part.find("image_url");
        if (const auto* detail = part.find("detail"))
          value["image_url"]["detail"] = *detail;
      } else if (type == "input_file") {
        value = json::Value::object();
        value["type"] = "file";
        value["file"] = part;
      } else if (type == "input_text" || type == "output_text")
        value["type"] = "text";
      else if (type != "text" && type != "input_audio") {
        *error = "unsupported Responses input content type";
        return false;
      }
      content.push_back(std::move(value));
    }
    converted["content"] = std::move(content);
  }
  return ParseMessage(converted, message, budget, error);
}

void LogReasoningNotes(const std::vector<std::string>& notes) {
  for (const std::string& note : notes)
    Logger::WarnOnce("reasoning", "request: " + note);
}

void WarnUnreadReasoningFields(const json::Value& body) {
  for (const std::string& field : UnreadReasoningFields(body))
    Logger::WarnOnce("reasoning", "request field '" + field +
                                      "' is not a thinking setting this "
                                      "server reads; it has no effect");
}

json::Value ReasoningCaps(const TextGenerationBackend& backend) {
  const ReasoningOptions defaults = backend.reasoning_defaults();
  if (defaults.maker == nullptr ||
      defaults.maker->model == MakerModel::kNeverThinks)
    return {};
  json::Value levels = json::Value::array();
  for (const MakerLevel& level : defaults.maker->Levels())
    levels.push_back(std::string(level.word));
  ReasoningOptions unsaid;
  ApplyReasoningDefaults(defaults, &unsaid);
  json::Value out = json::Value::object();
  out["levels"] = std::move(levels);
  const std::string standard = ApplyThinking(*defaults.maker, unsaid).word;
  out["default"] = standard;
  out["can_turn_off"] = CanTurnOff(*defaults.maker);
  if (defaults.think_when_stuck)
    out["think_when_stuck"] =
        std::string(ReasoningEffortName(*defaults.think_when_stuck));
  if (!defaults.maker->start.empty() && standard != defaults.maker->standard)
    out["maker_default"] = std::string(defaults.maker->standard);
  return out;
}

void ReportReasoning(const TextGenerationBackend& backend,
                     const ChatRequest& chat, std::size_t max_tokens,
                     HttpResponse* reply) {
  if (reply->status != 200)
    return;
  const bool format_first = backend.format_starts_reply(chat);
  if (const auto note = ThinkingNote(chat.reasoning);
      !note.empty() && !format_first)
    Logger::WarnOnce("reasoning", "request: " + note);
  const auto header = ThinkingHeader(chat.reasoning, format_first);
  if (chat.reasoning.source == ReasoningSource::kStuck)
    Logger::Info("reasoning", header);
  reply->headers.emplace_back(std::string(kReasoningHeader), header);
  if (!format_first && !chat.team &&
      NoAnswerReserve(max_tokens, chat.reasoning))
    reply->headers.emplace_back(std::string(kReasoningWarning),
                                "no-answer-reserve");
}

void LeaveRoomForFormat(const TextGenerationBackend& backend,
                        std::size_t reply_tokens, ChatRequest* chat) {
  ReasoningOptions& reasoning = chat->reasoning;
  const bool call = chat->tool_choice == ChatRequest::ToolChoice::kRequired &&
                    !chat->tools.empty();
  if (!chat->response_format && !call) {
    ReserveAnswer(reply_tokens,
                  !chat->tools.empty() &&
                      chat->tool_choice != ChatRequest::ToolChoice::kNone,
                  &reasoning);
    return;
  }
  if (reply_tokens == 0 || reasoning.maker == nullptr ||
      reasoning.maker->model == MakerModel::kNeverThinks ||
      backend.format_starts_reply(*chat))
    return;
  // A model with an off answers in the format at once. In front of a call it
  // may think all the same.
  if (CanTurnOff(*reasoning.maker) &&
      (!call || ApplyThinking(*reasoning.maker, reasoning).off))
    return;
  const std::size_t room = std::max<std::size_t>(1, reply_tokens / 2);
  if (reasoning.budget_tokens &&
      (!reasoning.budget_from_server || *reasoning.budget_tokens <= room))
    return;
  if (reasoning.budget_tokens && !reasoning.shortened_from)
    reasoning.shortened_from = reasoning.budget_tokens;
  reasoning.budget_tokens = room;
  reasoning.budget_from_server = true;
}

std::optional<HttpResponse> ParseReasoningControls(
    const json::Value& body, ReasoningFormat format,
    const ReasoningOptions& defaults, ChatRequest* chat) {
  std::string error;
  std::vector<std::string> notes;
  ReasoningOptions wish;
  wish.maker = defaults.maker;
  if (!ReadReasoningFields(body, format, &wish, &notes, &error,
                           defaults.think_when_stuck.has_value()))
    return Error(400, "Bad Request", std::move(error), "invalid_reasoning");
  LogReasoningNotes(notes);
  WarnUnreadReasoningFields(body);
  auto limit = stuck::RecoveryLimit::kDefault;
  if (const auto* field = body.find("superroc_recovery");
      field && !field->is_null()) {
    const auto value = field->is_string() ? std::string_view(field->str())
                                          : std::string_view{};
    if (value == "off")
      limit = stuck::RecoveryLimit::kOff;
    else if (value == "consecutive")
      limit = stuck::RecoveryLimit::kConsecutive;
    else if (value != "default")
      return Error(400, "Bad Request",
                   "'superroc_recovery' expects 'off', 'consecutive' or "
                   "'default'",
                   "invalid_reasoning");
  }
  stuck::Resolve(defaults, chat->messages, &wish, limit);
  chat->reasoning = std::move(wish);
  if (const auto* kwargs = body.find("chat_template_kwargs")) {
    if (const auto* vision_id = kwargs->find("add_vision_id")) {
      if (!vision_id->is_bool())
        return Error(400, "Bad Request",
                     "'chat_template_kwargs.add_vision_id' must be a boolean",
                     "invalid_template_options");
      chat->add_vision_id = vision_id->as_bool();
    }
  }
  return std::nullopt;
}

std::optional<HttpResponse> ParseOpenAiResponseControls(const json::Value& body,
                                                        ChatRequest* chat) {
  ParsedChatRequest parsed;
  parsed.chat = std::move(*chat);
  // Responses declares host tools (namespace/web_search) that only OpenAI can
  // execute; skip them rather than reject the whole request.
  if (auto error = ParseToolControls(body, &parsed, true, true))
    return error;
  // Clients route namespaced calls by namespace and name, so keep the
  // namespace of each flattened function and echo it on its calls.
  // ParseToolControls has validated the namespace tools arrays.
  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& item : tools->items()) {
      const auto name = item.member_str("name");
      if (item.member_str("type") != "namespace" || name.empty())
        continue;
      for (const auto& tool : item.find("tools")->items())
        if (tool.member_str("type") == "function")
          parsed.chat.tool_namespaces[tool.member_str("name")] = name;
    }
  }
  // Like llama.cpp, retain the supplied parameter schema when strict is
  // omitted or null. Promoting optional fields to required ones forces agents
  // to invent values. ParseToolControls still validates explicit strict:true
  // and enables tool constraints regardless of strictness.
  *chat = std::move(parsed.chat);

  if (const auto* progress = body.find("return_progress");
      progress != nullptr && !progress->is_null()) {
    if (!progress->is_bool())
      return Error(400, "Bad Request", "'return_progress' must be a boolean",
                   "invalid_return_progress");
    chat->return_progress = progress->as_bool();
  }
  if (const auto* cache = body.find("cache_prompt");
      cache != nullptr && !cache->is_null()) {
    if (!cache->is_bool())
      return Error(400, "Bad Request", "'cache_prompt' must be a boolean",
                   "invalid_cache_prompt");
    chat->cache_prompt = cache->as_bool();
  }
  // "disabled", that API's default, is what happens here: a prompt that does
  // not fit is refused. "auto" would drop the oldest items instead.
  if (const auto* truncation = body.find("truncation");
      truncation != nullptr && !truncation->is_null()) {
    const std::string mode = truncation->get_str();
    if (mode != "disabled")
      return Error(400, "Bad Request",
                   mode == "auto"
                       ? "'truncation' must be \"disabled\": this server does "
                         "not drop older items from a prompt that is too long"
                       : "'truncation' must be \"disabled\"",
                   "invalid_truncation");
  }
  if (const auto* options = body.find("stream_options");
      options != nullptr && !options->is_null()) {
    if (!options->is_object())
      return Error(400, "Bad Request", "'stream_options' must be an object",
                   "invalid_stream_options");
    for (const auto& [key, value] : options->members()) {
      if (value.is_null())
        continue;
      if (key != "include_obfuscation")
        return Error(400, "Bad Request",
                     "unsupported stream_options member: " + key,
                     "invalid_stream_options");
      if (!value.is_bool() || value.as_bool())
        return Error(400, "Bad Request",
                     "'stream_options.include_obfuscation' must be false: this "
                     "server adds no padding to its events",
                     "invalid_stream_options");
    }
  }
  // `chat` arrives with the server's defaults.
  if (auto error = ParseReasoningControls(body, ReasoningFormat::kResponses,
                                          chat->reasoning, chat))
    return error;
  if (const auto* text = body.find("text"); text && !text->is_null()) {
    if (!text->is_object())
      return Error(400, "Bad Request", "'text' must be an object",
                   "invalid_response_format");
    for (const auto& [key, value] : text->members()) {
      if (key == "verbosity")
        continue;  // Verbosity has no native equivalent; accept and ignore.
      if (key != "format")
        return Error(400, "Bad Request", "unsupported text member: " + key,
                     "invalid_response_format");
      try {
        chat->response_format = ParseResponseFormat(&value, true);
        if (chat->response_format)
          chat->response_format_description = value.member_str("description");
      } catch (const std::exception& error) {
        return Error(400, "Bad Request", error.what(),
                     "invalid_response_format");
      }
    }
  }
  return {};
}

std::optional<HttpResponse> ParseOpenAiResponseLogprobs(
    const json::Value& body, bool team, sampling::SamplingConfig* sampling) {
  std::optional<std::uint32_t> top;
  if (auto error = ReadTopLogprobs(body, &top))
    return error;
  bool included = false;
  if (const auto* include = body.find("include");
      include != nullptr && include->is_array())
    for (const auto& value : include->items())
      included |= value.get_str() == "message.output_text.logprobs";
  else if (include != nullptr && !include->is_null())
    Logger::WarnOnce("chat", "'include' is not an array and has no effect");
  const std::uint32_t alternatives = top.value_or(0);
  if (alternatives == 0 && !included)
    return std::nullopt;
  if (team) {
    if (alternatives > 0)
      return Error(400, "Bad Request",
                   "'top_logprobs' is not supported in team mode",
                   "invalid_top_logprobs");
    Logger::WarnOnce("chat",
                     "'include: message.output_text.logprobs' has no effect in "
                     "team mode");
    return std::nullopt;
  }
  sampling->logprobs = true;
  sampling->logprobs_top_n = alternatives;
  return std::nullopt;
}

std::optional<HttpResponse> ParseAnthropicToolControls(const json::Value& body,
                                                       ChatRequest* chat) {
  // Null means unset, as on the other endpoints.
  const auto given = [&](const char* key) {
    const auto* value = body.find(key);
    return value != nullptr && !value->is_null() ? value : nullptr;
  };
  const auto* tools = given("tools");
  const auto* choice = given("tool_choice");
  if (tools == nullptr && choice == nullptr)
    return {};
  // Rewrite the Messages declarations as Chat tools so validation, schema
  // constraints and tool framing stay on the single Chat tool path.
  json::Value converted = json::Value::object();
  if (tools != nullptr) {
    if (!tools->is_array())
      return Error(400, "Bad Request", "'tools' must be an array",
                   "invalid_tools");
    auto functions = json::Value::array();
    for (const auto& tool : tools->items()) {
      if (!tool.is_object() || tool.member_str("type", "custom") != "custom" ||
          !tool.contains("input_schema"))
        return Error(400, "Bad Request",
                     "only custom tools with an input_schema are supported",
                     "invalid_tools");
      json::Value function = json::Value::object();
      for (const auto* key : {"name", "description"})
        if (const auto* value = tool.find(key))
          function[key] = *value;
      function["parameters"] = *tool.find("input_schema");
      json::Value wrapped = json::Value::object();
      wrapped["type"] = "function";
      wrapped["function"] = std::move(function);
      functions.push_back(std::move(wrapped));
    }
    converted["tools"] = std::move(functions);
  }
  if (choice != nullptr) {
    const auto type = choice->is_object() ? choice->member_str("type") : "";
    if (type == "auto" || type == "none") {
      converted["tool_choice"] = type;
    } else if (type == "any") {
      converted["tool_choice"] = "required";
    } else if (type == "tool") {
      json::Value forced = json::Value::object();
      forced["type"] = "function";
      forced["function"] = json::Value::object();
      if (const auto* name = choice->find("name"))
        forced["function"]["name"] = *name;
      converted["tool_choice"] = std::move(forced);
    } else {
      return Error(400, "Bad Request",
                   "'tool_choice.type' must be auto, any, tool or none",
                   "invalid_tool_choice");
    }
    if (const auto* single = choice->find("disable_parallel_tool_use")) {
      if (!single->is_bool())
        return Error(400, "Bad Request",
                     "'disable_parallel_tool_use' must be a boolean",
                     "invalid_tools");
      if (type != "tool")
        converted["parallel_tool_calls"] = !single->as_bool();
    }
  }
  ParsedChatRequest parsed;
  parsed.chat = *chat;
  if (auto error = ParseToolControls(converted, &parsed))
    return error;
  *chat = std::move(parsed.chat);
  return {};
}

namespace {

// A field that is given and not null; null means unset, as on the other
// endpoints.
const json::Value* Given(const json::Value* object, const char* key) {
  const auto* value =
      object != nullptr && object->is_object() ? object->find(key) : nullptr;
  return value != nullptr && !value->is_null() ? value : nullptr;
}

// Reads the output format that the request sends as `name`. Returns what is
// wrong with it.
std::optional<std::string> ReadAnthropicFormat(const json::Value& format,
                                               const std::string& name,
                                               ChatRequest* chat) {
  if (!format.is_object() || format.member_str("type") != "json_schema")
    return "'" + name + ".type' must be json_schema";
  for (const auto& [key, value] : format.members())
    if (key != "type" && key != "schema" && !value.is_null())
      return "unsupported " + name + " member: " + key;
  const auto* schema = Given(&format, "schema");
  if (schema == nullptr)
    return "'" + name + ".schema' is required";
  try {
    // Not strict in the sense of Chat Completions: that rule asks for every
    // property to be required, which this API does not.
    chat->response_format =
        sampling::JsonConstraint::Compile(*schema, false, true);
  } catch (const std::exception& error) {
    return "'" + name + ".schema': " + error.what();
  }
  return std::nullopt;
}

}  // namespace

std::optional<HttpResponse> ParseAnthropicOutputFormat(
    const json::Value& body, const TextGenerationBackend& backend,
    ChatRequest* chat) {
  const auto* beta = Given(&body, "output_format");
  if (const auto* format = Given(Given(&body, "output_config"), "format")) {
    if (beta != nullptr)
      Logger::WarnOnce(
          "chat", "'output_format' is not read beside 'output_config.format'");
    if (auto wrong = ReadAnthropicFormat(*format, "output_config.format", chat))
      return Error(400, "Bad Request", std::move(*wrong),
                   "invalid_response_format");
    return std::nullopt;
  }
  if (beta == nullptr)
    return std::nullopt;
  // The beta name of the same field. It had no effect here for a long time, so
  // a client that sends it is answered without it where it cannot be honoured.
  auto wrong = ReadAnthropicFormat(*beta, "output_format", chat);
  if (!wrong)
    wrong = backend.response_format_refusal(*chat);
  if (wrong) {
    chat->response_format = nullptr;
    Logger::WarnOnce("chat",
                     "answered without the asked output format: " + *wrong);
  }
  return std::nullopt;
}

bool ParseAnthropicImage(const json::Value& block,
                         tokenization::ChatMessage* message,
                         core::ImageReadBudget& budget, std::string* error) {
  const auto* source = block.find("source");
  const auto type = source != nullptr && source->is_object()
                        ? source->member_str("type")
                        : std::string();
  std::string url;
  if (type == "base64") {
    const auto* media = source->find("media_type");
    const auto* data = source->find("data");
    if (media == nullptr || !media->is_string() || data == nullptr ||
        !data->is_string()) {
      *error = "base64 image sources require string media_type and data";
      return false;
    }
    url = "data:" + media->str() + ";base64," + data->str();
  } else if (type == "url") {
    const auto* spelled = source->find("url");
    if (spelled == nullptr || !spelled->is_string()) {
      *error = "url image sources require a string url";
      return false;
    }
    url = spelled->str();
  } else {
    *error = "image blocks require a base64 or url source";
    return false;
  }
  try {
    message->images.push_back(
        {message->content.size(),
         std::make_shared<const std::vector<std::uint8_t>>(
             core::ReadImageUrl(url, budget))});
  } catch (const std::exception& exception) {
    *error = exception.what();
    return false;
  }
  return true;
}

bool ParseAnthropicSource(const json::Value& block,
                          tokenization::ChatMessage* message,
                          core::ImageReadBudget& budget, std::string* error) {
  const std::string kind = block.member_str("type");
  const bool document = kind == "document";
  const auto fail = [&](std::string message_text) {
    *error = std::move(message_text);
    return false;
  };
  const auto given = [&](const char* key) {
    const auto* value = block.find(key);
    return value != nullptr && !value->is_null() ? value : nullptr;
  };
  if (const auto* citations = given("citations")) {
    if (!citations->is_object())
      return fail("'citations' must be an object");
    if (const auto* enabled = citations->find("enabled");
        enabled != nullptr && !enabled->is_null() &&
        (!enabled->is_bool() || enabled->as_bool()))
      return fail("'citations.enabled' must be false in a " + kind +
                  " block: this server returns no citations");
  }
  const json::Value* content = nullptr;
  if (document) {
    const auto* source = given("source");
    const std::string type = source != nullptr && source->is_object()
                                 ? source->member_str("type")
                                 : std::string();
    if (type == "base64" || type == "url" || type == "file")
      return fail("document blocks with a '" + type +
                  "' source (a PDF or a stored file) are not supported: send "
                  "the text of the document in a 'text' or 'content' source");
    if (type != "text" && type != "content")
      return fail("document blocks require a source of type text or content");
    content = source->find(type == "text" ? "data" : "content");
    if (content == nullptr ||
        (!content->is_string() && (type == "text" || !content->is_array())))
      return fail(type == "text"
                      ? "text document sources require string data"
                      : "content document sources require a string or an array "
                        "of text and image blocks");
  } else {
    for (const char* key : {"source", "title"})
      if (const auto* value = given(key);
          value == nullptr || !value->is_string())
        return fail("search_result blocks require a string '" +
                    std::string(key) + "'");
    content = given("content");
    if (content == nullptr || !content->is_array())
      return fail("search_result blocks require an array of text blocks");
  }
  // The block stands on lines of its own, so that its text does not run into
  // what the user wrote around it.
  std::string& out = message->content;
  const auto new_line = [&] {
    if (!out.empty() && out.back() != '\n')
      out += '\n';
  };
  new_line();
  out += "<" + kind + ">\n";
  for (const std::string label : {"title", document ? "context" : "source"}) {
    const auto* value = given(label.c_str());
    if (value == nullptr)
      continue;
    if (!value->is_string())
      return fail("'" + label + "' must be a string in a " + kind + " block");
    if (!value->str().empty())
      out += "<" + label + ">" + value->str() + "</" + label + ">\n";
  }
  if (content->is_string()) {
    out += content->str();
  } else {
    for (const auto& part : content->items()) {
      const std::string type =
          part.is_object() ? part.member_str("type") : std::string();
      if (document && type == "image") {
        if (!ParseAnthropicImage(part, message, budget, error))
          return false;
        continue;
      }
      const auto* text = type == "text" ? part.find("text") : nullptr;
      if (text == nullptr || !text->is_string())
        return fail(kind + " content must be " +
                    (document ? "text and image blocks" : "text blocks"));
      new_line();
      out += text->str();
    }
  }
  new_line();
  out += "</" + kind + ">\n";
  return true;
}

bool ParseAnthropicToolMessage(const json::Value& item,
                               std::vector<tokenization::ChatMessage>* messages,
                               core::ImageReadBudget& budget,
                               std::string* error) {
  const auto role = item.member_str("role");
  const auto* content = item.find("content");
  if (!item.is_object() || (role != "user" && role != "assistant") ||
      content == nullptr || !content->is_array()) {
    *error = "tool blocks require a user or assistant content array";
    return false;
  }
  const auto read_text = [&](const json::Value& part, std::string* out) {
    const auto* text = part.find("text");
    if (part.member_str("type") != "text" || text == nullptr ||
        !text->is_string()) {
      *error = "unsupported Messages content block: " +
               (part.is_object() ? part.member_str("type") : std::string());
      return false;
    }
    *out += text->str();
    return true;
  };
  // User text and tool results may also carry images and quoted sources.
  const auto read_part = [&](const json::Value& part,
                             tokenization::ChatMessage* target) {
    const std::string type =
        part.is_object() ? part.member_str("type") : std::string();
    if (type == "image")
      return ParseAnthropicImage(part, target, budget, error);
    if (type == "document" || type == "search_result")
      return ParseAnthropicSource(part, target, budget, error);
    // What a client's search for tools found. Every tool of the request stands
    // in the prompt, also one with `defer_loading`: a note is enough.
    if (type == "tool_reference") {
      auto name = part.member_str("tool_name");
      if (name.empty())
        name = part.member_str("name");
      if (name.empty()) {
        *error = "tool_reference blocks require a tool_name";
        return false;
      }
      if (!target->content.empty() && target->content.back() != '\n')
        target->content += '\n';
      target->content +=
          "The tool " + name + " is loaded. You can call it now.";
      return true;
    }
    return read_text(part, &target->content);
  };
  if (role == "assistant") {
    tokenization::ChatMessage message(tokenization::ChatRole::kAssistant, "");
    for (const auto& part : content->items()) {
      const auto type = part.is_object() ? part.member_str("type") : "";
      if (type == "thinking") {
        const auto* thinking = part.find("thinking");
        if (thinking == nullptr || !thinking->is_string()) {
          *error = "thinking blocks require thinking text";
          return false;
        }
        message.thought += thinking->str();
      } else if (type == "redacted_thinking") {
        // A thought that only its own service can read. The turn stands
        // without it, like one whose client sent no thought.
        continue;
      } else if (type == "tool_use") {
        const auto* id = part.find("id");
        const auto* input = part.find("input");
        if (id == nullptr || !id->is_string() || id->str().empty() ||
            input == nullptr || !input->is_object()) {
          *error = "tool_use blocks require a non-empty id and an object input";
          return false;
        }
        json::Value function = json::Value::object();
        if (const auto* name = part.find("name"))
          function["name"] = *name;
        function["arguments"] = input->dump();
        tokenization::ChatMessage::ToolCall call;
        call.id = id->str();
        if (!ParseHistoricalFunction(function, &call, error))
          return false;
        message.tool_calls.push_back(std::move(call));
      } else if (!read_text(part, &message.content)) {
        return false;
      }
    }
    messages->push_back(std::move(message));
    return true;
  }
  // One user turn carries the results of the previous calls, then any text.
  std::optional<tokenization::ChatMessage> text;
  for (const auto& part : content->items()) {
    if (!part.is_object() || part.member_str("type") != "tool_result") {
      if (!text)
        text.emplace(tokenization::ChatRole::kUser, "");
      if (!read_part(part, &*text))
        return false;
      continue;
    }
    if (text) {
      messages->push_back(std::move(*text));
      text.reset();
    }
    const auto* id = part.find("tool_use_id");
    const auto* failed = part.find("is_error");
    if (id == nullptr || !id->is_string() || id->str().empty() ||
        (failed != nullptr && !failed->is_bool())) {
      *error = "tool_result blocks require a non-empty tool_use_id";
      return false;
    }
    tokenization::ChatMessage result(tokenization::ChatRole::kTool, "");
    result.tool_call_id = id->str();
    result.tool_error = failed && failed->as_bool();
    if (const auto* output = part.find("content")) {
      if (output->is_string()) {
        result.content = output->str();
      } else if (!output->is_array()) {
        *error = "tool_result content must be a string, text or image blocks";
        return false;
      } else {
        for (const auto& block : output->items())
          if (!read_part(block, &result))
            return false;
      }
    }
    messages->push_back(std::move(result));
  }
  if (text)
    messages->push_back(std::move(*text));
  return true;
}

namespace {

/// Messages output as Anthropic content blocks. Streamed events follow
/// message_start, content_block_start/delta/stop and message_delta/stop.
class AnthropicOutput {
public:
  /// Messages errors carry a top-level "type":"error".
  static constexpr bool kTypedErrors = true;

  AnthropicOutput(std::string model, HttpResponse::BodyWriter writer,
                  const ChatRequest&, std::string_view /*thinking*/)
      : writer_(std::move(writer)) {
    message_ = json::Value::object();
    message_["id"] = RandomId("msg_");
    message_["type"] = "message";
    message_["role"] = "assistant";
    message_["model"] = std::move(model);
    message_["content"] = json::Value::array();
    message_["stop_reason"] = json::Value();
    message_["stop_sequence"] = json::Value();
    // Prompt accounting is final only with the result; message_delta carries
    // the complete usage.
    message_["usage"] = json::Value::object();
    message_["usage"]["input_tokens"] = 0;
    message_["usage"]["output_tokens"] = 0;
  }

  bool Begin() {
    auto event = Event("message_start");
    event["message"] = message_;
    return Emit(std::move(event));
  }

  bool Progress(const TextGenerationBackend::PromptProgress&) {
    return connected_;
  }

  bool Append(std::string_view text, bool reasoning) {
    if (!text.empty() && !CloseTool(false))
      return false;
    // Clear the preceding block's held whitespace before collecting this
    // block's first piece; otherwise CloseBlock discards its trailing space.
    if ((!active_ || reasoning_ != reasoning) && !CloseBlock())
      return false;
    std::string piece;
    if (reasoning) {
      // Thinking blocks carry the reasoning trimmed as Chat reports it: drop
      // leading whitespace and hold trailing whitespace until more follows.
      if (!active_ || !reasoning_)
        while (!text.empty() &&
               std::isspace(static_cast<unsigned char>(text.front())) != 0)
          text.remove_prefix(1);
      const auto body = TrimTrailing(text);
      if (body.empty()) {
        held_.append(text);
        return true;
      }
      piece = std::exchange(held_, std::string(text.substr(body.size())));
      piece.append(body);
      text = piece;
    }
    if (text.empty())
      return true;
    if (!active_ || reasoning_ != reasoning) {
      reasoning_ = reasoning;
      active_ = true;
      text_.clear();
      if (!Emit(BlockStart(Block())))
        return false;
    }
    text_.append(text);
    auto delta = json::Value::object();
    delta["type"] = reasoning ? "thinking_delta" : "text_delta";
    delta[reasoning ? "thinking" : "text"] = std::string(text);
    return Emit(BlockDelta(std::move(delta)));
  }

  bool Tool(const ToolDelta& call) {
    if (!call.id.empty()) {
      if (!CloseBlock())
        return false;
      tool_ = json::Value::object();
      tool_["type"] = "tool_use";
      tool_["id"] = call.id;
      tool_["name"] = call.name;
      tool_["input"] = json::Value::object();
      tool_arguments_.clear();
      if (!Emit(BlockStart(tool_)))
        return false;
    }
    tool_arguments_ += call.arguments;
    if (!call.arguments.empty()) {
      auto delta = json::Value::object();
      delta["type"] = "input_json_delta";
      delta["partial_json"] = call.arguments;
      if (!Emit(BlockDelta(std::move(delta))))
        return false;
    }
    return !call.complete || CloseTool(true);
  }

  bool CloseTool(bool complete) {
    if (tool_.is_null())
      return connected_;
    if (complete) {
      tool_["input"] = json::parse_as_written(tool_arguments_);
      tool_use_ = true;
    }
    message_["content"].push_back(std::move(tool_));
    tool_ = json::Value();
    return BlockStop();
  }

  json::Value Complete(const TextGenerationBackend::Result& result) {
    CloseTool(false);
    CloseBlock();
    if (message_["content"].empty()) {
      text_.clear();
      reasoning_ = false;
      active_ = true;
      Emit(BlockStart(Block()));
      CloseBlock();
    }
    // Same precedence as Chat finish_reason: a truncated or stopped turn is
    // reported as such even when complete calls precede the cut.
    using Finish = TextGenerationBackend::FinishReason;
    message_["stop_reason"] =
        result.finish_reason == Finish::kStopSequence ? "stop_sequence"
        : result.finish_reason == Finish::kLength     ? "max_tokens"
        : tool_use_                                   ? "tool_use"
                                                      : "end_turn";
    message_["stop_sequence"] = result.finish_reason == Finish::kStopSequence
                                    ? json::Value(result.stop_sequence)
                                    : json::Value();
    auto usage = json::Value::object();
    // Anthropic reports cache reads separately; input_tokens counts only the
    // uncached prompt, so the three input fields add up to the prompt length.
    usage["input_tokens"] =
        result.prompt_tokens -
        std::min(result.cached_prompt_tokens, result.prompt_tokens);
    usage["output_tokens"] = result.completion_tokens;
    usage["output_tokens_details"]["thinking_tokens"] = result.reasoning_tokens;
    usage["cache_creation_input_tokens"] = 0;
    usage["cache_read_input_tokens"] = result.cached_prompt_tokens;
    message_["usage"] = usage;
    message_["timings"] = GenerationTimings(result);
    auto delta = Event("message_delta");
    delta["delta"]["stop_reason"] = message_["stop_reason"];
    delta["delta"]["stop_sequence"] = message_["stop_sequence"];
    delta["usage"] = std::move(usage);
    if (Emit(std::move(delta)))
      Emit(Event("message_stop"));
    return message_;
  }

  bool Fail(std::string_view message) {
    auto event = Event("error");
    event["error"]["type"] = "api_error";
    event["error"]["message"] = std::string(message);
    return Emit(std::move(event));
  }

private:
  static json::Value Event(std::string_view type) {
    auto event = json::Value::object();
    event["type"] = std::string(type);
    return event;
  }

  json::Value Block() const {
    auto block = json::Value::object();
    block["type"] = reasoning_ ? "thinking" : "text";
    block[reasoning_ ? "thinking" : "text"] = text_;
    // Local reasoning is not signed; clients replay the block unchanged.
    if (reasoning_)
      block["signature"] = "";
    return block;
  }

  json::Value BlockStart(json::Value block) const {
    auto event = Event("content_block_start");
    event["index"] = index_;
    event["content_block"] = std::move(block);
    return event;
  }

  json::Value BlockDelta(json::Value delta) const {
    auto event = Event("content_block_delta");
    event["index"] = index_;
    event["delta"] = std::move(delta);
    return event;
  }

  bool BlockStop() {
    auto event = Event("content_block_stop");
    event["index"] = index_++;
    return Emit(std::move(event));
  }

  bool CloseBlock() {
    held_.clear();
    if (!active_)
      return connected_;
    message_["content"].push_back(Block());
    active_ = false;
    return BlockStop();
  }

  bool Emit(json::Value event) {
    if (!writer_)
      return true;
    if (!connected_)
      return false;
    connected_ =
        writer_("event: " + event.member_str("type") + "\n" + Sse(event));
    return connected_;
  }

  HttpResponse::BodyWriter writer_;
  json::Value message_;
  json::Value tool_;
  std::string tool_arguments_;
  std::string text_;
  /// Trailing reasoning whitespace, emitted only if more reasoning follows.
  std::string held_;
  std::size_t index_{0};
  bool active_{false};
  bool reasoning_{false};
  bool tool_use_{false};
  bool connected_{true};
};

/// One generation turn: the buffered result plus the final parse. The
/// team lead loop calls this once per turn; CreateCompatibilityResponse
/// calls it once and then completes the output.
struct TurnEnd {
  TextGenerationBackend::Result result;
  ParsedGeneration generation;
  bool cancelled{false};
  bool failed{false};
};

template<typename Sink>
TurnEnd RunTurn(TextGenerationBackend& backend, const ChatRequest& chat,
                std::size_t max_tokens,
                const sampling::SamplingConfig& sampling,
                const TextGenerationBackend::CancellationCheck& cancelled,
                bool streaming, Sink& sink, HttpResponse::StreamLog* stream_log,
                std::shared_ptr<TextGenerationBackend::GenerationRequest>
                    pregenerated = nullptr,
                StreamBatch* batch = nullptr) {
  ChatRequest chat_local = chat;  // LFM2: cleared below for pythonic tools
  if (backend.lfm2_pythonic_tools())
    chat_local.constrained_tools = false;
  if (backend.unconstrained_native_tools())
    chat_local.constrained_tools = false;
  if (backend.inkling_block_parse())
    chat_local.constrained_tools = false;
  const auto initial = backend.initial_output_state(chat_local);
  // Compatibility responses start the generation eagerly (admission and
  // tool-format snapshot before the first byte); the team loop passes
  // none and starts here.
  std::shared_ptr<TextGenerationBackend::GenerationRequest> generation =
      std::move(pregenerated);
  if (generation == nullptr) {
    chat_local.reply_end = OneCallReplyEnd(backend, chat_local, initial);
    generation = backend.start_chat(chat_local, max_tokens, sampling, cancelled,
                                    streaming);
  }
  const auto format = generation->ToolFormat();
  const ToolMarkerSet base_markers = ToolMarkers(format);
  const auto closers = ToolClosers(format);
  static constexpr std::array<std::string_view, 1> kLfm2ToolStart{
      "<|tool_call_start|>"};
  const bool lfm2 = backend.lfm2_pythonic_tools();
  const bool lfm2_tools_offered =
      lfm2 && !chat_local.tools.empty() &&
      chat_local.tool_choice != ChatRequest::ToolChoice::kNone;
  const ToolMarkerSet markers =
      lfm2_tools_offered ? ToolMarkerSet(kLfm2ToolStart) : base_markers;
  const bool north =
      format && *format == sampling::JsonConstraint::ToolFormat::kCohere2Moe;
  const bool structured = chat_local.response_format != nullptr;
  const bool muse = backend.muse_channel_parse();
  const bool lfm2_required =
      lfm2_tools_offered &&
      chat_local.tool_choice == ChatRequest::ToolChoice::kRequired;
  const bool inkling = backend.inkling_block_parse();
  const bool gemma4 = backend.gemma4_channel_parse();
  const bool owns_nemochonk = backend.nemochonk_parse();
  // Log probabilities arrive with the pieces, so a reply that carries them is
  // read piece by piece, also when the client gets it in one body.
  constexpr bool kCarriesLogprobs = requires(
      Sink& to, const std::vector<sampling::CapturedTokenLogprobs>& logged) {
    to.Append(std::string_view{}, false, logged);
  };
  const bool want_logprobs = kCarriesLogprobs && sampling.logprobs;
  const bool pieces = streaming || want_logprobs;
  TurnEnd out;
  bool started = false;
  // `sink` writes into `batch` when there is one, else to the connection.
  const auto flush = [&] { return batch == nullptr || batch->Flush(); };
  const auto begin = [&] {
    if (started)
      return true;
    started = true;
    if (sink.Begin() && flush())
      return true;
    generation->Cancel();
    return false;
  };
  if (streaming && chat_local.return_progress && !begin()) {
    out.cancelled = true;
    return out;
  }
  QuoteTracker quotes;
  // Log probabilities belong to one token each.
  StreamJoin join(
      streaming && !want_logprobs
          ? chat_local.stream_interval.value_or(DefaultStreamInterval())
          : kStreamPerToken,
      [&](std::string_view piece, bool reasoning) {
        return sink.Append(piece, reasoning);
      },
      [&](const ToolDelta& call) { return sink.Tool(call); });
  const auto end_step = [&] { return join.EndStep() && flush(); };
  StreamingTextFilter filter(
      initial,
      [&](std::string_view piece, bool reasoning) {
        bool sent = false;
        if constexpr (kCarriesLogprobs) {
          sent = want_logprobs ? sink.Append(piece, reasoning,
                                             filter.take_emitted_logprobs())
                               : join.Text(piece, reasoning);
        } else {
          sent = join.Text(piece, reasoning);
        }
        if (sent)
          return true;
        generation->Cancel();
        return false;
      },
      structured, chat_local.constrained_tools && !chat_local.response_format,
      !chat_local.tools.empty() &&
          chat_local.tool_choice != ChatRequest::ToolChoice::kNone,
      markers, closers, chat_local.tools, muse, format, inkling,
      /*start_in_tools=*/lfm2_required, gemma4, owns_nemochonk,
      chat_local.tool_choice);
  StreamingToolCalls tools([&](const ToolDelta& call) {
    if (join.Call(call))
      return true;
    generation->Cancel();
    return false;
  });
  filter.TakeOneCall(OneCallReader(chat_local, initial, markers, closers, muse,
                                   lfm2, inkling, format, north, gemma4,
                                   owns_nemochonk));
  try {
    TextGenerationBackend::ProgressCallback on_progress;
    if (streaming && chat_local.return_progress) {
      on_progress = [&](const TextGenerationBackend::PromptProgress& progress) {
        return begin() && sink.Progress(progress) && flush();
      };
    }
    if (streaming)
      generation->SetDrainedCallback(end_step);
    const bool drains = generation->reports_drained();
    std::optional<TextGenerationBackend::TokenMeta> pending_meta;
    if (want_logprobs) {
      generation->SetTokenMetaCallback(
          [&](const TextGenerationBackend::TokenMeta& meta) {
            pending_meta = meta;
            return true;
          });
    }
    out.result =
        pieces
            ? generation->Wait(
                  [&](std::string_view piece) {
                    if (!begin())
                      return false;
                    if (!filter.Push(piece, false,
                                     std::exchange(pending_meta, std::nullopt)))
                      return false;
                    // A client that gets one body gets the calls of the final
                    // parse. It may drop one that looked good on the way.
                    if (!streaming)
                      return true;
                    const auto own = filter.OwnCalls();
                    if (own ? !tools.Update(*own)
                            : filter.in_tools() && markers.size() <= 2 &&
                                  !tools.Update(StreamingGeneration(
                                                    filter, chat_local, initial,
                                                    markers, closers, quotes,
                                                    false, true, false, lfm2,
                                                    inkling, format, north,
                                                    gemma4, owns_nemochonk)
                                                    .tool_calls))
                      return false;
                    return join.EndToken() && (drains || end_step());
                  },
                  on_progress, begin)
            : generation->Wait();
    if (stream_log != nullptr)
      stream_log->details =
          GenerationLogDetails(out.result, chat_local.reasoning);
    RecordServerMetrics(out.result);
    if (out.result.cancelled) {
      (void)(join.Send() && flush());
      out.cancelled = true;
      return out;
    }
    if (!begin()) {
      out.cancelled = true;
      return out;
    }
    if (!pieces)
      filter.Push(out.result.text);
    if (filter.EndedWithCall(out.result.reply_ended)) {
      out.result.finish_reason = TextGenerationBackend::FinishReason::kStop;
      quotes.Reset();
    }
    filter.SetCut(out.result.finish_reason ==
                  TextGenerationBackend::FinishReason::kLength);
    if (!filter.Push({}, true)) {
      generation->Cancel();
      out.cancelled = true;
      return out;
    }
    const bool interrupted =
        out.result.finish_reason != TextGenerationBackend::FinishReason::kStop;
    out.generation = StreamingGeneration(
        filter, chat_local, initial, markers, closers, quotes, !interrupted,
        false, muse, lfm2, inkling, format, north, gemma4, owns_nemochonk);
    if (out.result.finish_reason ==
            TextGenerationBackend::FinishReason::kLength &&
        !inkling && !owns_nemochonk && filter.in_tools())
      DropCutCallFraming(&out.generation.text, markers, closers);
    if (lfm2 && !chat_local.tools.empty() &&
        chat_local.tool_choice != ChatRequest::ToolChoice::kNone &&
        out.result.finish_reason ==
            TextGenerationBackend::FinishReason::kLength)
      DropCutLfm2Block(&out.generation);
    if (!tools.Finish(out.generation.tool_calls, interrupted)) {
      generation->Cancel();
      out.cancelled = true;
      return out;
    }
    if (!filter.Finish(out.generation.hide_tool_markup, out.generation.text,
                       out.generation.reasoning_content) ||
        !join.Send()) {
      generation->Cancel();
      out.cancelled = true;
      return out;
    }
    SettleOneCall(chat_local, out.generation, &out.result);
    if (out.generation.tool_calls.empty() &&
        !out.generation.reasoning_content.empty()) {
      GeneratedHistory::Instance().Remember(
          chat_local.messages, chat_local.client_id, out.generation.text,
          out.generation.reasoning_content);
    }
    return out;
  } catch (const std::exception& error) {
    if (!streaming || !started)
      throw;
    const auto* generation_error =
        dynamic_cast<const TextGenerationError*>(&error);
    Logger::Error("chat", error.what());
    const bool sent = join.Send() && sink.Fail("generation failed") && flush();
    if (stream_log != nullptr) {
      stream_log->error_code = generation_error
                                   ? generation_error->stable_code()
                                   : "generation_failed";
      stream_log->error_event_sent = sent;
    }
    generation->Cancel();
    out.failed = true;
    return out;
  }
}

/// Chat endpoint output for team mode. Streaming writes the same chunks
/// StreamingResponse writes today (role chunk first, content,
/// reasoning_content and tool_calls deltas, terminal chunk with
/// finish_reason and timings, optional usage chunk, [DONE]); buffered
/// returns the object NonStreamingResponse builds. Plain chat requests
/// keep using StreamingResponse / NonStreamingResponse untouched.
class ChatOutput {
public:
  static constexpr bool kTypedErrors = false;

  ChatOutput(std::string model, HttpResponse::BodyWriter writer,
             bool include_usage)
      : writer_(std::move(writer)),
        model_(std::move(model)),
        include_usage_(include_usage) {
    id_ = RandomId("chatcmpl-");
    created_ = Now();
  }

  [[nodiscard]] const std::string& id() const { return id_; }
  [[nodiscard]] long long created() const { return created_; }
  [[nodiscard]] const std::string& model() const { return model_; }

  void SetTeamUsage(json::Value team_usage) {
    team_usage_ = std::move(team_usage);
  }

  bool Begin() {
    if (begun_)
      return connected_;
    begun_ = true;
    if (!writer_)
      return true;
    json::Value role_delta = json::Value::object();
    role_delta["role"] = "assistant";
    connected_ =
        writer_(Sse(ChoiceChunk(id_, created_, model_, std::move(role_delta))));
    return connected_;
  }

  bool Progress(const TextGenerationBackend::PromptProgress& progress) {
    if (!writer_)
      return true;
    auto chunk = ChoiceChunk(id_, created_, model_, json::Value::object());
    chunk["prompt_progress"] = PromptProgressJson(progress);
    connected_ = Begin() && writer_(Sse(chunk));
    return connected_;
  }

  bool Append(std::string_view text, bool reasoning) {
    if (text.empty())
      return true;
    if (reasoning)
      reasoning_.append(text);
    else
      text_.append(text);
    if (!writer_)
      return true;
    if (!Begin())
      return false;
    json::Value delta = json::Value::object();
    delta[reasoning ? "reasoning_content" : "content"] = std::string(text);
    connected_ =
        writer_(Sse(ChoiceChunk(id_, created_, model_, std::move(delta))));
    return connected_;
  }

  bool Tool(const ToolDelta& call) {
    if (!call.id.empty())
      calls_.push_back({call.id, call.name, ""});
    if (!calls_.empty() && !call.arguments.empty())
      calls_.back().arguments += call.arguments;
    if (!writer_)
      return true;
    if (call.id.empty() && call.arguments.empty())
      return connected_;
    auto item = json::Value::object();
    item["index"] = call.index;
    if (!call.id.empty()) {
      item["id"] = call.id;
      item["type"] = "function";
      item["function"]["name"] = call.name;
    }
    item["function"]["arguments"] = call.arguments;
    auto delta = json::Value::object();
    delta["tool_calls"] = json::Value::array();
    delta["tool_calls"].push_back(std::move(item));
    connected_ =
        writer_(Sse(ChoiceChunk(id_, created_, model_, std::move(delta))));
    return connected_;
  }

  json::Value Complete(const TextGenerationBackend::Result& result) {
    if (!writer_) {
      json::Value response = json::Value::object();
      response["id"] = id_;
      response["object"] = "chat.completion";
      response["created"] = created_;
      response["model"] = model_;
      json::Value choices = json::Value::array();
      json::Value choice = json::Value::object();
      choice["index"] = 0;
      json::Value message = json::Value::object();
      message["role"] = "assistant";
      if (!reasoning_.empty())
        message["reasoning_content"] = reasoning_;
      if (text_.empty() && !calls_.empty())
        message["content"] = json::Value();
      else
        message["content"] = text_;
      if (!calls_.empty()) {
        json::Value tool_calls = json::Value::array();
        for (const auto& call : calls_) {
          json::Value item = json::Value::object();
          item["id"] = call.id;
          item["type"] = "function";
          item["function"]["name"] = call.name;
          item["function"]["arguments"] = call.arguments;
          tool_calls.push_back(std::move(item));
        }
        message["tool_calls"] = std::move(tool_calls);
      }
      choice["message"] = std::move(message);
      choice["finish_reason"] = FinishReason(result, !calls_.empty());
      choices.push_back(std::move(choice));
      response["choices"] = std::move(choices);
      response["usage"] = TeamUsage(result);
      response["timings"] = GenerationTimings(result);
      return response;
    }
    json::Value terminal_delta = json::Value::object();
    auto terminal_chunk =
        ChoiceChunk(id_, created_, model_, std::move(terminal_delta),
                    FinishReason(result, !calls_.empty()));
    terminal_chunk["timings"] = GenerationTimings(result);
    if (!writer_(Sse(terminal_chunk)))
      return json::Value::object();
    if (include_usage_) {
      json::Value usage_chunk = BaseChunk(id_, created_, model_);
      usage_chunk["choices"] = json::Value::array();
      usage_chunk["usage"] = TeamUsage(result);
      usage_chunk["timings"] = GenerationTimings(result);
      if (!writer_(Sse(usage_chunk)))
        return json::Value::object();
    }
    (void)writer_("data: [DONE]\n\n");
    return json::Value::object();
  }

  bool Fail(std::string_view message) {
    if (!writer_)
      return true;
    json::Value error = json::Value::object();
    json::Value detail = json::Value::object();
    detail["message"] = std::string(message);
    detail["type"] = "server_error";
    detail["code"] = "generation_failed";
    error["error"] = std::move(detail);
    connected_ = writer_(Sse(error));
    return connected_;
  }

private:
  json::Value TeamUsage(const TextGenerationBackend::Result& result) {
    json::Value usage = Usage(result);
    if (!team_usage_.is_null())
      usage["orchestration"] = team_usage_;
    return usage;
  }

  struct Call {
    std::string id;
    std::string name;
    std::string arguments;
  };

  HttpResponse::BodyWriter writer_;
  std::string model_;
  bool include_usage_;
  std::string id_;
  long long created_{0};
  json::Value team_usage_;
  std::string text_;
  std::string reasoning_;
  std::vector<Call> calls_;
  bool begun_{false};
  bool connected_{true};
};

/// The reply of one task of a larger request. It is put together from the
/// pieces the turn hands over, and `on_text` gets the same pieces, so what a
/// stream showed and the reply at its end cannot differ.
class TaskOutput : public ChatOutput {
public:
  TaskOutput(std::string model, const TaskTextFn& on_text)
      : ChatOutput(std::move(model), {}, false), on_text_(on_text) {}

  bool Append(std::string_view text, bool reasoning) {
    if (on_text_ && !text.empty())
      on_text_(text, reasoning);
    return ChatOutput::Append(text, reasoning);
  }

  /// Keeps the error that is being handled, for Rethrow.
  bool Fail(std::string_view) {
    failure_ = std::current_exception();
    return true;
  }

  /// After a failed turn: TaskReply words the error, as it does for a reply
  /// nobody watches.
  [[noreturn]] void Rethrow() const {
    if (failure_ != nullptr)
      std::rethrow_exception(failure_);
    throw std::runtime_error("generation failed");
  }

private:
  const TaskTextFn& on_text_;
  std::exception_ptr failure_;
};

/// What a task answers to the executor of a larger request: the
/// `chat.completion` object `run` returns, or {"error": {message, type, code}}
/// for a cancelled run (no value) and for everything it throws.
template<typename Run>
json::Value TaskReply(const Run& run) {
  const auto error = [](std::string message, const char* type,
                        const char* code) {
    json::Value out = json::Value::object();
    out["error"]["message"] = std::move(message);
    out["error"]["type"] = type;
    out["error"]["code"] = code;
    return out;
  };
  try {
    if (std::optional<json::Value> reply = run())
      return std::move(*reply);
    return error("request cancelled", "server_error", "cancelled");
  } catch (const TextGenerationError& exception) {
    return error(exception.what(), "server_error", exception.stable_code());
  } catch (const std::length_error& exception) {
    return error(exception.what(), "invalid_request_error",
                 "context_length_exceeded");
  } catch (const std::invalid_argument& exception) {
    return error(exception.what(), "invalid_request_error", "invalid_prompt");
  } catch (const std::exception& exception) {
    // The cause stays in the server log.
    Logger::Error("task", exception.what());
    return error("generation failed", "server_error", "generation_failed");
  }
}

/// LeadSink wraps one Output for the team lead loop. Append passes
/// through (reasoning of later turns too). The FIRST tool call of a turn
/// decides the turn: a `delegate` first call swallows every tool call of
/// the turn (text already sent stays sent); any other first call is
/// forwarded as today and a later `delegate` call in the same turn is
/// dropped. One sink lives for the whole request (Begin emits once);
/// NewTurn resets the per-turn decision.
template<typename Output>
class LeadSink {
public:
  explicit LeadSink(Output& output) : output_(&output) {}

  [[nodiscard]] bool began() const { return begun_; }

  void NewTurn() {
    mode_ = Mode::kUndecided;
    forward_.clear();
  }

  bool Begin() {
    if (begun_)
      return true;
    begun_ = true;
    return output_->Begin();
  }

  bool Progress(const TextGenerationBackend::PromptProgress& progress) {
    return output_->Progress(progress);
  }

  bool Append(std::string_view text, bool reasoning) {
    return output_->Append(text, reasoning);
  }

  bool Tool(const ToolDelta& call) {
    if (mode_ == Mode::kUndecided) {
      if (call.name.empty())
        return true;
      mode_ = (call.name == "delegate") ? Mode::kDelegate : Mode::kClient;
    }
    if (mode_ == Mode::kDelegate)
      return true;
    if (!call.id.empty())
      forward_[call.index] = (call.name != "delegate");
    const auto decided = forward_.find(call.index);
    if (decided == forward_.end())
      return true;
    if (!decided->second)
      return true;
    return output_->Tool(call);
  }

  bool Fail(std::string_view message) { return output_->Fail(message); }

  void SetTeamUsage(json::Value team_usage) {
    team_usage_ = std::move(team_usage);
  }

  json::Value Complete(const TextGenerationBackend::Result& result) {
    if constexpr (requires { output_->SetTeamUsage(team_usage_); }) {
      output_->SetTeamUsage(team_usage_);
      return output_->Complete(result);
    } else {
      json::Value out = output_->Complete(result);
      if (!team_usage_.is_null()) {
        if (const json::Value* usage = out.find("usage");
            usage != nullptr && usage->is_object())
          out["usage"]["orchestration"] = team_usage_;
      }
      return out;
    }
  }

private:
  enum class Mode : std::uint8_t { kUndecided, kDelegate, kClient };

  Output* output_;
  Mode mode_{Mode::kUndecided};
  std::map<std::size_t, bool> forward_;
  json::Value team_usage_;
  bool begun_{false};
};

/// Discarding sink for buffered worker turns. RunTurn still parses the
/// reply fully; the team loop reads the TurnEnd instead.
struct NullSink {
  bool Begin() { return true; }
  bool Progress(const TextGenerationBackend::PromptProgress&) { return true; }
  bool Append(std::string_view, bool) { return true; }
  bool Tool(const ToolDelta&) { return true; }
  bool Fail(std::string_view) { return true; }
};

/// Team-mode helpers: hidden exchange cache, history bookkeeping and
/// worker dispatch. The client only ever sees one ordinary reply; the
/// delegate tool calls and their results stay server-side.
namespace team_mode {

constexpr int kMaxDelegations = 4;
constexpr int kMaxTurns = 8;
constexpr std::size_t kHiddenCacheSize = 64;

std::string RoleToString(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
      return "system";
    case tokenization::ChatRole::kDeveloper:
      return "developer";
    case tokenization::ChatRole::kUser:
      return "user";
    case tokenization::ChatRole::kAssistant:
      return "assistant";
    case tokenization::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

bool RoleFromString(const std::string& name, tokenization::ChatRole* out) {
  if (name == "system") {
    *out = tokenization::ChatRole::kSystem;
    return true;
  }
  if (name == "developer") {
    *out = tokenization::ChatRole::kDeveloper;
    return true;
  }
  if (name == "user") {
    *out = tokenization::ChatRole::kUser;
    return true;
  }
  if (name == "assistant") {
    *out = tokenization::ChatRole::kAssistant;
    return true;
  }
  if (name == "tool") {
    *out = tokenization::ChatRole::kTool;
    return true;
  }
  return false;
}

json::Value MessagesToJson(
    const std::vector<tokenization::ChatMessage>& messages) {
  json::Value out = json::Value::array();
  for (const auto& message : messages) {
    json::Value item = json::Value::object();
    item["role"] = RoleToString(message.role);
    item["content"] = message.content;
    out.push_back(std::move(item));
  }
  return out;
}

tokenization::ChatMessage AssistantFromTurn(const TurnEnd& turn) {
  tokenization::ChatMessage message(tokenization::ChatRole::kAssistant,
                                    turn.generation.text, "",
                                    turn.generation.reasoning_content);
  for (const auto& call : turn.generation.tool_calls) {
    tokenization::ChatMessage::ToolCall history;
    history.id = call.id;
    history.name = call.name;
    history.arguments = call.arguments;
    message.tool_calls.push_back(std::move(history));
  }
  return message;
}

tokenization::ChatMessage ToolResultMessage(const std::string& call_id,
                                            const std::string& content) {
  tokenization::ChatMessage message(tokenization::ChatRole::kTool, content);
  message.tool_call_id = call_id;
  return message;
}

std::string ErrorResultJson(const std::string& message) {
  json::Value out = json::Value::object();
  out["error"] = message;
  return out.dump();
}

bool SameToolCall(const tokenization::ChatMessage::ToolCall& a,
                  const tokenization::ChatMessage::ToolCall& b) {
  if (a.id != b.id || a.name != b.name ||
      a.arguments.size() != b.arguments.size())
    return false;
  for (std::size_t i = 0; i < a.arguments.size(); ++i) {
    if (a.arguments[i].name != b.arguments[i].name ||
        a.arguments[i].value != b.arguments[i].value ||
        a.arguments[i].is_string != b.arguments[i].is_string)
      return false;
  }
  return true;
}

bool SameMessage(const tokenization::ChatMessage& a,
                 const tokenization::ChatMessage& b) {
  if (a.role != b.role || a.content != b.content ||
      a.tool_call_id != b.tool_call_id || a.thought != b.thought ||
      a.tool_calls.size() != b.tool_calls.size())
    return false;
  for (std::size_t i = 0; i < a.tool_calls.size(); ++i) {
    if (!SameToolCall(a.tool_calls[i], b.tool_calls[i]))
      return false;
  }
  return true;
}

/// Bounded map from (client, messages before the reply, visible reply
/// text) to the full hidden message list, least recently used out.
class HiddenTeamCache {
public:
  static HiddenTeamCache& Instance() {
    static HiddenTeamCache cache;
    return cache;
  }

  void Remember(std::string client_id,
                std::vector<tokenization::ChatMessage> before,
                std::string visible,
                std::vector<tokenization::ChatMessage> hidden) {
    const std::lock_guard<std::mutex> lock(mutex_);
    entries_.push_front({std::move(client_id), std::move(before),
                         std::move(visible), std::move(hidden)});
    while (entries_.size() > kHiddenCacheSize)
      entries_.pop_back();
  }

  bool Restore(const std::string& client_id,
               std::vector<tokenization::ChatMessage>* messages) {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->client_id != client_id || messages->size() <= it->before.size())
        continue;
      bool prefix = true;
      for (std::size_t i = 0; i < it->before.size(); ++i) {
        if (!SameMessage((*messages)[i], it->before[i])) {
          prefix = false;
          break;
        }
      }
      if (!prefix)
        continue;
      const auto& replayed = (*messages)[it->before.size()];
      if (replayed.role != tokenization::ChatRole::kAssistant ||
          replayed.content != it->visible)
        continue;
      std::vector<tokenization::ChatMessage> merged = it->hidden;
      for (std::size_t i = it->before.size() + 1; i < messages->size(); ++i)
        merged.push_back((*messages)[i]);
      *messages = std::move(merged);
      entries_.splice(entries_.begin(), entries_, it);
      return true;
    }
    return false;
  }

  void ClearForTests() {
    const std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
  }

private:
  struct Entry {
    std::string client_id;
    std::vector<tokenization::ChatMessage> before;
    std::string visible;
    std::vector<tokenization::ChatMessage> hidden;
  };
  std::mutex mutex_;
  std::list<Entry> entries_;
};

struct TeamStats {
  std::size_t delegations{0};
  std::size_t workers{0};
  std::size_t worker_completion_tokens{0};
  std::size_t shared_prompt_tokens{0};
  long long wall_ms{0};
};

json::Value TeamStatsJson(const TeamStats& stats) {
  json::Value out = json::Value::object();
  out["delegations"] = stats.delegations;
  out["workers"] = stats.workers;
  out["worker_completion_tokens"] = stats.worker_completion_tokens;
  out["shared_prompt_tokens"] = stats.shared_prompt_tokens;
  out["wall_ms"] = stats.wall_ms;
  return out;
}

json::Value WorkerChatCompletion(const TurnEnd& turn,
                                 const std::string& model) {
  json::Value response = json::Value::object();
  response["id"] = RandomId("chatcmpl-");
  response["object"] = "chat.completion";
  response["created"] = Now();
  response["model"] = model;
  json::Value choices = json::Value::array();
  json::Value choice = json::Value::object();
  choice["index"] = 0;
  json::Value message = json::Value::object();
  message["role"] = "assistant";
  std::string content = turn.generation.text;
  if (!turn.generation.tool_calls.empty()) {
    json::Value wants = json::Value::array();
    for (const auto& call : turn.generation.tool_calls) {
      json::Value item = json::Value::object();
      item["name"] = call.name;
      item["arguments"] = ArgumentsJson(call.arguments);
      wants.push_back(std::move(item));
    }
    content += std::string(team::kWantsToolMarkerPrefix) + wants.dump() +
               std::string(team::kWantsToolMarkerSuffix);
  }
  message["content"] = std::move(content);
  if (!turn.generation.reasoning_content.empty())
    message["reasoning_content"] = turn.generation.reasoning_content;
  choice["message"] = std::move(message);
  choice["finish_reason"] =
      FinishReason(turn.result, !turn.generation.tool_calls.empty());
  choices.push_back(std::move(choice));
  response["choices"] = std::move(choices);
  response["usage"] = Usage(turn.result);
  return response;
}

/// Runs the delegation batch through orchestration::Run. The ChatFn
/// replays each worker's substituted messages through RunTurn buffered;
/// tool calls a worker makes are embedded in its content for
/// DelegateResult instead of running. While workers run, a keepalive
/// goes out every 5 s on streaming replies; a dead client cancels all
/// workers. Returns the tool-result string for the delegate call.
std::string RunTeamWorkers(
    TextGenerationBackend& backend,
    const std::vector<ChatRequest>& worker_requests,
    const std::vector<team::TeamTask>& tasks, const SubagentOptions& options,
    const sampling::SamplingConfig& sampling,
    const TextGenerationBackend::CancellationCheck& cancelled,
    const std::function<void(const orchestration::Event&, const std::string&,
                             long long)>& emit,
    const HttpResponse::BodyWriter& writer, const std::string& keepalive,
    std::atomic<bool>* client_gone, TeamStats* stats,
    TextGenerationBackend::Result* summed) {
  orchestration::Plan plan;
  plan.tasks.reserve(tasks.size());
  plan.max_concurrency = options.max_concurrency;
  plan.max_total_tokens = options.max_total_completion_tokens;
  plan.deadline = options.timeout;
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    orchestration::Task entry;
    entry.id = tasks[i].id;
    entry.depends_on = tasks[i].depends_on;
    entry.max_tokens = tasks[i].effective_max_tokens;
    entry.best_of = 1;
    json::Value body = json::Value::object();
    body["messages"] = MessagesToJson(worker_requests[i].messages);
    // In front of the task stands the conversation of the user.
    entry.own_from = body["messages"].size() - 1;
    body["max_tokens"] = tasks[i].effective_max_tokens;
    body["stream"] = false;
    body["team_worker_index"] = i;
    entry.body = std::move(body);
    plan.tasks.push_back(std::move(entry));
  }
  const std::string model = backend.model_id();
  // Each task runs once and writes only its own counters. Fold them in task
  // order after Run joins the workers, without retaining text or token arrays.
  std::vector<TextGenerationBackend::Result> work(tasks.size());
  orchestration::ChatFn chat_fn =
      [&](const json::Value& chat_body,
          const orchestration::DeltaFn& /*on_delta*/,
          const std::function<bool()>& task_cancelled) {
        const auto index = chat_body.member_size("team_worker_index");
        ChatRequest worker = worker_requests.at(index);
        if (const json::Value* messages = chat_body.find("messages");
            messages != nullptr && messages->is_array() &&
            messages->size() == worker.messages.size()) {
          std::size_t at = 0;
          for (const auto& item : messages->items()) {
            if (!item.is_object())
              break;
            tokenization::ChatRole role;
            if (!RoleFromString(item.member_str("role"), &role) ||
                role != worker.messages[at].role)
              break;
            worker.messages[at].content = item.member_str("content");
            ++at;
          }
        }
        return TaskReply([&]() -> std::optional<json::Value> {
          NullSink sink;
          const TurnEnd turn =
              RunTurn(backend, worker, worker.output_budget, sampling,
                      task_cancelled, false, sink, nullptr);
          if (turn.cancelled)
            return std::nullopt;
          AddGenerationWork(turn.result, &work[index]);
          return WorkerChatCompletion(turn, model);
        });
      };
  const auto wall_start = std::chrono::steady_clock::now();
  bool workers_done = false;  // guarded by worker_write_mutex
  std::mutex worker_write_mutex;
  std::condition_variable workers_done_signal;
  std::thread keepalive_thread;
  if (writer) {
    keepalive_thread = std::thread([&] {
      // Wakes at once when the workers finish, so the lead's next turn never
      // waits for the interval.
      std::unique_lock<std::mutex> lock(worker_write_mutex);
      while (!workers_done_signal.wait_for(lock, std::chrono::seconds(5),
                                           [&] { return workers_done; })) {
        if (!writer(keepalive)) {
          client_gone->store(true, std::memory_order_release);
          break;
        }
      }
    });
  }
  std::function<void(const orchestration::Event&)> guarded;
  if (emit) {
    guarded = [&](const orchestration::Event& event) {
      const std::string task_id =
          event.task < plan.tasks.size() ? plan.tasks[event.task].id : "";
      const long long ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - wall_start)
              .count();
      const std::lock_guard<std::mutex> lock(worker_write_mutex);
      emit(event, task_id, ms);
    };
  }
  orchestration::Result result =
      orchestration::Run(plan, chat_fn, guarded, [&] {
        return (cancelled && cancelled()) ||
               (client_gone != nullptr &&
                client_gone->load(std::memory_order_acquire));
      });
  {
    const std::lock_guard<std::mutex> lock(worker_write_mutex);
    workers_done = true;
  }
  workers_done_signal.notify_all();
  if (keepalive_thread.joinable())
    keepalive_thread.join();
  stats->workers += plan.tasks.size();
  stats->wall_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - wall_start)
                        .count();
  stats->worker_completion_tokens +=
      result.usage.member_size("completion_tokens");
  // Failed generations and skipped tasks have no usage. A completed
  // generation marked no_text still consumed its budget and carries usage.
  for (std::size_t i = 0; i < result.results.size(); ++i)
    if (result.results[i].find("usage"))
      AddGenerationWork(work[i], summed);
  if (const json::Value* orch = result.usage.find("orchestration");
      orch != nullptr && orch->is_object())
    stats->shared_prompt_tokens += orch->member_size("cached_prompt_tokens");
  return team::DelegateResult(result);
}

}  // namespace team_mode

/// Validates a team request and builds the lead ChatRequest: hidden
/// history restored, one extra `delegate` tool appended. Returns an error
/// response when team mode cannot run.
std::optional<HttpResponse> PrepareLead(const HttpRequest& request,
                                        ChatRequest base, ChatRequest* lead) {
  if (!TeamModelEnabled()) {
    return Error(404, "Not Found", "model is not served by this process",
                 "model_not_found");
  }
  for (const auto& tool : base.tools) {
    if (tool.name == "delegate") {
      return Error(400, "Bad Request",
                   "tool with name 'delegate' is reserved for team mode",
                   "tool_name_reserved");
    }
  }
  team_mode::HiddenTeamCache::Instance().Restore(request.client_id,
                                                 &base.messages);
  base.tools.push_back(team::DelegateTool());
  *lead = std::move(base);
  return std::nullopt;
}

/// Outcome of one team lead loop. `body` holds the buffered reply;
/// streaming replies are already on the wire when DriveTeamLoop returns.
struct TeamOutcome {
  bool cancelled{false};
  bool failed{false};
  json::Value body;
  TextGenerationBackend::Result summed;
  team_mode::TeamStats stats;
};

/// The lead loop: at most 4 delegations per request, one output object,
/// one id. A non-delegate turn ends the loop; delegate turns run workers
/// through orchestration::Run and append their results as tool messages.
template<typename Output>
TeamOutcome DriveTeamLoop(
    TextGenerationBackend& backend, const HttpRequest& request,
    ChatRequest lead, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling, bool streaming, Output& output,
    LeadSink<Output>& sink, const HttpResponse::BodyWriter& writer,
    const std::string& keepalive_payload,
    const std::function<void(const orchestration::Event&, const std::string&,
                             long long)>& emit,
    std::atomic<bool>* client_gone,
    const std::shared_ptr<HttpResponse::StreamLog>& stream_log) {
  TeamOutcome outcome;
  team_mode::TeamStats stats;
  const SubagentOptions* options = TeamSubagentOptions();
  if (options == nullptr || !options->enabled) {
    outcome.failed = true;
    return outcome;
  }
  const std::vector<tokenization::ChatMessage> before = lead.messages;
  ChatRequest cur = lead;
  std::size_t lead_completion = 0;
  std::string visible;
  bool have_first = false;
  TextGenerationBackend::Result summed;
  TextGenerationBackend::Result last_result;
  auto cancelled = [&] {
    return (request.is_cancelled && request.is_cancelled()) ||
           (client_gone != nullptr &&
            client_gone->load(std::memory_order_acquire));
  };
  const std::string refusal = team_mode::ErrorResultJson(
      "no delegations left, finish the task "
      "yourself");
  for (int turn_no = 0; turn_no < team_mode::kMaxTurns; ++turn_no) {
    sink.NewTurn();
    std::size_t budget = 0;
    if (max_tokens > 0)
      budget =
          (lead_completion >= max_tokens) ? 1 : (max_tokens - lead_completion);
    team::SetTurnBudget(&cur, budget);
    TurnEnd turn = RunTurn(backend, cur, budget, sampling, cancelled, streaming,
                           sink, stream_log.get());
    if (turn.cancelled) {
      outcome.cancelled = true;
      break;
    }
    if (turn.failed) {
      outcome.failed = true;
      break;
    }
    if (!have_first) {
      summed = turn.result;
      have_first = true;
    } else {
      AddGenerationWork(turn.result, &summed);
    }
    lead_completion += turn.result.completion_tokens;
    last_result = turn.result;
    visible += turn.generation.text;
    cur.messages.push_back(team_mode::AssistantFromTurn(turn));
    const bool is_delegate =
        !turn.generation.tool_calls.empty() &&
        turn.generation.tool_calls.front().name == "delegate";
    if (!is_delegate)
      break;
    const ParsedToolCall* first_delegate = nullptr;
    for (const auto& call : turn.generation.tool_calls) {
      if (call.name == "delegate") {
        first_delegate = &call;
        break;
      }
    }
    const bool refused = stats.delegations >=
                         static_cast<std::size_t>(team_mode::kMaxDelegations);
    std::string main_result;
    if (!refused && first_delegate != nullptr) {
      std::vector<team::TeamTask> tasks;
      std::string error;
      if (!team::ParseDelegateArguments(
              ArgumentsJson(first_delegate->arguments), *options, &tasks,
              &error)) {
        main_result = team_mode::ErrorResultJson(error);
      } else {
        std::vector<ChatRequest> worker_requests;
        worker_requests.reserve(tasks.size());
        for (const auto& task : tasks)
          worker_requests.push_back(team::WorkerRequest(cur, task));
        main_result = team_mode::RunTeamWorkers(
            backend, worker_requests, tasks, *options, sampling, cancelled,
            emit, writer, keepalive_payload, client_gone, &stats, &summed);
      }
      ++stats.delegations;
    }
    for (const auto& call : turn.generation.tool_calls) {
      std::string content;
      if (!refused && &call == first_delegate)
        content = main_result;
      else if (call.name == "delegate")
        content = refusal;
      else
        content =
            "Not run. Call it again after reading the delegated "
            "results.";
      cur.messages.push_back(team_mode::ToolResultMessage(call.id, content));
    }
  }
  if (outcome.cancelled || outcome.failed || !have_first)
    return outcome;
  summed.finish_reason = last_result.finish_reason;
  summed.stop_sequence = last_result.stop_sequence;
  summed.cancelled = false;
  outcome.summed = summed;
  outcome.stats = stats;
  // A request that never delegated stays byte-identical to the plain
  // model: no empty orchestration object is added.
  if (stats.delegations > 0 || stats.workers > 0)
    sink.SetTeamUsage(team_mode::TeamStatsJson(stats));
  outcome.body = sink.Complete(summed);
  if (!outcome.cancelled && !outcome.failed)
    team_mode::HiddenTeamCache::Instance().Remember(request.client_id, before,
                                                    visible, cur.messages);
  return outcome;
}

/// Chat endpoint team handler: one extra `delegate` tool, then the lead
/// loop. Buffered returns one chat.completion; streaming writes the chat
/// chunks plus optional orchestration events.
HttpResponse HandleTeamChat(const HttpRequest& request,
                            TextGenerationBackend& backend,
                            const ParsedChatRequest& parsed) {
  ChatRequest lead;
  if (auto error = PrepareLead(request, parsed.chat, &lead))
    return std::move(*error);
  auto stream_log = std::make_shared<HttpResponse::StreamLog>();
  if (!parsed.stream) {
    ChatOutput output(backend.model_id(), {}, parsed.include_usage);
    LeadSink<ChatOutput> sink(output);
    TeamOutcome outcome;
    try {
      outcome = DriveTeamLoop(backend, request, lead, parsed.max_tokens,
                              parsed.sampling, false, output, sink, {}, "",
                              nullptr, nullptr, stream_log);
    } catch (const TextGenerationError& exception) {
      return GenerationError(exception);
    } catch (const std::invalid_argument& exception) {
      return Error(400, "Bad Request", exception.what(), "invalid_prompt");
    } catch (const std::length_error& exception) {
      return Error(400, "Bad Request", exception.what(),
                   "context_length_exceeded");
    }
    if (outcome.cancelled) {
      auto error = CancelledError(false);
      error.log_details = stream_log->details;
      return error;
    }
    std::ostringstream timing;
    timing << std::fixed << std::setprecision(3)
           << "ttft;dur=" << outcome.summed.ttft_ms
           << ", inter_token;dur=" << outcome.summed.mean_inter_token_ms
           << ", max_inter_token;dur=" << outcome.summed.max_inter_token_ms;
    return {.status = 200,
            .reason = "OK",
            .body = outcome.body.dump(),
            .headers = {{"Server-Timing", timing.str()}},
            .stream_log = std::move(stream_log)};
  }
  const std::string model = backend.model_id();
  return {.status = 200,
          .reason = "OK",
          .body = {},
          .headers = {{"Content-Type", "text/event-stream"},
                      {"Cache-Control", "no-cache"},
                      {"X-Accel-Buffering", "no"}},
          .streaming_body =
              [request, &backend, lead, parsed, model,
               stream_log](const HttpResponse::BodyWriter& writer) {
                ChatOutput output(model, writer, parsed.include_usage);
                LeadSink<ChatOutput> sink(output);
                std::atomic<bool> client_gone{false};
                std::function<void(const orchestration::Event&,
                                   const std::string&, long long)>
                    emit;
                if (parsed.include_orchestration) {
                  emit = [&](const orchestration::Event& event,
                             const std::string& task_id, long long ms) {
                    const char* name = nullptr;
                    using Kind = orchestration::Event::Kind;
                    if (event.kind == Kind::kTaskStarted)
                      name = "task.started";
                    else if (event.kind == Kind::kTaskCompleted)
                      name = "task.completed";
                    else if (event.kind == Kind::kTaskFailed)
                      name = "task.failed";
                    else
                      return;
                    json::Value delta = json::Value::object();
                    auto chunk = ChoiceChunk(output.id(), output.created(),
                                             output.model(), std::move(delta));
                    json::Value orch = json::Value::object();
                    orch["event"] = name;
                    orch["task"] = task_id;
                    orch["ms"] = ms;
                    chunk["orchestration"] = std::move(orch);
                    if (!writer(Sse(chunk)))
                      client_gone.store(true, std::memory_order_release);
                  };
                }
                const std::string keepalive =
                    Sse(ChoiceChunk(output.id(), output.created(),
                                    output.model(), json::Value::object()));
                TeamOutcome outcome;
                try {
                  outcome =
                      DriveTeamLoop(backend, request, lead, parsed.max_tokens,
                                    parsed.sampling, true, output, sink, writer,
                                    keepalive, emit, &client_gone, stream_log);
                } catch (const std::exception&) {
                  if (!sink.began())
                    throw;
                  sink.Fail("generation failed");
                  (void)writer("data: [DONE]\n\n");
                  return;
                }
                if (outcome.failed)
                  (void)writer("data: [DONE]\n\n");
              },
          .stream_log = std::move(stream_log),
          .defer_stream_headers = !parsed.chat.return_progress,
          .sse_heartbeat_payload = Sse(ChoiceChunk(
              RandomId("chatcmpl-"), Now(), model, json::Value::object()))};
}

std::string ThinkingWord(const TextGenerationBackend& backend,
                         const ChatRequest& chat) {
  if (backend.format_starts_reply(chat))
    return "off";
  return ApplyThinking(chat.reasoning.maker != nullptr
                           ? *chat.reasoning.maker
                           : MakerProfileOf(MakerModel::kUnspecified),
                       chat.reasoning)
      .word;
}

/// Responses / Messages team handler. Same lead loop behind the
/// compatibility output; orchestration stream events are chat-only.
template<typename Output>
HttpResponse HandleTeamCompatibility(const HttpRequest& request,
                                     TextGenerationBackend& backend,
                                     const ChatRequest& chat,
                                     std::size_t max_tokens,
                                     const sampling::SamplingConfig& sampling,
                                     bool stream) {
  ChatRequest lead;
  if (auto error = PrepareLead(request, chat, &lead))
    return std::move(*error);
  auto stream_log = std::make_shared<HttpResponse::StreamLog>();
  const std::string model = backend.model_id();
  const std::string thinking = ThinkingWord(backend, chat);
  if (!stream) {
    Output output(model, {}, chat, thinking);
    LeadSink<Output> sink(output);
    TeamOutcome outcome;
    try {
      outcome =
          DriveTeamLoop(backend, request, lead, max_tokens, sampling, false,
                        output, sink, {}, "", nullptr, nullptr, stream_log);
    } catch (const TextGenerationError& exception) {
      return GenerationError(exception);
    } catch (const std::invalid_argument& exception) {
      return Error(400, "Bad Request", exception.what(), "invalid_prompt");
    } catch (const std::length_error& exception) {
      return Error(400, "Bad Request", exception.what(),
                   "context_length_exceeded");
    }
    if (outcome.cancelled) {
      auto error = CancelledError(Output::kTypedErrors);
      error.log_details = stream_log->details;
      return error;
    }
    std::ostringstream timing;
    timing << std::fixed << std::setprecision(3)
           << "ttft;dur=" << outcome.summed.ttft_ms
           << ", inter_token;dur=" << outcome.summed.mean_inter_token_ms
           << ", max_inter_token;dur=" << outcome.summed.max_inter_token_ms;
    return {.status = 200,
            .reason = "OK",
            .body = outcome.body.dump(),
            .headers = {{"Server-Timing", timing.str()}},
            .stream_log = std::move(stream_log)};
  }
  return {.status = 200,
          .reason = "OK",
          .body = {},
          .headers = {{"Content-Type", "text/event-stream"},
                      {"Cache-Control", "no-cache"},
                      {"X-Accel-Buffering", "no"}},
          .streaming_body =
              [request, &backend, lead, chat, max_tokens, sampling, model,
               thinking, stream_log](const HttpResponse::BodyWriter& writer) {
                Output output(model, writer, chat, thinking);
                LeadSink<Output> sink(output);
                std::atomic<bool> client_gone{false};
                TeamOutcome outcome;
                try {
                  outcome = DriveTeamLoop(backend, request, lead, max_tokens,
                                          sampling, true, output, sink, writer,
                                          ": ping\n\n", nullptr, &client_gone,
                                          stream_log);
                } catch (const std::exception&) {
                  if (!sink.began())
                    throw;
                  sink.Fail("generation failed");
                  return;
                }
                (void)outcome;
              },
          .stream_log = std::move(stream_log),
          .defer_stream_headers = !chat.return_progress};
}

/// Runs one Responses or Messages generation through the Chat reasoning,
/// UTF-8 and tool filters, buffered or as SSE events from Output.
template<typename Output>
HttpResponse CreateCompatibilityResponse(
    const HttpRequest& request, TextGenerationBackend& backend,
    const ChatRequest& chat, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling, bool stream) {
  ChatRequest chat_local = chat;  // LFM2: cleared below for pythonic tools
  if (backend.lfm2_pythonic_tools())
    chat_local.constrained_tools =
        false;  // LFM2: no grammar for the pythonic format; ParseGeneration's
                // lfm2 path parses the calls
  if (backend.unconstrained_native_tools())
    chat_local.constrained_tools =
        false;  // Ling3: no grammar; ParseGeneration's GLM-style branch parses
  if (backend.inkling_block_parse())
    chat_local.constrained_tools =
        false;  // Inkling 2: no grammar for the block stream; the inkling
                // path parses the calls after generation
                // the calls
  auto stream_log = std::make_shared<HttpResponse::StreamLog>();
  auto timing = std::make_shared<std::string>();
  // Set when the generation was cancelled, so a buffered reply can answer
  // with an error instead of a null body.
  auto cancelled = std::make_shared<bool>(false);
  const std::string model = backend.model_id();
  chat_local.reply_end = OneCallReplyEnd(
      backend, chat_local, backend.initial_output_state(chat_local));
  // Started eagerly so admission and the tool-format snapshot settle
  // before the first byte, exactly as before the team loop existed.
  // Log probabilities come with the pieces of a stream (RunTurn).
  auto generation =
      backend.start_chat(chat_local, max_tokens, sampling, request.is_cancelled,
                         stream || sampling.logprobs);
  const auto run = [&backend, chat_local, max_tokens, sampling, &request, model,
                    stream_log, timing, cancelled, generation,
                    thinking = ThinkingWord(backend, chat)](
                       const HttpResponse::BodyWriter& writer) {
    StreamBatch batch(writer, generation->reports_drained());
    HttpResponse::BodyWriter gather;
    if (writer)
      gather = [&](std::string_view message) { return batch.Write(message); };
    Output output(model, std::move(gather), chat_local, thinking);
    TurnEnd turn = RunTurn(backend, chat_local, max_tokens, sampling,
                           request.is_cancelled, static_cast<bool>(writer),
                           output, stream_log.get(), generation, &batch);
    if (turn.cancelled) {
      *cancelled = true;
      return json::Value();
    }
    if (turn.failed) {
      return json::Value();
    }
    if (!writer) {
      std::ostringstream value;
      value << std::fixed << std::setprecision(3)
            << "ttft;dur=" << turn.result.ttft_ms
            << ", inter_token;dur=" << turn.result.mean_inter_token_ms
            << ", max_inter_token;dur=" << turn.result.max_inter_token_ms;
      *timing = value.str();
    }
    auto body = output.Complete(turn.result);
    (void)batch.Flush();
    return body;
  };
  if (stream) {
    return {.status = 200,
            .reason = "OK",
            .body = {},
            .headers = {{"Content-Type", "text/event-stream"},
                        {"Cache-Control", "no-cache"},
                        {"X-Accel-Buffering", "no"}},
            .streaming_body =
                [run](const HttpResponse::BodyWriter& writer) {
                  (void)run(writer);
                },
            .stream_log = std::move(stream_log),
            .defer_stream_headers = !chat_local.return_progress};
  }
  auto response = run({});
  if (*cancelled) {
    auto error = CancelledError(Output::kTypedErrors);
    error.log_details = stream_log->details;
    return error;
  }
  return {.status = 200,
          .reason = "OK",
          .body = response.dump(),
          .headers = {{"Server-Timing", *timing}},
          .log_details = stream_log->details};
}

}  // namespace

HttpResponse CreateOpenAiResponse(const HttpRequest& request,
                                  TextGenerationBackend& backend,
                                  const ChatRequest& chat,
                                  std::size_t max_tokens,
                                  const sampling::SamplingConfig& sampling,
                                  bool stream) {
  auto reply = chat.team
                   ? HandleTeamCompatibility<ResponsesOutput>(
                         request, backend, chat, max_tokens, sampling, stream)
                   : CreateCompatibilityResponse<ResponsesOutput>(
                         request, backend, chat, max_tokens, sampling, stream);
  ReportReasoning(backend, chat, max_tokens, &reply);
  return reply;
}

HttpResponse CreateAnthropicMessage(const HttpRequest& request,
                                    TextGenerationBackend& backend,
                                    const ChatRequest& chat,
                                    std::size_t max_tokens,
                                    const sampling::SamplingConfig& sampling,
                                    bool stream) {
  auto reply = chat.team
                   ? HandleTeamCompatibility<AnthropicOutput>(
                         request, backend, chat, max_tokens, sampling, stream)
                   : CreateCompatibilityResponse<AnthropicOutput>(
                         request, backend, chat, max_tokens, sampling, stream);
  ReportReasoning(backend, chat, max_tokens, &reply);
  return reply;
}

std::vector<std::string_view> ChatAcceptedFields() {
  std::vector<std::string_view> fields{"model",
                                       "messages",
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
                                       "max_tokens",
                                       "max_completion_tokens",
                                       "stream",
                                       "stream_interval",
                                       "stream_options",
                                       "n",
                                       "stop",
                                       "tools",
                                       "tool_choice",
                                       "parallel_tool_calls",
                                       "tool_repeat_guard",
                                       "tool_cycle_guard",
                                       "response_format",
                                       "modalities",
                                       "cache_prompt",
                                       "return_progress",
                                       "logit_bias",
                                       "logprobs",
                                       "top_logprobs"};
  const auto& reasoning = ReasoningFieldNames();
  fields.insert(fields.end(), reasoning.begin(), reasoning.end());
  return fields;
}

HttpResponse HandleOpenAiChat(const HttpRequest& request,
                              TextGenerationBackend& backend) {
  ParsedChatRequest parsed;
  const auto defaults = backend.sampling_defaults();
  parsed.max_tokens = defaults.max_tokens;
  parsed.sampling = defaults.sampling;
  static const bool admit_trace = [] {
    const char* e = std::getenv("SUPERROC_SERVE_ADMIT_TRACE");
    return e != nullptr && e[0] == '1';
  }();
  const auto parse_start = admit_trace
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
  if (auto error = ParseRequest(request, backend, &parsed); error.has_value()) {
    return std::move(*error);
  }
  if (parsed.chat.team) {
    auto reply = HandleTeamChat(request, backend, parsed);
    ReportReasoning(backend, parsed.chat, parsed.max_tokens, &reply);
    return reply;
  }
  if (admit_trace) {
    std::fprintf(stderr, "admit_trace parse_ms=%.3f body_bytes=%zu\n",
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - parse_start)
                     .count(),
                 request.body.size());
  }
  if (backend.lfm2_pythonic_tools())
    parsed.chat.constrained_tools =
        false;  // LFM2: no grammar for the pythonic format; ParseGeneration's
                // lfm2 path parses the calls
  if (backend.unconstrained_native_tools())
    parsed.chat.constrained_tools =
        false;  // Ling3: no grammar; ParseGeneration's GLM-style branch parses
                // the calls
  if (backend.inkling_block_parse())
    parsed.chat.constrained_tools =
        false;  // Inkling 2: no grammar for the block stream; the inkling
                // path parses the calls after generation
  try {
    parsed.chat.output_budget = parsed.max_tokens;
    const auto initial_output_state = backend.initial_output_state(parsed.chat);
    parsed.chat.reply_end =
        OneCallReplyEnd(backend, parsed.chat, initial_output_state);
    auto generation =
        backend.start_chat(parsed.chat, parsed.max_tokens, parsed.sampling,
                           request.is_cancelled, parsed.stream);
    auto reply = parsed.stream
                     ? StreamingResponse(parsed, backend, std::move(generation),
                                         initial_output_state)
                     : NonStreamingResponse(parsed, backend, generation,
                                            initial_output_state);
    ReportReasoning(backend, parsed.chat, parsed.max_tokens, &reply);
    return reply;
  } catch (const TextGenerationError& exception) {
    return GenerationError(exception);
  } catch (const std::invalid_argument& exception) {
    return Error(400, "Bad Request", exception.what(), "invalid_prompt");
  } catch (const std::length_error& exception) {
    return Error(400, "Bad Request", exception.what(),
                 "context_length_exceeded");
  }
}

json::Value RunTaskChat(const HttpRequest& request,
                        TextGenerationBackend& backend,
                        const TaskTextFn& on_text) {
  return TaskReply([&]() -> std::optional<json::Value> {
    ParsedChatRequest parsed;
    const auto defaults = backend.sampling_defaults();
    parsed.max_tokens = defaults.max_tokens;
    parsed.sampling = defaults.sampling;
    if (const auto error = ParseRequest(request, backend, &parsed))
      return json::parse(error->body);
    parsed.chat.output_budget = parsed.max_tokens;
    TaskOutput output(backend.model_id(), on_text);
    const TurnEnd turn = RunTurn(backend, parsed.chat, parsed.max_tokens,
                                 parsed.sampling, request.is_cancelled,
                                 static_cast<bool>(on_text), output, nullptr);
    if (turn.failed)
      output.Rethrow();
    if (turn.cancelled)
      return std::nullopt;
    return output.Complete(turn.result);
  });
}

HttpResponse HandleApplyTemplate(const HttpRequest& request,
                                 TextGenerationBackend& backend) {
  ParsedChatRequest parsed;
  if (auto error = ParseRequest(request, backend, &parsed); error.has_value()) {
    return std::move(*error);
  }
  for (const auto& message : parsed.chat.messages) {
    if (!message.images.empty()) {
      return Error(400, "Bad Request",
                   "a request with images has no prompt text to show",
                   "unsupported_field");
    }
  }
  std::optional<std::string> prompt;
  try {
    prompt = backend.render_chat_prompt(parsed.chat);
  } catch (const std::invalid_argument& exception) {
    return Error(400, "Bad Request", exception.what(), "invalid_request");
  }
  if (!prompt) {
    return Error(501, "Not Implemented",
                 "this model's chat template is not available over HTTP",
                 "template_unavailable");
  }
  json::Value out = json::Value::object();
  out["prompt"] = *prompt;
  return {.status = 200, .reason = "OK", .body = out.dump()};
}

std::optional<HttpResponse> MakeTeamLead(const HttpRequest& request,
                                         ChatRequest* chat) {
  ChatRequest lead;
  if (auto error = PrepareLead(request, *chat, &lead))
    return error;
  *chat = std::move(lead);
  return std::nullopt;
}

}  // namespace superroc::server
