#include "src/models/inkling2/inkling2_chat.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>

#include "src/core/json.hpp"
#include "src/models/closed_thought_history.hpp"
#include "src/models/inkling2/vision/prompt.hpp"

namespace superroc::tokenization {
namespace {

// The official template's effort map and its own default ("high"), spelled
// exactly as jinja writes the floats: 0.0 collapses to "0".
constexpr std::string_view kDefaultEffort = "high";
constexpr std::array<std::pair<std::string_view, std::string_view>, 7>
    kEffortNames{{
        {"none", "0"},
        {"minimal", "0.1"},
        {"low", "0.2"},
        {"medium", "0.7"},
        {"high", "0.9"},
        {"xhigh", "0.99"},
        {"max", "0.99"},
    }};

constexpr std::string_view kSystemToken = "<|message_system|>";
constexpr std::string_view kUserToken = "<|message_user|>";
constexpr std::string_view kModelToken = "<|message_model|>";
constexpr std::string_view kToolToken = "<|message_tool|>";
constexpr std::string_view kEndMessage = "<|end_message|>";
constexpr std::string_view kContentText = "<|content_text|>";
constexpr std::string_view kContentThinking = "<|content_thinking|>";
constexpr std::string_view kContentXml = "<|content_xml|>";
constexpr std::string_view kContentInvoke = "<|content_invoke_tool_json|>";
constexpr std::string_view kModelEndSampling = "<|content_model_end_sampling|>";

void AppendContent(std::string& out, std::vector<ContentSpan>* spans,
                   std::string_view text) {
  const auto begin = out.size();
  out.append(text);
  if (spans != nullptr && !text.empty()) {
    spans->push_back({begin, out.size() - begin});
  }
}

// Compact spelling (",", ":"), which json::Value::dump() writes.
void AppendCompactJson(std::string& out, const json::Value& value) {
  out.append(value.dump());
}

// "Thinking effort level: N": a template name, else a number in [0.0, 0.99].
std::optional<std::string> ResolveEffort(const ChatTemplateOptions& options,
                                         std::string* error_msg) {
  const std::string& requested = options.reasoning_strength.empty()
                                     ? std::string(kDefaultEffort)
                                     : options.reasoning_strength;
  for (const auto& [name, spelled] : kEffortNames) {
    if (requested == name) {
      return std::string(spelled);
    }
  }
  const char* begin = requested.c_str();
  char* end = nullptr;
  const double number = std::strtod(begin, &end);
  if (end != begin + requested.size() || !std::isfinite(number) ||
      number < 0.0 || number > 0.99) {
    if (error_msg != nullptr) {
      *error_msg =
          "inkling2 reasoning effort must be a template name or a number in "
          "[0.0, 0.99], got '" +
          requested + "'";
    }
    return std::nullopt;
  }
  if (number == 0.0) {
    return std::string("0");
  }
  // Jinja spells a float the way Python's str() does, which is the shortest
  // round-trip form std::to_chars produces.
  char buffer[32];
  const auto [written, error] =
      std::to_chars(buffer, buffer + sizeof(buffer), number);
  if (error != std::errc{}) {
    if (error_msg != nullptr) {
      *error_msg = "inkling2 reasoning effort is not printable";
    }
    return std::nullopt;
  }
  return std::string(buffer, written);
}

void AppendEffort(std::string& out, const ChatTemplateOptions& options,
                  std::string* error_msg, bool* ok) {
  const auto effort = ResolveEffort(options, error_msg);
  if (!effort.has_value()) {
    *ok = false;
    return;
  }
  out.append(kSystemToken);
  out.append(kContentText);
  out.append("Thinking effort level: ");
  out.append(*effort);
  out.append(kEndMessage);
}

// <|message_system|>tool_declare<|content_xml|>[specs]<|end_message|>. Specs
// are the {"description","name","parameters","type"} objects the official
// template builds, with sorted keys and compact separators.
void AppendToolDeclare(std::string& out, std::span<const ChatTool> tools,
                       std::string* error_msg, bool* ok) {
  json::Value specs = json::Value::array();
  for (const ChatTool& tool : tools) {
    json::Value spec = json::Value::object();
    spec.append_member("description", json::Value(tool.description));
    spec.append_member("name", json::Value(tool.name));
    json::Value parameters = json::Value::object();
    if (!tool.parameters_json.empty()) {
      try {
        parameters = Inkling2SortedKeys(json::parse(tool.parameters_json));
      } catch (const std::exception&) {
        if (error_msg != nullptr) {
          *error_msg = "inkling2 tool '" + tool.name +
                       "' has parameters that are not valid JSON";
        }
        *ok = false;
        return;
      }
    }
    if (!parameters.is_object()) {
      if (error_msg != nullptr) {
        *error_msg = "inkling2 tool '" + tool.name +
                     "' has parameters that are not an object";
      }
      *ok = false;
      return;
    }
    spec.append_member("parameters", std::move(parameters));
    spec.append_member("type", json::Value("function"));
    specs.push_back(std::move(spec));
  }
  out.append(kSystemToken);
  out.append("tool_declare");
  out.append(kContentXml);
  AppendCompactJson(out, specs);
  out.append(kEndMessage);
}

// <|message_model|>name<|content_invoke_tool_json|>{"name":"n","args":{...}}
// <|end_message|>, arguments sorted by key, every value compact. The
// <|message_model|> is this function's: an assistant message with tool calls
// and neither text nor reasoning opens with no header at all, and the
// template's own header token is spelled here, once per call.
void AppendToolCall(std::string& out, std::vector<ContentSpan>* spans,
                    const ChatMessage::ToolCall& call) {
  out.append(kModelToken);
  AppendContent(out, spans, call.name);
  out.append(kContentInvoke);
  out.append(R"({"name":)");
  out.append(json::Value(call.name).dump());
  out.append(R"(,"args":)");
  json::Value args = json::Value::object();
  for (const auto& argument : call.arguments) {
    if (argument.is_string) {
      args.append_member(argument.name, json::Value(argument.value));
    } else {
      json::Value parsed = json::Value(argument.value);
      try {
        parsed = json::parse(argument.value);
      } catch (const std::exception&) {
        // The caller kept the raw bytes; keep them verbatim too.
      }
      args.append_member(argument.name, std::move(parsed));
    }
  }
  // The args object arrives with its braces from dump(); one more closes the
  // {"name":...,"args":...} wrapper.
  AppendCompactJson(out, Inkling2SortedKeys(args));
  out.append("}");
  out.append(kEndMessage);
}

std::string_view RoleToken(ChatRole role) {
  switch (role) {
    case ChatRole::kSystem:
    case ChatRole::kDeveloper:
      // The template has no developer role; it is a system message here.
      return kSystemToken;
    case ChatRole::kUser:
      return kUserToken;
    case ChatRole::kAssistant:
      return kModelToken;
    case ChatRole::kTool:
      return kToolToken;
  }
  return "";
}

// A tool message names its call after `name`, else the assistant tool call
// whose id it carries, exactly as the official template resolves it.
std::string ToolMessageHeader(const ChatMessage& message,
                              std::span<const ChatMessage> messages) {
  std::string header(kToolToken);
  if (!message.name.empty()) {
    header += message.name;
    return header;
  }
  if (message.tool_call_id.empty()) {
    return header;
  }
  for (const ChatMessage& previous : messages) {
    if (previous.role != ChatRole::kAssistant) {
      continue;
    }
    for (const auto& call : previous.tool_calls) {
      if (call.id == message.tool_call_id) {
        header += call.name;
        return header;
      }
    }
  }
  return header;
}

// Incremental admission, the Qwen path's method (qwen/vision/prompt.cpp):
// the last four text-only renders keep their bytes, token ids and content
// spans; a render whose bytes extend a kept one reuses the kept ids and
// encodes only the bytes after the cut. Inkling's template opens no
// assistant turn itself (no generation header), so the cut is the kept
// render's end and the new bytes must open the next turn with a role token:
// the tokenizer splits a special token off before anything else, so the ids
// before the cut do not depend on the bytes after it. Content is encoded
// through the same EncodeRendered as the Qwen path (a span overlapping a
// marker spelling is plain text), so the prefix spans must match too. Any
// check failing takes the full path.
struct InkIncAdmitEntry {
  std::string rendered;
  std::vector<TokenId> tokens;
  std::string options_sig;
  std::vector<ContentSpan> spans;
  const QwenTokenizer* tokenizer = nullptr;
};

enum class IncAdmitMode : std::uint8_t { Off, Fast, Verify };

IncAdmitMode IncAdmitModeNow() {
  static const IncAdmitMode mode = [] {
    const char* e = std::getenv("SUPERROC_SERVE_INCREMENTAL_ADMIT");
    if (e == nullptr || e[0] == '\0' || e[0] == '0')
      return IncAdmitMode::Off;
    if (std::string_view(e) == "verify")
      return IncAdmitMode::Verify;
    return IncAdmitMode::Fast;
  }();
  return mode;
}

std::mutex& IncAdmitMutex() {
  static std::mutex mutex;
  return mutex;
}

std::deque<std::shared_ptr<const InkIncAdmitEntry>>& IncAdmitLru() {
  static std::deque<std::shared_ptr<const InkIncAdmitEntry>> lru;
  return lru;
}

std::atomic<std::uint64_t>& IncAdmitMismatchAtomic() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}

std::atomic<std::uint64_t>& IncAdmitHitAtomic() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}

// The render reads reasoning_strength only; the other options are in the
// signature so a change in any of them still takes the full path.
std::string IncAdmitOptionsSig(const ChatTemplateOptions& options) {
  std::string sig;
  sig.push_back(options.add_generation_prompt ? '1' : '0');
  sig.push_back(options.enable_thinking ? '1' : '0');
  sig += std::to_string(static_cast<int>(options.reasoning_effort));
  sig.push_back('|');
  sig += options.reasoning_strength;
  sig.push_back('|');
  sig.push_back(options.preserve_thinking ? '1' : '0');
  sig.push_back(options.add_vision_id ? '1' : '0');
  sig.push_back(options.require_tool_call ? '1' : '0');
  sig.push_back('|');
  sig += std::to_string(options.max_output_bytes);
  return sig;
}

bool IncAdmitPrefixSpansEqual(const std::vector<ContentSpan>& fresh,
                              const std::vector<ContentSpan>& cached,
                              std::size_t cut) {
  std::size_t fresh_count = 0;
  while (fresh_count < fresh.size() && fresh[fresh_count].offset < cut)
    ++fresh_count;
  std::size_t cached_count = 0;
  while (cached_count < cached.size() && cached[cached_count].offset < cut)
    ++cached_count;
  if (fresh_count != cached_count)
    return false;
  for (std::size_t i = 0; i < fresh_count; ++i) {
    if (fresh[i].offset != cached[i].offset || fresh[i].size != cached[i].size)
      return false;
  }
  return true;
}

// The bytes after the cut open a turn: a role token, which ToolMessageHeader
// and AppendToolCall spell themselves. Every message's bytes start with one.
// The token must be one this tokenizer splits off (a special token), else the
// text before it would be merged with the bytes after the cut.
bool IncAdmitOpensTurn(const QwenTokenizer& tokenizer, std::string_view bytes) {
  for (const std::string_view marker :
       {kSystemToken, kUserToken, kModelToken, kToolToken}) {
    if (bytes.size() < marker.size() ||
        std::memcmp(bytes.data(), marker.data(), marker.size()) != 0)
      continue;
    return tokenizer.FindSpecialToken(marker).has_value();
  }
  return false;
}

bool AdmitTrace() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_SERVE_ADMIT_TRACE");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

}  // namespace

json::Value Inkling2SortedKeys(const json::Value& value) {
  if (value.is_object()) {
    json::Value out = json::Value::object();
    std::vector<json::Value::Member> members = value.members();
    std::sort(members.begin(), members.end(),
              [](const json::Value::Member& a, const json::Value::Member& b) {
                return a.first < b.first;
              });
    for (auto& member : members) {
      out.append_member(member.first, Inkling2SortedKeys(member.second));
    }
    return out;
  }
  if (value.is_array()) {
    json::Value out = json::Value::array();
    for (const json::Value& item : value.items()) {
      out.push_back(Inkling2SortedKeys(item));
    }
    return out;
  }
  return value;
}

void Inkling2ApplyReasoning(const ReasoningOptions& reasoning,
                            ChatTemplateOptions* options) {
  if (options == nullptr) {
    return;
  }
  // A budget of nothing is thinking off as well.
  if ((reasoning.enabled.has_value() && !*reasoning.enabled) ||
      reasoning.budget_tokens == std::size_t{0}) {
    options->reasoning_strength = "none";
    return;
  }
  if (reasoning.reasoning_strength.has_value()) {
    return;
  }
  if (reasoning.effort.has_value()) {
    switch (*reasoning.effort) {
      case ReasoningEffort::kMinimal:
        options->reasoning_strength = "minimal";
        break;
      case ReasoningEffort::kLow:
        options->reasoning_strength = "low";
        break;
      case ReasoningEffort::kMedium:
        options->reasoning_strength = "medium";
        break;
      case ReasoningEffort::kHigh:
        options->reasoning_strength = "high";
        break;
      case ReasoningEffort::kXHigh:
        options->reasoning_strength = "xhigh";
        break;
      case ReasoningEffort::kMax:
        options->reasoning_strength = "max";
        break;
    }
    return;
  }
  options->reasoning_strength.clear();
}

std::vector<std::string> Inkling2ReasoningEffortLevels() {
  return {"minimal", "low", "medium", "high", "xhigh"};
}

bool Inkling2ThinkingOff(const ChatTemplateOptions& options) {
  const auto effort = ResolveEffort(options, nullptr);
  return effort.has_value() && *effort == "0";
}

std::optional<std::string> Inkling2Render(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const ChatTemplateOptions& options, std::string* error_msg,
    std::vector<ContentSpan>* content_spans) {
  if (content_spans != nullptr) {
    content_spans->clear();
  }
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      // Template, then the media split. Markers stay in the string; the
      // token ids and the slot positions come from Inkling2RenderAndTokenize.
      return models::inkling2::vision::Format(messages, tools, options,
                                              error_msg);
    }
  }

  std::string out;
  out.reserve(1024);
  bool ok = true;
  if (!tools.empty()) {
    AppendToolDeclare(out, tools, error_msg, &ok);
    if (!ok) {
      return std::nullopt;
    }
  }

  bool effort_emitted = false;
  for (const ChatMessage& message : messages) {
    if (!effort_emitted && message.role != ChatRole::kSystem &&
        message.role != ChatRole::kDeveloper) {
      AppendEffort(out, options, error_msg, &ok);
      if (!ok) {
        return std::nullopt;
      }
      effort_emitted = true;
    }
    // Without tools a reply in a required format began with its text.
    if (message.role == ChatRole::kAssistant && message.thought.empty() &&
        (!tools.empty() || options.json_schema_json.empty()) &&
        Inkling2ThinkingOff(options) &&
        superroc::models::KeepsClosedThought()) {
      out.append(tools.empty() ? kInkling2EmptyThought
                               : kInkling2ClosedThought);
    }

    // ToolMessageHeader spells the token itself: a tool message names the
    // call it answers right after it.
    std::string header(message.role == ChatRole::kTool
                           ? ToolMessageHeader(message, messages)
                           : std::string(RoleToken(message.role)));
    if (message.role == ChatRole::kAssistant && !message.name.empty()) {
      header += message.name;
    }
    // The template writes the header only through the thinking and text
    // channels. An assistant message that carries tool calls and neither text
    // nor reasoning opens with no header at all -- its <|message_model|> is
    // the one each tool call spells.
    bool header_emitted = false;
    const auto emit_header = [&]() {
      if (!header_emitted) {
        out.append(header);
        header_emitted = true;
      }
    };

    // The official template's channel order inside a message: reasoning,
    // then text, then tool calls.
    if (message.role == ChatRole::kAssistant && !message.thought.empty()) {
      emit_header();
      out.append(kContentThinking);
      AppendContent(out, content_spans, message.thought);
      out.append(kEndMessage);
    }
    const bool assistant_hidden =
        message.role == ChatRole::kAssistant &&
        (!message.tool_calls.empty() || !message.thought.empty());
    if (!message.content.empty() || !assistant_hidden) {
      emit_header();
      out.append(kContentText);
      AppendContent(out, content_spans, TextWithInstructions(message));
      out.append(kEndMessage);
    }
    if (message.role == ChatRole::kAssistant) {
      for (const auto& call : message.tool_calls) {
        if (!message.name.empty() && message.name != call.name) {
          if (error_msg != nullptr) {
            *error_msg = "inkling2 assistant name '" + message.name +
                         "' does not match its tool call '" + call.name + "'";
          }
          return std::nullopt;
        }
        AppendToolCall(out, content_spans, call);
      }
      out.append(kModelEndSampling);
    }
  }

  if (!effort_emitted) {
    AppendEffort(out, options, error_msg, &ok);
    if (!ok) {
      return std::nullopt;
    }
  }
  if (!tools.empty() && Inkling2ThinkingOff(options)) {
    out.append(kInkling2ClosedThought);
  }
  return out;
}

namespace {

/// How many of a prompt's tokens stand before the closed thought. A message
/// cannot hold its framing tokens, so an equal tail is that thought.
std::size_t StableTokens(const QwenTokenizer& tokenizer,
                         std::span<const TokenId> tokens) {
  TokenizerOptions encode;
  encode.add_bos = false;
  encode.add_eos = false;
  encode.parse_special_tokens = true;
  const auto closed = tokenizer.Encode(kInkling2ClosedThought, encode);
  if (closed.empty() || closed.size() > tokens.size() ||
      !std::equal(closed.begin(), closed.end(),
                  tokens.end() - static_cast<std::ptrdiff_t>(closed.size()))) {
    return tokens.size();
  }
  return tokens.size() - closed.size();
}

}  // namespace

std::optional<std::vector<TokenId>> Inkling2RenderAndTokenize(
    const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
    std::span<const ChatTool> tools, const ChatTemplateOptions& options,
    std::string* error_msg,
    std::vector<models::inkling2::vision::Placement>* image_slots) {
  if (image_slots != nullptr) {
    image_slots->clear();
  }
  bool has_image = false;
  for (const ChatMessage& message : messages) {
    if (!message.images.empty()) {
      has_image = true;
      break;
    }
  }
  if (has_image) {
    const auto placed = models::inkling2::vision::Place(
        tokenizer, messages, tools, options, models::inkling2::vision::Config{},
        error_msg);
    if (!placed.has_value()) {
      return std::nullopt;
    }
    if (image_slots != nullptr) {
      *image_slots = placed->images;
    }
    return placed->tokens;
  }
  std::vector<ContentSpan> spans;
  const bool trace = AdmitTrace();
  const auto render_start = trace ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
  const auto rendered =
      Inkling2Render(messages, tools, options, error_msg, &spans);
  if (!rendered.has_value()) {
    return std::nullopt;
  }
  const auto encode_start = trace ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
  TokenizerOptions encode;
  encode.add_bos = false;
  encode.add_eos = false;
  encode.parse_special_tokens = true;
  const IncAdmitMode inc_mode = IncAdmitModeNow();
  std::string inc_sig;
  if (inc_mode != IncAdmitMode::Off) {
    inc_sig = IncAdmitOptionsSig(options);
  }
  std::optional<std::vector<TokenId>> inc_tokens;
  std::size_t inc_cut = 0;
  if (inc_mode != IncAdmitMode::Off) {
    std::shared_ptr<const InkIncAdmitEntry> hit;
    {
      const std::lock_guard lock(IncAdmitMutex());
      for (const auto& e : IncAdmitLru()) {
        if (e->tokenizer != &tokenizer || e->options_sig != inc_sig)
          continue;
        const std::size_t cut = e->rendered.size();
        if (rendered->size() < cut)
          continue;
        if (std::memcmp(rendered->data(), e->rendered.data(), cut) != 0)
          continue;
        hit = e;
        break;
      }
    }
    if (hit) {
      const std::size_t cut = hit->rendered.size();
      do {
        // New bytes must open a turn; an exact repeat has none, and its
        // tail is empty: the kept ids are the whole prompt.
        if (rendered->size() > cut &&
            !IncAdmitOpensTurn(tokenizer,
                               std::string_view(*rendered).substr(cut)))
          break;
        if (!IncAdmitPrefixSpansEqual(spans, hit->spans, cut))
          break;
        bool straddle = false;
        for (const auto& span : spans) {
          if (span.offset < cut && span.offset + span.size > cut) {
            straddle = true;
            break;
          }
        }
        if (straddle)
          break;
        auto tail = QwenChatTemplate::EncodeRendered(
            tokenizer, *rendered, cut, rendered->size(), spans, encode);
        std::vector<TokenId> combined;
        combined.reserve(hit->tokens.size() + tail.size());
        combined.insert(combined.end(), hit->tokens.begin(), hit->tokens.end());
        combined.insert(combined.end(), tail.begin(), tail.end());
        inc_tokens = std::move(combined);
        inc_cut = cut;
      } while (false);
    }
  }
  bool inc_fast_used = false;
  if (inc_mode == IncAdmitMode::Fast && inc_tokens.has_value()) {
    IncAdmitHitAtomic().fetch_add(1, std::memory_order_relaxed);
    inc_fast_used = true;
  }
  std::vector<TokenId> ids;
  if (inc_fast_used) {
    ids = std::move(*inc_tokens);
  } else {
    ids = QwenChatTemplate::EncodeRendered(tokenizer, *rendered, 0,
                                           rendered->size(), spans, encode);
    if (inc_mode == IncAdmitMode::Verify && inc_tokens.has_value()) {
      IncAdmitHitAtomic().fetch_add(1, std::memory_order_relaxed);
      const auto& fast = *inc_tokens;
      if (fast != ids) {
        std::size_t first_diff = 0;
        const std::size_t common = std::min(fast.size(), ids.size());
        while (first_diff < common && fast[first_diff] == ids[first_diff])
          ++first_diff;
        if (fast.size() != ids.size() && first_diff == common)
          first_diff = common;
        IncAdmitMismatchAtomic().fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "inc_admit MISMATCH tokens=%zu first_diff=%zu\n",
                     ids.size(), first_diff);
        std::fflush(stderr);
      }
    }
  }
  if (trace) {
    const auto encode_end = std::chrono::steady_clock::now();
    std::fprintf(
        stderr,
        "admit_trace render_ms=%.3f tokenize_ms=%.3f chars=%zu ids=%zu "
        "mode=%d reuse=%d cut=%zu\n",
        std::chrono::duration<double, std::milli>(encode_start - render_start)
            .count(),
        std::chrono::duration<double, std::milli>(encode_end - encode_start)
            .count(),
        rendered->size(), ids.size(), static_cast<int>(inc_mode),
        inc_tokens.has_value() ? 1 : 0, inc_cut);
    std::fflush(stderr);
  }
  if (inc_mode != IncAdmitMode::Off) {
    // Without the closed thought: the next turn writes the reply there.
    const std::size_t kept = StableTokens(tokenizer, ids);
    auto entry = std::make_shared<InkIncAdmitEntry>();
    entry->rendered = rendered->substr(
        0, rendered->size() -
               (kept < ids.size() ? kInkling2ClosedThought.size() : 0));
    entry->tokens.assign(ids.begin(),
                         ids.begin() + static_cast<std::ptrdiff_t>(kept));
    entry->options_sig = inc_sig;
    entry->spans = spans;
    entry->tokenizer = &tokenizer;
    const std::lock_guard lock(IncAdmitMutex());
    auto& lru = IncAdmitLru();
    lru.push_front(std::move(entry));
    while (lru.size() > 4)
      lru.pop_back();
  }
  return ids;
}

std::optional<std::size_t> Inkling2StableFrontier(
    const QwenTokenizer& tokenizer, std::span<const TokenId> tokens) {
  // The empty user turn that opens `<|message_user|>`: Encode splits that
  // token off first, so the ids before it are the ids of the shorter render.
  if (!tokenizer.FindSpecialToken(kUserToken).has_value()) {
    return std::nullopt;
  }
  return StableTokens(tokenizer, tokens);
}

std::uint64_t Inkling2IncAdmitHitCount() {
  return IncAdmitHitAtomic().load(std::memory_order_relaxed);
}

std::uint64_t Inkling2IncAdmitMismatchCount() {
  return IncAdmitMismatchAtomic().load(std::memory_order_relaxed);
}

void Inkling2IncAdmitResetForTest() {
  IncAdmitHitAtomic().store(0, std::memory_order_relaxed);
  IncAdmitMismatchAtomic().store(0, std::memory_order_relaxed);
  const std::lock_guard lock(IncAdmitMutex());
  IncAdmitLru().clear();
}

}  // namespace superroc::tokenization
