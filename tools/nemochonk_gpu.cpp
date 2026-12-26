// nemochonk_gpu.cpp — the device-resident front end: the same flags, the same
// tokenization and the same greedy loop as tools/nemochonk_ref.cpp, run
// through superroc::models::nemochonk::Model and its session instead of the
// float32 CPU reference. Both tools print the same lines, so their logs can be
// compared position by position.
//
// The trunk runs in one batched prefill pass (any prompt width) and one token
// per decode step. With --mtp the tool also primes the trailing prediction
// block once per prompt position after the first, exactly as the reference's
// prefill does, and then drafts one token per position before the trunk step.
// With --mtp-depth D the same priming feeds speculative decoding: each round
// drafts D tokens with the block's chain, verifies the last accepted token
// plus the drafts in one trunk pass, greedy-accepts the longest matching
// prefix and appends the bonus token, printing the accepted drafts per
// verify pass.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <iterator>
#include <sstream>
#include <system_error>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/reasoning.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/nemochonk/engine.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ContentSpan;
using superroc::tokenization::QwenChatTemplate;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;

void PrintUsage() {
  std::cout
      << "usage: nemochonk_gpu -m MODEL [--prompt TEXT | --prompt-file FILE]\n"
         "                     [--chat 0|1] [-n N] [--top5] [--mtp]\n"
         "                     [--mtp-depth D]\n"
         "                     [--prefill-chunk N] [--stage-times]\n"
         "                     [--ppl FILE | --ppl-text FILE]\n"
         "                     [--dump-layer L --dump-dir D]\n"
         "\n"
         "  -m MODEL          GGUF artifact to load and upload once\n"
         "  --prompt TEXT     prompt text\n"
         "  --prompt-file F   prompt text read from F\n"
         "  --prompt-tokens N keep only the first N prompt tokens, so a run\n"
         "                    starts from an exact context length\n"
         "  --prefill-chunk N forward the prompt in chunks of at most N\n"
         "                    tokens instead of one pass (0 = one pass)\n"
         "  --stage-times     time each part of every prefill chunk with\n"
         "                    hipEvent pairs and print one stage line per\n"
         "                    chunk\n"
         "  --chat 1          render the prompt through the engine's chat\n"
         "                    template (thinking off); 0 (default) encodes\n"
         "                    the text directly with the model's BOS rule\n"
         "  -n N              greedy tokens to generate (default 0)\n"
         "  --top5            print the five best candidates per position\n"
         "  --mtp             draft one token per position with the trailing\n"
         "                    prediction block and report how often it "
         "matches\n"
         "  --mtp-depth D     speculative decoding with the trailing "
         "prediction\n"
         "                    block: D drafted tokens per verify pass (0 =\n"
         "                    plain decode, at most 7)\n"
         "  --dump-layer L    record block L on every forward (0..40, where "
         "40\n"
         "                    is the trailing prediction block)\n"
         "  --dump-dir D      directory for layer_<L>_{a,sc,y,streams}.bin\n"
         "  --ppl FILE        teacher-forced in-turn perplexity of a\n"
         "                    \"### user\"/\"### assistant\" transcript,\n"
         "                    scoring assistant tokens only with the same\n"
         "                    arithmetic as the reference's --ppl; may be\n"
         "                    given several times\n"
         "  --ppl-text FILE   plain text scored in --ppl-windows windows of\n"
         "                    --ppl-window tokens, each token against the\n"
         "                    position before it\n"
         "  --ppl-window N    tokens per plain-text window (default 2048)\n"
         "  --ppl-windows N   number of plain-text windows (default 2)\n";
}

const char* TakeValue(int argc, char** argv, int* index, std::string* error) {
  if (*index + 1 >= argc) {
    *error = std::string("missing value for ") + argv[*index];
    return nullptr;
  }
  ++(*index);
  return argv[*index];
}

bool ParseU32(std::string_view text, std::uint32_t* out) {
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), *out);
  return result.ec == std::errc() && result.ptr == text.data() + text.size();
}

std::string JsonEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 2);
  for (const char ch : text) {
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          const auto byte = static_cast<unsigned char>(ch);
          out += "\\u00";
          out += kHex[byte >> 4];
          out += kHex[byte & 0x0f];
        } else {
          out += ch;
        }
    }
  }
  return out;
}

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                       start)
      .count();
}

bool Argmax(std::span<const float> logits, std::uint32_t* id,
            std::string* error) {
  if (logits.empty()) {
    *error = "empty logits";
    return false;
  }
  std::uint32_t best = 0;
  float best_value = logits[0];
  if (!std::isfinite(best_value)) {
    *error = "non-finite logit";
    return false;
  }
  for (std::size_t i = 1; i < logits.size(); ++i) {
    const float value = logits[i];
    if (!std::isfinite(value)) {
      *error = "non-finite logit";
      return false;
    }
    if (value > best_value) {
      best_value = value;
      best = static_cast<std::uint32_t>(i);
    }
  }
  *id = best;
  return true;
}

void PrintTop5(const QwenTokenizer& tokenizer, std::span<const float> logits,
               std::uint32_t position) {
  std::vector<std::uint32_t> ids(logits.size());
  std::iota(ids.begin(), ids.end(), 0U);
  const std::size_t count = std::min<std::size_t>(5, ids.size());
  std::partial_sort(ids.begin(),
                    ids.begin() + static_cast<std::ptrdiff_t>(count), ids.end(),
                    [logits](std::uint32_t lhs, std::uint32_t rhs) {
                      if (logits[lhs] != logits[rhs]) {
                        return logits[lhs] > logits[rhs];
                      }
                      return lhs < rhs;
                    });
  std::cout << "top5 " << position << ":";
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t id = ids[i];
    const std::string_view piece = tokenizer.DecodeToken(id);
    std::cout << " " << id << " " << logits[id] << " \"" << JsonEscape(piece)
              << "\"";
    if (i + 1 < count) {
      std::cout << " |";
    }
  }
  std::cout << '\n';
}

// Renders a conversation and tokenizes it exactly as the reference tool does:
// thinking off, the same chat options, the same generation prompt.
bool RenderConversation(const QwenTokenizer& tokenizer,
                        std::span<const ChatMessage> messages,
                        bool add_generation_prompt, std::string* rendered,
                        std::vector<ContentSpan>* spans, std::string* error) {
  superroc::ReasoningOptions reasoning;
  reasoning.enabled = false;
  auto options = superroc::tokenization::ResolveQwenChatOptions(reasoning, false);
  options.add_generation_prompt = add_generation_prompt;
  auto text = QwenChatTemplate::Render(messages, {}, options, error, nullptr,
                                       nullptr, spans);
  if (!text.has_value()) {
    return false;
  }
  *rendered = std::move(*text);
  return true;
}

std::vector<TokenId> EncodeRendered(const QwenTokenizer& tokenizer,
                                    const std::string& rendered,
                                    std::span<const ContentSpan> spans) {
  return QwenChatTemplate::EncodeRendered(tokenizer, rendered, 0,
                                          rendered.size(), spans, {});
}

// The teacher-forced negative log-likelihood of `target` under `logits`, with
// the same arithmetic tools/nemochonk_ref.cpp scores with.
double TokenNll(std::span<const float> logits, TokenId target,
                std::string* error) {
  if (target >= logits.size()) {
    *error = "target token " + std::to_string(target) +
             " is outside the vocabulary";
    return 0.0;
  }
  double max_logit = -1.0e300;
  for (const float value : logits) {
    if (!std::isfinite(value)) {
      *error = "non-finite logit";
      return 0.0;
    }
    max_logit = std::max(max_logit, static_cast<double>(value));
  }
  double sum_exp = 0.0;
  for (const float value : logits) {
    sum_exp += std::exp(static_cast<double>(value) - max_logit);
  }
  return (max_logit + std::log(sum_exp)) -
         static_cast<double>(logits[target]);
}

std::string Trim(std::string_view text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end && (text[begin] == '\n' || text[begin] == '\r' ||
                         text[begin] == ' ' || text[begin] == '\t')) {
    ++begin;
  }
  while (end > begin && (text[end - 1] == '\n' || text[end - 1] == '\r' ||
                         text[end - 1] == ' ' || text[end - 1] == '\t')) {
    --end;
  }
  return std::string(text.substr(begin, end - begin));
}

struct TranscriptTurn {
  ChatRole role{ChatRole::kUser};
  std::string text;
  /// Reasoning of an assistant turn: a "### think" block immediately before
  /// the "### assistant" block, written by the native template as
  /// [THINK]..[/THINK] before the answer and scored with the turn.
  std::string thought;
};

// Reads the transcript format tools/nemochonk_ref.cpp reads: alternating
// "### user" and "### assistant" blocks, with an optional "### think" block
// directly before an assistant block.
bool ParseTranscript(const std::string& body,
                     std::vector<TranscriptTurn>* turns, std::string* error) {
  std::istringstream stream(body);
  std::string line;
  std::string role;
  std::string content;
  std::string pending_thought;
  bool any = false;
  const auto flush = [&]() {
    if (role.empty()) {
      return;
    }
    std::string text = Trim(content);
    if (text.empty()) {
      *error = "empty \"" + role + "\" block";
      return;
    }
    if (role == "think") {
      if (!pending_thought.empty()) {
        *error = "\"### think\" must directly precede \"### assistant\"";
        return;
      }
      pending_thought = std::move(text);
      return;
    }
    if (role == "user" && !pending_thought.empty()) {
      *error = "\"### think\" must directly precede \"### assistant\"";
      return;
    }
    TranscriptTurn turn;
    turn.role = role == "assistant" ? ChatRole::kAssistant : ChatRole::kUser;
    turn.text = std::move(text);
    if (turn.role == ChatRole::kAssistant) {
      turn.thought = std::move(pending_thought);
      pending_thought.clear();
    }
    turns->push_back(std::move(turn));
    any = true;
  };
  while (std::getline(stream, line)) {
    if (line == "### user" || line == "### assistant" || line == "### think") {
      flush();
      if (!error->empty()) {
        return false;
      }
      role = line.substr(4);
      content.clear();
      continue;
    }
    if (role.empty()) {
      if (!Trim(line).empty()) {
        *error = "text before the first \"### user\" marker";
        return false;
      }
      continue;
    }
    if (!content.empty()) {
      content += '\n';
    }
    content += line;
  }
  flush();
  if (!error->empty()) {
    return false;
  }
  if (!pending_thought.empty()) {
    *error = "\"### think\" must directly precede \"### assistant\"";
    return false;
  }
  if (!any) {
    *error = "no turns found";
    return false;
  }
  for (std::size_t i = 0; i < turns->size(); ++i) {
    const ChatRole expected =
        i % 2 == 0 ? ChatRole::kUser : ChatRole::kAssistant;
    if ((*turns)[i].role != expected) {
      *error = "turns must alternate user/assistant, starting with user";
      return false;
    }
  }
  return true;
}

/// One scored span: `context` is forwarded first (one prefill), then every
/// token of `reply` is scored against the logits of the position before it.
struct PplSpan {
  std::string prefix;  ///< "ppl_turn" or "ppl_window"
  std::size_t index{0};
  std::vector<TokenId> context;
  std::vector<TokenId> reply;
};

// Renders every assistant turn the way tools/nemochonk_ref.cpp's --ppl does:
// the pinned NemoChonk template with the default high effort, the context
// ending at the user turn's [/INST], and the reply slice where the finished
// turn extends the context tokens.
bool BuildTranscriptPlan(const std::string& path,
                         const QwenTokenizer& tokenizer,
                         std::vector<PplSpan>* plan, std::string* error) {
  std::ifstream file(path);
  if (!file) {
    *error = "cannot open " + path;
    return false;
  }
  const std::string body((std::istreambuf_iterator<char>(file)),
                         std::istreambuf_iterator<char>());
  std::vector<TranscriptTurn> turns;
  std::string parse_error;
  if (!ParseTranscript(body, &turns, &parse_error)) {
    *error = "transcript " + path + ": " + parse_error;
    return false;
  }
  superroc::tokenization::NemoChonkChatOptions options;
  options.chat.add_generation_prompt = true;
  options.chat.reasoning_effort =
      superroc::tokenization::QwenReasoningEffort::kHigh;
  std::vector<ChatMessage> history;
  std::size_t scored = 0;
  for (const TranscriptTurn& turn : turns) {
    if (turn.role != ChatRole::kAssistant) {
      history.emplace_back(turn.role, turn.text);
      continue;
    }
    auto context = superroc::tokenization::NemoChonkRenderAndTokenize(
        tokenizer, history, {}, options, error);
    if (!context.has_value()) {
      return false;
    }
    PplSpan span;
    span.context = std::move(*context);
    std::vector<ChatMessage> full = history;
    ChatMessage answer(ChatRole::kAssistant, turn.text);
    answer.thought = turn.thought;
    full.push_back(std::move(answer));
    auto full_tokens = superroc::tokenization::NemoChonkRenderAndTokenize(
        tokenizer, full, {}, options, error);
    if (!full_tokens.has_value()) {
      return false;
    }
    if (span.context.empty() ||
        full_tokens->size() <= span.context.size() ||
        !std::equal(span.context.begin(), span.context.end(),
                    full_tokens->begin())) {
      *error = "an assistant turn does not continue its context tokens";
      return false;
    }
    span.reply.assign(
        full_tokens->begin() + static_cast<std::ptrdiff_t>(span.context.size()),
        full_tokens->end());
    ++scored;
    span.prefix = "ppl_turn";
    span.index = scored;
    plan->push_back(std::move(span));
    ChatMessage assistant(ChatRole::kAssistant, turn.text);
    assistant.thought = turn.thought;
    history.push_back(std::move(assistant));
  }
  if (plan->empty()) {
    *error = "transcript scored no assistant tokens";
    return false;
  }
  return true;
}

// Plain text scored in consecutive windows: in each window the first token is
// the context and the rest are scored, the same rule applied to every window.
bool BuildTextPlan(const std::string& path, const QwenTokenizer& tokenizer,
                   std::uint32_t window, std::uint32_t windows,
                   std::vector<PplSpan>* plan, std::string* error) {
  if (window < 2 || windows == 0) {
    *error = "a window must hold at least two tokens";
    return false;
  }
  std::ifstream file(path);
  if (!file) {
    *error = "cannot open " + path;
    return false;
  }
  const std::string body((std::istreambuf_iterator<char>(file)),
                         std::istreambuf_iterator<char>());
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = tokenizer.RawPromptBos().has_value();
  std::vector<TokenId> tokens = tokenizer.Encode(body, options);
  const std::size_t needed = static_cast<std::size_t>(window) * windows;
  if (tokens.size() < needed) {
    *error = path + " tokenized to " + std::to_string(tokens.size()) +
             " tokens, fewer than the " + std::to_string(needed) + " needed";
    return false;
  }
  tokens.resize(needed);
  for (std::uint32_t w = 0; w < windows; ++w) {
    const std::size_t at = static_cast<std::size_t>(w) * window;
    PplSpan span;
    span.prefix = "ppl_window";
    span.index = static_cast<std::size_t>(w) + 1;
    span.context.assign(tokens.begin() + static_cast<std::ptrdiff_t>(at),
                        tokens.begin() + static_cast<std::ptrdiff_t>(at + 1));
    span.reply.assign(tokens.begin() + static_cast<std::ptrdiff_t>(at + 1),
                      tokens.begin() + static_cast<std::ptrdiff_t>(at + window));
    plan->push_back(std::move(span));
  }
  return true;
}

bool RunPplSpans(superroc::models::nemochonk::Session& session,
                 const std::vector<PplSpan>& plan) {
  double total_nll = 0.0;
  std::size_t total_tokens = 0;
  std::string error;
  for (const PplSpan& span : plan) {
    session.Reset();
    superroc::models::nemochonk::ForwardOutput out;
    error.clear();
    if (!session.Forward(span.context, &out, false, &error)) {
      std::cerr << span.prefix << " " << span.index << ": " << error << '\n';
      return false;
    }
    if (out.logits.empty()) {
      std::cerr << span.prefix << " " << span.index
                << ": the context returned no logits\n";
      return false;
    }
    double span_nll = 0.0;
    for (std::size_t j = 0; j < span.reply.size(); ++j) {
      error.clear();
      const double nll = TokenNll(out.logits, span.reply[j], &error);
      if (!error.empty()) {
        std::cerr << span.prefix << " " << span.index << ": " << error << '\n';
        return false;
      }
      span_nll += nll;
      if (j + 1 < span.reply.size()) {
        const std::uint32_t one[1] = {span.reply[j]};
        error.clear();
        if (!session.Forward({one, 1}, &out, false, &error)) {
          std::cerr << span.prefix << " " << span.index << " step " << j
                    << ": " << error << '\n';
          return false;
        }
        if (out.logits.empty()) {
          std::cerr << span.prefix << " " << span.index << " step " << j
                    << ": no logits\n";
          return false;
        }
      }
    }
    total_nll += span_nll;
    total_tokens += span.reply.size();
    std::cout << span.prefix << " " << span.index << ": tokens "
              << span.reply.size() << " nll " << span_nll << " ppl "
              << std::exp(span_nll / static_cast<double>(span.reply.size()))
              << '\n';
  }
  std::cout << "ppl_turns: " << plan.size() << '\n';
  std::cout << "ppl_tokens: " << total_tokens << '\n';
  std::cout << "ppl_nll: " << total_nll << '\n';
  std::cout << "ppl: "
            << std::exp(total_nll / static_cast<double>(total_tokens))
            << '\n';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  std::string model_path;
  std::string prompt_text;
  std::string prompt_file;
  std::vector<std::string> ppl_paths;
  std::string ppl_text_path;
  std::string dump_dir;
  std::optional<std::uint32_t> dump_layer;
  std::uint32_t n_tokens = 0;
  std::uint32_t prompt_limit = 0;
  std::uint32_t prefill_chunk = 0;
  std::uint32_t ppl_window = 2048;
  std::uint32_t ppl_windows = 2;
  bool chat = false;
  bool top5 = false;
  bool mtp = false;
  bool stage_times = false;
  std::uint32_t mtp_depth = 0;

  std::string error;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "-m" || flag == "--model") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      model_path = value;
    } else if (flag == "--prompt") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      prompt_text = value;
    } else if (flag == "--prompt-file") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      prompt_file = value;
    } else if (flag == "--prompt-tokens") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed) || parsed == 0) {
        error = std::string("bad --prompt-tokens value ") + value;
        break;
      }
      prompt_limit = parsed;
    } else if (flag == "--prefill-chunk") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed)) {
        error = std::string("bad --prefill-chunk value ") + value;
        break;
      }
      prefill_chunk = parsed;
    } else if (flag == "--stage-times") {
      stage_times = true;
    } else if (flag == "--dump-dir") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      dump_dir = value;
    } else if (flag == "--dump-layer") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed)) {
        error = std::string("bad --dump-layer value ") + value;
        break;
      }
      dump_layer = parsed;
    } else if (flag == "--chat") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      const std::string_view mode = value;
      if (mode == "0") {
        chat = false;
      } else if (mode == "1") {
        chat = true;
      } else {
        error = std::string("bad --chat value ") + value;
        break;
      }
    } else if (flag == "-n") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed)) {
        error = std::string("bad -n value ") + value;
        break;
      }
      n_tokens = parsed;
    } else if (flag == "--top5") {
      top5 = true;
    } else if (flag == "--mtp") {
      mtp = true;
    } else if (flag == "--mtp-depth") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed) || parsed > 7) {
        error = std::string("bad --mtp-depth value ") + value;
        break;
      }
      mtp_depth = parsed;
    } else if (flag == "--ppl") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      ppl_paths.emplace_back(value);
    } else if (flag == "--ppl-text") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      ppl_text_path = value;
    } else if (flag == "--ppl-window") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed) || parsed < 2) {
        error = std::string("bad --ppl-window value ") + value;
        break;
      }
      ppl_window = parsed;
    } else if (flag == "--ppl-windows") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed) || parsed == 0) {
        error = std::string("bad --ppl-windows value ") + value;
        break;
      }
      ppl_windows = parsed;
    } else if (flag == "-h" || flag == "--help") {
      PrintUsage();
      return 0;
    } else {
      error = "unknown argument " + std::string(flag);
      break;
    }
  }
  if (!error.empty()) {
    std::cerr << error << '\n';
    PrintUsage();
    return 2;
  }
  if (model_path.empty()) {
    std::cerr << "-m MODEL is required\n";
    return 2;
  }
  const bool ppl_mode = !ppl_paths.empty() || !ppl_text_path.empty();
  if (ppl_mode) {
    if (!ppl_paths.empty() && !ppl_text_path.empty()) {
      std::cerr << "--ppl and --ppl-text are separate modes\n";
      return 2;
    }
    if (!prompt_text.empty() || !prompt_file.empty()) {
      std::cerr << "a prompt and --ppl go separately\n";
      return 2;
    }
    if (mtp) {
      std::cerr << "--ppl scores the trunk's logits; --mtp goes separately\n";
      return 2;
    }
    if (mtp_depth > 0) {
      std::cerr << "--ppl scores the trunk's logits; --mtp-depth goes "
                   "separately\n";
      return 2;
    }
  }
  if (mtp && mtp_depth > 0) {
    std::cerr << "--mtp and --mtp-depth are separate modes\n";
    return 2;
  }
  if (!ppl_mode && prompt_text.empty() && prompt_file.empty()) {
    std::cerr << "a prompt or --ppl is required\n";
    return 2;
  }
  if (dump_layer.has_value() != !dump_dir.empty()) {
    std::cerr << "--dump-layer and --dump-dir go together\n";
    return 2;
  }

  if (!prompt_file.empty()) {
    std::ifstream file(prompt_file);
    if (!file) {
      std::cerr << "cannot open " << prompt_file << '\n';
      return 1;
    }
    std::string file_content((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
    prompt_text = prompt_text.empty() ? std::move(file_content)
                                      : file_content + "\n" + prompt_text;
  }

  // The tokenizer and the chat template come from the artifact's metadata,
  // read the same way the reference reads them.
  const auto reader = superroc::core::GgufReader::OpenFile(model_path, &error);
  if (!reader) {
    std::cerr << "cannot open " << model_path << ": " << error << '\n';
    return 1;
  }
  auto tokenizer = QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cerr << "tokenizer: " << error << '\n';
    return 1;
  }

  std::vector<TokenId> prompt_tokens;
  std::size_t rendered_bytes = 0;
  std::vector<PplSpan> ppl_plan;
  if (ppl_mode) {
    for (const std::string& path : ppl_paths) {
      if (!BuildTranscriptPlan(path, *tokenizer, &ppl_plan, &error)) {
        std::cerr << error << '\n';
        return 1;
      }
    }
    if (ppl_paths.empty() &&
        !BuildTextPlan(ppl_text_path, *tokenizer, ppl_window, ppl_windows,
                       &ppl_plan, &error)) {
      std::cerr << error << '\n';
      return 1;
    }
  } else {
    if (chat) {
      std::vector<ChatMessage> messages;
      messages.emplace_back(ChatRole::kUser, prompt_text);
      std::string rendered;
      std::vector<ContentSpan> spans;
      if (!RenderConversation(*tokenizer, messages, true, &rendered, &spans,
                              &error)) {
        std::cerr << "chat template: " << error << '\n';
        return 1;
      }
      rendered_bytes = rendered.size();
      prompt_tokens = EncodeRendered(*tokenizer, rendered, spans);
    } else {
      superroc::tokenization::TokenizerOptions options;
      options.add_bos = tokenizer->RawPromptBos().has_value();
      prompt_tokens = tokenizer->Encode(prompt_text, options);
    }
    if (prompt_tokens.empty()) {
      std::cerr << "the prompt tokenized to nothing\n";
      return 1;
    }
  }
  const std::size_t tokenized = prompt_tokens.size();
  if (!ppl_mode && prompt_limit != 0 && tokenized > prompt_limit) {
    prompt_tokens.resize(prompt_limit);
  }

  // One artifact load for the whole run; the session is sized for the positions
  // this run can reach: the prompt and generated tokens, or the longest scored
  // span, plus the prediction block's own rows.
  const auto load_start = std::chrono::steady_clock::now();
  auto model = superroc::models::nemochonk::Model::Load(model_path, {}, &error);
  if (model == nullptr) {
    std::cerr << "model: " << error << '\n';
    return 1;
  }
  std::uint64_t needed = 0;
  if (ppl_mode) {
    for (const PplSpan& span : ppl_plan) {
      const std::uint64_t positions =
          static_cast<std::uint64_t>(span.context.size()) +
          static_cast<std::uint64_t>(span.reply.size()) + 2;
      needed = std::max(needed, positions);
    }
  } else {
    needed = static_cast<std::uint64_t>(prompt_tokens.size()) + n_tokens +
             mtp_depth + 2;
  }
  if (needed > model->MaxContext()) {
    std::cerr << "this run needs " << needed << " positions, the artifact holds "
              << model->MaxContext() << '\n';
    return 1;
  }
  auto session = model->CreateSession(static_cast<std::uint32_t>(needed),
                                      &error);
  if (session == nullptr) {
    std::cerr << "session: " << error << '\n';
    return 1;
  }
  std::cout << "load_seconds: " << SecondsSince(load_start) << '\n';
  const superroc::models::nemochonk::LoadReport& report =
      model->load_report();
  std::cout << "load_tensors: " << report.tensors
            << " tensor_bytes: " << report.tensor_bytes
            << " device_bytes: " << report.device_bytes << '\n';
  if (dump_layer.has_value()) {
    session->SetDumpLayer(*dump_layer);
  }
  if (ppl_mode) {
    return RunPplSpans(*session, ppl_plan) ? 0 : 1;
  }

  std::cout << "chat: " << (chat ? 1 : 0) << '\n';
  if (chat) {
    std::cout << "rendered_prompt_bytes: " << rendered_bytes << '\n';
  }
  std::cout << "prompt_tokens: " << prompt_tokens.size() << '\n';
  if (prompt_tokens.size() != tokenized) {
    std::cout << "prompt_tokens_from: " << tokenized << '\n';
  }

  superroc::models::nemochonk::ForwardOutput out;
  std::vector<float> prefill_rows;  // the head rows of every chunk, when mtp
  if (stage_times) {
    session->SetStageTiming(true);
  }
  const std::size_t prompt_count = prompt_tokens.size();
  const std::size_t chunk =
      prefill_chunk == 0
          ? prompt_count
          : std::min<std::size_t>(prefill_chunk, prompt_count);
  double prefill_seconds = 0.0;
  std::size_t chunk_index = 0;
  for (std::size_t offset = 0; offset < prompt_count; offset += chunk) {
    const std::size_t count = std::min(chunk, prompt_count - offset);
    const std::span<const TokenId> part(prompt_tokens.data() + offset, count);
    superroc::models::nemochonk::ForwardOutput chunk_out;
    const auto prefill_start = std::chrono::steady_clock::now();
    if (!session->Forward(part, &chunk_out, mtp || mtp_depth > 0,
                          &error)) {
      std::cerr << "prefill chunk " << chunk_index << ": " << error << '\n';
      return 1;
    }
    prefill_seconds += SecondsSince(prefill_start);
    if (mtp || mtp_depth > 0) {
      prefill_rows.insert(prefill_rows.end(), chunk_out.rows.begin(),
                          chunk_out.rows.end());
    }
    out = std::move(chunk_out);
    if (stage_times) {
      const superroc::models::nemochonk::StageTimes times =
          session->LastStageTimes();
      const double total_ms = times.streams_ms + times.projections_ms +
                              times.gdp_ms + times.dsa_ms + times.moe_ms +
                              times.head_ms + times.other_ms;
      std::cout << "stage " << chunk_index << " tokens " << count
                << " streams_ms " << times.streams_ms << " projections_ms "
                << times.projections_ms << " gdp_ms " << times.gdp_ms
                << " dsa_ms " << times.dsa_ms << " moe_ms " << times.moe_ms
                << " head_ms " << times.head_ms << " other_ms "
                << times.other_ms << " total_ms " << total_ms << '\n';
    }
    ++chunk_index;
  }
  const auto prime_start = std::chrono::steady_clock::now();
  if (chunk_index > 1) {
    std::cout << "prefill_chunks: " << chunk_index << '\n';
  }
  if (out.logits.empty()) {
    std::cerr << "prefill returned no logits\n";
    return 1;
  }
  const std::size_t hidden = out.hidden.size();

  // The trailing block saw, for every prompt position after the first, the row
  // the previous position was read from — the same feed the reference's
  // prefill performs, so its cache holds the same rows. A chunked prefill
  // keeps those rows in order, so priming after the last chunk is the same
  // sequence.
  if (mtp || mtp_depth > 0) {
    if (prefill_rows.size() != prompt_tokens.size() * hidden) {
      std::cerr << "prefill returned " << prefill_rows.size()
                << " head floats for " << prompt_tokens.size() << " positions\n";
      return 1;
    }
    if (!session->PrimeMtp(
            std::span<const float>(prefill_rows).first(prefill_rows.size() - hidden),
            std::span<const std::uint32_t>(prompt_tokens).subspan(1), &error)) {
      std::cerr << "mtp prime: " << error << '\n';
      return 1;
    }
  }
  const double prime_seconds = SecondsSince(prime_start);
  std::cout << "mtp_prime_seconds: " << prime_seconds << '\n'
            << "prefill_seconds: " << prefill_seconds + prime_seconds << '\n';

  std::vector<TokenId> generated;
  std::vector<std::size_t> stop_positions;
  double decode_seconds = 0.0;
  std::size_t step_count = 0;
  std::size_t mtp_compared = 0;
  std::size_t mtp_accepted = 0;
  std::size_t verify_passes = 0;

  if (mtp_depth > 0) {
  std::uint32_t picked = 0;
  if (!Argmax(out.logits, &picked, &error)) {
    std::cerr << "prefill argmax: " << error << '\n';
    return 1;
  }

  while (generated.size() < n_tokens) {
    const std::uint32_t position = session->Position();
    generated.push_back(picked);
    if (tokenizer->IsStopToken(picked)) {
      stop_positions.push_back(position);
    }
    std::cout << "token " << position << ": " << picked << " \""
              << JsonEscape(tokenizer->DecodeToken(picked)) << "\"\n";
    if (generated.size() >= n_tokens) {
      break;
    }

    const auto step_start = std::chrono::steady_clock::now();
    bool advanced = false;
    if (mtp_depth > 0 &&
        session->MaxContext() - session->Position() >= mtp_depth + 1) {
      std::vector<std::uint32_t> chain_tokens;
      if (!session->DraftChainTokens(out.hidden, picked, mtp_depth,
                                     &chain_tokens, &error)) {
        std::cerr << "draft chain " << position << ": " << error << '\n';
        return 1;
      }
      superroc::models::nemochonk::VerifyOutput ver;
      // Logits are copied back only when the five best candidates are asked
      // for; otherwise the pass reads each row's greedy token on the device.
      if (!session->Verify(chain_tokens, &ver, &error, /*copy_logits=*/top5)) {
        std::cerr << "verify " << position << ": " << error << '\n';
        return 1;
      }
      const std::size_t rows = chain_tokens.size();
      const bool have_logits = !ver.logits.empty();
      const std::size_t vocab = have_logits ? ver.logits.size() / rows : 0;
      if (!have_logits && ver.argmax.size() != rows) {
        std::cerr << "verify " << position << " returned no argmax\n";
        return 1;
      }
      // Greedy accept: the longest prefix whose draft equals the previous
      // row's argmax; the bonus token is the accepting row's own argmax.
      auto row_argmax = [&](std::uint32_t row_index,
                            std::uint32_t* id) -> bool {
        if (have_logits) {
          return Argmax(std::span<const float>(
                            ver.logits.data() +
                                static_cast<std::size_t>(row_index) * vocab,
                            vocab),
                        id, &error);
        }
        *id = ver.argmax[row_index];
        return true;
      };
      std::uint32_t accepted = 0;
      while (accepted < mtp_depth) {
        std::uint32_t trunk_id = 0;
        if (!row_argmax(accepted, &trunk_id)) {
          std::cerr << "verify argmax " << position << ": " << error << '\n';
          return 1;
        }
        if (trunk_id != chain_tokens[accepted + 1]) {
          break;
        }
        ++accepted;
      }
      std::uint32_t bonus = 0;
      if (!row_argmax(accepted, &bonus)) {
        std::cerr << "verify argmax " << position << ": " << error << '\n';
        return 1;
      }
      if (!session->CommitVerify(accepted, &error)) {
        std::cerr << "commit " << position << ": " << error << '\n';
        return 1;
      }
      // The accepted drafts are the pass's rows 1..accepted; each occupies
      // the position its trunk pass covered.
      for (std::uint32_t j = 1;
           j <= accepted && generated.size() < n_tokens; ++j) {
        const std::uint32_t id = chain_tokens[j];
        const std::uint32_t at = position + j;
        generated.push_back(id);
        if (tokenizer->IsStopToken(id)) {
          stop_positions.push_back(at);
        }
        std::cout << "token " << at << ": " << id << " \""
                  << JsonEscape(tokenizer->DecodeToken(id)) << "\"\n";
      }
      // The next chain drafts from the last kept row's head row with the
      // bonus token.
      out.hidden.assign(
          ver.rows.data() + static_cast<std::size_t>(accepted) * hidden,
          ver.rows.data() + (static_cast<std::size_t>(accepted) + 1) * hidden);
      picked = bonus;
      decode_seconds += SecondsSince(step_start);
      ++step_count;
      ++verify_passes;
      mtp_compared += mtp_depth;
      mtp_accepted += accepted;
      advanced = true;
      std::cout << "verify " << position << ": accepted " << accepted << '/'
                << mtp_depth << " bonus " << bonus << '\n';
      if (top5) {
        const auto bonus_row = std::span<const float>(
            ver.logits.data() + static_cast<std::size_t>(accepted) * vocab,
            vocab);
        PrintTop5(*tokenizer, bonus_row, position + accepted + 1);
      }
    }
    if (!advanced) {
      std::span<const std::uint32_t> one(&picked, 1);
      superroc::models::nemochonk::ForwardOutput next;
      if (!session->Forward(one, &next, false, &error)) {
        std::cerr << "step " << position << ": " << error << '\n';
        return 1;
      }
      picked = 0;
      if (!Argmax(next.logits, &picked, &error)) {
        std::cerr << "step " << position << ": " << error << '\n';
        return 1;
      }
      out = std::move(next);
      if (out.logits.empty()) {
        std::cerr << "step " << position << " returned no logits\n";
        return 1;
      }
      decode_seconds += SecondsSince(step_start);
      ++step_count;
      if (top5) {
        PrintTop5(*tokenizer, out.logits, session->Position());
      }
    }
  }
  } else {
  for (std::uint32_t i = 0; i < n_tokens; ++i) {
    std::uint32_t picked = 0;
    if (!Argmax(out.logits, &picked, &error)) {
      std::cerr << "position " << session->Position() << ": " << error << '\n';
      return 1;
    }
    const std::uint32_t position = session->Position();
    generated.push_back(picked);
    if (tokenizer->IsStopToken(picked)) {
      stop_positions.push_back(position);
    }
    std::cout << "token " << position << ": " << picked << " \""
              << JsonEscape(tokenizer->DecodeToken(picked)) << "\"\n";
    if (top5) {
      PrintTop5(*tokenizer, out.logits, position);
    }

    const bool need_next = i + 1 < n_tokens || mtp;
    if (!need_next) {
      break;
    }

    std::optional<superroc::models::nemochonk::DraftOutput> draft;
    if (mtp) {
      draft.emplace();
      if (!session->Draft(out.hidden, picked, &*draft, &error)) {
        std::cerr << "mtp " << position << ": " << error << '\n';
        return 1;
      }
      if (draft->logits.empty()) {
        std::cerr << "the trailing block returned no draft logits\n";
        return 1;
      }
    }
    const auto step_start = std::chrono::steady_clock::now();
    const std::span<const std::uint32_t> one(&picked, 1);
    superroc::models::nemochonk::ForwardOutput next;
    if (!session->Forward(one, &next, false, &error)) {
      std::cerr << "step " << position << ": " << error << '\n';
      return 1;
    }
    decode_seconds += SecondsSince(step_start);
    ++step_count;
    out = std::move(next);
    if (out.logits.empty()) {
      std::cerr << "step " << position << " returned no logits\n";
      return 1;
    }
    if (draft.has_value()) {
      std::uint32_t draft_id = 0;
      std::uint32_t trunk_id = 0;
      if (!Argmax(draft->logits, &draft_id, &error) ||
          !Argmax(out.logits, &trunk_id, &error)) {
        std::cerr << "mtp position " << position << ": " << error << '\n';
        return 1;
      }
      ++mtp_compared;
      const bool match = draft_id == trunk_id;
      if (match) {
        ++mtp_accepted;
      }
      std::cout << "mtp " << position << ": draft " << draft_id << " trunk "
                << trunk_id << (match ? " match" : " miss") << '\n';
    }
  }
  }

  const std::string text = tokenizer->Decode(
      std::span<const TokenId>(generated.data(), generated.size()));
  std::cout << "generated_tokens: " << generated.size() << '\n';
  std::cout << "decode_seconds: " << decode_seconds << '\n';
  if (step_count != 0) {
    std::cout << "seconds_per_token: "
              << decode_seconds / static_cast<double>(step_count) << '\n';
  }
  if (!generated.empty() && decode_seconds > 0.0) {
    std::cout << "tok_per_second: "
              << static_cast<double>(generated.size()) / decode_seconds
              << '\n';
  }
  if (mtp_depth > 0) {
    std::cout << "verify_passes: " << verify_passes << '\n';
  }
  std::cout << "stop_token_positions:";
  if (stop_positions.empty()) {
    std::cout << " none";
  } else {
    for (const std::size_t position : stop_positions) {
      std::cout << " " << position;
    }
  }
  std::cout << '\n';
  std::cout << "generated_text_json: \"" << JsonEscape(text) << "\"\n";
  if (mtp || mtp_depth > 0) {
    std::cout << "mtp_accepted: " << mtp_accepted << "/" << mtp_compared
              << '\n';
  }
  std::cout << "--- text ---\n" << text << "\n--- end text ---\n";

  if (dump_layer.has_value()) {
    if (!session->DumpLayer(*dump_layer, dump_dir, &error)) {
      std::cerr << "dump: " << error << '\n';
      return 1;
    }
    std::cout << "dump: layer " << *dump_layer << " a,sc,y,streams -> "
              << dump_dir << " (trunk_position " << session->Position()
              << ", mtp_rows " << session->MtpRows() << ")\n";
  }
  return 0;
}
