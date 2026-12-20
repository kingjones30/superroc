// NemoChonk: command-line front end for the float32 CPU reference.
//
// It loads one GGUF artifact, tokenizes a prompt (raw or through the
// artifact's own chat template), runs the CPU reference incrementally and
// reports greedy text, token timings, the top five candidates, the MTP
// block's first-draft acceptance, teacher-forced in-turn perplexity, the
// parsed assistant turn, and the dumps nc2/nc3 compare their kernels against.
//
// The chat render is the native NemoChonk renderer (src/models/nemochonk/
// chat.hpp): the artifact's Mistral-family template, with its control strings
// emitted as the single control ids the vocabulary holds.
//
// Usage:
//   nemochonk_ref -m MODEL [--prompt TEXT | --prompt-file FILE] [--chat 0|1]
//                 [-n N] [--top5] [--mtp] [--ppl FILE] [--think 0|1]
//                 [--think-budget N] [--dump-layer L --dump-dir D]
//
// --ppl reads a transcript written as alternating "### user" and
// "### assistant" blocks; an optional "### think" block immediately before an
// assistant block is that turn's reasoning and is scored with it. Every
// assistant block is scored in turn: the
// conversation up to that block (plus the generation prompt) is the
// context, then the reference resets for the next turn. Only the assistant's
// text tokens contribute to the perplexity: the thought block's controls and
// the turn-closing eos are framing and are run through the model but not
// counted.
//
// --think 0 is the engine's off state: the pinned template has no off level,
// so the prompt renders its smallest effort and carries the empty thought
// block ([THINK][/THINK] as control ids) as the first assistant tokens.
// --think-budget N forces [/THINK] once N generated reasoning tokens (the
// opener included) are spent, then the answer continues.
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
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/nemochonk/chat.hpp"
#include "src/models/nemochonk/reference.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTool;
using superroc::ReasoningEffort;
using superroc::ReasoningOptions;
using superroc::tokenization::NemoChonkChatOptions;
using superroc::tokenization::NemoChonkRenderAndTokenize;
using superroc::tokenization::ParseNemoChonkOutput;
using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::ResolveNemoChonkChatOptions;
using superroc::tokenization::TokenId;

void PrintUsage() {
  std::cout
      << "usage: nemochonk_ref -m MODEL [--prompt TEXT | --prompt-file FILE]\n"
         "                     [--chat 0|1] [-n N] [--top5] [--mtp]\n"
         "                     [--ppl FILE] [--think 0|1] [--think-budget N]\n"
         "                     [--dump-layer L --dump-dir D]\n"
         "\n"
         "  -m MODEL          GGUF artifact to load\n"
         "  --prompt TEXT     prompt text\n"
         "  --prompt-file F   prompt text read from F\n"
         "  --chat 1          render the prompt through the artifact's own\n"
         "                    chat template; 0 (default) encodes the text\n"
         "                    directly with the model's BOS rule\n"
         "  --effort E        reasoning_effort low, high (default) or max\n"
         "  --think 0|1       thinking off (1 default): 0 renders the\n"
         "                    smallest effort and pre-fills the empty\n"
         "                    thought block, so the reply starts as the answer\n"
         "  --think-budget N  force [/THINK] once N generated reasoning tokens\n"
         "                    (the [THINK] opener included) are spent\n"
         "  --ppl-empty-think with --ppl, write an empty [THINK][/THINK] before\n"
         "                    every assistant turn (the no-reasoning shape)\n"
         "  --shell-tool      offer one shell tool (name shell, command arg)\n"
         "  --tool-call N J   a call of name N with JSON arguments J in the\n"
         "                    assistant history (repeatable)\n"
         "  --tool-result T   a tool result in the history (repeatable)\n"
         "  -n N              greedy tokens to generate (default 0)\n"
         "  --top5            print the five best candidates per position\n"
         "  --mtp             draft one token per position with the MTP block\n"
         "                    and report how often it matches the trunk\n"
         "  --render FILE     print the rendered ids of a transcript (the\n"
         "                    same ### user / ### assistant format as --ppl),\n"
         "                    including the off shape's prompt prefill\n"
         "  --ppl FILE        teacher-forced in-turn perplexity of a\n"
         "                    transcript (assistant tokens only; a\n"
         "                    \"### think\" block before \"### assistant\" is\n"
         "                    that turn's reasoning and is scored with it)\n"
         "  --ppl-tokens      with --ppl, print every scored token and its nll\n"
         "  --dump-layer L    record block L on every forward (0..40, where 40\n"
         "                    is the MTP block)\n"
         "  --dump-dir D      directory for layer_<L>_{a,sc,y,streams}.bin\n"
         "  --dump-template F write tokenizer.chat_template to F and exit\n"
         "  --special-token S print S's special-token id, vocabulary id and\n"
         "                    special flag, then exit (repeatable)\n"
         "  --encode S        print S's ids with special parsing on and off,\n"
         "                    then exit (repeatable)\n";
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
  std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(count),
                    ids.end(), [logits](std::uint32_t lhs, std::uint32_t rhs) {
                      if (logits[lhs] != logits[rhs]) {
                        return logits[lhs] > logits[rhs];
                      }
                      return lhs < rhs;
                    });
  std::cout << "top5 " << position << ":";
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t id = ids[i];
    const std::string_view piece = tokenizer.DecodeToken(id);
    std::cout << " " << id << " " << logits[id] << " \"" <<
        JsonEscape(piece) << "\"";
    if (i + 1 < count) {
      std::cout << " |";
    }
  }
  std::cout << '\n';
}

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
  /// the "### assistant" block. The native template writes it as
  /// [THINK]..[/THINK] before the answer, and it is scored with the turn.
  std::string thought;
};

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
    // An empty assistant block is a served turn whose answer text is empty
    // (for example a reply that was all reasoning and hit its token limit);
    // it is what an OpenAI assistant message with content "" renders. Only
    // user and think blocks must carry text.
    if (text.empty() && role != "assistant") {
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

// Renders a conversation through the native NemoChonk template and tokenizes
// it: control strings become their control ids, text is encoded as text.
bool RenderConversation(const QwenTokenizer& tokenizer,
                        std::span<const ChatMessage> messages,
                        std::span<const ChatTool> tools,
                        const NemoChonkChatOptions& options,
                        std::vector<TokenId>* tokens, std::size_t* bytes,
                        std::string* error) {
  const auto rendered =
      superroc::tokenization::NemoChonkRender(messages, tools, options, error);
  if (!rendered.has_value()) {
    return false;
  }
  if (bytes != nullptr) {
    *bytes = rendered->size();
  }
  const auto encoded = NemoChonkRenderAndTokenize(tokenizer, messages, tools,
                                                  options, error);
  if (!encoded.has_value()) {
    return false;
  }
  *tokens = std::move(*encoded);
  return true;
}

bool RunPerplexity(const std::string& path, const QwenTokenizer& tokenizer,
                   const NemoChonkChatOptions& options,
                   superroc::models::nemochonk::NemoChonkReference& reference,
                   bool print_tokens) {
  std::ifstream file(path);
  if (!file) {
    std::cerr << "cannot open " << path << '\n';
    return false;
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();

  std::string error;
  std::vector<TranscriptTurn> turns;
  if (!ParseTranscript(buffer.str(), &turns, &error)) {
    std::cerr << "transcript " << path << ": " << error << '\n';
    return false;
  }

  std::vector<ChatMessage> history;
  double total_nll = 0.0;
  std::size_t total_tokens = 0;
  std::size_t turn_index = 0;
  for (std::size_t i = 0; i < turns.size(); ++i) {
    if (turns[i].role != ChatRole::kAssistant) {
      history.emplace_back(turns[i].role, turns[i].text);
      continue;
    }

    std::vector<TokenId> context_tokens;
    if (!RenderConversation(tokenizer, history, {}, options, &context_tokens,
                            nullptr, &error)) {
      std::cerr << "chat template: " << error << '\n';
      return false;
    }
    std::vector<ChatMessage> full = history;
    ChatMessage answer(ChatRole::kAssistant, turns[i].text);
    answer.thought = turns[i].thought;
    full.push_back(std::move(answer));
    std::vector<TokenId> full_tokens;
    if (!RenderConversation(tokenizer, full, {}, options, &full_tokens,
                            nullptr, &error)) {
      std::cerr << "chat template: " << error << '\n';
      return false;
    }
    // The scored slice starts where the generation prompt ends. The template
    // closes the user turn with [/INST], a control token, so the finished
    // turn's ids extend the context's ids exactly.
    if (full_tokens.size() <= context_tokens.size() ||
        !std::equal(context_tokens.begin(), context_tokens.end(),
                    full_tokens.begin())) {
      std::cerr << "chat template: assistant turn does not continue the "
                   "context tokens\n";
      return false;
    }
    const std::span<const TokenId> reply_tokens(
        full_tokens.data() + context_tokens.size(),
        full_tokens.size() - context_tokens.size());
    if (context_tokens.empty() || reply_tokens.empty()) {
      std::cerr << "turn " << (i + 1) << ": empty context or reply tokens\n";
      return false;
    }

    // Score the assistant's text tokens only. The thought block's controls,
    // the turn-closing eos and a tool call's envelope are framing: every
    // token still runs through the model in order (teacher forcing), but only
    // text contributes to the perplexity.
    const TokenId eos = tokenizer.GetEosTokenId();
    const TokenId call_open =
        superroc::tokenization::NemoChonkControlTokenId("[TOOL_CALLS]")
            .value_or(0);
    std::vector<bool> scored(reply_tokens.size(), true);
    bool in_thought = false;
    bool text_closed = false;
    std::size_t scored_tokens = 0;
    for (std::size_t j = 0; j < reply_tokens.size(); ++j) {
      const TokenId id = reply_tokens[j];
      if (id == superroc::tokenization::kNemoChonkThinkOpenId) {
        in_thought = true;
        scored[j] = false;
        continue;
      }
      if (id == superroc::tokenization::kNemoChonkThinkCloseId) {
        in_thought = false;
        scored[j] = false;
        continue;
      }
      if (id == eos || id == call_open) {
        text_closed = true;
      }
      if (in_thought || text_closed) {
        scored[j] = false;
        continue;
      }
      ++scored_tokens;
    }
    if (scored_tokens == 0) {
      std::cerr << "turn " << (i + 1) << ": no assistant text tokens\n";
      return false;
    }

    std::vector<float> logits = reference.Prefill(context_tokens);
    if (logits.empty()) {
      std::cerr << "turn " << (i + 1) << ": prefill returned no logits\n";
      return false;
    }
    double turn_nll = 0.0;
    for (std::size_t j = 0; j < reply_tokens.size(); ++j) {
      error.clear();
      const double nll = TokenNll(logits, reply_tokens[j], &error);
      if (!error.empty()) {
        std::cerr << "turn " << (i + 1) << ": " << error << '\n';
        return false;
      }
      if (scored[j]) {
        turn_nll += nll;
      }
      if (print_tokens) {
        std::cout << "ppl_token " << (i + 1) << " " << j << ": id "
                  << reply_tokens[j] << " \""
                  << JsonEscape(tokenizer.DecodeToken(reply_tokens[j]))
                  << "\" nll " << nll << " scored " << (scored[j] ? 1 : 0)
                  << '\n';
      }
      if (j + 1 < reply_tokens.size()) {
        logits = reference.Step(reply_tokens[j]);
        if (logits.empty()) {
          std::cerr << "turn " << (i + 1) << ": step returned no logits\n";
          return false;
        }
      }
    }
    total_nll += turn_nll;
    total_tokens += scored_tokens;
    ++turn_index;
    std::cout << "ppl_turn " << turn_index << ": tokens " << scored_tokens
              << " skipped " << (reply_tokens.size() - scored_tokens)
              << " nll " << turn_nll << " ppl "
              << std::exp(turn_nll / static_cast<double>(scored_tokens))
              << '\n';
    ChatMessage assistant(ChatRole::kAssistant, turns[i].text);
    assistant.thought = turns[i].thought;
    history.push_back(std::move(assistant));
  }
  if (total_tokens == 0) {
    std::cerr << "transcript scored no assistant tokens\n";
    return false;
  }
  std::cout << "ppl_turns: " << turn_index << '\n';
  std::cout << "ppl_tokens: " << total_tokens << '\n';
  std::cout << "ppl_nll: " << total_nll << '\n';
  std::cout << "ppl: " << std::exp(total_nll / static_cast<double>(total_tokens))
            << '\n';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  // Progress lines are worth more than the buffering on a run that takes
  // minutes: every line is flushed as it is printed.
  std::cout << std::unitbuf;
  std::string model_path;
  std::string prompt_text;
  std::string prompt_file;
  std::string ppl_path;
  std::string render_path;
  std::string dump_dir;
  std::string template_path;
  std::string effort_name = "high";
  bool shell_tool = false;
  std::vector<std::string> tool_call_names;
  std::vector<std::string> tool_call_arguments;
  std::vector<std::string> tool_results;
  std::vector<std::string> special_queries;
  std::vector<std::string> encode_queries;
  std::optional<std::uint32_t> dump_layer;
  std::uint32_t n_tokens = 0;
  bool chat = false;
  bool top5 = false;
  bool mtp = false;
  bool ppl_tokens = false;
  bool think_on = true;
  bool ppl_empty_think = false;
  std::optional<std::uint32_t> think_budget;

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
    } else if (flag == "--ppl") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      ppl_path = value;
    } else if (flag == "--render") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      render_path = value;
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
    } else if (flag == "--dump-template") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      template_path = value;
    } else if (flag == "--special-token") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      special_queries.emplace_back(value);
    } else if (flag == "--encode") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      encode_queries.emplace_back(value);
    } else if (flag == "--effort") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      effort_name = value;
      if (effort_name != "low" && effort_name != "high" &&
          effort_name != "max") {
        error = std::string("bad --effort value ") + value;
        break;
      }
    } else if (flag == "--shell-tool") {
      shell_tool = true;
    } else if (flag == "--tool-call") {
      const char* name = TakeValue(argc, argv, &i, &error);
      if (name == nullptr) {
        break;
      }
      const std::string call_name = name;
      const char* arguments = TakeValue(argc, argv, &i, &error);
      if (arguments == nullptr) {
        break;
      }
      tool_call_names.push_back(call_name);
      tool_call_arguments.emplace_back(arguments);
    } else if (flag == "--tool-result") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      tool_results.emplace_back(value);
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
    } else if (flag == "--ppl-tokens") {
      ppl_tokens = true;
    } else if (flag == "--ppl-empty-think") {
      ppl_empty_think = true;
    } else if (flag == "--think") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      const std::string_view mode = value;
      if (mode == "0") {
        think_on = false;
      } else if (mode == "1") {
        think_on = true;
      } else {
        error = std::string("bad --think value ") + value;
        break;
      }
    } else if (flag == "--think-budget") {
      const char* value = TakeValue(argc, argv, &i, &error);
      if (value == nullptr) {
        break;
      }
      std::uint32_t parsed = 0;
      if (!ParseU32(value, &parsed)) {
        error = std::string("bad --think-budget value ") + value;
        break;
      }
      think_budget = parsed;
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
  if (ppl_path.empty() && render_path.empty() && prompt_text.empty() &&
      prompt_file.empty() && template_path.empty() && special_queries.empty() &&
      encode_queries.empty()) {
    std::cerr << "a prompt or --ppl is required\n";
    return 2;
  }
  if (dump_layer.has_value() != !dump_dir.empty()) {
    std::cerr << "--dump-layer and --dump-dir go together\n";
    return 2;
  }

  if (tool_call_names.size() != tool_call_arguments.size()) {
    std::cerr << "--tool-call needs a name and JSON arguments\n";
    return 2;
  }
  if (tool_call_names.size() != tool_results.size()) {
    std::cerr << "every --tool-result needs one --tool-call in front of it\n";
    return 2;
  }
  if ((!tool_call_names.empty() || shell_tool) && !chat) {
    std::cerr << "tools are rendered by the chat template; add --chat 1\n";
    return 2;
  }
  if ((!think_on || think_budget.has_value()) && !chat) {
    std::cerr << "--think and --think-budget render through the chat template;"
                 " add --chat 1\n";
    return 2;
  }
  if (think_budget.has_value() && n_tokens == 0) {
    std::cerr << "--think-budget needs -n N tokens to generate\n";
    return 2;
  }
  if (ppl_empty_think && ppl_path.empty()) {
    std::cerr << "--ppl-empty-think only applies to --ppl\n";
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
  if (!template_path.empty()) {
    const auto chat_template =
        reader->GetMetadataString("tokenizer.chat_template");
    if (!chat_template.has_value()) {
      std::cerr << "tokenizer.chat_template is absent\n";
      return 1;
    }
    std::ofstream out(template_path, std::ios::binary);
    if (!out) {
      std::cerr << "cannot write " << template_path << '\n';
      return 1;
    }
    out.write(chat_template->data(),
              static_cast<std::streamsize>(chat_template->size()));
    if (!out) {
      std::cerr << "short write to " << template_path << '\n';
      return 1;
    }
    std::cout << "template_bytes: " << chat_template->size() << '\n';
  }
  if (!special_queries.empty()) {
    const auto token_types =
        reader->GetMetadataUintArray("tokenizer.ggml.token_type");
    for (const std::string& query : special_queries) {
      const auto special = tokenizer->FindSpecialToken(query);
      const auto vocab = tokenizer->FindVocabToken(query);
      std::string type = "none";
      if (vocab.has_value() && *vocab < token_types.size()) {
        type = std::to_string(token_types[*vocab]);
      }
      std::cout << "special_token " << JsonEscape(query) << " special "
                << (special.has_value() ? std::to_string(*special) : "none")
                << " vocab "
                << (vocab.has_value() ? std::to_string(*vocab) : "none")
                << " is_special "
                << (vocab.has_value() && tokenizer->IsSpecialToken(*vocab) ? 1
                                                                          : 0)
                << " gguf_type " << type << '\n';
    }
  }
  if (!encode_queries.empty()) {
    for (const std::string& query : encode_queries) {
      superroc::tokenization::TokenizerOptions options;
      const auto with_special = tokenizer->Encode(query, options);
      options.parse_special_tokens = false;
      const auto without_special = tokenizer->Encode(query, options);
      std::cout << "encode " << JsonEscape(query) << " on";
      for (const TokenId id : with_special) {
        std::cout << ' ' << id;
      }
      std::cout << " off";
      for (const TokenId id : without_special) {
        std::cout << ' ' << id;
      }
      std::cout << '\n';
    }
  }
  if (!template_path.empty() || !special_queries.empty() ||
      !encode_queries.empty()) {
    return 0;
  }
  auto reference = superroc::models::nemochonk::NemoChonkReference::Create(
      *reader, &error);
  if (reference == nullptr) {
    std::cerr << "model: " << error << '\n';
    return 1;
  }
  if (dump_layer.has_value()) {
    reference->SetDumpLayer(dump_layer);
  }

  // The render options are the engine's own resolve: thinking off renders the
  // smallest effort (the template has no off level) and, in a transcript,
  // every assistant turn carries the empty thought block; the effort names map
  // as low/high/max.
  ReasoningOptions reasoning;
  if (!think_on) {
    reasoning.enabled = false;
  } else if (effort_name == "low") {
    reasoning.effort = ReasoningEffort::kLow;
  } else if (effort_name == "max") {
    reasoning.effort = ReasoningEffort::kMax;
  }
  // --effort names an effort for this request: the off rule must read it as
  // an ask, not as the seat's default (see NemoChonkThinkingDisabled).
  reasoning.request_think_or_effort = effort_name != "high";
  NemoChonkChatOptions chat_options = ResolveNemoChonkChatOptions(reasoning);
  chat_options.empty_thought_block = ppl_empty_think || !think_on;
  std::vector<ChatTool> tools;
  if (shell_tool) {
    ChatTool shell;
    shell.name = "shell";
    shell.description = "Run a shell command and return its output.";
    shell.parameters_json =
        "{\"type\":\"object\",\"properties\":{\"command\":{"
        "\"type\":\"string\"}},\"required\":[\"command\"]}";
    tools.push_back(std::move(shell));
  }

  if (!render_path.empty()) {
    // The ids a conversation renders to, in order: the serve cache reuses a
    // previous turn's session only when this prompt starts with the previous
    // prompt followed by the tokens it generated, so both renders are dumped.
    std::ifstream file(render_path);
    if (!file) {
      std::cerr << "cannot open " << render_path << '\n';
      return 1;
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    std::vector<TranscriptTurn> turns;
    if (!ParseTranscript(buffer.str(), &turns, &error)) {
      std::cerr << "transcript " << render_path << ": " << error << '\n';
      return 1;
    }
    std::vector<ChatMessage> messages;
    messages.reserve(turns.size());
    for (auto& turn : turns) {
      ChatMessage message(turn.role, turn.text);
      message.thought = std::move(turn.thought);
      messages.push_back(std::move(message));
    }
    std::vector<TokenId> ids;
    if (!RenderConversation(*tokenizer, messages, {}, chat_options, &ids,
                            nullptr, &error)) {
      std::cerr << "chat template: " << error << '\n';
      return 1;
    }
    // The served request with thinking off carries the empty thought block as
    // its generation prompt's first assistant tokens (the runner appends
    // them), so the dump does too: a prompt has to be compared with the ids
    // the server actually prefills.
    if (superroc::tokenization::NemoChonkThinkingDisabled(reasoning)) {
      const auto prefill = superroc::tokenization::NemoChonkEmptyThinkPrefill();
      ids.insert(ids.end(), prefill.begin(), prefill.end());
    }
    std::cout << "render_tokens: " << ids.size() << '\n';
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::cout << "render_token " << i << ": " << ids[i] << " \""
                << JsonEscape(tokenizer->DecodeToken(ids[i])) << "\"\n";
    }
    return 0;
  }

  if (!ppl_path.empty()) {
    std::cout << "ppl_effort: "
              << superroc::tokenization::NemoChonkReasoningEffort(
                     chat_options.chat.reasoning_effort)
              << '\n';
    std::cout << "ppl_empty_thought_block: "
              << (chat_options.empty_thought_block ? 1 : 0) << '\n';
    return RunPerplexity(ppl_path, *tokenizer, chat_options, *reference,
                         ppl_tokens)
               ? 0
               : 1;
  }

  std::vector<TokenId> prompt_tokens;
  std::size_t rendered_bytes = 0;
  if (chat) {
    std::vector<ChatMessage> messages;
    messages.emplace_back(ChatRole::kUser, prompt_text);
    if (!tool_call_names.empty()) {
      ChatMessage assistant_message(ChatRole::kAssistant, "");
      for (std::size_t index = 0; index < tool_call_names.size(); ++index) {
        ChatMessage::ToolCall call;
        call.id = "call_" + std::to_string(index + 1);
        call.name = tool_call_names[index];
        superroc::json::Value arguments;
        try {
          arguments = superroc::json::parse(tool_call_arguments[index]);
        } catch (const std::exception& exc) {
          std::cerr << "tool call " << (index + 1)
                    << ": arguments are not JSON: " << exc.what() << '\n';
          return 2;
        }
        if (!arguments.is_object()) {
          std::cerr << "tool call " << (index + 1)
                    << ": arguments must be a JSON object\n";
          return 2;
        }
        for (const auto& [name, value] : arguments.members()) {
          ChatMessage::ToolArgument argument;
          argument.name = name;
          argument.is_string = value.is_string();
          argument.value = value.is_string() ? value.str() : value.dump();
          call.arguments.push_back(std::move(argument));
        }
        assistant_message.tool_calls.push_back(std::move(call));
      }
      messages.push_back(std::move(assistant_message));
      for (std::size_t index = 0; index < tool_results.size(); ++index) {
        ChatMessage result(ChatRole::kTool, tool_results[index]);
        result.tool_call_id = "call_" + std::to_string(index + 1);
        messages.push_back(std::move(result));
      }
    }
    if (!RenderConversation(*tokenizer, messages, tools, chat_options,
                            &prompt_tokens, &rendered_bytes, &error)) {
      std::cerr << "chat template: " << error << '\n';
      return 1;
    }
    if (!think_on) {
      // Thinking off: the empty thought block is the first assistant tokens,
      // so the reply starts as the answer.
      const auto prefill = superroc::tokenization::NemoChonkEmptyThinkPrefill();
      prompt_tokens.insert(prompt_tokens.end(), prefill.begin(), prefill.end());
    }
  } else {
    superroc::tokenization::TokenizerOptions options;
    options.add_bos = tokenizer->RawPromptBos().has_value();
    prompt_tokens = tokenizer->Encode(prompt_text, options);
  }
  if (prompt_tokens.empty()) {
    std::cerr << "the prompt tokenized to nothing\n";
    return 1;
  }

  std::cout << "chat: " << (chat ? 1 : 0) << '\n';
  if (chat) {
    std::cout << "rendered_prompt_bytes: " << rendered_bytes << '\n';
    std::cout << "effort: "
              << superroc::tokenization::NemoChonkReasoningEffort(
                     chat_options.chat.reasoning_effort)
              << '\n';
    std::cout << "think: " << (think_on ? 1 : 0) << '\n';
    std::cout << "prefill_empty_think: "
              << (think_on ? 0 : static_cast<int>(
                                      superroc::tokenization::
                                          NemoChonkEmptyThinkPrefill()
                                              .size()))
              << '\n';
    if (think_budget.has_value()) {
      std::cout << "think_budget: " << *think_budget << '\n';
    }
    std::cout << "tools: " << tools.size() << '\n';
    std::cout << "tool_results: " << tool_results.size() << '\n';
  }
  std::cout << "prompt_tokens: " << prompt_tokens.size() << '\n';

  const auto prefill_start = std::chrono::steady_clock::now();
  std::vector<float> logits = reference->Prefill(prompt_tokens);
  const double prefill_seconds = SecondsSince(prefill_start);
  if (logits.empty()) {
    std::cerr << "prefill returned no logits\n";
    return 1;
  }
  std::cout << "prefill_seconds: " << prefill_seconds << '\n';

  std::vector<TokenId> generated;
  std::vector<std::size_t> stop_positions;
  double decode_seconds = 0.0;
  std::size_t step_count = 0;
  std::size_t mtp_compared = 0;
  std::size_t mtp_accepted = 0;
  bool in_thought = false;
  std::uint32_t thought_tokens = 0;
  bool budget_forced = false;

  for (std::uint32_t i = 0; i < n_tokens; ++i) {
    std::uint32_t picked = 0;
    // The reasoning budget closes the thought block once its count is spent:
    // the opener counts as the first reasoning token, as the serve path's
    // budget counts every generated token after the start tag.
    const bool force_thought_end =
        think_budget.has_value() && in_thought && !budget_forced &&
        thought_tokens >= *think_budget;
    if (force_thought_end) {
      picked = superroc::tokenization::kNemoChonkThinkCloseId;
      budget_forced = true;
    } else if (!Argmax(logits, &picked, &error)) {
      std::cerr << "position " << reference->Position() << ": " << error
                << '\n';
      return 1;
    }
    const std::uint32_t position = reference->Position();
    generated.push_back(picked);
    if (think_budget.has_value()) {
      if (picked == superroc::tokenization::kNemoChonkThinkOpenId) {
        in_thought = true;
        thought_tokens = 1;
      } else if (picked == superroc::tokenization::kNemoChonkThinkCloseId) {
        in_thought = false;
      } else if (in_thought) {
        ++thought_tokens;
      }
      if (force_thought_end) {
        std::cout << "think_budget force " << position << ": "
                  << picked << '\n';
      }
    }
    const bool stop = tokenizer->IsStopToken(picked);
    if (stop) {
      stop_positions.push_back(position);
    }
    std::cout << "token " << position << ": " << picked << " \""
              << JsonEscape(tokenizer->DecodeToken(picked)) << "\"\n";
    if (top5) {
      PrintTop5(*tokenizer, logits, position);
    }
    // A stop token ends the turn: nothing after it belongs to the answer.
    if (stop) {
      break;
    }

    const bool need_next = i + 1 < n_tokens || mtp;
    if (!need_next) {
      break;
    }

    std::optional<superroc::models::nemochonk::NemoChonkReference::Draft> draft;
    if (mtp) {
      draft = reference->MtpDraft(reference->LastHfin(), picked);
      if (draft->logits.empty()) {
        std::cerr << "the MTP block returned no draft logits\n";
        return 1;
      }
    }
    const auto step_start = std::chrono::steady_clock::now();
    logits = reference->Step(picked);
    decode_seconds += SecondsSince(step_start);
    ++step_count;
    if (logits.empty()) {
      std::cerr << "step " << position << " returned no logits\n";
      return 1;
    }
    if (draft.has_value()) {
      std::uint32_t draft_id = 0;
      std::uint32_t trunk_id = 0;
      if (!Argmax(draft->logits, &draft_id, &error) ||
          !Argmax(logits, &trunk_id, &error)) {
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

  const std::string text = tokenizer->Decode(
      std::span<const TokenId>(generated.data(), generated.size()));
  std::cout << "generated_tokens: " << generated.size() << '\n';
  {
    // Reasoning tokens as the parse sees them: the generated tokens between
    // the thought block's controls, never the controls themselves.
    std::size_t reasoning_tokens = 0;
    bool counting = false;
    for (const TokenId id : generated) {
      if (id == superroc::tokenization::kNemoChonkThinkOpenId) {
        counting = true;
      } else if (id == superroc::tokenization::kNemoChonkThinkCloseId) {
        counting = false;
      } else if (counting) {
        ++reasoning_tokens;
      }
    }
    std::cout << "reasoning_tokens: " << reasoning_tokens << '\n';
  }
  if (think_budget.has_value()) {
    std::cout << "think_budget_forced: " << (budget_forced ? 1 : 0) << '\n';
  }
  std::cout << "decode_seconds: " << decode_seconds << '\n';
  if (step_count != 0) {
    std::cout << "seconds_per_token: "
              << decode_seconds / static_cast<double>(step_count) << '\n';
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
  if (chat) {
    const auto output = ParseNemoChonkOutput(generated, *tokenizer);
    std::cout << "ended_with_eos: " << (output.ended_with_eos ? 1 : 0) << '\n';
    std::cout << "output_reasoning_chars: " << output.reasoning_content.size()
              << '\n';
    std::cout << "output_reasoning_json: \""
              << JsonEscape(output.reasoning_content) << "\"\n";
    std::cout << "output_content_json: \"" << JsonEscape(output.content)
              << "\"\n";
    std::cout << "output_tool_calls_json: [";
    for (std::size_t index = 0; index < output.tool_calls.size(); ++index) {
      if (index != 0) {
        std::cout << ", ";
      }
      std::cout << "{\"name\": \""
                << JsonEscape(output.tool_calls[index].name)
                << "\", \"arguments\": \""
                << JsonEscape(output.tool_calls[index].arguments_json) << "\"}";
    }
    std::cout << "]\n";
  }
  if (mtp) {
    std::cout << "mtp_accepted: " << mtp_accepted << "/" << mtp_compared
              << '\n';
  }
  std::cout << "--- text ---\n" << text << "\n--- end text ---\n";

  if (dump_layer.has_value()) {
    if (!reference->DumpLayer(*dump_layer, dump_dir, &error)) {
      std::cerr << "dump: " << error << '\n';
      return 1;
    }
    std::cout << "dump: layer " << *dump_layer
              << " a,sc,y,streams -> " << dump_dir
              << " (trunk_position " << reference->Position()
              << ", mtp_rows " << reference->MtpPosition() << ")\n";
  }
  return 0;
}
