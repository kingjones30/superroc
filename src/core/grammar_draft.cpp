#include "src/core/grammar_draft.hpp"

#include <algorithm>
#include <string_view>
#include <utility>

#include "src/core/env.hpp"

namespace superroc::sampling {
namespace {

// Longer than any run that still fits the widest verification pass.
constexpr std::size_t kMaxDraftBytes = 96;

bool IsLayoutByte(unsigned char byte) {
  return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}

// One legal byte that stands for what is likely to follow `state`: a tokenizer
// decides by the class of the next character where a token ends. Letters come
// before digits and digits before punctuation, as in replies. -1: none.
int FollowingByte(const JsonConstraint& grammar,
                  const JsonConstraint::State& state) {
  if (const auto next = grammar.Next(state); !next.many && next.value >= 0)
    return next.value;
  constexpr std::string_view order =
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
      "\"-{[<}],";
  for (const char byte : order)
    if (!grammar.Advance(state, static_cast<unsigned char>(byte)).empty())
      return static_cast<unsigned char>(byte);
  return -1;
}

}  // namespace

bool GrammarDraftEnabled() {
  static const bool enabled = [] {
    const char* value = core::GetEnv("SUPERROC_GRAMMAR_DRAFT");
    return value == nullptr || std::string_view(value) != "0";
  }();
  return enabled;
}

std::string JsonLayout::Line(std::uint32_t depth) const {
  std::string line = "\n";
  for (std::uint32_t level = 0; level < depth; ++level)
    line += indent_;
  return line;
}

void JsonLayout::SetLines(std::uint32_t level, bool lines) {
  if (level < kLevels)
    lines_ = (lines_ & ~(1ULL << level)) | (std::uint64_t{lines} << level);
}

void JsonLayout::CloseGap(unsigned char next) {
  const auto line = gap_.rfind('\n');
  const bool lines = line != std::string::npos;
  // Blank lines are filler, not a style to repeat.
  const bool blank = lines && gap_.find('\n') != line;
  const bool opening = last_ == '{' || last_ == '[';
  if (last_ == ':') {
    colon_ = gap_;
  } else if (opening && next != '}' && next != ']') {
    opened_[last_ == '[' ? 1 : 0] = lines ? 1 : 0;
    SetLines(depth_ - 1, lines);
  } else if (last_ == ',' && depth_ != 0) {
    if (!lines)
      comma_ = gap_;
    else if (!blank)
      trail_ = gap_.substr(0, line);
    SetLines(depth_ - 1, lines);
  } else {
    return;
  }
  if (!lines || blank || last_ == ':' || depth_ == 0)
    return;
  const auto width = gap_.size() - line - 1;
  if (width != 0 && width % depth_ == 0)
    indent_ = gap_.substr(line + 1, width / depth_);
}

JsonConstraint::State JsonLayout::Follow(const JsonConstraint& grammar,
                                         const JsonConstraint::State& state,
                                         unsigned char byte) {
  auto next = grammar.Advance(state, byte);
  if (next.empty())
    return next;
  const auto value = grammar.OpenValue(state);
  if (!value.open)
    holds_tags_ = false;
  else if (!value.end.empty() &&
           static_cast<unsigned char>(value.end.front()) != byte)
    holds_tags_ = true;
  Observe(byte, grammar.AdmitsLayout(state), grammar.AdmitsLayout(next));
  return next;
}

void JsonLayout::Observe(unsigned char byte, bool before, bool after) {
  if (before && IsLayoutByte(byte)) {
    if (gap_.size() < kMaxGap)
      gap_ += static_cast<char>(byte);
    return;
  }
  if (before)
    CloseGap(byte);
  gap_.clear();
  last_ = 0;
  if ((byte == '{' || byte == '[') && after) {
    ++depth_;
    SetLines(depth_ - 1, false);
    last_ = byte;
  } else if (before && (byte == '}' || byte == ']')) {
    depth_ -= depth_ != 0 ? 1 : 0;
  } else if (before && (byte == ',' || byte == ':')) {
    last_ = byte;
  }
}

std::optional<std::string> JsonLayout::Gap(unsigned char next) const {
  const bool closing = next == '}' || next == ']';
  const bool broken = gap_.find('\n') != std::string::npos;
  std::string expected;
  if (last_ == '{' || last_ == '[') {
    const std::size_t kind = last_ == '[' ? 1 : 0;
    const auto seen = opened_[kind] >= 0 ? opened_[kind] : opened_[1 - kind];
    if (!closing && (broken || seen > 0))
      expected = Line(depth_);
  } else if (last_ == ':') {
    expected = colon_;
  } else if (depth_ != 0 && last_ == ',') {
    expected = broken || Lines(depth_ - 1) ? trail_ + Line(depth_) : comma_;
  } else if (depth_ != 0 && closing && (broken || Lines(depth_ - 1))) {
    expected = Line(depth_ - 1);
  }
  if (expected.starts_with(gap_))
    return expected.substr(gap_.size());
  const auto line = gap_.rfind('\n');
  const auto start = expected.find('\n');
  if (!broken || start == std::string::npos || gap_.find('\n') != line)
    return std::nullopt;
  const auto written = std::string_view(gap_).substr(line);
  const auto usual = std::string_view(expected).substr(start);
  if (usual.starts_with(written))
    return std::string(usual.substr(written.size()));
  // Tokenizers keep the last space of an indentation for the word after it, so
  // an odd width that has outgrown the known indentation is one short.
  return written.size() % 2 == 0 && written.back() == ' ' ? " " : "";
}

std::string ForcedText(const JsonConstraint& grammar,
                       JsonConstraint::State state, std::size_t max_bytes) {
  std::string text;
  while (text.size() < max_bytes && !state.empty() &&
         !grammar.Complete(state)) {
    const auto next = grammar.Next(state);
    if (next.many || next.layout || next.value < 0)
      break;
    state = grammar.Advance(state, static_cast<unsigned char>(next.value));
    if (state.empty())
      break;
    text += static_cast<char>(next.value);
  }
  return text;
}

ExpectedText LikelyText(const JsonConstraint& grammar,
                        JsonConstraint::State* state, JsonLayout* layout,
                        std::size_t max_bytes) {
  ExpectedText expected;
  auto& text = expected.text;
  bool guessed = false;
  while (text.size() < max_bytes && !state->empty() &&
         !grammar.Complete(*state)) {
    const auto next = grammar.Next(*state);
    std::string add;
    if (next.layout) {
      auto gap =
          layout->Gap(next.many ? 0 : static_cast<unsigned char>(next.value));
      if (!gap)
        break;
      add = std::move(*gap);
    }
    if (!next.many && next.value >= 0) {
      add += static_cast<char>(next.value);
    } else if (next.many && !next.layout) {
      const auto value = grammar.OpenValue(*state);
      add = value.start;
      if (add.empty() && !layout->HoldsTags()) {
        add = value.end.substr(0, 1);
        guessed = guessed || !add.empty();
      }
    }
    if (add.empty())
      break;
    for (const unsigned char byte : add) {
      auto advanced = layout->Follow(grammar, *state, byte);
      if (advanced.empty())
        return expected;
      *state = std::move(advanced);
      text += static_cast<char>(byte);
      if (!guessed)
        expected.fixed = text.size();
    }
    // A gap in front of an open choice is as far as this can see.
    if (next.many && next.layout)
      break;
  }
  return expected;
}

GrammarProposal ProposeFromGrammar(const TokenConstraint& constraint,
                                   JsonConstraint::State state,
                                   JsonLayout layout,
                                   std::span<const std::uint32_t> drafted,
                                   std::size_t max_tokens) {
  const auto& grammar = *constraint.grammar;
  const auto& vocabulary = *constraint.vocabulary;
  GrammarProposal proposal;
  for (const auto token : drafted) {
    if (token >= vocabulary.size() || !vocabulary.Allows(grammar, state, token))
      break;
    ++proposal.legal;
    if (vocabulary.piece(token).stop)
      return proposal;
    state = vocabulary.Accept(grammar, state, token, &layout);
  }
  if (max_tokens == 0)
    return proposal;
  const auto expected = LikelyText(grammar, &state, &layout, kMaxDraftBytes);
  const auto& text = expected.text;
  if (text.empty())
    return proposal;
  // Encode one byte past the text and keep the tokens that end inside it: the
  // last token may otherwise be one that a real reply never ends there, such
  // as the space of ` true`. Text cut at the limit goes on with a known byte.
  const int following = FollowingByte(grammar, state);
  const auto keep = [&](const std::vector<std::uint32_t>& tokens) {
    std::size_t offset = 0;
    for (const auto token : tokens) {
      if (proposal.tokens.size() == max_tokens || token >= vocabulary.size())
        break;
      const auto& piece = vocabulary.piece(token);
      if (piece.stop || piece.text.empty() ||
          text.compare(offset, piece.text.size(), piece.text) != 0 ||
          offset + piece.text.size() > text.size())
        break;
      proposal.tokens.push_back(token);
      offset += piece.text.size();
      if (offset <= expected.fixed)
        ++proposal.fixed;
    }
  };
  if (constraint.encode) {
    auto sample = text;
    if (following >= 0)
      sample += static_cast<char>(following);
    keep(constraint.encode(sample));
  }
  // No encoder, or one that starts every text with a token of its own.
  if (proposal.tokens.empty())
    keep(vocabulary.LongestTokens(text, following));
  return proposal;
}

}  // namespace superroc::sampling
