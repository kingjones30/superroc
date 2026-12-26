#include "src/core/answer_watch.hpp"

#include <stdexcept>

namespace superroc::sampling {
namespace {

constexpr char kArrow = 1;
constexpr char kOther = 2;
constexpr char kSpace = ' ';
// Any white space but a single space.
constexpr char kBlank = '\n';
constexpr std::uint32_t kFirstLetter = 1U << 24;

bool IsDigit(char32_t c) noexcept {
  return c >= U'0' && c <= U'9';
}

bool IsSmall(char32_t c) noexcept {
  return c >= U'a' && c <= U'z';
}

bool IsBlank(char32_t c) noexcept {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 ||
         c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}

// Whether a number in front of `c` goes on: "12th", "3x" and "5π" are no
// whole numbers. Beyond Latin-1 everything is a letter except the blocks of
// punctuation, signs, arrows and pictures.
bool IsWord(char32_t c) noexcept {
  if (c < 0x80)
    return IsDigit(c) || IsSmall(c) || (c >= U'A' && c <= U'Z') || c == U'_';
  if (c < 0x100)
    return c >= 0xC0 ? c != 0xD7 && c != 0xF7
                     : c == 0xAA || c == 0xB2 || c == 0xB3 || c == 0xB5 ||
                           c == 0xB9 || c == 0xBA || (c >= 0xBC && c <= 0xBE);
  return !((c >= 0x2010 && c <= 0x206F) || (c >= 0x20A0 && c <= 0x20CF) ||
           (c >= 0x2190 && c <= 0x245F) || (c >= 0x2500 && c <= 0x2775) ||
           (c >= 0x2794 && c <= 0x2BFF) || (c >= 0x3001 && c <= 0x3004) ||
           (c >= 0x3008 && c <= 0x3020) || (c >= 0xFF01 && c <= 0xFF0F) ||
           (c >= 0xFF1A && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) ||
           (c >= 0xFF5B && c <= 0xFF65) || (c >= 0x1F000 && c <= 0x1FAFF) ||
           c == 0xFFFD || IsBlank(c));
}

bool IsStop(char32_t c) noexcept {
  return c == U'.' || c == U',' || c == U';' || c == U':' || c == U'!' ||
         c == U'?' || IsBlank(c);
}

}  // namespace

ReasoningAnswerRule ParseReasoningAnswerRule(std::string_view text) {
  const auto fail = [&] {
    throw std::invalid_argument(
        "SUPERROC_REASONING_ANSWER_WATCH=\"" + std::string(text) +
        "\" is malformed: want <times>:<gap> with 2 to 100 times and a gap of "
        "at most 1000000 characters, for example \"3:200\"");
  };
  std::uint32_t parts[2] = {0, 0};
  std::size_t field = 0;
  bool digits = false;
  for (const char c : text) {
    if (c == ':' && digits && field == 0) {
      field = 1;
      digits = false;
      continue;
    }
    if (c < '0' || c > '9')
      fail();
    parts[field] = parts[field] * 10 + static_cast<std::uint32_t>(c - '0');
    if (parts[field] > 1000000)
      fail();
    digits = true;
  }
  if (field != 1 || !digits || parts[0] < 2 || parts[0] > 100)
    fail();
  return {.times = parts[0], .gap = parts[1]};
}

bool OffersLetteredChoices(std::string_view question) noexcept {
  // Where a line begins with `letter` and `mark`, from `from` on. Inside a line
  // they may be anything: the points of a drawing, the end of a sentence.
  const auto choice = [&](char letter, char mark, std::size_t from) {
    for (std::size_t i = question.find(letter, from);
         i != std::string_view::npos; i = question.find(letter, i + 1)) {
      const auto front = question.find_last_not_of(" \t*([-", i - 1);
      std::size_t behind = i + 1;
      while (behind < question.size() && question[behind] == '*')
        ++behind;
      if (behind < question.size() && question[behind] == mark &&
          (i == 0 || front == std::string_view::npos ||
           question[front] == '\n'))
        return i;
    }
    return std::string_view::npos;
  };
  for (const char mark : {'.', ')', ':', ']'}) {
    const auto first = choice('A', mark, 0);
    if (first != std::string_view::npos &&
        choice('B', mark, first + 1) != std::string_view::npos)
      return true;
  }
  return false;
}

bool AnswerScanner::Read(std::string_view piece) noexcept {
  if (met_ || rule_.times == 0)
    return met_;
  for (const char byte : piece) {
    const auto c = static_cast<unsigned char>(byte);
    if (c < 0x80) {
      missing_ = 0;
      ReadCharacter(c);
    } else if (c >= 0xC0) {
      missing_ = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
      partial_ = c & (0x3FU >> missing_);
    } else if (missing_ != 0) {
      partial_ = partial_ << 6 | (c & 0x3FU);
      if (--missing_ == 0)
        ReadCharacter(partial_);
    }
    if (met_)
      break;
  }
  return met_;
}

void AnswerScanner::Append(char c) noexcept {
  tail_[tail_size_++ % tail_.size()] = c;
}

void AnswerScanner::ReadCharacter(char32_t c) noexcept {
  if (open_ != Open::kNone) {
    Settle(c);
    if (met_)
      return;
  }
  const bool blank = IsBlank(c);
  if (blank && tail_size_ != 0 && (Tail(0) == kSpace || Tail(0) == kBlank)) {
    tail_[(tail_size_ - 1) % tail_.size()] = kBlank;
    ++read_;
    return;
  }
  if (open_ == Open::kNone) {
    if (c >= U'A' && c <= U'J') {
      if ((rule_.kinds & ReasoningAnswerRule::kLetters) != 0 &&
          LetterMayFollow()) {
        open_ = Open::kLetter;
        marks_ = 0;
        closed_ = false;
        value_ = kFirstLetter + static_cast<std::uint32_t>(c - U'A');
        end_ = read_ + 1;
      }
    } else if (IsDigit(c) &&
               (rule_.kinds & ReasoningAnswerRule::kNumbers) != 0 &&
               !IsDigit(static_cast<unsigned char>(Tail(0))) &&
               NumberMayFollow()) {
      open_ = Open::kDigits;
      digits_ = 1;
      value_ = static_cast<std::uint32_t>(c - U'0');
      end_ = read_ + 1;
    }
  }
  Append(blank         ? (c == U' ' ? kSpace : kBlank)
         : c == 0x2192 ? kArrow
         : c < 0x80    ? static_cast<char>(c)
                       : kOther);
  ++read_;
}

// `c` stands behind a possible answer.
void AnswerScanner::Settle(char32_t c) noexcept {
  switch (open_) {
    case Open::kNone:
      return;
    case Open::kLetter:
      if (!closed_ && ((c == U'*' && marks_ < 2) || c == U')')) {
        ++marks_;
        closed_ = c == U')';
        end_ = read_ + 1;
      } else if (!IsStop(c)) {
        open_ = Open::kNone;
      } else if (value_ == kFirstLetter && marks_ == 0 && IsBlank(c)) {
        open_ = Open::kArticle;
      } else {
        State();
      }
      return;
    case Open::kArticle:
      if (IsSmall(c))
        open_ = Open::kNone;
      else if (!IsBlank(c) || ++marks_ == 2)
        State();
      return;
    case Open::kDigits:
      if (IsDigit(c)) {
        // More than six digits are no answer.
        if (++digits_ > 6) {
          open_ = Open::kNone;
          return;
        }
        value_ = value_ * 10 + static_cast<std::uint32_t>(c - U'0');
        end_ = read_ + 1;
      } else if (c == U'.') {
        open_ = Open::kPoint;
      } else if (IsWord(c)) {
        open_ = Open::kNone;
      } else {
        State();
      }
      return;
    case Open::kPoint:
      if (IsDigit(c))
        open_ = Open::kNone;
      else
        State();
      return;
  }
}

// The answer `value_` was stated and ends at `end_`.
void AnswerScanner::State() noexcept {
  open_ = Open::kNone;
  if (value_ != current_) {
    current_ = value_;
    times_ = 1;
    counted_at_ = end_;
  } else if (end_ - counted_at_ >= rule_.gap) {
    ++times_;
    counted_at_ = end_;
  }
  met_ = times_ >= rule_.times;
}

bool AnswerScanner::Match(std::string_view word,
                          std::size_t* back) const noexcept {
  for (std::size_t i = 0; i < word.size(); ++i)
    if (Tail(*back + i) != word[word.size() - 1 - i])
      return false;
  *back += word.size();
  return true;
}

void AnswerScanner::SkipBlank(std::size_t* back) const noexcept {
  if (Tail(*back) == kSpace || Tail(*back) == kBlank)
    ++*back;
}

bool AnswerScanner::AnswerWord(std::size_t back, bool number) const noexcept {
  const auto answer = [&](std::size_t at) {
    return Match("nswer", &at) && (Tail(at) == 'a' || Tail(at) == 'A');
  };
  if (answer(back))
    return true;
  if (auto at = back; number && Match("boxed{", &at))
    return true;
  if (auto at = back; Match(":", &at))
    return answer(at);
  if (auto at = back; number && Match("=", &at)) {
    SkipBlank(&at);
    return answer(at);
  }
  for (const std::string_view word : {"is", "would be", "should be", "seems"}) {
    auto at = back;
    if ((number && word == "seems") || !Match(word, &at))
      continue;
    const auto blank = at;
    SkipBlank(&at);
    return at != blank && answer(at);
  }
  return false;
}

bool AnswerScanner::LetterMayFollow() const noexcept {
  std::size_t back = 0;
  while (back < 3 && Tail(back) == '*')
    ++back;
  if (back == 3)
    return false;
  if (Tail(back) == '(')
    ++back;
  SkipBlank(&back);
  if (Tail(back) == ':') {
    // "answer:" may have one more colon behind it.
    ++back;
    SkipBlank(&back);
  }
  if (Tail(back) == kArrow || AnswerWord(back, false))
    return true;
  if (auto at = back; Match("=>", &at))
    return true;
  for (const std::string_view word : {"so", "choose", "pick", "choice",
                                      "option", "thus", "hence", "therefore"}) {
    auto at = back;
    if (Match(word.substr(1), &at) &&
        (Tail(at) == word[0] || Tail(at) == word[0] - 'a' + 'A'))
      return true;
  }
  return false;
}

bool AnswerScanner::NumberMayFollow() const noexcept {
  std::size_t back = 0;
  if (auto at = back; Match("boxed{", &at))
    return true;
  while (back < 3 && Tail(back) == '*')
    ++back;
  if (back == 3)
    return false;
  if (Tail(back) == '$')
    ++back;
  SkipBlank(&back);
  if (Tail(back) == ':') {
    ++back;
    SkipBlank(&back);
  }
  return AnswerWord(back, true);
}

}  // namespace superroc::sampling
