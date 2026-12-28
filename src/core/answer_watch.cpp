#include "src/core/answer_watch.hpp"

#include <algorithm>
#include <stdexcept>

namespace superroc::sampling {
namespace {

constexpr char kArrow = 1;
constexpr char kOther = 2;
constexpr char kSpace = ' ';
// Any white space but a single space.
constexpr char kBlank = '\n';
constexpr std::uint32_t kFirstLetter = 1U << 24;

bool PredictStableChoice(std::uint32_t times, bool changed, bool direct,
                         std::uint64_t at, std::uint64_t span) noexcept {
  // Logistic regression fitted on 389 prefix events from 19 questions.
  // Predict agreement with the eventual answer, not correctness. Log odds
  // scaled by 1000 avoid a sigmoid. 2945 is approximately log(19) * 1000.
  const int repeats = static_cast<int>(std::min(times - 1, 3U));
  const int late = at >= 1000;
  const int sustained = span >= 1000;
  return 445 + 1267 * repeats - 842 * changed + 482 * direct + 249 * late +
             245 * sustained >=
         2945;
}

bool IsDigit(char32_t c) noexcept {
  return c >= U'0' && c <= U'9';
}

// A repeated first operand does not confirm a whole-number answer.
bool IsNumericOperator(char32_t c) noexcept {
  return c == U'+' || c == U'-' || c == U'*' || c == U'/' || c == U'^' ||
         c == U'=' || c == U'<' || c == U'>' || c == 0xD7 || c == 0xF7 ||
         c == 0x2044 || c == 0x2215 || c == 0x2013 || c == 0x2212;
}

bool IsSmall(char32_t c) noexcept {
  return c >= U'a' && c <= U'z';
}

bool IsHorizontalBlank(char32_t c) noexcept {
  return c == U' ' || c == U'\t' || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}

bool IsBlank(char32_t c) noexcept {
  return IsHorizontalBlank(c) || (c >= 0x0A && c <= 0x0D) ||
         (c >= 0x1C && c <= 0x1F) || c == 0x85 || c == 0x2028 || c == 0x2029;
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

// The decider needs a word boundary before a cue. Otherwise "also B"
// matches "so B". Preserve the operator watch's original suffix matching.
bool CueStartsWord(ReasoningDecider mode, char before) noexcept {
  return mode == ReasoningDecider::kOff ||
         !IsWord(static_cast<unsigned char>(before));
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

std::uint8_t DeciderChoices(std::string_view question) noexcept {
  // Require a single-letter reply contract and a contiguous list of choices.
  const auto tail = question.find_last_not_of(" \t\r\n");
  if (tail == std::string_view::npos ||
      !question.substr(0, tail + 1).ends_with("\nAnswer: <letter>") ||
      question.find('`') != std::string_view::npos ||
      question.find("~~~") != std::string_view::npos)
    return 0;
  std::uint8_t count = 0;
  while (!question.empty()) {
    const auto end = question.find('\n');
    const auto line = question.substr(0, end);
    // A partial list could let the decider close on the wrong option.
    const std::string_view marks = count == 0 ? "." : ".):]";
    const auto first = line.find_first_not_of(" \t");
    if (first != std::string_view::npos && line.size() - first >= 2 &&
        line[first] >= 'A' && line[first] <= 'Z' &&
        marks.find(line[first + 1]) != std::string_view::npos &&
        (line.size() == first + 2 || line[first + 2] == ' ' ||
         line[first + 2] == '\t' || line[first + 2] == '\r')) {
      if (first != 0 || line[0] != 'A' + count || count >= 10 ||
          line.substr(1, 2) != ". " ||
          line.find_first_not_of(" \t\r", 3) == std::string_view::npos)
        return 0;
      ++count;
    }
    if (end == std::string_view::npos)
      break;
    question.remove_prefix(end + 1);
  }
  return count >= 2 ? count : 0;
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

// Recognize an explicitly introduced example in prose or an object.
// A quoted answer or an ordinary answer field can be a real choice.
bool AnswerScanner::StartsQuotedExample() const noexcept {
  std::size_t back = 0;
  SkipBlank(&back);
  if (Tail(back) == ',' || Tail(back) == ':') {
    auto at = back + 1;
    SkipBlank(&at);
    if (Match("xample", &at) && (Tail(at) == 'e' || Tail(at) == 'E') &&
        !IsWord(static_cast<unsigned char>(Tail(at + 1))))
      return true;
  }
  if (!Match(":", &back))
    return false;
  SkipBlank(&back);
  if (!Match("\"example\"", &back))
    return false;
  SkipBlank(&back);
  return Tail(back) == '{' || Tail(back) == ',';
}

void AnswerScanner::ReadCharacter(char32_t c) noexcept {
  if (example_ != Example::kOutside) {
    // Raw control characters end malformed strings. Backslash escapes and
    // the string itself may span token boundaries.
    if (c < 0x20 || (c == U'"' && example_ != Example::kEscape))
      example_ = Example::kOutside;
    else if (c == U'\\' && example_ != Example::kEscape)
      example_ = Example::kEscape;
    else
      example_ = Example::kString;
    ++read_;
    return;
  }
  if (c == U'"' && rule_.decider != ReasoningDecider::kOff &&
      StartsQuotedExample()) {
    example_ = Example::kString;
    Append(kOther);
    ++read_;
    return;
  }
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
  const bool question = c == U'?' || c == 0xFF1F || c == 0x061F;
  switch (open_) {
    case Open::kNone:
      return;
    case Open::kLetter:
      if (!closed_ && ((c == U'*' && marks_ < 2) || c == U')')) {
        ++marks_;
        closed_ = c == U')';
        end_ = read_ + 1;
        return;
      }
      if (rule_.decider != ReasoningDecider::kOff) {
        // The end of a token is not a sentence boundary. A longer word
        // beginning with a choice letter is not a proposal at all.
        if (IsWord(c) && !question) {
          open_ = Open::kNone;
          return;
        }
        // Wait for the word boundary: "Wrong answer: Banana" does not
        // reject choice B.
        if (rejected_answer_) {
          DiscardChoice();
          return;
        }
        confirmation_size_ = 0;
        open_ = Open::kConfirmation;
      } else {
        if (!IsStop(c))
          open_ = Open::kNone;
        else if (value_ == kFirstLetter && marks_ == 0 && IsBlank(c))
          open_ = Open::kArticle;
        else
          State(question);
        return;
      }
      [[fallthrough]];
    case Open::kConfirmation: {
      // Confirm only complete clauses. Treat ambiguous or rejected choices
      // as a break in the streak, even when split across several tokens.
      constexpr std::string_view allowed[] = {"is correct", "is right",
                                              "is the answer"};
      const std::string_view text(confirmation_.data(), confirmation_size_);
      if (question || c == U'.' || c == U'!' || c == 0x3002 || c == 0xFF01 ||
          c == 0xFF0E) {
        bool complete = text.empty();
        for (const auto phrase : allowed)
          complete |= phrase == text;
        if (complete) {
          State(question);
          return;
        }
      } else if (IsBlank(c)) {
        if (text.empty() || text.back() == ' ')
          return;
        c = U' ';
      } else if (c >= U'A' && c <= U'Z') {
        c += U'a' - U'A';
      }
      if (confirmation_size_ < confirmation_.size()) {
        for (const auto phrase : allowed) {
          if (phrase.size() > text.size() && phrase.starts_with(text) &&
              c == static_cast<char32_t>(phrase[text.size()])) {
            confirmation_[confirmation_size_++] = static_cast<char>(c);
            return;
          }
        }
      }
      DiscardChoice();
      return;
    }
    case Open::kArticle:
      // The legacy operator watch uses bounded lookahead for the article.
      if (IsSmall(c))
        open_ = Open::kNone;
      else if (!IsBlank(c) || ++marks_ == 2)
        State(question);
      return;
    case Open::kDigits:
      if (IsDigit(c)) {
        // More than six digits are no answer.
        if (++digits_ > 6) {
          DiscardNumber();
          return;
        }
        value_ = value_ * 10 + static_cast<std::uint32_t>(c - U'0');
        end_ = read_ + 1;
      } else if (c == U'.' || c == U',' || c == U':') {
        open_ = Open::kSeparator;
      } else if (IsHorizontalBlank(c)) {
        open_ = Open::kNumberSpace;
      } else if (c == U'*' && Tail(digits_) == '*') {
        open_ =
            Tail(digits_ + 1) == '*' ? Open::kNumberBold : Open::kNumberSpace;
      } else if (question || IsWord(c) || IsNumericOperator(c)) {
        DiscardNumber();
      } else {
        State();
      }
      return;
    case Open::kNumberBold:
      if (c == U'*')
        open_ = Open::kNumberSpace;
      else
        DiscardNumber();
      return;
    case Open::kNumberSpace:
      if (IsHorizontalBlank(c))
        return;
      if (question || IsDigit(c) || IsNumericOperator(c) || c == U':' ||
          c == U'x' || c == U'X')
        DiscardNumber();
      else
        State();
      return;
    case Open::kSeparator:
      if (IsDigit(c) || question)
        DiscardNumber();
      else
        State();
      return;
  }
}

void AnswerScanner::DiscardChoice() noexcept {
  open_ = Open::kNone;
  current_ = UINT32_MAX;
  changed_ |= times_ != 0;
  times_ = 0;
  statements_ = 0;
}

// A different or uncertain number breaks a run of matching statements.
void AnswerScanner::DiscardNumber() noexcept {
  open_ = Open::kNone;
  current_ = UINT32_MAX;
  times_ = 0;
}

// The answer `value_` was stated and ends at `end_`.
void AnswerScanner::State(bool question) noexcept {
  open_ = Open::kNone;
  if (value_ != current_) {
    changed_ |= times_ != 0;
    first_at_ = end_;
    current_ = value_;
    statements_ = 0;
    times_ = 1;
    counted_at_ = end_;
  } else if (end_ - counted_at_ >= rule_.gap) {
    ++times_;
    counted_at_ = end_;
  } else
    return;
  if (rule_.decider != ReasoningDecider::kOff) {
    // Preserve the fitted cue history. A question cannot trigger a decision
    // or satisfy the minimum number of spaced statements for this choice.
    if (question)
      return;
    ++statements_;
    // Observe only, once per counted statement. The score saturates at four.
    if (rule_.decider == ReasoningDecider::kObserve && statements_ > peak_ &&
        peak_ < 4)
      peak_ = static_cast<std::uint8_t>(statements_);
    // Never act on a first mention, an unlisted option or the pronoun I.
    met_ = times_ >= rule_.times && statements_ >= rule_.times &&
           value_ - kFirstLetter < rule_.choices &&
           (value_ != kFirstLetter + 8 || explicit_answer_) &&
           PredictStableChoice(times_, changed_, explicit_answer_, end_,
                               end_ - first_at_);
    return;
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

bool AnswerScanner::AnswerWord(std::size_t back, bool number,
                               std::size_t* before) const noexcept {
  const auto answer = [&](std::size_t at) {
    if (!Match("nswer", &at) || (Tail(at) != 'a' && Tail(at) != 'A') ||
        !CueStartsWord(rule_.decider, Tail(at + 1)))
      return false;
    if (before)
      *before = at + 1;
    return true;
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

// Read one space-separated modifier backwards within the fixed tail.
bool AnswerScanner::TakeWord(std::string_view word,
                             std::size_t* back) const noexcept {
  auto at = *back;
  SkipBlank(&at);
  if (at == *back)
    return false;
  for (std::size_t i = word.size(); i != 0; --i) {
    char c = Tail(at++);
    if (c >= 'A' && c <= 'Z')
      c += 'a' - 'A';
    if (c != word[i - 1])
      return false;
  }
  if (!CueStartsWord(rule_.decider, Tail(at)))
    return false;
  *back = at;
  return true;
}

bool AnswerScanner::RejectsAnswer(std::size_t before) const noexcept {
  const auto take = [&](std::string_view word) {
    return TakeWord(word, &before);
  };
  if (take("wrong") || take("incorrect") || take("false") || take("invalid") ||
      take("rejected"))
    return true;
  // "not the correct answer", "not a valid answer", "not an answer".
  if (!take("correct"))
    take("valid");
  if (!take("the") && !take("an"))
    take("a");
  return take("not");
}

bool AnswerScanner::LetterMayFollow() noexcept {
  explicit_answer_ = false;
  rejected_answer_ = false;
  std::size_t back = 0;
  while (back < 3 && Tail(back) == '*')
    ++back;
  if (back == 3)
    return false;
  if (Tail(back) == '(')
    ++back;
  auto modifier = back;
  SkipBlank(&back);
  if (Tail(back) == ':') {
    // "answer:" may have one more colon behind it.
    ++back;
    SkipBlank(&back);
  }
  std::size_t before = 0;
  explicit_answer_ = AnswerWord(back, false, &before);
  if (explicit_answer_) {
    rejected_answer_ =
        rule_.decider != ReasoningDecider::kOff && RejectsAnswer(before);
    return true;
  }
  if (rule_.decider != ReasoningDecider::kOff && TakeWord("not", &modifier)) {
    SkipBlank(&modifier);
    if (AnswerWord(modifier, false)) {
      rejected_answer_ = true;
      return true;
    }
  }
  if (Tail(back) == kArrow)
    return true;
  if (auto at = back; Match("=>", &at))
    return true;
  for (const std::string_view word : {"so", "choose", "pick", "choice",
                                      "option", "thus", "hence", "therefore"}) {
    auto at = back;
    if (!Match(word.substr(1), &at) ||
        (Tail(at) != word[0] && Tail(at) != word[0] - 'a' + 'A'))
      continue;
    if (rule_.decider == ReasoningDecider::kOff)
      return true;
    // "I choose B" is a cue. "I don't choose B" and "wrong option B"
    // are not. Accept a bare cue or a first-person subject.
    ++at;
    if (!CueStartsWord(rule_.decider, Tail(at)))
      return false;
    SkipBlank(&at);
    if (!IsWord(static_cast<unsigned char>(Tail(at))))
      return true;
    for (const auto subject : {"I", "we", "We"}) {
      auto before = at;
      if (Match(subject, &before) && CueStartsWord(rule_.decider, Tail(before)))
        return true;
    }
    return false;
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
