// gemma4_draft_words_test -- the vocabulary rows of the drafter's short head
// (CPU).

#include "src/models/gemma4/draft_words.hpp"

#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace {

using superroc::models::gemma4::DraftWords;
using Ids = std::vector<std::int32_t>;

constexpr std::size_t kVocabulary = 100;
constexpr std::size_t kLimit = 4;
int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL gemma4_draft_words_test: %s\n", what);
    ++failures;
  }
}

/// The rows after a draft step: the waiting words are copied first.
std::vector<std::uint32_t> Step(DraftWords& words) {
  if (!words.Waiting(kLimit).empty())
    words.WaitingCopied();
  return {words.Rows().begin(), words.Rows().end()};
}

DraftWords Fresh() {
  DraftWords words;
  words.Set(Ids{3, 1, 2}, kVocabulary);
  return words;
}

void TestTextJoinsTheList() {
  auto words = Fresh();
  Check(Step(words) == std::vector<std::uint32_t>{3, 1, 2}, "the list as set");
  words.BeginText();
  words.Note(Ids{1, 50, 50, 2, 40, -1, 100});
  Check(words.OnList(50) && words.OnList(3) && !words.OnList(60) &&
            !words.OnList(-1) && !words.OnList(100),
        "a noted word counts as listed before it has a row");
  Check(Step(words) == std::vector<std::uint32_t>{3, 1, 2, 50, 40},
        "new words get the next rows, once");
  words.Note(Ids{60, 61, 62});
  Check(Step(words) == std::vector<std::uint32_t>{3, 1, 2, 60, 61, 62} &&
            !words.OnList(50),
        "too many words: the list starts over with the newest");
  words.Note(Ids{70, 71, 72, 73, 74, 75});
  Check(Step(words) == std::vector<std::uint32_t>{3, 1, 2, 72, 73, 74, 75} &&
            !words.OnList(70) && !words.OnList(60),
        "more than the room at once: the newest of them");
}

void TestOtherTexts() {
  // What a program that read this text alone proposes from.
  const Ids prompt{9, 2, 50, 8};
  const Ids reply{51, 9, 52};
  auto alone = Fresh();
  alone.BeginText();
  alone.Note(prompt);
  const auto first = Step(alone);
  alone.Note(reply);
  const auto later = Step(alone);

  auto words = Fresh();
  words.BeginText();
  words.Note(Ids{50, 60});
  static_cast<void>(Step(words));
  words.Note(Ids{61});  // no draft step after this one
  words.BeginText();
  words.Note(prompt);
  Check(words.OnList(60) && words.OnList(61),
        "the words of an earlier text stay");
  auto kept = words;
  Check(Step(kept) != first, "an earlier text changes the rows");
  words.KeepThisText();
  Check(!words.OnList(60) && !words.OnList(61) && words.OnList(50),
        "the words of the earlier text are gone, the shared one stays");
  Check(Step(words) == first, "the rows of the text alone");
  words.Note(reply);
  Check(Step(words) == later, "and of its reply");

  // The same prompt once more, with nothing new in it.
  words.BeginText();
  words.Note(Ids{1, 2});
  words.KeepThisText();
  Check(words.Waiting(kLimit).empty() && words.Rows().size() == 3,
        "a text of listed words keeps the list as set");
}

void TestNoList() {
  DraftWords words;
  words.BeginText();
  words.Note(Ids{5});
  words.KeepThisText();
  Check(
      words.Rows().empty() && words.Waiting(kLimit).empty() && !words.OnList(5),
      "without a list there is nothing to join");
}

}  // namespace

int main() {
  TestTextJoinsTheList();
  TestOtherTexts();
  TestNoList();
  std::printf("gemma4_draft_words_test %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
