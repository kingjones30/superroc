#include "src/core/answer_watch.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using superroc::sampling::AnswerScanner;
using superroc::sampling::ParseReasoningAnswerRule;
using superroc::sampling::ReasoningAnswerRule;
using superroc::sampling::TokenTexts;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

// Whether `text` states an answer: said twice, it meets a rule of two.
bool States(std::string_view text) {
  AnswerScanner scan({.times = 2, .gap = 0});
  const std::string twice =
      std::string(text) + "\n--\n" + std::string(text) + "\n--\n";
  return scan.Read(twice);
}

void TestWhatCountsAsStated() {
  for (const std::string_view text : {"So the answer is B.",
                                      "answer: C",
                                      "Answer : D, then",
                                      "the answer would be (E)",
                                      "answer should be **F**!",
                                      "Thus G",
                                      "=> H\n",
                                      "\xE2\x86\x92 J ",
                                      "I choose A, clearly",
                                      "pick\n\n  A. Yes",
                                      "Answer: **A** is",
                                      "option (B) then",
                                      "so A?",
                                      "answer  \n is \t C;",
                                      "answer is\xC2\xA0"
                                      "D ",
                                      "answer is 42.",
                                      "answer 007 ",
                                      "the answer = $12$",
                                      "\\boxed{588}",
                                      "answer: \\boxed{3}",
                                      "answer would be **17**",
                                      "answer is 5\xC2\xB0",
                                      "answer is 12, and"})
    Expect(States(text), std::string("an answer: ") + std::string(text));
  for (const std::string_view text :
       {"So A man walks in", "thus A  small step", "the answer is unclear",
        "answer is Because", "so K.", "answer ***B***", "option B)x",
        "the answer is 3.14 here", "answer is 1234567 ", "answer 5th",
        "answer 5\xCF\x80 ", "B. is the answer", "42 is the answer",
        "answer ( B )", "answerer 42 ", "boxed 42 "})
    Expect(!States(text), std::string("no answer: ") + std::string(text));
}

// The same answer has to come `times` times in a row, each `gap` characters
// behind the last one that counted, and another one starts over.
void TestTimesAndGap() {
  const std::string say = "The answer is B. ";
  const auto met_at = [](std::string_view text, std::uint32_t times,
                         std::uint32_t gap, std::size_t piece = 1) {
    AnswerScanner scan({.times = times, .gap = gap});
    for (std::size_t at = 0; at < text.size() && !scan.met(); at += piece)
      (void)scan.Read(text.substr(at, piece));
    return scan.met() ? static_cast<std::int64_t>(scan.met_at()) : -1;
  };
  Expect(met_at(say + say + say, 3, 17) == 2 * 17 + 15,
         "the third statement meets the rule at its last character");
  Expect(met_at(say + say + say, 3, 18) == -1,
         "statements closer than the gap do not count");
  Expect(met_at(say + say + say + say + say, 3, 18) == 4 * 17 + 15,
         "the gap counts from the last statement that counted");
  Expect(met_at(say + say + "No, the answer is C. " + say + say, 3, 0) == -1,
         "another answer starts the count again");
  Expect(met_at("answer is 07. answer is 7. ", 2, 0) == 25,
         "leading zeros do not make another number");
  // Characters are counted, not bytes, however the bytes arrive.
  const std::string wide = "\xCF\x80\xE2\x89\x88\xF0\x9F\x98\x80 answer: B, ";
  for (std::size_t piece = 1; piece < 9; ++piece)
    Expect(met_at(wide + wide, 2, 15, piece) == 15 + 13 &&
               met_at(wide + wide, 2, 16, piece) == -1,
           "a character of several bytes counts once");
  // A long run of white space hides nothing in front of it.
  Expect(
      met_at("answer" + std::string(500, ' ') + ": B. answer: B. ", 2, 0) > 0,
      "white space of any length may stand between");
  AnswerScanner off;
  Expect(!off.Read(say + say + say), "no rule never fires");
}

void TestParsing() {
  const auto rule = ParseReasoningAnswerRule("3:200");
  Expect(rule.times == 3 && rule.gap == 200, "a well-formed value parses");
  Expect(ParseReasoningAnswerRule("2:0").gap == 0, "a gap of nothing is one");
  for (const std::string_view bad :
       {"3", "3:", ":200", "1:200", "0:0", "101:5", "3:200:1", "3:1000001",
        "3 :200", "-3:200", "x:200", "3:99999999999999999999", ""}) {
    bool threw = false;
    try {
      (void)ParseReasoningAnswerRule(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw,
           std::string("a malformed value is rejected: ") + std::string(bad));
  }
}

void TestLetteredChoices() {
  using superroc::sampling::OffersLetteredChoices;
  for (const std::string_view question :
       {"Which one?\nA. red\nB. blue\nC. green", "Pick:\n  A) red\n  B) blue",
        "(A) red\n(B) blue", "**A.** red\n**B.** blue", "A: red\nB: blue",
        "- [A] red\n- [B] blue",
        "Rich in vitamin A. Which?\n(A) milk\n(B) salt"})
    Expect(OffersLetteredChoices(question),
           std::string("choices: ") + std::string(question));
  for (const std::string_view question :
       {"", "A", "What is 12 * 13?", "A box holds 3 apples. B holds none.",
        "B. blue\nA. red", "Rich in vitamin A. Why?", "DNA. RNAB.",
        "class A: pass\nclass B: pass", "\\node at (A) {};\n\\node at (B) {};",
        "A. red\nB) blue"})
    Expect(!OffersLetteredChoices(question),
           std::string("no choices: ") + std::string(question));
  // Letters state nothing in a thought about a number, and the reverse.
  const std::string_view letters = "So B. So B. So B. ";
  const std::string_view numbers = "answer is 7. answer is 7. answer is 7. ";
  for (const auto kinds :
       {ReasoningAnswerRule::kLetters, ReasoningAnswerRule::kNumbers}) {
    const ReasoningAnswerRule rule{.times = 3, .gap = 0, .kinds = kinds};
    Expect(AnswerScanner(rule).Read(letters) ==
                   (kinds == ReasoningAnswerRule::kLetters) &&
               AnswerScanner(rule).Read(numbers) ==
                   (kinds == ReasoningAnswerRule::kNumbers),
           "only the asked kind of answer counts");
  }
}

void TestTokenTexts() {
  TokenTexts texts;
  for (const std::string_view text : {"so", "", " B"})
    texts.Add(text);
  Expect(texts.size() == 3 && texts[0] == "so" && texts[1].empty() &&
             texts[2] == " B" && texts[3].empty(),
         "every token has its text, and one outside the vocabulary none");
}

}  // namespace

int main() {
  TestWhatCountsAsStated();
  TestTimesAndGap();
  TestParsing();
  TestLetteredChoices();
  TestTokenTexts();
  std::cout << "answer_watch_test passed\n";
}
