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

void TestWholeNumbersAcrossPieces() {
  const auto check = [](std::string_view text, bool expected) {
    for (std::size_t i = 0; i <= text.size(); ++i) {
      AnswerScanner scanner(
          {.times = 2, .gap = 0, .kinds = ReasoningAnswerRule::kNumbers});
      scanner.Read(text.substr(0, i));
      scanner.Read(text.substr(i));
      Expect(scanner.met() == expected, std::string(text));
    }
  };
  for (auto text :
       {"answer is 1/2. answer is 1/3. ", "answer is 1⁄2. answer is 1⁄3. ",
        "answer is 9*37. answer is 9*39. ",
        "answer is **9*37**. answer is **9*39**. ",
        "answer is **9** + 1. answer is **9** + 2. ",
        "answer is 9 × 37. answer is 9 × 39. ",
        "answer is 12 / 3. answer is 12 / 4. ",
        "answer is 21 + 3. answer is 21 + 4. ",
        "answer is 15 ÷ 3. answer is 15 ÷ 5. ",
        "answer is 24 ? answer is 24 ? ",
        "answer is 4\u202F800. answer is 4\u202F700. ",
        "answer is 24. answer is 24 + 5. answer is 24. ",
        "answer is 12:45. answer is 12:50. ",
        "answer is 1,700. answer is 1,100. ", "answer is 4:7. answer is 4:9. ",
        "answer is 152? answer is 152? ", "answer is 17–20. answer is 17–19. ",
        "answer is 23. answer is 23.4. answer is 23. ",
        "answer is 23. answer is 1234567. answer is 23. "})
    check(text, false);
  check("answer is 152, and the answer is 152: yes.", true);
  check("answer is 12:30. answer is 7. answer is 7. ", true);
  check("answer is **17**. answer is **17**. ", true);
  check("answer is 24 hours. answer is 24 hours. ", true);
  check("answer is 45 \nanswer is 45 \n", true);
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

void TestDecider() {
  using superroc::sampling::DeciderChoices;
  const auto options =
      DeciderChoices("Which?\nA. red\nB. blue\nC. black\n\nAnswer: <letter>\n");
  Expect(options == 3, "count the offered choices");
  for (const auto text : {"A. one\nB. two", "Answer: <letter>",
                          "A. one\nC. two\nAnswer: <letter>",
                          "A. one\nB. two\nAnswer: <letter>\nExplain.",
                          "A. one\nB. two\n```code```\nAnswer: <letter>"})
    Expect(DeciderChoices(text) == 0, "skip free text and malformed choices");

  for (const auto text :
       {"A.   \nB. two\nAnswer: <letter>", "A. one\nB. \t\r\nAnswer: <letter>",
        "A. one\nB. two\nC.\nAnswer: <letter>",
        "A. one\nB. two\nC.\tthree\nAnswer: <letter>",
        "A. one\nB. two\nC) three\nAnswer: <letter>",
        "A. one\nB. two\nC: three\nAnswer: <letter>",
        "A. one\nB. two\nC] three\nAnswer: <letter>",
        "A. one\nB. two\n C. three\nAnswer: <letter>"})
    Expect(DeciderChoices(text) == 0,
           "do not force an answer with an empty or skipped choice");
  Expect(DeciderChoices("A. one\r\nB.  two\r\nAnswer: <letter>\r\n") == 2,
         "allow padding around actual choices");
  Expect(DeciderChoices("Q: Pick one\nA. CA\nB. NY\nAnswer: <letter>") == 2,
         "allow a question label outside the choices");
  Expect(DeciderChoices("U.S. states?\nA. CA\nB. NY\nFinish.\n"
                        "Answer: <letter>") == 2,
         "keep the trailing instruction before the answer format");

  const auto decides = [&](std::string_view text) {
    AnswerScanner scan({.times = 2,
                        .gap = 200,
                        .kinds = ReasoningAnswerRule::kLetters,
                        .decider = superroc::ReasoningDecider::kClose,
                        .choices = options});
    for (const char& c : text)
      if (scan.Read(std::string_view(&c, 1)))
        return true;
    return false;
  };
  const auto gap = std::string(200, ' ');
  const auto b = "Answer: B." + gap;
  const auto d = "Answer: D." + gap;
  AnswerScanner observed({.times = 2,
                          .gap = 200,
                          .kinds = ReasoningAnswerRule::kLetters,
                          .decider = superroc::ReasoningDecider::kObserve,
                          .choices = options});
  Expect(!observed.Read(b + b + "So B is wrong." + gap + b) &&
             observed.choice_peak() == 2 && observed.choice_changed(),
         "a streak broken inside a single piece keeps its peak");
  Expect(observed.Read(b + b + b) && observed.choice_peak() == 4,
         "a new longer run updates the observed peak");
  for (const auto text : {"The evidence rules out A and also B.",
                          "The file labels this a nonanswer: B."}) {
    const auto phrase = text + gap;
    Expect(!decides(phrase + phrase + phrase),
           "a suffix inside a word does not endorse a choice");
  }
  for (const auto text :
       {"Not option B.", "The wrong option B.", "I don't choose B.",
        R"(For example, "Answer: B.")"}) {
    const auto phrase = text + gap;
    Expect(!decides(phrase + phrase + phrase) && !decides(b + b + phrase),
           "modified cues and illustrative answers cannot close thinking");
  }
  for (const auto text :
       {"Wrong answer: B.", "An incorrect Answer: **B**.",
        "The invalid answer is B.", "NOT the answer: B.",
        "Not the correct answer: B.", "Not a valid answer: B.",
        "The answer is not B.", "The answer is NOT (B)."}) {
    const auto no = text + gap;
    Expect(!decides(no + no + no) && !decides(b + b + no + b),
           "a rejected answer label breaks the confirmation streak");
    Expect(decides(b + b + no + b + b + b + b),
           "a fresh streak after rejection still counts");
  }
  for (const auto text :
       {"The correct answer is B.", "My final answer: B.",
        "Knot the answer: B.", "Wrong answer: Banana. Answer: B."}) {
    const auto ok = text + gap;
    Expect(decides(ok + ok + ok), "a valid choice survives unrelated words");
  }
  Expect(States("Wrong answer: B."), "the operator watch is unchanged");
  const auto so = "So B." + gap;
  Expect(decides(so + so + so), "a standalone cue still counts");
  for (const auto text :
       {"So B is not correct.", "Option **C** IS NOT valid."}) {
    const auto reject = text + gap;
    Expect(!decides(reject + reject + reject),
           "repeated elimination is not confirmation");
  }
  Expect(!decides(so + so + "So B\n  is\t not correct." + gap + so),
         "elimination breaks an earlier streak across whitespace");
  for (const auto text :
       {"So B isn't right.", "So B isn’t right.", "So B is wrong.",
        "Option B is incorrect.", "So B can't work.", "So B is never right.",
        "So B seems wrong.", "So B is notable.",
        "So B is correct only if A is false.", "So B is correct?", "So B is?",
        "So B is ？", "So B, however, is wrong.", "So B is rightfully",
        "So B is the answer I would eliminate."}) {
    const auto phrase = text + gap;
    Expect(!decides(phrase + phrase + phrase) && !decides(b + b + phrase),
           "only an unambiguous confirmation can close a thought");
  }
  for (const auto text : {"So B is correct.", "So A is correct.",
                          "So B is the answer!", "Option **C** IS\tRIGHT.",
                          "So B\n   is      correct.", "Answer: B。"}) {
    const auto phrase = text + gap;
    Expect(decides(phrase + phrase + phrase),
           "complete confirmations survive byte splits");
  }
  Expect(!decides(b + b + "So B is correct"),
         "the end of a piece is not the end of a statement");
  Expect(!decides(b + b + "So B is wrong." + gap + b) &&
             decides(b + b + "So B is wrong." + gap + b + b + b + b),
         "a rejection interrupts the streak and a new streak can form");
  for (const auto text : {"Should I choose B?", "Option (B)?!", "So **C**??",
                          "So A   ?", "Answer: B \t?", "So B \uFF1F"}) {
    const auto ask = text + gap;
    Expect(!decides(ask + ask + ask), "a repeated question is not a decision");
  }
  const auto example = R"({"example": "Answer: B."})" + gap;
  Expect(!decides(example + example + example),
         "a quoted JSON example cannot confirm a choice");
  Expect(!decides(example + example + b + b) &&
             decides(example + example + b + b + b),
         "an example supplies no evidence and scanning resumes after it");
  const auto escaped =
      R"({"id":1, "example" : "He said \"Answer: B.\" here."})" + gap;
  Expect(!decides(b + b + escaped), "an escaped quote stays in the example");
  for (const auto text :
       {R"("Answer: B.")", R"({"answer": "Answer: B."})", "Answer: **B**."}) {
    const auto phrase = text + gap;
    Expect(decides(phrase + phrase + phrase), "formatted answers count");
  }
  Expect(States(example), "the operator watch retains its example behavior");
  const auto ask = "Should I choose B?" + gap;
  Expect(!decides(b + b + ask), "a question cannot trigger a decision");
  Expect(!decides(ask + ask + b), "questions cannot supply a second statement");
  Expect(decides(ask + ask + b + b), "two later statements can confirm B");
  Expect(States("Should I choose B?"), "the legacy answer watch is unchanged");
  Expect(!decides(b + b) && decides(b + b + b), "a stable choice");
  Expect(!decides("Answer: A." + gap + b + b + b),
         "a recent change lowers the score below threshold");
  Expect(decides("Answer: A." + gap + b + b + b + b),
         "further confirmation overcomes an earlier change");
  Expect(!decides(d + d + d + d), "a choice outside the list is ignored");
  Expect(!decides("Answer: B. Answer: B. Answer: B. Answer: B."),
         "nearby repetitions do not count");
}

}  // namespace

int main() {
  TestWhatCountsAsStated();
  TestWholeNumbersAcrossPieces();
  TestTimesAndGap();
  TestParsing();
  TestLetteredChoices();
  TestTokenTexts();
  TestDecider();
  std::cout << "answer_watch_test passed\n";
}
