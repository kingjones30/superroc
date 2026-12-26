// The prompt pass check on a small made-up model, right and wrong.

#include "tests/testing/prompt_pass.hpp"

#include <cstdlib>
#include <set>
#include <sstream>

namespace {

using superroc::test::PromptReader;
using superroc::test::PromptTokens;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
  }
}

enum class Fault {
  kNone,
  kLastToken,
  kStateNotCarried,
  kNotANumber,
  kEveryStep,
  kSecondPassNan
};

// Predicts from a decaying sum of what it has read. A pass holds 16 tokens.
struct ToyModel {
  static constexpr std::size_t kVocabulary = 50;
  static constexpr std::size_t kPass = 16;
  Fault fault{Fault::kNone};
  std::vector<float> state = std::vector<float>(kVocabulary, 0.0F);
  bool bad{false};

  void Step(std::uint32_t token) {
    const float keep = fault == Fault::kEveryStep ? 0.5F : 0.9F;
    for (std::size_t i = 0; i < kVocabulary; ++i)
      state[i] = keep * state[i] +
                 static_cast<float>((token * 31 + i * i * 7) % 13) * 0.5F;
  }
  void Read(std::span<const std::uint32_t> tokens) {
    for (std::size_t at = 0; at < tokens.size(); at += kPass) {
      const auto pass = tokens.subspan(at, std::min(kPass, tokens.size() - at));
      if (fault == Fault::kStateNotCarried)
        std::ranges::fill(state, 0.0F);
      for (std::size_t i = 0; i < pass.size(); ++i)
        if (fault != Fault::kLastToken || i + 1 < pass.size())
          Step(pass[i]);
    }
    // NaN only for prompts long enough for a second full pass: with a
    // 16-token pass that is 32 prompt tokens or more.
    bad = fault == Fault::kNotANumber ||
          (fault == Fault::kSecondPassNan && tokens.size() >= 2 * kPass);
  }
  PromptReader Reader() {
    return {.reset =
                [this] {
                  std::ranges::fill(state, 0.0F);
                  bad = false;
                },
            .read = [this](auto tokens) { Read(tokens); },
            .step = [this](std::uint32_t token) { Step(token); },
            .logits =
                [this] {
                  auto logits = state;
                  if (bad)
                    logits[3] = std::numeric_limits<float>::quiet_NaN();
                  return logits;
                }};
  }
};

PromptTokens SomeTokens(std::size_t count, std::uint32_t seed) {
  PromptTokens tokens;
  for (std::size_t i = 0; i < count; ++i)
    tokens.push_back((seed * 17 + static_cast<std::uint32_t>(i * i) * 5) %
                     ToyModel::kVocabulary);
  return tokens;
}

void TestDivergence() {
  const std::vector<float> a = {1.0F, 2.0F, 4.0F};
  const std::vector<float> shifted = {11.0F, 12.0F, 14.0F};
  Expect(superroc::test::LogitDivergence(a, a) == 0, "equal logits");
  Expect(std::abs(superroc::test::LogitDivergence(a, shifted)) < 1e-6,
         "a constant added to all logits changes nothing");
  const std::vector<float> other = {4.0F, 2.0F, 1.0F};
  Expect(superroc::test::LogitDivergence(a, other) > 1, "other predictions");
  const std::vector<float> bad = {1.0F, std::numeric_limits<float>::quiet_NaN(),
                                  4.0F};
  Expect(std::isinf(superroc::test::LogitDivergence(a, bad)),
         "a value that is not a number is no match");
}

void TestTheRule() {
  // The right path of the made-up model is exact.
  constexpr double kLimit = 1e-6;
  std::vector<PromptTokens> prompts;
  for (std::uint32_t i = 0; i < 8; ++i)
    prompts.push_back(SomeTokens(9 + i * 5, i + 1));
  const auto text = SomeTokens(200, 77);
  constexpr std::array<std::size_t, 8> kLengths = {15, 16, 17,  32,
                                                   48, 90, 128, 160};
  for (const auto fault : {Fault::kNone, Fault::kLastToken,
                           Fault::kStateNotCarried, Fault::kNotANumber}) {
    ToyModel reference;
    ToyModel served{.fault = fault};
    std::ostringstream out;
    const auto replies =
        superroc::test::ReferenceReplies(reference.Reader(), prompts);
    const auto beginnings =
        superroc::test::ReferenceBeginnings(reference.Reader(), text, kLengths);
    for (const auto& one : beginnings)
      Expect(one.logits.size() == superroc::test::kFollowingTokens + 1,
             "a prediction at the end and behind every following token");
    // A state that is lost between passes cannot show in prompts of one pass,
    // which is why long prompts are read too.
    Expect(superroc::test::CheckPromptPasses(served.Reader(), beginnings,
                                             kLimit, "text",
                                             out) == (fault == Fault::kNone),
           "long prompts, fault " + std::to_string(static_cast<int>(fault)) +
               "\n" + out.str());
    if (fault != Fault::kStateNotCarried)
      Expect(superroc::test::CheckPromptPasses(served.Reader(), replies, kLimit,
                                               "prompts",
                                               out) == (fault == Fault::kNone),
             "short prompts, fault " + std::to_string(static_cast<int>(fault)) +
                 "\n" + out.str());
  }
}

void TestSecondPassNan() {
  // Eight prompts, of which only the two longest reach a second full pass.
  // The served reader is exact on the six short ones and NaN on the two long
  // ones, so the median over eight stays small and only the finiteness rule
  // fails the check.
  constexpr std::array<std::size_t, 8> kLengths = {8,  10, 12, 14,
                                                   16, 20, 32, 48};
  std::vector<PromptTokens> prompts;
  for (std::size_t i = 0; i < kLengths.size(); ++i)
    prompts.push_back(
        SomeTokens(kLengths[i], static_cast<std::uint32_t>(i + 1)));
  ToyModel served{.fault = Fault::kSecondPassNan};
  std::size_t bad = 0;
  for (const auto& prompt : prompts) {
    auto reader = served.Reader();
    reader.reset();
    reader.read(prompt);
    bool nan = false;
    for (const float value : reader.logits())
      nan = nan || !std::isfinite(value);
    if (prompt.size() >= 2 * ToyModel::kPass) {
      Expect(nan, "a prompt past a second full pass reads NaN");
      ++bad;
    } else {
      Expect(!nan, "a shorter prompt reads finite logits");
    }
  }
  Expect(bad == 2, "two of eight prompts are bad");
  ToyModel reference;
  const auto cases =
      superroc::test::ReferenceReplies(reference.Reader(), prompts);
  std::ostringstream out;
  const bool ok = superroc::test::CheckPromptPasses(served.Reader(), cases,
                                                    1e-6, "prompts", out);
  Expect(!ok, "two NaN prompts of eight must fail\n" + out.str());
  Expect(out.str().find("not finite") != std::string::npos,
         "the failure says not finite\n" + out.str());
}

void TestLongPasses() {
  const auto text = SomeTokens(200, 77);
  constexpr std::array<std::size_t, 3> kLengths = {40, 90, 170};
  ToyModel model;
  const auto passes =
      superroc::test::ReferencePasses(model.Reader(), text, kLengths);
  const auto steps =
      superroc::test::ReferenceBeginnings(model.Reader(), text, kLengths);
  Expect(passes.size() == steps.size(), "a reference for every length");
  for (std::size_t i = 0; i < steps.size(); ++i)
    Expect(passes[i].prompt == steps[i].prompt &&
               passes[i].following == steps[i].following &&
               passes[i].logits == steps[i].logits,
           "exact passes are the same reference as steps");
}

// With a recipe, a fault that the pass and the step share shows against the
// step of a plain start and nowhere else.
void TestAgainstPlainStart() {
  const auto text = [](std::size_t count) { return std::string(count, 'x'); };
  for (const auto fault : {Fault::kNone, Fault::kEveryStep}) {
    std::ostringstream out;
    auto* const shown = std::cout.rdbuf(out.rdbuf());
    const auto check = [&](const std::optional<std::string>& start) {
      return superroc::test::CheckPassesAgainstSteps(
          [&](const std::optional<std::string>& recipe) {
            const auto model = std::make_shared<ToyModel>();
            model->fault = recipe ? fault : Fault::kNone;
            const auto read = [model] {
              auto reader = model->Reader();
              return PromptReader{.reset = [model, f = reader.reset] { f(); },
                                  .read = reader.read,
                                  .step = reader.step,
                                  .logits = reader.logits};
            };
            return superroc::test::ServedModel{.encode =
                                                   [](const std::string& one) {
                                                     return SomeTokens(
                                                         one.size() + 20, 3);
                                                   },
                                               .reference = read,
                                               .served = read};
          },
          start, text(200), std::array<std::size_t, 2>{40, 90},
          std::array<std::size_t, 1>{90}, 1e-6);
    };
    const bool plain = check(std::nullopt);
    const bool tuned = check("tuned");
    std::cout.rdbuf(shown);
    Expect(plain, "a plain start\n" + out.str());
    Expect(tuned == (fault == Fault::kNone), "a tuned start\n" + out.str());
  }
}

void TestAnotherProcess() {
  const auto text = SomeTokens(80, 5);
  constexpr std::array<std::size_t, 2> kLengths = {20, 41};
  ToyModel model;
  const auto here =
      superroc::test::ReferenceBeginnings(model.Reader(), text, kLengths);
  int touched = 0;
  const auto there = superroc::test::FromAnotherProcess([&] {
    touched = 1;
    ToyModel other;
    return superroc::test::ReferenceBeginnings(other.Reader(), text, kLengths);
  });
  Expect(touched == 0, "the reference is made in another process");
  Expect(there.size() == here.size(), "every prompt comes back");
  for (std::size_t i = 0; i < here.size(); ++i)
    Expect(there[i].prompt == here[i].prompt &&
               there[i].following == here[i].following &&
               there[i].logits == here[i].logits,
           "a reference comes back whole");
  bool refused = false;
  std::cerr.setstate(std::ios::failbit);
  try {
    (void)superroc::test::FromAnotherProcess(
        []() -> std::vector<superroc::test::PromptCase> {
          throw std::runtime_error("on purpose");
        });
  } catch (const std::runtime_error&) {
    refused = true;
  }
  std::cerr.clear();
  Expect(refused, "a failure in the other process is a failure here");
}

void TestStoreRoomText() {
  const std::string text = superroc::test::StoreRoomText(900);
  // Every box number is used once, so that a question has one answer.
  std::set<std::string> boxes;
  std::istringstream lines(text);
  std::size_t entries = 0;
  for (std::string line; std::getline(lines, line);)
    if (line.starts_with("Box ")) {
      ++entries;
      boxes.insert(line.substr(4, line.find(' ', 4) - 4));
    }
  Expect(entries == 900 && boxes.size() == entries, "box numbers repeat");
  Expect(text.starts_with(superroc::test::StoreRoomText(12)),
         "a longer text begins with the shorter one");
}

}  // namespace

int main() {
  TestDivergence();
  TestTheRule();
  TestSecondPassNan();
  TestLongPasses();
  TestAgainstPlainStart();
  TestAnotherProcess();
  TestStoreRoomText();
  std::cout << "PASS prompt_pass_test\n";
}
