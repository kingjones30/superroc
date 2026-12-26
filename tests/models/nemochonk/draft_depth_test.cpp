// The choice between a plain step and one or two drafts, with prices and
// acceptance rates measured on the 95B file: it has to be about as fast as the
// best fixed number of drafts on every kind of text.
#include "src/models/nemochonk/draft_depth.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>

namespace {

using superroc::models::nemochonk::DraftDepth;

int g_fails = 0;

void Report(bool ok, const char* name, double got, double wanted) {
  std::printf("%s %s: %.2f, %.2f wanted\n", ok ? "PASS" : "FAIL", name, got,
              wanted);
  g_fails += ok ? 0 : 1;
}

class Rng {
public:
  double Next() noexcept {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) * 0x1.0p-53;
  }

private:
  std::uint64_t state_ = 42;
};

struct Text {
  double first;   ///< how often the first draft is right
  double second;  ///< and the second one after it
};

constexpr Text kCode{0.85, 0.80};
constexpr Text kStory{0.45, 0.42};
constexpr Text kFacts{0.64, 0.38};
constexpr double kMs[] = {19.6, 30.5, 40.5};

/// Tokens per second over `rounds` rounds after `skip` others.
/// `fixed` >= 0: that many drafts in every round.
double Pace(
    const std::function<Text(int)>& text, int fixed, int skip, int rounds,
    const std::function<double(int)>& slow = [](int) { return 1.0; }) {
  DraftDepth depth;
  Rng rng;
  double tokens = 0.0;
  double ms = 0.0;
  for (int i = 0; i < skip + rounds; ++i) {
    const unsigned drafts =
        fixed >= 0 ? static_cast<unsigned>(fixed) : depth.Choose(2);
    const Text now = text(i);
    unsigned accepted = 0;
    if (drafts > 0 && rng.Next() < now.first)
      accepted = drafts > 1 && rng.Next() < now.second ? 2 : 1;
    const double took = kMs[drafts] * slow(i) * (0.97 + 0.06 * rng.Next());
    depth.Observe(drafts, accepted, took);
    if (i >= skip) {
      tokens += accepted + 1;
      ms += took;
    }
  }
  return 1000.0 * tokens / ms;
}

void CheckTexts() {
  const auto one = [](Text t) { return [t](int) { return t; }; };
  const double plain = 1000.0 / kMs[0];
  const double code = Pace(one(kCode), 2, 0, 20000);
  double got = Pace(one(kCode), -1, 0, 20000);
  Report(got > 0.97 * code, "code: near two drafts", got, code);
  got = Pace(one(kStory), -1, 0, 20000);
  Report(got > 0.98 * plain, "a story: near no draft", got, plain);
  // The check means something only if fixed drafts lose here.
  const double fixed = Pace(one(kStory), 2, 0, 20000);
  Report(fixed < 0.85 * plain, "a story: two drafts lose", fixed, plain);
  const double single = Pace(one(kFacts), 1, 0, 20000);
  got = Pace(one(kFacts), -1, 0, 20000);
  Report(got > 0.96 * single, "facts: near one draft", got, single);
}

void CheckChange() {
  // Code and a story in turn, 150 rounds each.
  const auto text = [](int i) { return i / 150 % 2 == 0 ? kCode : kStory; };
  const double got = Pace(text, -1, 0, 20000);
  double best = 0.0;
  for (int fixed = 0; fixed <= 2; ++fixed)
    best = std::max(best, Pace(text, fixed, 0, 20000));
  Report(got > 0.98 * best, "a text that changes: near the best", got, best);
}

void CheckReturn() {
  // The first 40 rounds of a copy behind a long story, with the prices of the
  // grouped check pass, where two drafts cost little more than one.
  constexpr Text kCopy{0.95, 0.93};
  constexpr double kPrices[] = {19.5, 24.1, 30.2};
  double pace[2] = {};
  for (int fixed = 0; fixed < 2; ++fixed) {
    Rng rng;
    double tokens = 0.0;
    double ms = 0.0;
    for (int reply = 0; reply < 200; ++reply) {
      DraftDepth depth;
      for (int i = 0; i < 240; ++i) {
        const unsigned drafts = fixed ? 2 : depth.Choose(2);
        const Text now = i < 200 ? kStory : kCopy;
        unsigned accepted = 0;
        if (drafts > 0 && rng.Next() < now.first)
          accepted = drafts > 1 && rng.Next() < now.second ? 2 : 1;
        depth.Observe(drafts, accepted, kPrices[drafts]);
        if (i >= 200) {
          tokens += accepted + 1;
          ms += kPrices[drafts];
        }
      }
    }
    pace[fixed] = 1000.0 * tokens / ms;
  }
  Report(pace[0] > 0.96 * pace[1], "a copy behind a story", pace[0], pace[1]);
}

void CheckSlowPhase() {
  // Everything slow for a while, or two single stalls, then as usual.
  const auto code = [](int) { return kCode; };
  const double calm = Pace(code, -1, 200, 2000);
  for (int until : {1, 60, 150}) {
    const double got = Pace(code, -1, until + 100, 2000,
                            [until](int i) { return i < until ? 3.0 : 1.0; });
    Report(got > 0.97 * calm, "after a slow phase", got, calm);
  }
  const auto stalls = [](int i) { return i == 3 || i == 40 ? 12.0 : 1.0; };
  const double got = Pace(code, -1, 0, 300, stalls);
  const double same = Pace(code, 2, 0, 300, stalls);
  Report(got > 0.95 * same, "two stalls", got, same);
}

void CheckLimits() {
  DraftDepth depth;
  bool ok = true;
  for (int i = 0; i < 200; ++i) {
    const unsigned most = static_cast<unsigned>(i % 3);
    const unsigned drafts = depth.Choose(most);
    ok = ok && drafts <= most;
    depth.Observe(drafts, drafts, 1.0);
  }
  Report(ok, "never more than allowed", ok, 1);
  for (int i = 0; i < 200; ++i) {
    const unsigned drafts = depth.Choose(2, 1);
    ok = ok && drafts >= 1 && drafts <= 2;
    depth.Observe(drafts, 0, 1.0);
  }
  Report(ok, "never fewer than asked for", ok, 1);
  // Right every time at equal prices: the longest chain wins. Never right: a
  // plain step wins, but for one look in sixteen rounds.
  DraftDepth good;
  DraftDepth bad;
  int longest = 0;
  int plain = 0;
  for (int i = 0; i < 320; ++i) {
    unsigned drafts = good.Choose(5);
    longest += i >= 160 && drafts == 5 ? 1 : 0;
    good.Observe(drafts, drafts, 20.0 + drafts);
    drafts = bad.Choose(5);
    plain += i >= 160 && drafts == 0 ? 1 : 0;
    bad.Observe(drafts, 0, 20.0 + drafts);
  }
  Report(longest >= 155, "all right: the longest chain", longest, 155);
  Report(plain == 150, "never right: plain steps", plain, 150);
}

}  // namespace

int main() {
  CheckTexts();
  CheckChange();
  CheckReturn();
  CheckSlowPhase();
  CheckLimits();
  return g_fails == 0 ? 0 : 1;
}
