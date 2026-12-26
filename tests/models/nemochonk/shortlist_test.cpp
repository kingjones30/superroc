// A check pass with the shortlist head scores the tokens near the best one and
// lowers the others. This decides which replies may be written from such a row.
#include <cstdio>
#include <memory>
#include <vector>

#include "src/cli/serve/nemochonk_shortlist.hpp"

namespace {

using superroc::sampling::ReasoningBudget;
using superroc::sampling::SamplerState;
using superroc::sampling::SamplingConfig;
using superroc::server::BestIsBanned;
using superroc::server::ShortlistRowServes;

int g_fails = 0;

void Expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  g_fails += ok ? 0 : 1;
}

SamplingConfig Near() {
  SamplingConfig config;
  config.temperature = 0.7F;
  config.min_p = 0.05F;
  return config;
}

}  // namespace

int main() {
  // Token 1 opens a thought and leads by far, token 7 comes next.
  const std::vector<float> thought{0, 20, 0, 0, 0, 0, 0, 1};
  const std::vector<float> plain{0, 1, 0, 0, 0, 0, 0, 20};
  Expect(ShortlistRowServes(plain, SamplerState(Near())),
         "sampling near the best token");
  SamplingConfig greedy;
  greedy.temperature = 0;
  Expect(!ShortlistRowServes(plain, SamplerState(greedy)),
         "not a choice at temperature 0 that needs the row");
  SamplingConfig wide = Near();
  wide.min_p = 0;
  Expect(!ShortlistRowServes(plain, SamplerState(wide)),
         "not sampling without min_p");

  // A budget that is spent: the reply may not open another thought.
  auto budget = std::make_shared<ReasoningBudget>();
  budget->tokens = 2;
  budget->forced = {3};
  budget->ends = {3};
  budget->opening.tokens = {1};
  SamplingConfig config = Near();
  config.reasoning_budget = budget;
  SamplerState sampler(config);
  Expect(
      !BestIsBanned(thought, sampler) && ShortlistRowServes(thought, sampler),
      "while the thought may open, its token is a token like the others");
  for (const std::uint32_t token : {1U, 5U, 5U, 3U})
    sampler.Accept(token);
  Expect(sampler.IsBanned(1), "the spent budget bans the opening token");
  Expect(
      BestIsBanned(thought, sampler) && !ShortlistRowServes(thought, sampler),
      "not where the best token may not be written");
  Expect(!BestIsBanned(plain, sampler) && ShortlistRowServes(plain, sampler),
         "a banned token far below the best one changes nothing");
  return g_fails == 0 ? 0 : 1;
}
