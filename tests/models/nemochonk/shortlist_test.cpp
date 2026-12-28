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
  using superroc::server::BeginWatchedPair;
  using superroc::server::CanCheckWatchedPair;
  const auto next = [](const SamplerState& state, unsigned first,
                       std::span<const float> row) {
    auto preview = BeginWatchedPair(state, first);
    return preview ? superroc::server::WatchedPairNext(*preview, row)
                   : std::nullopt;
  };
  greedy.reasoning_budget = budget;
  SamplerState owner(greedy);
  owner.Accept(1);
  Expect(CanCheckWatchedPair(owner), "greedy thought permits a pair");
  Expect(!next(owner, 5, plain),
         "a stop after the first token cannot report a later budget event");
  Expect(!owner.ReasoningBudgetFired(), "early termination reports no cut");
  auto longer = std::make_shared<ReasoningBudget>(*budget);
  longer->tokens = 3;
  auto longer_config = greedy;
  longer_config.reasoning_budget = longer;
  SamplerState ordinary(longer_config);
  ordinary.Accept(1);
  Expect(next(ordinary, 5, plain) == 7, "ordinary full row");
  auto guard = std::make_shared<superroc::sampling::ReasoningLoopGuard>();
  guard->min_period = guard->max_period = 1;
  guard->repeats = 2;
  guard->forced = {3};
  guard->ends = {3};
  longer_config.reasoning_loop_guard = guard;
  Expect(!CanCheckWatchedPair(SamplerState(longer_config)),
         "leave loop and decider events on individual steps");
  owner.Accept(5);
  Expect(!next(owner, 5, plain), "end before forced closure");
  Expect(!BeginWatchedPair(owner, 5), "skip a known forced closer");
  Expect(BeginWatchedPair(owner, 3).has_value(),
         "a natural end can still pair on the last budget token");
  Expect(!owner.ForcedToken(), "preview leaves the real budget untouched");
  owner.Accept(5);
  Expect(owner.ForcedToken() == 3 && !CanCheckWatchedPair(owner),
         "real step now forces the closing token");
  owner.Accept(3);
  Expect(!CanCheckWatchedPair(owner) && owner.Sample(thought) == 7,
         "resumed answer honors the banned opener");
  SamplerState natural(greedy);
  natural.Accept(1);
  Expect(next(natural, 3, thought) == 1,
         "ordinary natural closure allows another thought");
  auto leading = std::make_shared<ReasoningBudget>(*budget);
  leading->opening.leading_only = true;
  auto leading_config = greedy;
  leading_config.reasoning_budget = leading;
  SamplerState single(leading_config);
  single.Accept(1);
  Expect(next(single, 3, thought) == 7,
         "leading-only closure masks the next opener on the copy");
  natural.DeferSample(2);
  Expect(!CanCheckWatchedPair(natural) && natural.Sample(plain) == 2,
         "deferred selection survives fallback");
  Expect(!CanCheckWatchedPair(SamplerState(config)), "sampling stays ordinary");
  greedy.presence_penalty = 0.5F;
  Expect(!CanCheckWatchedPair(SamplerState(greedy)), "penalties stay ordinary");
  return g_fails == 0 ? 0 : 1;
}
