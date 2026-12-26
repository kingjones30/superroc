#include "src/models/qwen38_flash_next/draft_switch.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>

using superroc::models::qwen38_flash_next::DraftArm;
using superroc::models::qwen38_flash_next::DraftSwitch;

namespace {

int failures = 0;
void Expect(bool ok, const char* what) {
  if (!ok) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
}

struct Round {
  double ms;
  std::uint32_t emitted;
  std::uint32_t drafts;
};
struct Total {
  double ms{0.0};
  std::uint32_t tokens{0};
};

// Runs `tokens` tokens of a text whose rounds look like `block` / `chain`.
void Run(DraftSwitch* s, std::uint32_t tokens,
         const std::function<Round(DraftArm, std::uint32_t)>& text,
         Total* total) {
  std::uint32_t made = 0;
  for (std::uint32_t i = 0; made < tokens; ++i) {
    const DraftArm arm = s->Next();
    const Round r = text(arm, i);
    s->Observe(arm, r.ms, r.emitted, r.drafts);
    made += r.emitted;
    total->ms += r.ms;
    total->tokens += r.emitted;
  }
}

Round Code(DraftArm arm, std::uint32_t i) {
  return arm == DraftArm::kBlock ? Round{38.0, i % 4 == 0 ? 4U : 7U, 6}
                                 : Round{36.0, i % 5 == 0 ? 3U : 5U, 4};
}
Round Prose(DraftArm arm, std::uint32_t i) {
  return arm == DraftArm::kBlock ? Round{31.0, i % 2 == 0 ? 1U : 3U, 3}
                                 : Round{26.0, i % 3 == 0 ? 3U : 2U, 2};
}
// Prose with now and then two full chains in a row: a sign that misleads.
Round Bait(DraftArm arm, std::uint32_t i) {
  return arm == DraftArm::kChain && i % 12 < 2 ? Round{36.0, 5, 4}
                                               : Prose(arm, i);
}

}  // namespace

int main() {
  {
    DraftSwitch s;
    Expect(s.Next() == DraftArm::kBlock, "a request starts with the blocks");
  }
  {
    // A coding answer: one sentence of prose, then 800 tokens of code.
    DraftSwitch s;
    Total prose, code;
    Run(&s, 24, Prose, &prose);
    Run(&s, 800, Code, &code);
    Expect(s.Current() == DraftArm::kBlock, "code ends on the blocks");
    const double best = 38.0 / 6.25;
    Expect(code.ms / code.tokens < best * 1.05,
           "code costs at most 5 % more than blocks alone");
  }
  {
    // Prose all the way: the chain takes over and trials stay cheap.
    DraftSwitch s;
    Total prose;
    Run(&s, 800, Prose, &prose);
    Expect(s.Current() == DraftArm::kChain, "prose ends on the chain");
    const double best = 26.0 / (7.0 / 3.0);
    Expect(prose.ms / prose.tokens < best * 1.04,
           "prose costs at most 4 % more than the chain alone");
    Expect(s.Trials() <= 7, "lost trials back off");
  }
  {
    DraftSwitch s;
    Total t;
    Run(&s, 1200, Bait, &t);
    Expect(s.Current() == DraftArm::kChain, "misleading signs do not stick");
    Expect(s.Trials() <= 9, "misleading signs back off");
  }
  {
    // Prose, code, prose: it follows both ways.
    DraftSwitch s;
    Total t;
    Run(&s, 200, Prose, &t);
    Expect(s.Current() == DraftArm::kChain, "follows into prose");
    Run(&s, 300, Code, &t);
    Expect(s.Current() == DraftArm::kBlock, "follows into code");
    Run(&s, 300, Prose, &t);
    Expect(s.Current() == DraftArm::kChain, "follows back into prose");
  }
  {
    // The block drafter cannot run (long prompt): the chain keeps working
    // and nothing divides by zero.
    DraftSwitch s;
    for (int i = 0; i < 200; ++i) {
      s.Observe(DraftArm::kChain, 30.0, 3, 3);
    }
    Expect(s.Switches() == 0, "no switch without a trial");
    s.Observe(DraftArm::kBlock, 0.0, 3, 3);
    s.Observe(DraftArm::kBlock, 10.0, 0, 3);
    Expect(s.Rounds(DraftArm::kBlock) == 0, "bad samples are ignored");
    s.Reset();
    Expect(s.Rounds(DraftArm::kChain) == 0, "reset clears the history");
  }
  std::printf("draft_switch_test: %s\n", failures == 0 ? "ok" : "FAILED");
  return failures == 0 ? 0 : 1;
}
