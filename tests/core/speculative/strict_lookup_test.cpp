#include <iostream>
#include <memory>
#include <stdexcept>

#include "src/core/speculative/lookup_draft_backend.hpp"
#include "src/core/speculative/speculative_verifier.hpp"

int main() {
  using namespace superroc::speculative;
  namespace sampling = superroc::sampling;
  unsigned checks = 0;
  auto check = [&](bool value) {
    if (!value)
      throw std::runtime_error("strict lookup check " +
                               std::to_string(checks + 1));
    ++checks;
  };

  LookupDraftBackend pure(nullptr);
  LookupDraftBackend mixed(std::make_unique<LookupDraftBackend>(nullptr));
  SpeculativeOptions options;
  check(!options.strict_greedy_lookup);
  ValidateStrictLookup(options, nullptr);
  options.strict_greedy_lookup = true;
  const auto invalid = [&](const IDraftBackend* backend) {
    try {
      ValidateStrictLookup(options, backend);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  check(invalid(&pure));
  options.prompt_lookup = true;
  check(!invalid(&pure));
  check(invalid(&mixed));
  check(invalid(nullptr));
  options.use_batched_verification = true;
  check(invalid(&pure));
  options.use_batched_verification = false;
  options.dspark_threshold = 2048;
  check(invalid(&pure));

  sampling::SamplingConfig plain;
  plain.temperature = 0;
  check(StrictLookupCanPropose(plain, false));
  check(!StrictLookupCanPropose(plain, true));
  plain.logprobs = true;
  check(StrictLookupCanPropose(plain, false));
  const auto reject = [&](auto change) {
    auto c = plain;
    change(c);
    check(!StrictLookupCanPropose(c, false));
    check(!StrictLookupCanPropose(c, true));
  };
  reject([](auto& c) { c.temperature = 0.7F; });
  reject([](auto& c) {
    c.temperature = 1.0F;
    c.top_k = 1;
  });
  reject([](auto& c) { c.repeat_penalty = 1.2F; });
  reject([](auto& c) { c.presence_penalty = -0.5F; });
  reject([](auto& c) { c.frequency_penalty = 0.1F; });
  reject([](auto& c) {
    c.constraint = std::make_shared<sampling::TokenConstraint>();
  });
  reject([](auto& c) {
    c.reasoning_budget = std::make_shared<sampling::ReasoningBudget>();
  });
  reject([](auto& c) {
    c.reasoning_loop_guard = std::make_shared<sampling::ReasoningLoopGuard>();
  });
  reject([](auto& c) {
    c.reasoning_word_ban = std::make_shared<sampling::ReasoningWordBan>();
  });
  std::cout << "PASS " << checks << " strict lookup policy checks\n";
  return 0;
}
