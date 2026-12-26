// The switches for several requests are built in for the 2048-wide model and
// opt-in for every other width; a set value wins on both.
#include "src/models/qwen38_flash_next/batch_switches.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace qfn = superroc::models::qwen38_flash_next;

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL " << what << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  for (std::size_t i = 0; i < qfn::kBatchSwitches.size(); ++i) {
    const auto which = static_cast<qfn::BatchSwitch>(i);
    const auto& [key, on] = qfn::kBatchSwitches[i];
    const std::string name = key;
    Check(on > 0, name + " has a built-in level");
    Check(qfn::BatchLevel(which, nullptr, 2048) == on,
          name + " is on at width 2048");
    for (const std::uint32_t width : {0U, 1024U, 2560U, 4096U})
      Check(qfn::BatchLevel(which, nullptr, width) == 0,
            name + " is opt-in at width " + std::to_string(width));
    for (const std::uint32_t width : {2048U, 2560U}) {
      const std::string at = name + " at width " + std::to_string(width);
      Check(qfn::BatchLevel(which, "0", width) == 0, "0 turns off " + at);
      Check(qfn::BatchLevel(which, "1", width) == 1, "1 is taken for " + at);
      Check(qfn::BatchLevel(which, "3", width) == 3, "3 is taken for " + at);
      for (const char* text : {"", "on", "10", "-1"})
        Check(qfn::BatchLevel(which, text, width) == 0,
              std::string("'") + text + "' turns off " + at);
    }
  }
  // The wide form of a step needs both switches.
  for (const std::uint32_t width : {2048U, 2560U}) {
    const auto wide = [&](const char* once, const char* step) {
      return qfn::BatchStepOnce(
          qfn::BatchLevel(qfn::BatchSwitch::kOnce, once, width),
          qfn::BatchLevel(qfn::BatchSwitch::kDense, step, width));
    };
    const std::string at = " at width " + std::to_string(width);
    Check(wide(nullptr, nullptr) == (width == 2048), "the wide form" + at);
    Check(wide("1", "1") && wide("1", "2"), "the wide form set" + at);
    Check(!wide(nullptr, "0") && !wide("1", "0"),
          "0 for a step turns off its wide form" + at);
    Check(!wide("0", nullptr) && !wide("0", "2"),
          "0 for the wide form turns it off for every step" + at);
  }
  // The process environment gives the same answers.
  for (const auto& row : qfn::kBatchSwitches)
    ::unsetenv(row.key);
  ::setenv("SUPERROC_FN_BATCH_RAGGED", "0", 1);
  ::setenv("SUPERROC_FN_BATCH_VERIFY", "1", 1);
  ::setenv("SUPERROC_Q4_BATCH_EXPERT128", "0", 1);
  Check(!qfn::BatchOn(qfn::BatchSwitch::kRagged, 2048) &&
            !qfn::BatchOn(qfn::BatchSwitch::kRagged, 2560),
        "a variable set to 0 wins at both widths");
  Check(qfn::BatchOn(qfn::BatchSwitch::kVerify, 2048) &&
            qfn::BatchOn(qfn::BatchSwitch::kVerify, 2560),
        "a variable set to 1 wins at both widths");
  Check(qfn::BatchOn(qfn::BatchSwitch::kReuse, 2048) &&
            !qfn::BatchOn(qfn::BatchSwitch::kReuse, 2560),
        "an unset variable follows the width");
  Check(qfn::BatchLevel(qfn::BatchSwitch::kGain, 2048) == 3 &&
            qfn::BatchLevel(qfn::BatchSwitch::kDense, 2048) == 2 &&
            qfn::BatchLevel(qfn::BatchSwitch::kGain, 2560) == 0,
        "switches with levels keep their built-in one");
  Check(!qfn::BatchStepOnce(qfn::BatchSwitch::kExperts, 2048) &&
            qfn::BatchStepOnce(qfn::BatchSwitch::kReuse, 2048),
        "a step's variable set to 0 wins over the wide form");
  if (failures == 0)
    std::cout << "batch switches: 2048 built in, other widths opt-in, a set "
                 "value wins\n";
  return failures == 0 ? 0 : 1;
}
