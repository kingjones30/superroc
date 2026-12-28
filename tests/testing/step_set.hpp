#pragma once

#include <cstdio>
#include <cstdlib>

// Declared here and not included: the header with the steps would give the
// test's own code object a constant to keep in step.
namespace superroc::core {
bool SelectFp4Steps(int set) noexcept;
int CurrentFp4Steps() noexcept;
}  // namespace superroc::core

namespace superroc::test {

/// SUPERROC_TEST_STEPS2=1 runs a kernel test with the second set of 4-bit
/// steps, which a model file of types 130 and 131 selects in the engine, and
/// SUPERROC_TEST_STEPS3=1 with the third (types 132 and 133) and
/// SUPERROC_TEST_STEPS4=1 with the fourth (types 134 and 135). False when a
/// kernel did not take the set; the test must then stop.
inline bool StepSetFromEnvironment() {
  const int set = std::getenv("SUPERROC_TEST_STEPS4") != nullptr   ? 4
                  : std::getenv("SUPERROC_TEST_STEPS3") != nullptr ? 3
                  : std::getenv("SUPERROC_TEST_STEPS2") != nullptr ? 2
                                                                   : 1;
  if (set == 1) {
    return true;
  }
  const bool selected = core::SelectFp4Steps(set);
  std::fprintf(stderr, "4-bit steps: set %d %s\n", set,
               selected ? "selected" : "NOT selected");
  return selected;
}

}  // namespace superroc::test
