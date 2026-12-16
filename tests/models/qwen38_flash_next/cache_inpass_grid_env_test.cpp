// Cache in-pass grid env handling. ctest registers this binary three times,
// one process per SUPERROC_CACHE_INPASS_GRID value (unset, =1, =0), so the
// wrapper's remembered env text is read fresh in each run. The decision
// itself must be recomputed on every call: a process can hold profiles of
// different widths, and a remembered decision would fix the first one's.
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "src/models/qwen38_flash_next/mtp_defaults.hpp"

namespace qfn = superroc::models::qwen38_flash_next;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

// Ask 2560 then 2048, then 2048 then 2560: the two repeats show the answer
// still follows the profile once the wrapper holds the env text.
void CheckDecisionFollowsProfile(bool views_2560, bool views_2048) {
  Require(qfn::CacheInPassGridEnabled(2560) == views_2560,
          "the first 2560-wide call did not follow its profile");
  Require(qfn::CacheInPassGridEnabled(2048) == views_2048,
          "the first 2048-wide call did not follow its profile");
  Require(qfn::CacheInPassGridEnabled(2048) == views_2048,
          "a repeated 2048-wide call did not follow its profile");
  Require(qfn::CacheInPassGridEnabled(2560) == views_2560,
          "a repeated 2560-wide call did not follow its profile");
}

int main() {
  try {
    const char* env = std::getenv("SUPERROC_CACHE_INPASS_GRID");
    if (env == nullptr) {
      // Unset: the per-profile default. A value leaking from the caller's
      // environment takes the branch below and fails the run loudly.
      CheckDecisionFollowsProfile(false, true);
      std::cout << "cache in-pass grid, env unset: the decision follows "
                   "the profile on every call\n";
    } else if (env[0] == '1' && env[1] == '\0') {
      CheckDecisionFollowsProfile(true, true);
      std::cout << "cache in-pass grid, env=1: both profiles take the "
                   "views on every call\n";
    } else if (env[0] == '0' && env[1] == '\0') {
      CheckDecisionFollowsProfile(false, false);
      std::cout << "cache in-pass grid, env=0: both profiles keep the "
                   "cuts on every call\n";
    } else {
      throw std::runtime_error(
          "SUPERROC_CACHE_INPASS_GRID must be unset, 1 or 0 for this test");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
