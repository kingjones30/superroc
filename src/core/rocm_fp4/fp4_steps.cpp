#include "src/core/rocm_fp4/fp4_steps.hpp"

#include <atomic>
#include <mutex>

namespace superroc::core {
namespace {

std::atomic<int> current{1};
// Filled by static objects before main and only read afterwards.
Fp4StepsSite* sites = nullptr;

}  // namespace

Fp4StepsSite::Fp4StepsSite(Write write_in) noexcept
    : write(write_in), next(sites) {
  sites = this;
}

int CurrentFp4Steps() noexcept {
  return current.load(std::memory_order_acquire);
}

const Fp4Steps& HostFp4Steps() noexcept {
  return kFp4StepSets[CurrentFp4Steps() - 1];
}

bool SelectFp4Steps(int set) noexcept {
  if (set < 1 || set > kFp4StepSetCount) {
    return false;
  }
  if (set == CurrentFp4Steps()) {
    return true;
  }
  bool written = true;
  for (const Fp4StepsSite* site = sites; site != nullptr; site = site->next) {
    written = site->write(kFp4StepSets[set - 1]) && written;
  }
  if (!written) {
    // All kernels keep the set the host has.
    for (const Fp4StepsSite* site = sites; site != nullptr; site = site->next) {
      (void)site->write(HostFp4Steps());
    }
    return false;
  }
  current.store(set, std::memory_order_release);
  return true;
}

bool ClaimFp4Steps(int set, std::string* error_msg) {
  static std::mutex mutex;
  static int claimed = 0;
  const std::lock_guard<std::mutex> lock(mutex);
  if (claimed == set) {
    return true;
  }
  const char* reason = nullptr;
  if (claimed != 0) {
    reason =
        "This model's 4-bit weights have other steps than the ones already "
        "open: a model and its drafter must share one set";
  } else if (!SelectFp4Steps(set)) {
    reason = "The kernels could not be given this file's 4-bit steps";
  }
  if (reason != nullptr) {
    if (error_msg != nullptr) {
      *error_msg = reason;
    }
    return false;
  }
  claimed = set;
  return true;
}

}  // namespace superroc::core
