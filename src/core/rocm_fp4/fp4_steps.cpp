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

namespace {

std::mutex selection_mutex;
int claimed = 0;
bool synchronized = true;

bool WriteAllSites(const Fp4Steps& steps) noexcept {
  bool written = true;
  for (const Fp4StepsSite* site = sites; site != nullptr; site = site->next) {
    if (!site->write(steps))
      written = false;
  }
  return written;
}

bool SelectLocked(int set) noexcept {
  if (set < 1 || set > kFp4StepSetCount || (claimed && set != claimed)) {
    return false;
  }
  if (synchronized && set == CurrentFp4Steps()) {
    return true;
  }
  if (!WriteAllSites(kFp4StepSets[set - 1])) {
    // A failed rollback can leave some code objects on the new set. Even
    // a retry of the host set must then rewrite every device constant.
    synchronized = WriteAllSites(HostFp4Steps());
    return false;
  }
  synchronized = true;
  current.store(set, std::memory_order_release);
  return true;
}

}  // namespace

bool SelectFp4Steps(int set) noexcept {
  const std::lock_guard<std::mutex> lock(selection_mutex);
  return SelectLocked(set);
}

bool ClaimFp4Steps(int set, std::string* error_msg) {
  const std::lock_guard<std::mutex> lock(selection_mutex);
  const char* reason = nullptr;
  if (claimed != 0 && claimed != set) {
    reason =
        "This model's 4-bit weights have other steps than the ones already "
        "open: a model and its drafter must share one set";
  } else if (!SelectLocked(set)) {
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
