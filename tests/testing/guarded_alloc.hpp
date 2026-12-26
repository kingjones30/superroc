#ifndef SUPERROC_TESTS_TESTING_GUARDED_ALLOC_HPP_
#define SUPERROC_TESTS_TESTING_GUARDED_ALLOC_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace superroc::test {

/// GPU memory for a test, between two filled areas. A kernel that writes past
/// the end of its buffer, or in front of it, changes the filling and fails the
/// check of GuardedFree; without the areas the same write can hit memory of
/// nobody, and the driver then resets the GPU. All bytes start as 0xFF, a NaN
/// in every float format, so that a value read from outside the uploaded data
/// shows in the result.
constexpr std::size_t kGuardFront = std::size_t{1} << 20;
constexpr std::size_t kGuardBack = std::size_t{2} << 20;
constexpr int kGuardByte = 0xFF;

inline std::map<void*, std::size_t>& GuardedSizes() {
  static std::map<void*, std::size_t> sizes;
  return sizes;
}

/// `bytes` bytes between the two areas, or nullptr.
[[nodiscard]] inline void* GuardedAlloc(std::size_t bytes) {
  void* base = nullptr;
  if (hipMalloc(&base, kGuardFront + bytes + kGuardBack) != hipSuccess) {
    return nullptr;
  }
  if (hipMemset(base, kGuardByte, kGuardFront + bytes + kGuardBack) !=
      hipSuccess) {
    (void)hipFree(base);
    return nullptr;
  }
  void* const p = static_cast<std::uint8_t*>(base) + kGuardFront;
  GuardedSizes()[p] = bytes;
  return p;
}

/// Waits for the GPU, frees memory of GuardedAlloc and says whether both areas
/// still hold their filling.
[[nodiscard]] inline bool GuardedFree(void* p) {
  const auto it = GuardedSizes().find(p);
  if (it == GuardedSizes().end()) {
    return false;
  }
  const std::size_t bytes = it->second;
  GuardedSizes().erase(it);
  std::uint8_t* const at = static_cast<std::uint8_t*>(p);
  std::uint8_t* const base = at - kGuardFront;
  std::vector<std::uint8_t> front(kGuardFront);
  std::vector<std::uint8_t> back(kGuardBack);
  bool ok = hipDeviceSynchronize() == hipSuccess &&
            hipMemcpy(front.data(), base, front.size(),
                      hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(back.data(), at + bytes, back.size(),
                      hipMemcpyDeviceToHost) == hipSuccess;
  const auto filled = [](std::uint8_t b) { return b == kGuardByte; };
  ok = ok && std::all_of(front.begin(), front.end(), filled) &&
       std::all_of(back.begin(), back.end(), filled);
  return hipFree(base) == hipSuccess && ok;
}

}  // namespace superroc::test

#endif  // SUPERROC_TESTS_TESTING_GUARDED_ALLOC_HPP_
