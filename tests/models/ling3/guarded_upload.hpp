#ifndef SUPERROC_TESTS_LING3_GUARDED_UPLOAD_HPP_
#define SUPERROC_TESTS_LING3_GUARDED_UPLOAD_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <type_traits>
#include <vector>

/// Device copies of host data with a filled area behind each: a kernel that
/// writes past the end of a buffer changes it, and the test says so.
namespace guarded {

inline constexpr std::size_t kGuard = 4096;
inline constexpr std::uint8_t kFill = 0xA5;

inline std::map<void*, std::size_t>& Live() {
  static std::map<void*, std::size_t> live;
  return live;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  const std::size_t bytes = host.size() * sizeof(T);
  std::uint8_t* device = nullptr;
  if (hipMalloc(&device, bytes + kGuard) != hipSuccess ||
      hipMemcpy(device, host.data(), bytes, hipMemcpyHostToDevice) !=
          hipSuccess ||
      hipMemset(device + bytes, kFill, kGuard) != hipSuccess) {
    std::printf("FAIL device memory\n");
    std::exit(1);
  }
  Live()[device] = bytes;
  return reinterpret_cast<T*>(device);
}

/// Whether the area behind `device` still holds its fill.
inline bool Intact(void* device) {
  const auto it = Live().find(device);
  if (it == Live().end())
    return true;
  std::vector<std::uint8_t> guard(kGuard);
  return hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(guard.data(),
                   static_cast<std::uint8_t*>(device) + it->second, kGuard,
                   hipMemcpyDeviceToHost) == hipSuccess &&
         std::all_of(guard.begin(), guard.end(),
                     [](std::uint8_t b) { return b == kFill; });
}

/// Buffers written past their end, freed ones included.
inline int& Broken() {
  static int broken = 0;
  return broken;
}

template<typename T>
void Release(T* device) {
  void* const p = const_cast<std::remove_const_t<T>*>(device);
  Broken() += Intact(p) ? 0 : 1;
  Live().erase(p);
  (void)hipFree(p);
}

/// Call at the end of the test: true when nothing was written past any buffer.
inline bool AllIntact() {
  for (const auto& [device, bytes] : Live())
    Broken() += Intact(device) ? 0 : 1;
  return Broken() == 0;
}

}  // namespace guarded

#endif  // SUPERROC_TESTS_LING3_GUARDED_UPLOAD_HPP_
