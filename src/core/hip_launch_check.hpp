#ifndef SUPERROC_CORE_HIP_LAUNCH_CHECK_HPP_
#define SUPERROC_CORE_HIP_LAUNCH_CHECK_HPP_
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>
namespace superroc::hip_check {
// A launch whose configuration is invalid never enqueues;
// hipGetLastError reports it here instead of later stale data.
inline void ThrowIfLaunchFailed(const char* what, const char* file, int line) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    throw std::runtime_error(std::string("HIP launch failed: ") + what + " (" +
                             hipGetErrorString(e) + ") at " + file + ":" +
                             std::to_string(line));
  }
}
// For a state that starts afresh behind a call that failed and was handled,
// such as a restore: the runtime keeps that error, and the next launch check
// would take it for its own.
inline void ForgetHandledError() noexcept {
  (void)hipGetLastError();
}
[[nodiscard]] inline bool LaunchFailed() noexcept {
  return hipGetLastError() != hipSuccess;
}
}  // namespace superroc::hip_check
#define SUPERROC_CHECK_LAUNCH(what) \
  ::superroc::hip_check::ThrowIfLaunchFailed((what), __FILE__, __LINE__)
#else
namespace superroc::hip_check {
inline void ForgetHandledError() noexcept {}
}  // namespace superroc::hip_check
#endif
#endif
