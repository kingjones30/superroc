#pragma once

#include <hip/hip_runtime.h>

#include <chrono>
#include <thread>

#include "src/core/env.hpp"

namespace superroc::hip {

/// Whether long GPU waits sleep instead of spinning (SUPERROC_QUIET_WAIT, on
/// by default; =0 spins).
inline bool QuietWaits() {
  static const bool on = [] {
    const char* env = ::superroc::core::GetEnv("SUPERROC_QUIET_WAIT");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return on;
}

/// Waits for `event` in short sleeps. The runtime's own wait keeps a core
/// busy, and on an APU the processor and the GPU share one power limit: that
/// core slows the GPU down for as long as a prompt pass runs. A sleep can end
/// up to about 0.1 ms after the event, so this suits waits of milliseconds.
inline hipError_t QuietWait(hipEvent_t event) {
  if (QuietWaits()) {
    hipError_t status;
    while ((status = hipEventQuery(event)) == hipErrorNotReady)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    if (status != hipSuccess)
      return status;
  }
  return hipEventSynchronize(event);
}

/// The same for everything queued on `stream`.
inline hipError_t QuietWait(hipStream_t stream) {
  if (QuietWaits()) {
    hipError_t status;
    while ((status = hipStreamQuery(stream)) == hipErrorNotReady)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    if (status != hipSuccess)
      return status;
  }
  return hipStreamSynchronize(stream);
}

}  // namespace superroc::hip
