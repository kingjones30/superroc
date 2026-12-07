// Opt-in timeline of the session cache path (SUPERROC_CACHE_TIMELINE=1).
#pragma once

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <ctime>

#include "src/core/env.hpp"

namespace superroc::core {

/// SUPERROC_CACHE_TIMELINE=1 prints one stderr line per cache event (capture,
/// restore, prefill step) with a CLOCK_MONOTONIC stamp in milliseconds, so a
/// client that records the same clock can place every event inside its own
/// time to first token. Read once; off by default.
inline bool CacheTimelineEnabled() {
  static const bool enabled = [] {
    const char* e = GetEnv("SUPERROC_CACHE_TIMELINE");
    return e != nullptr && e[0] == '1';
  }();
  return enabled;
}

/// CLOCK_MONOTONIC in milliseconds.
inline double CacheTimelineNowMs() {
  timespec now{};
  clock_gettime(CLOCK_MONOTONIC, &now);
  return static_cast<double>(now.tv_sec) * 1e3 +
         static_cast<double>(now.tv_nsec) * 1e-6;
}

/// Milliseconds since `start` on the steady clock.
inline double CacheTimelineSinceMs(
    std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

/// One "cache_timeline t=<ms> <message>" line when the timeline is on.
inline void CacheTimeline(const char* format, ...) {
  if (!CacheTimelineEnabled())
    return;
  char message[512];
  va_list args;
  va_start(args, format);
  std::vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  std::fprintf(stderr, "cache_timeline t=%.3f %s\n", CacheTimelineNowMs(),
               message);
}

}  // namespace superroc::core
