#ifndef SUPERROC_CORE_RUN_ON_THREADS_HPP_
#define SUPERROC_CORE_RUN_ON_THREADS_HPP_

#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace superroc::core {

/// Runs `work` on up to `threads` threads at once, the caller's among them, and
/// returns how many ran it once all have ended. `work` shares its jobs out by
/// itself. A machine with no thread left starts fewer: the job is then slower,
/// and the process goes on.
template<typename Work>
std::size_t RunOnThreads(std::size_t threads, const Work& work) {
  std::vector<std::jthread> helpers;
  try {
    helpers.reserve(threads);
    while (helpers.size() + 1 < threads)
      helpers.emplace_back([&work] { work(); });
  } catch (const std::exception&) {
    // Those that did start, and the caller, do all of it.
  }
  work();
  return helpers.size() + 1;
}

}  // namespace superroc::core

#endif  // SUPERROC_CORE_RUN_ON_THREADS_HPP_
