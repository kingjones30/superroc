// For programs that run the GPU without a loop that could look at a request to
// stop: `superroc prompt`, `chat` and `bench`, and the test and tool programs
// (gpu_runtime_defaults_object.cpp). SIGINT, SIGTERM and SIGHUP would end them
// in the middle of a pass; with this they end behind the work the GPU already
// has. The server asks its own loop instead
// (src/cli/serve/shutdown_signals.hpp).
#ifndef SUPERROC_CORE_STOP_BEHIND_PASS_HPP_
#define SUPERROC_CORE_STOP_BEHIND_PASS_HPP_

#include <semaphore.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <string_view>
#include <thread>

namespace superroc::core {

/// Ends the process by the default action of `signal`, so that a shell and a
/// supervisor see what ended it. For signal handlers and threads.
inline void EndByDefaultAction(int signal) noexcept {
  struct sigaction restore{};
  restore.sa_handler = SIG_DFL;
  (void)::sigemptyset(&restore.sa_mask);
  (void)::sigaction(signal, &restore, nullptr);
  sigset_t only;
  (void)::sigemptyset(&only);
  (void)::sigaddset(&only, signal);
  (void)::pthread_sigmask(SIG_UNBLOCK, &only, nullptr);
  (void)::raise(signal);
}

namespace stop_detail {

inline std::atomic<int> asked{0};
inline sem_t wake;
inline pid_t owner = 0;
inline void (*finish)() = nullptr;
inline std::chrono::milliseconds limit{0};
static_assert(std::atomic<int>::is_always_lock_free);

// A second signal ends the process at once. So does the first one in a child
// that was forked from it: the child has no thread that waits.
inline void OnSignal(int signal) noexcept {
  if (::getpid() != owner || asked.exchange(signal) != 0) {
    EndByDefaultAction(signal);
    return;
  }
  const int saved = errno;
  (void)::sem_post(&wake);
  errno = saved;
}

inline void WaitForSignal() {
  while (::sem_wait(&wake) != 0) {
  }
  std::thread([] {
    finish();
    EndByDefaultAction(asked.load());
  }).detach();
  const auto quiet = std::min(limit, std::chrono::milliseconds(500));
  std::this_thread::sleep_for(quiet);
  constexpr std::string_view kSaid =
      "Stopping behind the running GPU pass; a second signal ends at once.\n";
  (void)!::write(STDERR_FILENO, kSaid.data(), kSaid.size());
  std::this_thread::sleep_for(limit - quiet);
  EndByDefaultAction(asked.load());
}

}  // namespace stop_detail

/// From now on a signal lets `finish` wait for the GPU, for at most `limit`,
/// and then ends the process as it did before. The longest pass that was
/// stopped so far took 4.1 s. A signal that the caller ignores (nohup) or
/// handles itself stays with it. Call it once.
inline void StopBehindRunningPass(
    void (*finish)(),
    std::chrono::milliseconds limit = std::chrono::seconds(5)) {
  stop_detail::finish = finish;
  stop_detail::limit = limit;
  stop_detail::owner = ::getpid();
  if (::sem_init(&stop_detail::wake, 0, 0) != 0)
    return;
  std::thread(stop_detail::WaitForSignal).detach();
  for (const int signal : {SIGINT, SIGTERM, SIGHUP}) {
    struct sigaction action{};
    if (::sigaction(signal, nullptr, &action) != 0 ||
        (action.sa_flags & SA_SIGINFO) != 0 || action.sa_handler != SIG_DFL)
      continue;
    action = {};
    action.sa_handler = stop_detail::OnSignal;
    action.sa_flags = SA_RESTART;
    (void)::sigemptyset(&action.sa_mask);
    (void)::sigaction(signal, &action, nullptr);
  }
}

}  // namespace superroc::core

#endif  // SUPERROC_CORE_STOP_BEHIND_PASS_HPP_
