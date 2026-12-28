#include "src/cli/serve/shutdown_signals.hpp"

#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <system_error>

#include "src/core/stop_behind_pass.hpp"

namespace superroc::server {
namespace {

std::atomic<int> requested{0};
std::atomic<bool> watched{false};
static_assert(std::atomic<int>::is_always_lock_free &&
              std::atomic<bool>::is_always_lock_free);

// A signal may arrive on any thread. Only async-signal-safe calls belong here:
// sockets are closed and threads joined by the code that reads the request.
void OnSignal(int signal) noexcept {
  if (watched.load())
    requested.store(signal);
  else
    EndBySignal("[WARN] [server] event=shutdown_at_once signal=", signal);
}

}  // namespace

ShutdownSignals::ShutdownSignals() {
  requested.store(0);
  struct sigaction action{};
  action.sa_handler = OnSignal;
  ::sigemptyset(&action.sa_mask);
  if (::sigaction(SIGINT, &action, &previous_interrupt_) != 0)
    throw std::system_error(errno, std::generic_category(),
                            "install SIGINT handler");
  if (::sigaction(SIGTERM, &action, &previous_terminate_) != 0) {
    const int error = errno;
    (void)::sigaction(SIGINT, &previous_interrupt_, nullptr);
    throw std::system_error(error, std::generic_category(),
                            "install SIGTERM handler");
  }
}

ShutdownSignals::~ShutdownSignals() {
  (void)::sigaction(SIGTERM, &previous_terminate_, nullptr);
  (void)::sigaction(SIGINT, &previous_interrupt_, nullptr);
}

int ShutdownSignals::Requested() noexcept {
  return requested.load();
}

ShutdownSignals::Watch::Watch() noexcept {
  watched.store(true);
}

ShutdownSignals::Watch::~Watch() {
  watched.store(false);
}

void EndBySignal(std::string_view line, int signal) noexcept {
  char digits[12];
  std::size_t first = sizeof(digits);
  digits[--first] = '\n';
  int value = signal;
  do {
    digits[--first] = static_cast<char>('0' + value % 10);
    value /= 10;
  } while (value > 0);
  (void)!::write(STDERR_FILENO, line.data(), line.size());
  (void)!::write(STDERR_FILENO, digits + first, sizeof(digits) - first);
  core::EndByDefaultAction(signal);
}

}  // namespace superroc::server
