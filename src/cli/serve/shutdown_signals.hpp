#pragma once

#include <csignal>
#include <string_view>

namespace superroc::server {

/// Takes SIGINT and SIGTERM for as long as it lives. While a Watch lives, a
/// signal only asks: the running step (a pass of the GPU, a request) is
/// finished, and whoever made the Watch ends the program. Without one a signal
/// ends the process at once and says so on stderr.
class ShutdownSignals {
public:
  /// Forgets an earlier request. Throws std::system_error.
  ShutdownSignals();
  /// Puts the previous handlers back.
  ~ShutdownSignals();
  ShutdownSignals(const ShutdownSignals&) = delete;
  ShutdownSignals& operator=(const ShutdownSignals&) = delete;

  /// The signal that asked for an end, or 0. To be read between two steps, and
  /// once more after the Watch is gone.
  [[nodiscard]] static int Requested() noexcept;

  class Watch {
  public:
    Watch() noexcept;
    ~Watch();
    Watch(const Watch&) = delete;
    Watch& operator=(const Watch&) = delete;
  };

private:
  struct sigaction previous_interrupt_{};
  struct sigaction previous_terminate_{};
};

/// For signal handlers: writes `line` and the number of `signal` to stderr,
/// then lets the default action of `signal` end the process, so that the exit
/// status and a core dump still name it.
void EndBySignal(std::string_view line, int signal) noexcept;

}  // namespace superroc::server
