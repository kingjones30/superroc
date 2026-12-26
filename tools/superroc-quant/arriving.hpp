#ifndef SUPERROC_TOOLS_QUANT_ARRIVING_HPP_
#define SUPERROC_TOOLS_QUANT_ARRIVING_HPP_

// --input-part PART: quantize a file that is still being downloaded.
//
// The program that downloads writes to PART (the input's own name is used once
// it is there) and tells this one on standard input how far it got: one line
// per step, the number of bytes that are in the file without a gap. The line
// "ok" says that the whole file is there and is the right one. Until then
// nothing is published: when standard input ends without it, the run fails and
// leaves no output.

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace superroc::quant_tool {

class ArrivingInput {
public:
  /// Reads the progress lines from `fd` until it ends.
  explicit ArrivingInput(int fd) : state_(std::make_shared<State>()) {
    // Detached: at a failure this program ends while the line reader still
    // waits for the other one. It touches only the shared state.
    std::thread([fd, state = state_] { Read(fd, *state); }).detach();
  }

  /// True once the first `end` bytes are there, false after `patience`
  /// without them. Throws when no more will come.
  bool WaitFor(std::uint64_t end, std::chrono::milliseconds patience) const {
    std::unique_lock<std::mutex> lock(state_->mu);
    state_->cv.wait_for(lock, patience, [&] {
      return state_->ready >= end || state_->ok || state_->ended;
    });
    if (state_->ready >= end)
      return true;
    if (state_->ok || state_->ended)
      throw std::runtime_error(Stopped());
    return false;
  }
  /// Bytes that are there now; waits for the first ones and for more than
  /// `seen`. Returns `seen` when the file is complete.
  std::uint64_t WaitForMoreThan(std::uint64_t seen) const {
    std::unique_lock<std::mutex> lock(state_->mu);
    state_->cv.wait(lock, [&] {
      return state_->ready > seen || state_->ok || state_->ended;
    });
    if (state_->ready <= seen && !state_->ok)
      throw std::runtime_error(Stopped());
    return state_->ready;
  }
  /// Returns when the file is complete and checked. Throws otherwise.
  void WaitForOk() const {
    std::unique_lock<std::mutex> lock(state_->mu);
    state_->cv.wait(lock, [&] { return state_->ok || state_->ended; });
    if (!state_->ok)
      throw std::runtime_error(Stopped());
  }

private:
  struct State {
    std::mutex mu;
    std::condition_variable cv;
    std::uint64_t ready = 0;
    bool ok = false;
    bool ended = false;
  };

  std::string Stopped() const {
    return "the input stopped arriving after " + std::to_string(state_->ready) +
           " bytes";
  }

  static void Read(int fd, State& state) {
    std::string line;
    char buffer[256];
    for (;;) {
      const ssize_t n = ::read(fd, buffer, sizeof(buffer));
      if (n < 0 && errno == EINTR)
        continue;
      std::lock_guard<std::mutex> lock(state.mu);
      if (n <= 0) {
        state.ended = true;
        state.cv.notify_all();
        return;
      }
      for (ssize_t i = 0; i < n; ++i) {
        if (buffer[i] != '\n') {
          line.push_back(buffer[i]);
          continue;
        }
        if (line == "ok") {
          state.ok = true;
        } else if (!line.empty() && line.size() <= 18 &&
                   line.find_first_not_of("0123456789") == std::string::npos) {
          const std::uint64_t ready = std::stoull(line);
          if (ready > state.ready)
            state.ready = ready;
        }
        line.clear();
      }
      state.cv.notify_all();
    }
  }

  std::shared_ptr<State> state_;
};

}  // namespace superroc::quant_tool

#endif  // SUPERROC_TOOLS_QUANT_ARRIVING_HPP_
