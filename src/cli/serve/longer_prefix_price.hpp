#ifndef SUPERROC_SERVER_LONGER_PREFIX_PRICE_HPP_
#define SUPERROC_SERVER_LONGER_PREFIX_PRICE_HPP_

#include <chrono>
#include <cstddef>
#include <mutex>
#include <optional>

namespace superroc::server {

/// Weighs the two ways to a prompt whose beginning is stored twice: a shorter
/// copy in memory, and a longer one on disk.
///
/// The disk saves the tokens between the two at the rate this server reads
/// prompts, and costs its file at the rate this server restored files so far,
/// checks included. Until something was measured both rates are careful: a
/// fast prompt and a slow disk, so the server stays with the copy in memory
/// when in doubt.
class LongerPrefixPrice {
public:
  using Clock = std::chrono::steady_clock;

  /// Tokens per second. Faster than the families here read a long prompt.
  static constexpr double kFirstPromptRate = 4000.0;
  /// Bytes per second, a slow solid-state disk with its checks.
  static constexpr double kFirstReadRate = 1e9;
  /// Less than this says more about the start of the work than its rate.
  static constexpr std::size_t kPromptTokens = 1024;
  static constexpr std::size_t kReadBytes = std::size_t{16} << 20;
  /// Share of the saved time a read may take. The rest covers the error of
  /// the two rates.
  static constexpr double kReadShare = 0.75;
  /// How long a slow disk counts as slow. Afterwards it gets another try,
  /// since only a read can show that it is fast again.
  static constexpr std::chrono::minutes kSlowDiskAge{10};

  /// `seconds`: from the first pass over `tokens` prompt tokens to the end of
  /// the last, with everything a caller waits for in between.
  void NotePrompt(std::size_t tokens, double seconds) {
    if (tokens < kPromptTokens || !(seconds > 0.0))
      return;
    const std::lock_guard lock(mutex_);
    prompt_.Add(static_cast<double>(tokens), seconds);
  }

  /// A finished restore of a file of `bytes`.
  void NoteRead(std::size_t bytes, double seconds,
                Clock::time_point now = Clock::now()) {
    if (bytes < kReadBytes || !(seconds > 0.0))
      return;
    const std::lock_guard lock(mutex_);
    read_.Add(static_cast<double>(bytes), seconds);
    read_at_ = now;
  }

  /// A restore that ended after its time, or would have.
  void NoteGivenUp(Clock::time_point now = Clock::now()) {
    const std::lock_guard lock(mutex_);
    given_up_at_ = now;
  }

  /// The seconds a restore of the longer prefix may take, or zero when the
  /// copy in memory is the faster way.
  [[nodiscard]] double ReadSeconds(std::size_t memory_tokens,
                                   std::size_t disk_tokens,
                                   std::size_t file_bytes,
                                   Clock::time_point now = Clock::now()) {
    if (disk_tokens <= memory_tokens)
      return 0.0;
    const std::lock_guard lock(mutex_);
    if (given_up_at_ && now - *given_up_at_ < kSlowDiskAge)
      return 0.0;
    if (now - read_at_ > kSlowDiskAge)
      read_ = {};
    const double limit = kReadShare *
                         static_cast<double>(disk_tokens - memory_tokens) /
                         prompt_.PerSecond(kFirstPromptRate);
    return static_cast<double>(file_bytes) <=
                   limit * read_.PerSecond(kFirstReadRate)
               ? limit
               : 0.0;
  }

private:
  /// Amount over time, where each older entry counts for half of the next.
  struct Rate {
    double amount{0.0};
    double seconds{0.0};
    void Add(double more, double took) {
      amount = amount / 2 + more;
      seconds = seconds / 2 + took;
    }
    [[nodiscard]] double PerSecond(double first) const {
      return seconds > 0.0 ? amount / seconds : first;
    }
  };

  std::mutex mutex_;
  Rate prompt_;
  Rate read_;
  Clock::time_point read_at_{};
  std::optional<Clock::time_point> given_up_at_;
};

}  // namespace superroc::server

#endif
