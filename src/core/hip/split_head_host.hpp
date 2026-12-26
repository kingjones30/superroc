#pragma once
// A family's two-stage output head as one object; see split_head.hpp.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "src/core/hip/split_head.hpp"
#include "src/core/sampling.hpp"

namespace superroc::hip::split_head {

/// The kept tokens of input `i` of a finished pass, for a sampler.
void ReadKept(const Top& top, int i, std::size_t vocab,
              sampling::PartialLogitRow* row);

struct HeadOptions {
  const char* name{"output head"};
  std::size_t beside{0};  ///< see Allocate
  int inputs{kInputs};    ///< the largest pass, up to kMaxInputs
};

/// A family's two-stage head: memory, load check, passes, counters, log.
/// One user at a time.
class Head {
public:
  /// Null when the head stays whole; `log` says why (one line, no newline).
  /// Its rows are compared with the full head's first, bit for bit and for
  /// every pass size, because rows of either head meet in one reply.
  static std::unique_ptr<Head> Create(std::unique_ptr<Rows> code,
                                      const void* weights, core::GgmlType type,
                                      std::size_t rows, std::size_t width,
                                      const HeadOptions& options,
                                      hipStream_t stream, std::string* log);
  ~Head();
  Head(const Head&) = delete;
  Head& operator=(const Head&) = delete;

  /// Launches both stages for `n` inputs `x` and the download of the result.
  /// `token`, if any, gets the n best tokens on the device (0 in an open
  /// pass). Without `kept` only the best tokens come to the host. The result
  /// is ready when the stream is, and the caller waits for the stream before
  /// the next launch: that one counts the last result and overwrites it.
  /// `estimates`: see LaunchBounds.
  [[nodiscard]] bool Launch(const void* x, int n, float slack, bool kept,
                            std::uint32_t* token, hipStream_t stream,
                            float* estimates = nullptr);
  /// After the stream: whether the last pass decided nothing.
  [[nodiscard]] bool open() const noexcept;
  /// After the stream: the best token of input `i`, or nothing.
  [[nodiscard]] std::optional<std::uint32_t> Best(int i) const noexcept;
  /// After the stream: the tokens input `i` kept, of a vocabulary of `vocab`.
  void Read(int i, std::size_t vocab, sampling::PartialLogitRow* row) const;
  /// The full head for the same inputs.
  [[nodiscard]] bool Full(const void* x, float* logits, int n,
                          hipStream_t stream);
  /// A drafter's pass over the first `rows` rows, for one input at `x`: every
  /// row's estimate goes to `logits`, and the rows that may lie within `slack`
  /// of the best one get their value from the full head's row code. The
  /// largest of them is then the full head's best token among those rows. The
  /// caller brings DraftBytes(rows) of memory, so passes of several sessions
  /// do not meet; the result stays on the device.
  [[nodiscard]] bool Draft(const void* x, int rows, float slack, void* memory,
                           float* logits, hipStream_t stream) const;
  [[nodiscard]] static std::size_t DraftBytes(int rows);
  /// Counts a row whose kept tokens did not decide the next token.
  void CountUndecided() noexcept { ++stats_.undecided; }

  [[nodiscard]] std::size_t bytes() const noexcept { return memory_.bytes; }

  struct Stats {
    std::uint64_t passes{0}, inputs{0}, computed{0}, open{0}, over{0},
        undecided{0}, full{0};
  };
  [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

private:
  Head() = default;
  void Settle() const;  ///< adds the finished pass to the counters

  std::unique_ptr<Rows> code_;
  std::string name_;
  Memory memory_;
  Top* host_{nullptr};
  int rows_{0}, width_{0}, tops_{1}, inputs_{0};
  bool kept_{false};
  // SUPERROC_SPLIT_HEAD_CHECK=1: every pass is compared with the full head.
  float* audit_logits_{nullptr};
  Audit* audit_{nullptr};
  mutable bool unsettled_{false};
  mutable Stats stats_;
};

}  // namespace superroc::hip::split_head
