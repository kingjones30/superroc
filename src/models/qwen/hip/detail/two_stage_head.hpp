#pragma once
// The output head read in two stages (src/core/hip/split_head.hpp) for the
// models of this runtime. One object per model serves all of its sessions;
// each session keeps the tops of its own last rows.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "src/core/hip/split_head_host.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::models {
struct QwenModelWeights;
}  // namespace superroc::models

namespace superroc::hip::detail {

/// The rows of one session's last pass whose head read only the top. What the
/// head read is kept too, so a reader of a whole row can still have it.
class KeptHeadRows {
public:
  /// Every row is whole again (or gone).
  void Clear() noexcept { rows_.clear(); }
  /// Whether row `row` holds its top only.
  [[nodiscard]] bool Has(std::size_t row) const noexcept {
    return row < rows_.size() && !whole_[row];
  }
  [[nodiscard]] const sampling::PartialLogitRow& Row(std::size_t row) const {
    return rows_[row];
  }
  /// What the head read for `row`, in memory the device reads too.
  [[nodiscard]] std::span<const float> Input(std::size_t row) const {
    return {input_.get() + row * width_, width_};
  }
  void MarkWhole(std::size_t row) { whole_[row] = 1; }
  /// Becomes a copy of row `row` of `from`; nothing when that row is whole.
  void Take(const KeptHeadRows& from, std::size_t row);

private:
  friend class QwenTwoStageHead;
  struct HostFree {
    void operator()(float* pointer) const noexcept {
      (void)hipHostFree(pointer);
    }
  };
  void Reserve(std::size_t rows, std::size_t width);

  std::vector<sampling::PartialLogitRow> rows_;
  std::vector<std::uint8_t> whole_;
  std::unique_ptr<float, HostFree> input_;
  std::size_t width_{0}, capacity_{0};
};

class QwenTwoStageHead {
public:
  /// Null when the switch is off, or the head stays whole (the log says why).
  /// `beside`: device bytes to leave free besides the usual reserve.
  static std::unique_ptr<QwenTwoStageHead> Create(
      const models::QwenModelWeights& weights, std::size_t beside,
      hipStream_t stream);

  /// Consecutive rows of a pass that belong to one session.
  struct Part {
    std::size_t rows;
    KeptHeadRows* kept;
  };
  /// Runs the head on `tokens.size()` rows of `inputs` and waits for it.
  /// True: `tokens` holds the best token of each row, `kept` the tops down to
  /// `slack` below them (none with slack 0: a greedy reader needs no more).
  /// False: nothing was decided and nothing is kept; run the whole head. A
  /// pass of more than kMaxRows rows takes a launch and a wait for each group
  /// of them. That pays for a wide vocabulary matrix, so the caller says up to
  /// how many rows (`longest`).
  [[nodiscard]] bool Run(const float* inputs, float slack,
                         std::span<const Part> parts,
                         std::span<tokenization::TokenId> tokens,
                         hipStream_t stream, std::size_t longest);
  /// Launches the whole head for `rows` rows, up to 8, as many logits each as
  /// the head has rows.
  void Whole(const float* input, float* logits, hipStream_t stream,
             std::size_t rows = 1);
  /// The whole row for an input kept on the host.
  void Whole(std::span<const float> input, std::span<float> logits,
             hipStream_t stream);
  /// A drafter's head over the first `rows` rows: see split_head::Head::Draft.
  [[nodiscard]] bool Draft(const float* input, std::size_t rows, float slack,
                           void* memory, float* logits,
                           hipStream_t stream) const {
    return head_->Draft(input, static_cast<int>(rows), slack, memory, logits,
                        stream);
  }
  [[nodiscard]] static std::size_t DraftBytes(std::size_t rows) {
    return split_head::Head::DraftBytes(static_cast<int>(rows));
  }
  void CountUndecided() noexcept { head_->CountUndecided(); }
  [[nodiscard]] std::size_t bytes() const noexcept { return head_->bytes(); }

  ~QwenTwoStageHead();
  QwenTwoStageHead(const QwenTwoStageHead&) = delete;
  QwenTwoStageHead& operator=(const QwenTwoStageHead&) = delete;

  /// Rows one pass can hold.
  static constexpr std::size_t kMaxRows = split_head::kMaxInputs;

private:
  QwenTwoStageHead() = default;

  std::mutex mutex_;  ///< one pass at a time: sessions share the lists
  std::unique_ptr<split_head::Head> head_;
  std::size_t vocab_{0}, width_{0};
  std::size_t head_rows_{0};  ///< fewer than vocab_ where the ids are padded
  float* staged_input_{nullptr};   ///< pinned, one row
  float* staged_logits_{nullptr};  ///< pinned, one whole row
};

}  // namespace superroc::hip::detail
