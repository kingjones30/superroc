#ifndef SUPERROC_MODELS_QWEN_HIP_DFLASH_SKIPPED_HISTORY_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DFLASH_SKIPPED_HISTORY_HPP_

#include <algorithm>
#include <cstdint>

namespace superroc::hip {

// A skipped prefix can span many passes. Its last rows are already zero in
// every layer, including when a checkpoint is taken between two passes.
// One instance per executor. The ring capacity is fixed for its lifetime.
class DFlashSkippedHistory {
public:
  // Call before writing new key/value rows, restoring or resetting a session.
  void Forget() noexcept { zeros_ = 0; }

  // The caller checks that position is the next committed row. The known
  // zeros immediately precede position, so a full turn through the ring
  // reaches them only after all other slots have been cleared.
  template<class Clear>
  void Advance(std::uint32_t position, std::uint32_t rows,
               std::uint32_t capacity, Clear clear) {
    const auto count = std::min(rows, capacity - zeros_);
    if (count == 0)
      return;
    const auto slot = count == capacity ? 0U : position % capacity;
    const auto first = std::min(count, capacity - slot);
    clear(slot, first);
    if (count > first)
      clear(0U, count - first);
    // A failed enqueue can be retried without assuming that it wrote zeros.
    zeros_ += count;
  }

private:
  std::uint32_t zeros_{0};
};

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_QWEN_HIP_DFLASH_SKIPPED_HISTORY_HPP_
