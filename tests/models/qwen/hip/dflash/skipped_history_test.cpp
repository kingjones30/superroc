#include "src/models/qwen/hip/dflash/skipped_history.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using superroc::hip::DFlashSkippedHistory;

void Require(bool pass, const char* message) {
  if (!pass)
    throw std::runtime_error(message);
}

void TestEveryStartingSlot() {
  for (std::uint32_t capacity = 1; capacity <= 32; ++capacity) {
    for (std::uint32_t start = 0; start < capacity; ++start) {
      for (std::uint32_t first = 0; first <= capacity + 1; ++first) {
        DFlashSkippedHistory history;
        std::vector<int> expected(capacity, 1), actual = expected;
        std::uint32_t written = 0;
        auto advance = [&](std::uint32_t position, std::uint32_t rows) {
          for (std::uint32_t i = 0; i < rows; ++i)
            expected[(position + i) % capacity] = 0;
          history.Advance(position, rows, capacity,
                          [&](std::uint32_t slot, std::uint32_t count) {
                            Require(slot < capacity && count > 0 &&
                                        count <= capacity - slot,
                                    "clear must stay inside the ring");
                            std::fill_n(actual.begin() + slot, count, 0);
                            written += count;
                          });
          Require(expected == actual, "checkpoint differs after skip");
          Require(written == std::min(position + rows - start, capacity),
                  "each physical row should be cleared once");
        };
        advance(start, first);
        advance(start + first, capacity / 3);
        advance(start + first + capacity / 3, 3 * capacity);
        // Restoring a different snapshot at the same position may replace
        // every row. No information about the old zeros may carry over.
        history.Forget();
        std::fill(actual.begin(), actual.end(), 1);
        expected = actual;
        written = 0;
        advance(start, capacity);
      }
    }
  }
}

void TestRetryAndLargeSkip() {
  DFlashSkippedHistory history;
  std::uint32_t calls = 0;
  try {
    history.Advance(6, 4, 8, [&](auto, auto) {
      if (++calls == 2)
        throw std::runtime_error("second enqueue failed");
    });
  } catch (const std::runtime_error&) {
  }
  Require(calls == 2, "exercise the wrapped enqueue");
  std::uint32_t cleared = 0;
  history.Advance(6, 4, 8, [&](auto, auto n) { cleared += n; });
  Require(cleared == 4, "retry must cover both spans");
  history.Forget();
  calls = 0;
  history.Advance(7, std::numeric_limits<std::uint32_t>::max() - 7, 2048,
                  [&](auto slot, auto n) {
                    Require(slot == 0 && n == 2048, "clear one whole ring");
                    ++calls;
                  });
  Require(calls == 1, "no work proportional to the long prefix");
}
}  // namespace

int main() {
  TestEveryStartingSlot();
  TestRetryAndLargeSkip();
  std::cout << "skipped_history_test passed\n";
}
