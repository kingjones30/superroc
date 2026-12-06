// Flint prompt-pass drafter taps: only rows at or after the drafter's first
// consumed row are copied to the host. FlintTapSkipRows gives the number of
// leading rows of a chunk to leave out.

#include "src/models/flint/flint_capture.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::cout << "FAIL " << what << "\n";
    ++failures;
  }
}

}  // namespace

int main() {
  using superroc::models::flint::FlintTapSkipRows;
  // No window boundary: every row is copied.
  Check(FlintTapSkipRows(0, 0, 512) == 0, "first row 0, chunk at 0");
  Check(FlintTapSkipRows(0, 4096, 512) == 0, "first row 0, later chunk");
  // Boundary inside the chunk: the rows before it are skipped.
  Check(FlintTapSkipRows(300, 0, 512) == 300, "boundary inside first chunk");
  Check(FlintTapSkipRows(4100, 4096, 512) == 4, "boundary inside chunk");
  // Boundary at or before the chunk start: nothing skipped.
  Check(FlintTapSkipRows(4096, 4096, 512) == 0, "boundary at chunk start");
  Check(FlintTapSkipRows(100, 4096, 512) == 0, "boundary before chunk");
  // Boundary past the chunk: the whole chunk is skipped, never more.
  Check(FlintTapSkipRows(9000, 4096, 512) == 512, "boundary past chunk");
  Check(FlintTapSkipRows(4608, 4096, 512) == 512, "boundary at chunk end");
  Check(FlintTapSkipRows(4607, 4096, 512) == 511, "one row left");
  // Largest positions do not wrap.
  Check(FlintTapSkipRows(0xFFFFFFFFU, 0xFFFFFF00U, 512) == 255,
        "top of the position range");
  Check(FlintTapSkipRows(0xFFFFFFFFU, 0, 1) == 1, "one-row chunk");
  if (failures == 0) {
    std::cout << "flint_capture_test PASS\n";
    return 0;
  }
  return 1;
}
