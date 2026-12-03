// Inkling 2 image rows: the rows a prompt pass needs and the coverage check
// that refuses a pass over image positions without them. CPU only.

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/inkling2/vision/image_rows.hpp"

namespace {

using superroc::models::inkling2::vision::ImageCoverageError;
using superroc::models::inkling2::vision::ImagePositions;
using superroc::models::inkling2::vision::ImageRowsInSpan;
using superroc::models::inkling2::vision::ImageRowSpan;
using superroc::models::inkling2::vision::ImageSlot;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (condition) {
    std::cout << "PASS " << message << "\n";
  } else {
    std::cout << "FAIL " << message << "\n";
    ++failures;
  }
}

using Positions = std::vector<std::uint32_t>;

// Two images: 4 rows at positions 10..13 (rows 0..3) and 3 rows at
// positions 40..42 (rows 4..6).
const std::vector<ImageSlot> kSlots = {{10, 4, 0}, {40, 3, 4}};

void TestRowsInSpan() {
  const ImageRowSpan whole = ImageRowsInSpan(kSlots, 0, 100);
  Check(whole.row_offset == 0 &&
            whole.positions == Positions{10, 11, 12, 13, 40, 41, 42},
        "a pass over the whole prompt takes every row from row 0");
  const ImageRowSpan first = ImageRowsInSpan(kSlots, 0, 20);
  Check(first.row_offset == 0 && first.positions == Positions{10, 11, 12, 13},
        "a pass that ends between the images takes the first image");
  const ImageRowSpan second = ImageRowsInSpan(kSlots, 20, 80);
  Check(second.row_offset == 4 && second.positions == Positions{40, 41, 42},
        "a pass that starts between the images starts at the second image's "
        "rows");
  const ImageRowSpan inside = ImageRowsInSpan(kSlots, 12, 30);
  Check(inside.row_offset == 2 && inside.positions == Positions{12, 13, 40, 41},
        "a pass that starts and ends inside images takes the partial rows");
  const ImageRowSpan cut = ImageRowsInSpan(kSlots, 0, 12);
  Check(cut.row_offset == 0 && cut.positions == Positions{10, 11},
        "a pass that ends inside the first image stops there");
  Check(ImageRowsInSpan(kSlots, 14, 26).positions.empty(),
        "a pass between the images takes no row");
  Check(ImageRowsInSpan(kSlots, 43, 500).positions.empty(),
        "a pass after the images takes no row");
  Check(ImageRowsInSpan(kSlots, 10, 0).positions.empty(),
        "an empty pass takes no row");
  Check(ImageRowsInSpan({}, 0, 100).positions.empty(),
        "a request without images takes no row");
  Check(ImagePositions(kSlots) == Positions{10, 11, 12, 13, 40, 41, 42},
        "image positions list every slot position in order");
}

void TestCoverage() {
  const Positions images = ImagePositions(kSlots);
  const Positions none;
  // The bug this guards: a pass over image positions handed no rows.
  const std::string missing = ImageCoverageError(images, 0, 100, none, false);
  Check(!missing.empty() &&
            missing.find("7 image positions") != std::string::npos &&
            missing.find("rows for 0") != std::string::npos,
        "a pass over image positions without rows is refused: " + missing);
  Check(ImageCoverageError(images, 0, 100, images, false).empty(),
        "a pass handed every row it covers is accepted");
  // The handed rows come from the same helper the serve layer uses.
  for (const std::uint32_t start : {0U, 5U, 11U, 13U, 14U, 39U, 41U, 43U}) {
    for (const std::size_t count : {1U, 2U, 6U, 30U, 64U}) {
      const ImageRowSpan span = ImageRowsInSpan(kSlots, start, count);
      Check(ImageCoverageError(images, start, count, span.positions, false)
                .empty(),
            "rows from ImageRowsInSpan cover the pass at " +
                std::to_string(start) + "+" + std::to_string(count));
    }
  }
  const Positions partial = {10, 11, 12, 13};
  Check(!ImageCoverageError(images, 0, 100, partial, false).empty(),
        "a pass handed only the first image's rows is refused");
  const Positions shifted = {11, 12, 13, 14};
  Check(!ImageCoverageError(images, 0, 20, shifted, false).empty(),
        "a pass handed rows for the wrong positions is refused");
  Check(ImageCoverageError(images, 14, 26, none, false).empty(),
        "a pass between the images needs no row");
  Check(ImageCoverageError(images, 43, 2000, none, false).empty(),
        "a pass after the images (generated tokens) needs no row");
  Check(ImageCoverageError(none, 0, 100, none, false).empty(),
        "a request without images accepts every pass");
  // One-token passes: a step row covers exactly one image position.
  Check(ImageCoverageError(images, 12, 1, none, true).empty(),
        "a one-token pass on an image position with its step row is accepted");
  Check(!ImageCoverageError(images, 12, 1, none, false).empty(),
        "a one-token pass on an image position without a row is refused");
  Check(ImageCoverageError(images, 20, 1, none, false).empty(),
        "a one-token pass on a text position needs no row");
  Check(!ImageCoverageError(images, 10, 4, none, true).empty(),
        "a step row cannot cover a multi-token pass over image positions");
  // Positions at the top of the 32-bit range do not wrap.
  const Positions high = {4294967290U, 4294967291U};
  Check(!ImageCoverageError(high, 4294967289U, 6, none, false).empty() &&
            ImageCoverageError(high, 4294967289U, 6, high, false).empty(),
        "positions near the 32-bit limit are checked without wrapping");
}

}  // namespace

int main() {
  TestRowsInSpan();
  TestCoverage();
  if (failures == 0) {
    std::cout << "inkling2_image_rows_test PASS\n";
    return 0;
  }
  std::cout << "inkling2_image_rows_test FAIL (" << failures << " failures)\n";
  return 1;
}
