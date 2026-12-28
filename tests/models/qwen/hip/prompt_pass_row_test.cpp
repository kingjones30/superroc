// Where a row of a prompt pass lies when the pass ran as a pair of pieces half
// a layer apart: the first piece's rows are in a buffer of their own, the
// second piece's rows where one pass keeps them all, so the half the row lies
// in decides the address. A saved row of either half (the in-pass grid) must
// come out at its own place, and a row past the pass must throw rather than
// read another pass's rows.
#include "src/models/qwen/hip/detail/prompt_pass_row.hpp"

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using superroc::hip::detail::PromptPassRowPlace;
using superroc::hip::detail::PromptPassRowPlaceOf;

int failures{0};

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

void CheckPlace(std::size_t row, std::size_t rows, std::size_t first, int half,
                std::size_t inside, std::string_view what) {
  const auto place = PromptPassRowPlaceOf(row, rows, first);
  Check(place.half == half && place.row == inside,
        std::string(what) + ": half " + std::to_string(place.half) + " row " +
            std::to_string(place.row));
}

void Throws(std::size_t row, std::size_t rows, std::size_t first,
            std::string_view what) {
  try {
    (void)PromptPassRowPlaceOf(row, rows, first);
  } catch (const std::exception&) {
    return;
  }
  Check(false, std::string(what) + ": read past the pass instead of throwing");
}

// One piece of 4,096 rows and another of the same: the two halves meet at the
// middle of the pass.
void PairOfEqualHalves() {
  constexpr std::size_t kRows = 4096 + 4096;
  constexpr std::size_t kFirst = 4096;
  CheckPlace(0, kRows, kFirst, 0, 0, "first row of the first half");
  CheckPlace(1, kRows, kFirst, 0, 1, "second row of the first half");
  CheckPlace(4095, kRows, kFirst, 0, 4095, "last row of the first half");
  CheckPlace(4096, kRows, kFirst, 1, 0, "first row of the second half");
  CheckPlace(4097, kRows, kFirst, 1, 1, "second row of the second half");
  CheckPlace(8191, kRows, kFirst, 1, 4095, "last row of the pass");
  Throws(kRows, kRows, kFirst, "one past the last row");
  Throws(kRows + 1, kRows, kFirst, "a row of another pass");
}

// A first piece of 4,096 and a second of 1,024: the second half's rows start
// at the first piece's end, not at the middle.
void PairOfUnequalHalves() {
  constexpr std::size_t kRows = 4096 + 1024;
  constexpr std::size_t kFirst = 4096;
  CheckPlace(4095, kRows, kFirst, 0, 4095, "last row the pair's own rows hold");
  CheckPlace(4096, kRows, kFirst, 1, 0, "first row after the first half");
  CheckPlace(5119, kRows, kFirst, 1, 1023, "last row of the pass");
  Throws(kRows, kRows, kFirst, "one past a short second half");
}

// Rows the in-pass grid saves: one in each half, at the place a reader asks
// for (position - 1 - begin).
void GridRowsOfBothHalves() {
  constexpr std::size_t kFirst = 2048;
  for (const std::size_t rows : {4096U + 2048U, 4096U + 1024U}) {
    const std::string label = "pass of " + std::to_string(rows);
    CheckPlace(600, rows, kFirst, 0, 600, label + ": grid row of the first");
    CheckPlace(kFirst - 1, rows, kFirst, 0, kFirst - 1,
               label + ": grid row at the seam");
    CheckPlace(kFirst, rows, kFirst, 1, 0, label + ": grid row after the seam");
    CheckPlace(kFirst + 700, rows, kFirst, 1, 700,
               label + ": grid row of the second");
    CheckPlace(rows - 1, rows, kFirst, 1, rows - 1 - kFirst,
               label + ": the pass's own last row");
    Throws(rows, rows, kFirst, label + ": past the pass");
  }
}

// A pass that ran on its own keeps every row in the arena's rows.
void PassOfOnePiece() {
  for (const std::size_t rows : {512U, 4096U}) {
    const std::string label = "pass of " + std::to_string(rows);
    CheckPlace(0, rows, 0, 1, 0, label + ": first row");
    CheckPlace(rows - 1, rows, 0, 1, rows - 1, label + ": last row");
    Throws(rows, rows, 0, label + ": past the pass");
  }
}

// A split that no pass can have must not read as a short one.
void ImpossibleSplit() {
  Throws(0, 1024, 2048, "a first half longer than the pass");
  Throws(1023, 1024, 2048, "the last row of an impossible pass");
}

}  // namespace

int main() {
  PairOfEqualHalves();
  PairOfUnequalHalves();
  GridRowsOfBothHalves();
  PassOfOnePiece();
  ImpossibleSplit();
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
