// DFlashValueWidth: the draft width chosen by expected value from the slots'
// top-1 probabilities and a verify cost per row count, and the accept rates
// it learns from verified rounds.
#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen/hip/dflash/value_width.hpp"

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

// Verify ms for 1..8 rows: a plain step of 20 ms and 7 ms per extra row.
constexpr std::array<double, 9> kVerify{0.0,  20.0, 27.0, 34.0, 41.0,
                                        48.0, 55.0, 62.0, 69.0};

// Flint's verify table: a plain step first, every further row costs more,
// deeper buckets cost more, and a confident block keeps its slots.
void TestFlintTable() {
  using superroc::hip::kFlintVerifyMs;
  for (int b = 0; b < 4; ++b) {
    for (int r = 2; r <= 8; ++r) {
      Expect(kFlintVerifyMs[b][r] > kFlintVerifyMs[b][r - 1],
             "a Flint verify row costs time");
    }
    if (b > 0) {
      Expect(kFlintVerifyMs[b][1] >= kFlintVerifyMs[b - 1][1],
             "a deeper Flint bucket is not cheaper");
    }
  }
  superroc::hip::DFlashValueWidth table;
  const std::vector<float> sure(7, 0.999F);
  Expect(table.Choose(sure, kFlintVerifyMs[1]) == 7U,
         "sure Flint slots keep the block");
  const std::vector<float> unsure(7, 0.01F);
  Expect(table.Choose(unsure, kFlintVerifyMs[3]) == 0U,
         "unsure Flint slots make a plain step");
  std::cout << "PASS flint table\n";
}

void TestBins() {
  using superroc::hip::DFlashValueWidth;
  Expect(DFlashValueWidth::Bin(0.0F) == 0U, "zero is bin 0");
  Expect(DFlashValueWidth::Bin(-1.0F) == 0U, "negative is bin 0");
  Expect(DFlashValueWidth::Bin(0.5F) == 6U, "0.5 is bin 6");
  Expect(DFlashValueWidth::Bin(1.0F) == 11U, "1.0 is the last bin");
  std::cout << "PASS bins\n";
}

void TestChoosePrior() {
  superroc::hip::DFlashValueWidth table;
  const std::vector<float> sure(7, 0.999F);
  Expect(table.Choose(sure, kVerify.data()) == 7U,
         "sure slots keep the whole block");
  const std::vector<float> unsure(7, 0.01F);
  Expect(table.Choose(unsure, kVerify.data()) == 0U,
         "unsure slots make a plain step");
  // One confident slot then doubt: (1 + 0.96) / 27 beats 1 / 20, and a
  // second slot at 0.04 adds less than its verify row costs.
  const std::vector<float> mixed{0.999F, 0.01F, 0.01F};
  Expect(table.Choose(mixed, kVerify.data()) == 1U,
         "the width stops where the expected gain falls below the cost");
  Expect(table.Choose(std::vector<float>{}, kVerify.data()) == 0U,
         "no slots is a plain step");
  std::cout << "PASS choose from the prior\n";
}

void TestTraining() {
  superroc::hip::DFlashValueWidth table;
  const unsigned bin = superroc::hip::DFlashValueWidth::Bin(0.5F);
  const double before = table.Rate(0, bin);
  const std::vector<float> kept(3, 0.5F);
  for (int round = 0; round < 40; ++round) {
    table.Train(kept, 3);
  }
  Expect(table.Rate(0, bin) > 0.9 && table.Rate(2, bin) > 0.9,
         "accepted links learn a high rate");
  Expect(table.Rate(3, bin) == before, "an unkept link stays at the prior");
  superroc::hip::DFlashValueWidth rejecting;
  for (int round = 0; round < 40; ++round) {
    rejecting.Train(kept, 0);
  }
  Expect(rejecting.Rate(0, bin) < 0.1, "a rejected first link learns low");
  Expect(rejecting.Rate(1, bin) == before,
         "links past the first rejection are never judged");
  const std::vector<float> half(7, 0.5F);
  Expect(table.Choose(half, kVerify.data()) >= 3U,
         "a learned high rate widens the block");
  Expect(rejecting.Choose(half, kVerify.data()) == 0U,
         "a learned low rate makes a plain step");
  std::cout << "PASS training\n";
}

}  // namespace

int main() {
  try {
    TestBins();
    TestFlintTable();
    TestChoosePrior();
    TestTraining();
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << "\n";
    return 1;
  }
}
