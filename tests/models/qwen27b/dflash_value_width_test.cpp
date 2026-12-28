// DFlashValueWidth: the draft width chosen by expected value from the slots'
// top-1 probabilities and a verify cost per row count, and the accept rates
// it learns from verified rounds.
#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/inkling2/dspark/dspark_value.hpp"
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
  using superroc::hip::kFlint11RoundMs;
  using superroc::hip::kFlintVerifyMs;
  for (int i = 1; i <= 8; ++i)
    Expect(kFlint11RoundMs[i] > kFlint11RoundMs[i - 1], "round cost increases");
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
  Expect(table.Choose(sure, kFlint11RoundMs) == 7U, "keep sure slots");
  Expect(table.Choose(unsure, kFlint11RoundMs) == 0U, "drop weak slots");
  const std::array<float, 1> mid{0.16F};
  Expect(table.Choose(mid, kFlint11RoundMs) == 1U &&
             table.Choose(mid, kFlintVerifyMs[1]) == 0U,
         "round price changes width");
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

void TestCalibratedBins() {
  using superroc::hip::DFlashCalibratedWidth;
  Expect(DFlashCalibratedWidth::Bin(0.0F) == 0U, "cal zero is bin 0");
  Expect(DFlashCalibratedWidth::Bin(0.05F) == 0U, "cal 0.05 is bin 0");
  Expect(DFlashCalibratedWidth::Bin(0.5F) == 5U, "cal 0.5 is bin 5");
  Expect(DFlashCalibratedWidth::Bin(0.89F) == 8U, "cal 0.89 is bin 8");
  Expect(DFlashCalibratedWidth::Bin(0.9F) == 9U, "cal 0.9 is bin 9");
  Expect(DFlashCalibratedWidth::Bin(0.95F) == 10U, "cal 0.95 is bin 10");
  Expect(DFlashCalibratedWidth::Bin(0.98F) == 11U, "cal 0.98 is bin 11");
  Expect(DFlashCalibratedWidth::Bin(0.99F) == 12U, "cal 0.99 is bin 12");
  Expect(DFlashCalibratedWidth::Bin(0.999F) == 13U, "cal 0.999 is bin 13");
  Expect(DFlashCalibratedWidth::Bin(1.0F) == 13U, "cal 1.0 is bin 13");
  std::cout << "PASS calibrated bins\n";
}

void TestCalibratedPriors() {
  using superroc::hip::DFlashCalibratedWidth;
  DFlashCalibratedWidth greedy;
  DFlashCalibratedWidth coupled(true);
  // The DFlash2 greedy prior rates a 0.4-0.5 proposal at 0.44, where the
  // old Laplace-toward-center prior sat near 0.04-0.46 off.
  Expect(greedy.Rate(0, DFlashCalibratedWidth::Bin(0.05F)) == 0.10,
         "cal greedy low-p prior is 0.10");
  Expect(greedy.Rate(3, DFlashCalibratedWidth::Bin(0.45F)) == 0.44,
         "cal greedy mid-p prior is 0.44");
  Expect(greedy.Rate(0, DFlashCalibratedWidth::Bin(0.99F)) == 0.98,
         "cal greedy top prior is 0.98");
  Expect(coupled.Rate(0, DFlashCalibratedWidth::Bin(0.45F)) == 0.53,
         "cal coupled mid-p prior is 0.53");
  Expect(coupled.Rate(0, DFlashCalibratedWidth::Bin(0.05F)) == 0.18,
         "cal coupled low-p prior is 0.18");
  Expect(greedy.Weight(0, 0) == 16.0, "cal prior weight is 16");
  std::cout << "PASS calibrated priors\n";
}

void TestCalibratedDraftCost() {
  using superroc::hip::DFlashCalibratedWidth;
  DFlashCalibratedWidth table;
  const std::vector<float> sure(7, 0.999F);
  Expect(table.Choose(sure, kVerify.data(), 0.0) == 7U,
         "cal sure slots keep the block when drafting is free");
  Expect(table.Choose(sure, kVerify.data(), 1000.0) == 7U,
         "cal sure slots keep the block when drafting is already spent");
  const std::vector<float> unsure(7, 0.01F);
  Expect(table.Choose(unsure, kVerify.data(), 0.0) == 0U,
         "cal unsure slots make a plain step");
  const std::vector<float> mixed{0.999F, 0.01F, 0.01F};
  Expect(table.Choose(mixed, kVerify.data(), 0.0) == 1U,
         "cal free draft keeps one sure slot");
  Expect(table.Choose(mixed, kVerify.data(), 1000.0) == 2U,
         "cal sunk draft cost verifies a further cheap row");
  std::cout << "PASS calibrated draft cost\n";
}

void TestCalibratedLearning() {
  using superroc::hip::DFlashCalibratedWidth;
  DFlashCalibratedWidth table;
  const std::size_t bin = DFlashCalibratedWidth::Bin(0.5F);
  const std::vector<float> kept(3, 0.5F);
  for (int round = 0; round < 100; ++round) {
    table.Train(kept, 3);
  }
  Expect(table.Rate(0, bin) > 0.9 && table.Rate(2, bin) > 0.9,
         "cal accepted links learn a high rate");
  Expect(std::abs(table.Rate(3, bin) - 0.50) < 1e-12,
         "cal an unkept link stays at the prior");
  DFlashCalibratedWidth rejecting;
  for (int round = 0; round < 200; ++round) {
    rejecting.Train(kept, 0);
  }
  Expect(rejecting.Rate(0, bin) < 0.1, "cal a rejected link learns low");
  Expect(rejecting.Rate(1, bin) == 0.50,
         "cal links past the first rejection are never judged");
  // Past 1024 observations the bin halves: 1100 trains stay bounded.
  DFlashCalibratedWidth windowed;
  const std::vector<float> one(1, 0.5F);
  for (int round = 0; round < 1100; ++round) {
    windowed.Train(one, 1);
  }
  Expect(windowed.Weight(0, bin) <= 1040.0, "cal old observations halve");
  Expect(windowed.Weight(0, bin) > 16.0, "cal recent observations remain");
  std::cout << "PASS calibrated learning\n";
}

// Widths by price: what a slot must bring depends on what the reply earns.
void TestPricedWidth() {
  using superroc::hip::DFlashPricedWidth;
  using superroc::hip::kInklingCheckMs;
  using superroc::hip::kInklingDraftMs;
  using superroc::hip::kValueInitVerify;
  const double* ms = kInklingCheckMs[1];
  DFlashPricedWidth width;
  Expect(width.Choose(std::vector<float>(7, 0.9995F), ms) == 7U,
         "seven sure slots are all checked");
  Expect(superroc::hip::DFlashValueWidth{}.Choose(
             std::vector<float>(7, 0.9995F), kValueInitVerify[1]) < 7U,
         "the other drafter's prices stop short of seven");
  Expect(width.Choose(std::vector<float>(7, 0.05F), ms) == 0U,
         "unlikely slots make a plain step");
  Expect(width.Choose(std::vector<float>{}, ms) == 0U,
         "no slots is a plain step");
  // A slot the drafter calls 85 % is right in fewer than half of the cases,
  // so a doubtful tail is dropped behind sure slots.
  std::vector<float> tail{0.9995F, 0.9995F, 0.85F, 0.5F, 0.4F, 0.3F, 0.2F};
  const std::size_t start = width.Choose(tail, ms);
  Expect(start >= 2U && start <= 3U, "the doubtful tail is not checked");
  // The same slots in a reply that earns more per ms: fewer pay.
  DFlashPricedWidth fast;
  const std::vector<float> sure(7, 0.9995F);
  for (int round = 0; round < 60; ++round) {
    fast.Observe(sure, 7, ms[8] + kInklingDraftMs[1]);
  }
  Expect(fast.TokensPerMs() > 0.1, "sure rounds raise the reply's speed");
  Expect(fast.Choose(tail, ms) <= start, "a fast reply is choosier");
  const double earned = fast.TokensPerMs();
  fast.StartReply();
  Expect(fast.TokensPerMs() < earned &&
             fast.TokensPerMs() == DFlashPricedWidth{}.TokensPerMs(),
         "a new reply starts from the usual speed");
  // Slots that are always refused stop being checked, whatever they claim.
  DFlashPricedWidth burned;
  for (int round = 0; round < 200; ++round) {
    burned.Observe(std::vector<float>{0.9995F}, 0, ms[2] + kInklingDraftMs[1]);
  }
  Expect(burned.Choose(sure, ms) == 0U, "refused slots go back to plain steps");
  // Prices rise with every row and with depth.
  for (unsigned depth = 0; depth < 4; ++depth) {
    for (unsigned rows = 1; rows < 8; ++rows) {
      Expect(kInklingCheckMs[depth][rows] < kInklingCheckMs[depth][rows + 1],
             "one more row costs more");
      Expect(depth == 0 || kInklingCheckMs[depth - 1][rows] <=
                               kInklingCheckMs[depth][rows],
             "more depth costs more");
    }
  }
  std::cout << "PASS priced width\n";
}

// A seeded reply draws again for every checked slot: what other replies taught
// the drafter must not move the number of slots.
void TestSeededReplyStartsFresh() {
  using superroc::hip::DFlashReplyPrices;
  const double* ms = superroc::hip::kInklingCheckMs[1];
  const std::vector<float> sure(7, 0.9995F);
  const auto refuse = [&](DFlashReplyPrices& prices) {
    for (int round = 0; round < 200; ++round) {
      prices.For(true).Observe(std::vector<float>{0.9995F}, 0,
                               ms[2] + superroc::hip::kInklingDraftMs[1]);
    }
  };
  DFlashReplyPrices prices;
  prices.SetRepeatable(true);
  prices.StartReply();
  const std::size_t first = prices.For(true).Choose(sure, ms);
  Expect(first == 7U, "a fresh drafter checks seven sure slots");
  refuse(prices);
  Expect(prices.For(true).Choose(sure, ms) == 0U,
         "within its reply a seeded request learns like any other");
  // The next request comes in either order: told before or after the start.
  prices.SetRepeatable(true);
  prices.StartReply();
  Expect(prices.For(true).Choose(sure, ms) == first,
         "the same seed after another seeded reply gets the same widths");
  prices.SetRepeatable(false);
  prices.StartReply();
  Expect(prices.For(true).Choose(sure, ms) == first,
         "a seeded reply leaves nothing behind for the others");
  refuse(prices);
  prices.StartReply();
  Expect(prices.For(true).Choose(sure, ms) == 0U,
         "replies without a seed keep what the drafter learned");
  prices.StartReply();
  prices.SetRepeatable(true);
  Expect(prices.For(true).Choose(sure, ms) == first,
         "the same seed after a reply without one gets the same widths");
  Expect(prices.For(false).Choose(sure, ms) == first,
         "greedy replies keep rates of their own");
  prices.SetRepeatable(false);
  Expect(prices.For(true).Choose(sure, ms) == 0U,
         "and the learned rates are still there afterwards");
  std::cout << "PASS seeded reply starts fresh\n";
}

}  // namespace

int main() {
  try {
    TestBins();
    TestFlintTable();
    TestChoosePrior();
    TestTraining();
    TestCalibratedBins();
    TestCalibratedPriors();
    TestPricedWidth();
    TestSeededReplyStartsFresh();
    TestCalibratedDraftCost();
    TestCalibratedLearning();
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << "\n";
    return 1;
  }
}
