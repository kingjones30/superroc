// A prompt pass that runs as a pair of pieces half a layer apart must leave
// every value a pass on its own leaves, the saved rows of the in-pass grid
// included. One pass of 4,096 rows runs with the pair and without it, a row of
// each half is stood at in both, and the logits of the saved row, of the
// pass's own last row and of the steps after the pass must be the same bits.
// After a step, a row of the finished pass throws instead of being read.
//
// Runs on a model file of this runtime whose shape takes the pair.
// usage: qwen_prompt_pair_model_test [gguf]  (or QWEN_PROMPT_PAIR_GGUF)
// Exit 0 pass, 1 fail, 77 skipped (no file named, or the shape cannot pair).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

using Token = superroc::tokenization::TokenId;
using Executor = superroc::hip::QwenGpuExecutor;

// One piece of 4,096 rows: the shortest the pair takes, and one batch, so the
// pass's rows all fit the arena's rows.
constexpr std::size_t kRows = 4096;
constexpr std::uint32_t kBegin = 0;
// A saved row of each half: the first piece takes 2,048 of this pass (the NPU
// may move a block of 512 over), so 600 is always in it and 3,500 never is.
const std::vector<std::uint32_t> kSavedRows{600U, 3500U};
constexpr int kSteps = 3;

void Expect(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<float> Copy(std::span<const float> row) {
  return {row.begin(), row.end()};
}

bool Same(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

/// How far two rows of logits lie apart: the largest difference (a value that
/// is no number counts as infinite) and the best token of each.
std::string Distance(std::span<const float> a, std::span<const float> b) {
  if (a.size() != b.size() || a.empty())
    return "other sizes";
  double largest = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    largest = std::max(
        largest,
        superroc::test::OrInf(std::fabs(static_cast<double>(a[i]) - b[i])));
  }
  const auto best = [](std::span<const float> row) {
    return std::max_element(row.begin(), row.end()) - row.begin();
  };
  // The head of this model computes the promising tokens exactly and the rest
  // from a coarser copy, so the best tokens are what counts.
  std::vector<std::size_t> order(a.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  const std::size_t top = std::min<std::size_t>(20, order.size());
  std::partial_sort(order.begin(), order.begin() + top, order.end(),
                    [&](std::size_t x, std::size_t y) { return a[x] > a[y]; });
  double near = 0.0;
  for (std::size_t i = 0; i < top; ++i) {
    near = std::max(near, superroc::test::OrInf(std::fabs(
                              static_cast<double>(a[order[i]]) - b[order[i]])));
  }
  return "of the 20 best " + std::to_string(near) + ", largest difference " +
         std::to_string(largest) + ", best token " + std::to_string(best(a)) +
         " and " + std::to_string(best(b));
}

/// One pass over the prompt with the saved rows armed: the logits of every
/// saved row, the logits the pass ends with, and the steps that follow it.
struct Leg {
  std::size_t first_piece{0};
  std::vector<std::vector<float>> row_logits;
  std::vector<float> end_logits;
  std::vector<Token> tokens;
  std::vector<std::vector<float>> step_logits;
  bool finished_row_threw{false};
};

Leg Run(Executor& executor, std::span<const Token> prompt) {
  // Every leg starts from an empty conversation: the recurrence of this family
  // goes on from what the last leg left.
  executor.Reset();
  Expect(executor.ArmPromptRows(kSavedRows), "no memory for a prompt row");
  const Token frontier =
      executor.ForwardPromptBatch(prompt.first(kRows), kBegin, true);
  Leg leg;
  // Asked for now: the steps below are not prompt passes.
  leg.first_piece = executor.LastPromptPairFirstRows();
  leg.tokens.push_back(frontier);
  for (const std::uint32_t row : kSavedRows) {
    executor.StandAtPromptRow(kBegin, row);
    leg.row_logits.push_back(Copy(executor.CopyLastLogits()));
  }
  executor.LeavePromptRows(kRows);
  leg.end_logits = Copy(executor.CopyLastLogits());
  Token token = frontier;
  std::uint32_t at = kBegin + static_cast<std::uint32_t>(kRows);
  for (int i = 0; i < kSteps; ++i) {
    token = executor.ForwardToken(token, at++);
    leg.tokens.push_back(token);
    leg.step_logits.push_back(Copy(executor.CopyLastLogits()));
  }
  // A step is not a prompt pass: its rows are gone, and a reader of one must
  // be told rather than read another pass's rows.
  try {
    executor.StandAtPromptRow(kBegin, kSavedRows.front());
  } catch (const std::exception&) {
    leg.finished_row_threw = true;
  }
  return leg;
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model = argc > 1 ? argv[1] : std::getenv("QWEN_PROMPT_PAIR_GGUF");
  if (model == nullptr) {
    std::cout << "SKIP: QWEN_PROMPT_PAIR_GGUF is unset\n";
    return 77;
  }
  // The pair without an NPU, and the pass on its own for the other leg
  // (KAT_PREFILL_PROF at "0" turns the pair off and nothing else on).
  (void)setenv("SUPERROC_PROMPT_PAIR", "1", 1);
  (void)unsetenv("KAT_PREFILL_PROF");
  (void)unsetenv("SUPERROC_NPU");
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model, &error);
    Expect(owner != nullptr, error);
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    const auto& config = shared->GetConfig();
    // The NPU is unset above, so this executor does not take part in it.
    if (superroc::hip::QwenPromptPairRows(config, false) == 0) {
      std::cout << "SKIP: this model's shape reads its prompt one piece at a "
                   "time\n";
      return 77;
    }
    // Room for the pass and the steps after it, and no more: the attention
    // rows grow with it.
    auto executor = Executor::Create(shared, &error,
                                     static_cast<std::uint32_t>(kRows + 512U));
    Expect(executor != nullptr, error);
    const auto end = static_cast<std::uint32_t>(kRows);
    for (const std::uint32_t row : kSavedRows) {
      // A pass that cannot hold a row's state as it goes cannot stand at it.
      if (!executor->PromptPassHolds(kBegin, end, row)) {
        std::cout << "SKIP: this model's pass keeps no row of itself\n";
        return 77;
      }
    }
    std::vector<Token> prompt(kRows);
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = static_cast<Token>(
          (1000U + 37U * static_cast<unsigned>(i % 6)) % config.vocab_size);
    // The pair first: a shape that cannot take it has nothing to compare.
    const Leg paired = Run(*executor, prompt);
    const std::size_t first = paired.first_piece;
    // The shape can pair, so a first piece of 0 is a fault of the pass.
    Expect(first != 0, "a pair was asked for and the first piece has 0 rows");
    Expect(kSavedRows.front() > kBegin && kSavedRows.front() < first,
           "the first saved row is not in the first piece");
    Expect(kSavedRows.back() > first && kSavedRows.back() < kRows,
           "the second saved row is not in the second piece");
    (void)setenv("KAT_PREFILL_PROF", "0", 1);
    const Leg alone = Run(*executor, prompt);
    const Leg again = Run(*executor, prompt);
    (void)unsetenv("KAT_PREFILL_PROF");
    Expect(alone.first_piece == 0, "the pass on its own reports a pair");
    Expect(paired.finished_row_threw && alone.finished_row_threw,
           "a row of a finished pass was read in one of the legs");
    // Every difference is named with its size before the test fails: a last
    // bit and another row's logits are different faults.
    std::cerr << "the same pass twice, last row: "
              << Distance(alone.end_logits, again.end_logits) << "\n";
    bool same = true;
    const auto compare = [&](std::span<const float> a, std::span<const float> b,
                             const std::string& what) {
      if (Same(a, b))
        return;
      same = false;
      std::cerr << "DIFFERENT: " << what << ": " << Distance(a, b) << "\n";
    };
    for (std::size_t i = 0; i < kSavedRows.size(); ++i) {
      compare(paired.row_logits.at(i), alone.row_logits.at(i),
              "saved row " + std::to_string(kSavedRows.at(i)));
    }
    compare(paired.end_logits, alone.end_logits, "the pass's own last row");
    for (std::size_t i = 0; i < paired.step_logits.size(); ++i) {
      compare(paired.step_logits.at(i), alone.step_logits.at(i),
              "step " + std::to_string(i) + " after the pass");
    }
    Expect(paired.tokens == alone.tokens, "the steps after the pass: tokens");
    Expect(same, "logits of the pair and of the pass on its own");
    std::cout << "PASS: pieces of " << first << " and " << kRows - first
              << " rows, " << kSavedRows.size() << " saved rows the same\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
