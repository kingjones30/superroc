// The Muse Glimmer check pass at every width from nine rows on. Up to sixteen
// rows it must give, row for row and bit for bit, the logits that passes of at
// most eight rows give for the same tokens at the same positions. Wider ones
// multiply in half precision: there a row must have the same bits whatever the
// width, and lie close to the short passes' one. A rejected pass must leave the
// cache as it was; and it must be one pass over the weights, not one step per
// token.
//
// usage: glimmer_verify_rows_test [TARGET.gguf]
// The file also comes from SUPERROC_GLIMMER_TARGET.
// Exit 0 pass, 1 fail, 2 usage, 77 skipped (no file named or no device).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

using superroc::hip::QwenGpuExecutor;
using superroc::hip::QwenGpuModel;
using Token = superroc::tokenization::TokenId;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kWide = superroc::hip::kGlimmerVerifyRows;
constexpr std::size_t kHalf = superroc::hip::kGlimmerHalfRows;
// The most a half-precision row may differ from a single step's integer
// products, in nats. A NaN fails the comparison.
constexpr double kApart = 0.05;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    throw std::runtime_error(what);
  }
}

double Ms(Clock::time_point from) {
  return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values.empty() ? 0.0 : values[values.size() / 2];
}

// Plain sentences from a fixed word list, so that every run sees one prompt.
std::vector<Token> PromptTokens(const QwenGpuExecutor& executor,
                                std::size_t count) {
  static const char* const kWords[] = {
      "the",   "river", "ran",     "past",   "a",     "stone", "house",
      "where", "old",   "letters", "were",   "kept",  "in",    "order",
      "by",    "year",  "and",     "name",   "until", "one",   "winter",
      "when",  "water", "reached", "every",  "shelf", "of",    "that",
      "room",  "with",  "no",      "warning"};
  std::mt19937 rng(29);
  std::string text;
  while (text.size() < count * 8) {
    const std::size_t length = 7 + rng() % 9;
    for (std::size_t i = 0; i < length; ++i) {
      text += i == 0 ? "\nAnd " : " ";
      text += kWords[rng() % std::size(kWords)];
    }
    text += " " + std::to_string(rng() % 1000) + ".";
  }
  auto tokens = executor.GetTokenizer().Encode(text);
  Expect(tokens.size() >= count, "the prompt text is too short");
  tokens.resize(count);
  return tokens;
}

struct Rows {
  std::vector<Token> predictions;
  std::vector<std::vector<float>> logits;
  std::vector<float> features;
};

// One pass over `tokens`; the rows are left written and uncommitted.
Rows Check(QwenGpuExecutor& executor, std::span<const Token> tokens,
           std::uint32_t position) {
  Rows out;
  out.predictions = executor.ForwardVerificationChunk(tokens, position, true);
  Expect(out.predictions.size() == tokens.size(), "one prediction per row");
  for (std::size_t row = 0; row < tokens.size(); ++row) {
    const auto logits = executor.CopyVerificationLogits(row);
    out.logits.emplace_back(logits.begin(), logits.end());
  }
  const auto features = executor.GetVerificationHiddenStates();
  out.features.assign(features.begin(), features.end());
  return out;
}

bool SameRow(const Rows& a, std::size_t row_a, const Rows& b,
             std::size_t row_b) {
  const auto& x = a.logits[row_a];
  const auto& y = b.logits[row_b];
  if (a.predictions[row_a] != b.predictions[row_b] || x.size() != y.size() ||
      std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) != 0) {
    return false;
  }
  const std::size_t width = a.features.size() / a.logits.size();
  return width == b.features.size() / b.logits.size() &&
         std::memcmp(a.features.data() + row_a * width,
                     b.features.data() + row_b * width,
                     width * sizeof(float)) == 0;
}

// How far row `a` lies from row `b` as a prediction: the Kullback-Leibler
// divergence of their softmax in nats. Raw logits would not do: behind a line
// end the words nobody picks move together and change nothing.
double Divergence(const std::vector<float>& a, const std::vector<float>& b) {
  const auto log_sum = [](const std::vector<float>& row, double top) {
    double sum = 0;
    for (const float value : row)
      sum += std::exp(value - top);
    return top + std::log(sum);
  };
  const double sum_a = log_sum(a, *std::ranges::max_element(a));
  const double sum_b = log_sum(b, *std::ranges::max_element(b));
  double out = 0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    const double log_a = a[i] - sum_a;
    const double log_b = b[i] - sum_b;
    out += std::exp(log_b) * (log_b - log_a);
  }
  return out;
}

bool CheckDepth(QwenGpuExecutor& executor, std::span<const Token> tokens,
                std::uint32_t position) {
  bool ok = true;
  // The reference: passes of eight rows, each committed whole.
  const auto snapshot = executor.SaveSnapshot(position);
  Expect(snapshot != nullptr, "snapshot");
  const auto rows = tokens.subspan(position, kWide);
  const Rows low = Check(executor, rows.first(8), position);
  float spread = 0.0F;
  for (const float value : low.logits.front()) {
    spread = std::max(spread, std::abs(value));
  }
  Expect(spread > 0.0F, "the reference logits are all zero");
  executor.CommitVerificationChunk(rows.first(8), position);
  // Never more than sixteen rows: those have a single step's bits.
  Rows high;
  for (std::size_t at = 8; at < kWide; at += 8) {
    const std::size_t count = std::min<std::size_t>(8, kWide - at);
    const auto start = position + static_cast<std::uint32_t>(at);
    Rows part = Check(executor, rows.subspan(at, count), start);
    executor.CommitVerificationChunk(rows.subspan(at, count), start);
    high.predictions.insert(high.predictions.end(), part.predictions.begin(),
                            part.predictions.end());
    high.features.insert(high.features.end(), part.features.begin(),
                         part.features.end());
    for (auto& row : part.logits)
      high.logits.push_back(std::move(row));
  }
  executor.RestoreSnapshot(*snapshot);
  // The half-precision rows: all of them at once are the reference.
  const Rows whole = Check(executor, rows, position);
  executor.CommitVerificationChunk(rows.first(3), position);
  const Rows behind = Check(executor, rows.subspan(3, 8), position + 3);
  executor.CommitVerificationChunk({}, position + 3);
  executor.RestoreSnapshot(*snapshot);
  double apart = 0;
  std::size_t other = 0;
  for (std::size_t row = 0; row < kWide; ++row) {
    const Rows& exact = row < 8 ? low : high;
    const std::size_t at = row < 8 ? row : row - 8;
    apart = std::max(apart, Divergence(whole.logits[row], exact.logits[at]));
    other += whole.predictions[row] != exact.predictions[at] ? 1U : 0U;
  }
  std::cout << "position=" << position << " half precision: apart " << apart
            << ", other predictions " << other << " of " << kWide << '\n';
  ok = apart < kApart && other <= kWide / 8;
  for (std::size_t width = 9; width <= kWide; ++width) {
    const Rows wide = Check(executor, rows.first(width), position);
    std::size_t bad = 0;
    for (std::size_t row = 0; row < width; ++row) {
      const bool same = width >= kHalf ? SameRow(wide, row, whole, row)
                        : row < 8      ? SameRow(wide, row, low, row)
                                       : SameRow(wide, row, high, row - 8);
      bad += same ? 0U : 1U;
    }
    // Reject all: the next pass must find the cache as before this one.
    executor.CommitVerificationChunk({}, position);
    const Rows again = Check(executor, rows.first(8), position);
    for (std::size_t row = 0; row < 8; ++row) {
      bad += SameRow(again, row, low, row) ? 0U : 1U;
    }
    executor.CommitVerificationChunk({}, position);
    // Keep three rows of this width, then check the rest from there.
    (void)Check(executor, rows.first(width), position);
    executor.CommitVerificationChunk(rows.first(3), position);
    const Rows rest = Check(executor, rows.subspan(3, 8), position + 3);
    for (std::size_t row = 0; row < 8; ++row) {
      const bool same = width >= kHalf ? SameRow(rest, row, behind, row)
                        : row + 3 < 8  ? SameRow(rest, row, low, row + 3)
                                       : SameRow(rest, row, high, row + 3 - 8);
      bad += same ? 0U : 1U;
    }
    executor.CommitVerificationChunk({}, position + 3);
    executor.RestoreSnapshot(*snapshot);
    std::cout << "position=" << position << " width=" << width
              << " rows that differ=" << bad << '\n';
    ok = ok && bad == 0;
  }
  // One pass reads the weights once. A pass that ran step by step would take
  // as many steps' time; half of that is far above one pass.
  std::vector<double> wide_ms;
  std::vector<double> step_ms;
  for (int i = 0; i < 3; ++i) {
    auto start = Clock::now();
    (void)executor.ForwardVerificationChunk(rows, position);
    wide_ms.push_back(Ms(start));
    executor.CommitVerificationChunk({}, position);
    start = Clock::now();
    (void)executor.ForwardToken(rows.front(), position);
    step_ms.push_back(Ms(start));
    executor.RestoreSnapshot(*snapshot);
  }
  std::cout << "position=" << position << " width=" << kWide
            << " ms=" << Median(wide_ms) << " one step ms=" << Median(step_ms)
            << '\n';
  if (Median(wide_ms) > 0.5 * static_cast<double>(kWide) * Median(step_ms)) {
    std::cout << "FAIL a check of " << kWide << " rows ran step by step\n";
    ok = false;
  }
  return ok;
}

int Run(const char* target) {
  std::string error;
  std::shared_ptr<const superroc::core::GgufReader> reader(
      superroc::core::GgufReader::OpenFile(target, &error));
  if (reader == nullptr) {
    std::cerr << "SKIP " << target << ": " << error << '\n';
    return 77;
  }
  // The second one lies past the sliding window: the local layers' cache wraps.
  constexpr std::uint32_t kDepths[] = {300, 2100};
  constexpr std::uint32_t kTaps[] = {0, 1};
  const auto model = QwenGpuModel::CreateFromGguf(reader, &error);
  Expect(model != nullptr, error);
  // The cache a server gives this family.
  superroc::hip::QwenExecutionPolicy policy;
  superroc::hip::ApplyFamilyExecutionPolicy(model->GetConfig(), policy);
  auto executor = QwenGpuExecutor::Create(model, &error, 2612, policy);
  Expect(executor != nullptr, error);
  Expect(executor->GetConfig().attention_only, "not a Muse Glimmer file");
  Expect(executor->MaxVerificationRows() == kWide, "the family's check width");

  const auto tokens = PromptTokens(*executor, kDepths[1] + kWide);
  bool ok = true;
  std::uint32_t position = 0;
  for (const std::uint32_t depth : kDepths) {
    while (position < depth) {
      const std::uint32_t count =
          std::min(depth - position, executor->GetMaxPromptBatch());
      executor->SetPromptHiddenCapture(true, kTaps);
      (void)executor->ForwardPromptBatch(
          std::span<const Token>(tokens).subspan(position, count), position,
          false);
      position += count;
    }
    ok = CheckDepth(*executor, tokens, position) && ok;
  }
  std::cout << (ok ? "PASS" : "FAIL") << '\n';
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const char* target =
      argc == 2 ? argv[1] : std::getenv("SUPERROC_GLIMMER_TARGET");
  if (argc > 2) {
    std::cerr << "usage: glimmer_verify_rows_test [TARGET.gguf]\n";
    return 2;
  }
  if (target == nullptr || target[0] == '\0') {
    std::cerr << "SKIP: SUPERROC_GLIMMER_TARGET is not set\n";
    return 77;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP: no HIP device\n";
    return 77;
  }
  try {
    return Run(target);
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
