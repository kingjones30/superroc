// The two-stage output head against the full Q6_K head: the tokens it keeps,
// their values, the bound behind it, and the cases it must refuse.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/split_head_host.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen38_flash_next/kernels/rocm/split_head.hpp"
#include "tests/testing/kept_row.hpp"

namespace split = superroc::hip::split_head;

namespace {

constexpr int kVocab = 248320;
constexpr std::size_t kBlockBytes = 210;  // Q6_K: 128 low, 64 high, 16 scales

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Random {
  std::uint64_t state;
  std::uint32_t operator()() {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<std::uint32_t>(z >> 32);
  }
  float Normal() {
    double sum = 0.0;
    for (int i = 0; i < 12; ++i)
      sum += (*this)() / 4294967296.0;
    return static_cast<float>(sum - 6.0);
  }
};

template<typename T>
class Buffer {
public:
  explicit Buffer(std::size_t count) : count_(count) {
    Require(hipMalloc(&data_, std::max<std::size_t>(1, count) * sizeof(T)) ==
                hipSuccess,
            "device allocation");
  }
  explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
    Write(host.data(), host.size(), 0);
  }
  ~Buffer() { (void)hipFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Write(const T* host, std::size_t count, std::size_t at) {
    Require(hipMemcpy(data_ + at, host, count * sizeof(T),
                      hipMemcpyHostToDevice) == hipSuccess,
            "upload");
  }
  [[nodiscard]] std::vector<T> Read(std::size_t at = 0) const {
    std::vector<T> host(count_ - at);
    Require(hipMemcpy(host.data(), data_ + at, host.size() * sizeof(T),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "download");
    return host;
  }
  [[nodiscard]] T* data() const { return data_; }

private:
  T* data_{nullptr};
  std::size_t count_;
};

/// A Q6_K head from 6-bit codes: `code(row, column)` in 0..63.
template<typename Code>
std::vector<std::uint8_t> MakeHead(int rows, int k, Random& random, Code code) {
  std::vector<std::uint8_t> head(static_cast<std::size_t>(rows) * (k / 256) *
                                 kBlockBytes);
  for (int row = 0; row < rows; ++row) {
    for (int b = 0; b < k / 256; ++b) {
      std::uint8_t* block =
          head.data() +
          (static_cast<std::size_t>(row) * (k / 256) + b) * kBlockBytes;
      for (int i = 0; i < 256; ++i) {
        const int value = code(row, b * 256 + i);
        const int half = i / 128, part = (i % 128) / 32, lane = i % 32;
        block[64 * half + (part % 2) * 32 + lane] |=
            static_cast<std::uint8_t>((value & 15) << (part < 2 ? 0 : 4));
        block[128 + 32 * half + lane] |=
            static_cast<std::uint8_t>((value >> 4) << (2 * part));
      }
      for (int s = 0; s < 16; ++s)
        block[192 + s] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(20 + random() % 41));
      const __half d = __float2half(0.0001F + 0.00001F * (random() % 8));
      std::memcpy(block + 208, &d, 2);
    }
  }
  return head;
}

/// One head on the device with its copy and a pass's buffers.
struct Fixture {
  int rows, k;
  bool q8_head;
  Buffer<std::uint8_t> head, copy, scratch, q8;
  Buffer<float> x, full, slack;
  Buffer<std::int32_t> draw_top;
  Buffer<SplitHeadTop> top;
  Fixture(const std::vector<std::uint8_t>& weights, int rows_, int k_,
          bool use_q8 = false)
      : rows(rows_),
        k(k_),
        q8_head(use_q8),
        head(weights),
        copy(split::CopyBytes(static_cast<std::size_t>(rows_), k_)),
        scratch(split::ScratchBytes(static_cast<std::size_t>(rows_))),
        q8(qfn_mmq_q8_1_bytes(kSplitHeadInputs, k_)),
        x(static_cast<std::size_t>(kSplitHeadInputs) * k_),
        full(static_cast<std::size_t>(kSplitHeadInputs) * rows_),
        slack(1),
        draw_top(1),
        top(1) {
    Require(SplitHeadBuild(head.data(), copy.data(), rows, k, nullptr, q8_head),
            "copy build");
  }
  void Input(const std::vector<float>& values) {
    x.Write(values.data(), values.size(), 0);
    Require(qfn_mmq_quantize_q8_1(x.data(), q8.data(),
                                  static_cast<int>(values.size()) / k, k,
                                  nullptr) == 0,
            "input quantization");
  }
  /// `best`: the k of a raised floor, or none.
  void Run(int n, float allowed, std::int32_t best = 0) {
    slack.Write(&allowed, 1, 0);
    draw_top.Write(&best, 1, 0);
    Require(SplitHeadLogits(head.data(), copy.data(), q8.data(), rows, n, k,
                            slack.data(), best != 0 ? draw_top.data() : nullptr,
                            scratch.data(), top.data(), nullptr, q8_head),
            "two-stage launch");
    int rc =
        q8_head ? qfn_mmq_q8_0_dense_vec_preq(head.data(), nullptr, q8.data(),
                                              full.data(), rows, n, k, nullptr)
                : qfn_mmq_q6_K_dense_vec_preq(head.data(), q8.data(),
                                              full.data(), rows, n, k, nullptr);
    Require(rc == 0, "full launch");
  }
};

/// Tokens within each slack besides the best one, over all checks.
std::map<float, std::size_t> more_in_reach;

/// The kept tokens are the full head's tokens at or above the floor, with its
/// values bit for bit, and every row stays below its bound.
void CheckKept(Fixture& f, int n, float slack, const std::string& what) {
  f.Run(n, slack);
  const auto top = std::make_unique<SplitHeadTop>(f.top.Read()[0]);
  const auto full = f.full.Read();
  std::vector<float> bound(static_cast<std::size_t>(n) * f.rows);
  Require(
      hipMemcpy(
          bound.data(),
          split::Bounds(f.scratch.data(), static_cast<std::size_t>(f.rows)),
          bound.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
      "bounds download");
  // The second stage computes the rows whose bound reaches a floor, all of
  // them or, past its limit, none.
  int listed = 0;
  for (int j = 0; j < f.rows; ++j) {
    bool reaches = false;
    for (int t = 0; t < n; ++t)
      reaches |=
          bound[static_cast<std::size_t>(t) * f.rows + j] >= top->floor[t];
    listed += reaches;
  }
  const bool open = listed > split::RowLimit(f.rows);
  Require((top->open != 0) == open && top->computed == (open ? 0 : listed),
          what + ": the second stage computed other rows than its bounds list");
  if (open) {
    std::cout << what << " inputs=" << n << " slack=" << slack << " listed "
              << listed << ": open\n";
    return;
  }
  std::size_t kept = 0;
  for (int t = 0; t < n; ++t) {
    const float* row = full.data() + static_cast<std::size_t>(t) * f.rows;
    const float* upper = bound.data() + static_cast<std::size_t>(t) * f.rows;
    const float best = *std::max_element(row, row + f.rows);
    Require(best >= top->floor[t] && top->floor[t] <= best - slack,
            what + ": the floor leaves out the best token");
    int expected = 0;
    for (int j = 0; j < f.rows; ++j) {
      Require(row[j] <= upper[j], what + ": a logit above its bound");
      expected += row[j] >= top->floor[t];
    }
    Require(top->count[t] == expected, what + ": a token is missing");
    std::vector<bool> seen(f.rows);
    for (int i = 0; i < std::min(expected, kSplitHeadTop); ++i) {
      const auto& entry = top->entries[t][i];
      Require(entry.token >= 0 && entry.token < f.rows && !seen[entry.token],
              what + ": a token is repeated");
      seen[entry.token] = true;
      Require(std::memcmp(&entry.logit, &row[entry.token], 4) == 0,
              what + ": a value differs from the full head's");
    }
    const std::span<const float> whole(row, f.rows);
    const auto reach = superroc::testing::InReach(whole, slack);
    superroc::sampling::PartialLogitRow list;
    split::ReadKept(*top, t, whole.size(), &list);
    Require(list.complete
                ? superroc::testing::KeptMatches(list, whole) &&
                      superroc::testing::ReachIsKept(list, whole, slack)
                : reach <= static_cast<std::size_t>(top->count[t]),
            what + ": a token within the slack is missing");
    more_in_reach[slack] += reach - 1;
    kept += static_cast<std::size_t>(expected);
  }
  if (n == 1 || n == kSplitHeadInputs)
    std::cout << what << " inputs=" << n << " slack=" << slack
              << " computed=" << top->computed << " kept=" << kept << '\n';
}

/// A top-k draw from the kept tokens has the odds of the whole row.
void CheckDraw(const superroc::sampling::PartialLogitRow& kept,
               std::span<const float> whole, int top_k,
               const std::string& what) {
  superroc::sampling::SamplingConfig config;
  config.seed = 9;
  config.temperature = 1.0F;
  config.top_k = top_k;
  config.top_p = 0.95F;
  const superroc::sampling::SamplerState sampler(config);
  const auto part = sampler.Distribution(kept.View());
  Require(part.has_value(), what + ": the kept tokens leave a draw open");
  const auto all = sampler.Distribution(whole);
  bool same = part->entries().size() == all.entries().size();
  for (std::size_t i = 0; same && i < all.entries().size(); ++i)
    same = part->entries()[i].token == all.entries()[i].token &&
           part->entries()[i].value == all.entries()[i].value;
  Require(same, what + ": other odds than those of the whole row");
}

/// Rows that can tell a right pass from a wrong one.
void RequireRealRow(std::span<const float> row, const std::string& what) {
  std::size_t zero = 0;
  for (const float value : row) {
    Require(std::isfinite(value), what + ": a logit is not finite");
    zero += value == 0.0F;
  }
  Require(zero * 100 <= row.size(), what + ": a row of zeros");
}

/// Flat rows, whose slack reaches most of the vocabulary: with the k of the
/// draw the pass keeps the k best tokens and all others above its floor, and
/// the floor stands close below the k-th best. A k out of range changes
/// nothing.
void CheckRaisedByTop(Fixture& f, int n, const std::string& what) {
  constexpr float kSlack = 1e6F;
  int closed = 0;
  for (const int best : {1, 20, 28, split::kFloorTop, split::kFloorTop + 1}) {
    f.Run(n, kSlack, best);
    const auto top = std::make_unique<SplitHeadTop>(f.top.Read()[0]);
    // One candidate from every 32 rows.
    const bool raises = best <= std::min(split::kFloorTop, (f.rows + 31) / 32);
    const bool all = f.rows <= split::RowLimit(f.rows);
    if (!raises) {
      Require((top->open != 0) == !all,
              what + ": the slack alone should leave this pass open");
      continue;
    }
    // Flat rows can reach the raised floor in more places than the second stage
    // takes: then the whole head runs, which is exact as well.
    if (top->open != 0) {
      std::cout << what << " inputs=" << n << " best=" << best
                << " past the row limit\n";
      continue;
    }
    const auto full = f.full.Read();
    for (int t = 0; t < n; ++t) {
      const std::span<const float> whole(
          full.data() + static_cast<std::size_t>(t) * f.rows, f.rows);
      RequireRealRow(whole, what);
      std::vector<float> order(whole.begin(), whole.end());
      std::ranges::sort(order, std::greater<>());
      superroc::sampling::PartialLogitRow kept;
      split::ReadKept(*top, t, whole.size(), &kept);
      Require(superroc::testing::KeptMatches(kept, whole),
              what + ": the kept tokens against the raised floor");
      CheckDraw(kept, whole, best, what);
      Require(kept.floor <= order[best - 1],
              what + ": the floor leaves out one of the best tokens");
      Require(f.rows < 256 * 32 || kept.floor >= order[4 * best],
              what + ": the floor lies too low to help");
    }
    ++closed;
    std::cout << what << " inputs=" << n << " best=" << best
              << " computed=" << top->computed << '\n';
  }
  Require(closed > 0 || n > 1 || f.rows < 32,
          what + ": the raised floor closed no pass");
}

/// A floor that is 0.01 too high: its own rule holds, the whole row's does not.
/// The slack ends exactly on a token of the row, the twentieth best.
void CheckRaisedFloor(Fixture& f, const std::string& what) {
  f.Run(1, 0.0F);
  const auto full = f.full.Read();
  const std::span<const float> whole(full.data(), f.rows);
  std::vector<float> order(whole.begin(), whole.end());
  std::ranges::sort(order, std::greater<>());
  const float last = order[19];
  float slack = order[0] - last;
  while (static_cast<double>(order[0]) - static_cast<double>(slack) >
         static_cast<double>(last))
    slack = std::nextafter(slack, INFINITY);
  for (const float raised : {0.0F, 0.01F}) {
    f.Run(1, slack - raised);
    const auto top = std::make_unique<SplitHeadTop>(f.top.Read()[0]);
    superroc::sampling::PartialLogitRow kept;
    split::ReadKept(*top, 0, whole.size(), &kept);
    Require(superroc::testing::KeptMatches(kept, whole),
            what + ": the kept tokens against the pass's own floor");
    Require(
        superroc::testing::ReachIsKept(kept, whole, slack) == (raised == 0.0F),
        what + (raised == 0.0F ? ": a token on the edge of the slack is lost"
                               : ": a floor 0.01 too high goes unseen"));
  }
}

std::vector<float> HeadRow(const std::vector<std::uint8_t>& head, int row,
                           int k) {
  std::vector<float> w(k);
  for (int c = 0; c < k; ++c) {
    const std::uint8_t* block =
        head.data() +
        (static_cast<std::size_t>(row) * (k / 256) + c / 256) * kBlockBytes;
    const int i = c % 256, half = i / 128, part = (i % 128) / 32, lane = i % 32;
    const int low = block[64 * half + (part % 2) * 32 + lane];
    const int code = ((part < 2 ? low : low >> 4) & 15) |
                     (((block[128 + 32 * half + lane] >> (2 * part)) & 3) << 4);
    __half d;
    std::memcpy(&d, block + 208, 2);
    w[c] = __half2float(d) *
           static_cast<float>(static_cast<std::int8_t>(block[192 + i / 16])) *
           static_cast<float>(code - 32);
  }
  return w;
}

/// Inputs of a model that is fairly sure: noise plus the direction of one
/// head row, whose logit stands about eight deviations above the others.
std::vector<float> PeakedInput(const std::vector<std::uint8_t>& head, int rows,
                               int n, int k, Random& random) {
  std::vector<float> x(static_cast<std::size_t>(n) * k);
  for (int t = 0; t < n; ++t) {
    const auto w = HeadRow(head, (4 + 7 * t) % rows, k);
    double norm = 0.0;
    for (const float value : w)
      norm += static_cast<double>(value) * value;
    for (int c = 0; c < k; ++c)
      x[static_cast<std::size_t>(t) * k + c] =
          random.Normal() + static_cast<float>(8.0 / std::sqrt(norm)) * w[c];
  }
  return x;
}

int NormalCode(Random& random) {
  return std::clamp(static_cast<int>(std::lround(32 + 12 * random.Normal())), 0,
                    63);
}

/// Where a floor from candidates could go wrong: the two best tokens tie in
/// different parts of the vocabulary, and the best token is no candidate since
/// a neighbour has the larger estimate.
void CheckTopCandidates(int k) {
  constexpr int kRows = 12000, kTwin = 5000, kCrowd = 8192;
  constexpr float kSlack = 1e6F;
  Random random{static_cast<std::uint64_t>(k) + 31};
  std::vector<int> base(k);
  for (auto& code : base)
    code = NormalCode(random);
  // One part of 32 rows that all point one way.
  auto head = MakeHead(kRows, k, random, [&](int row, int column) {
    if (row / 32 != kCrowd / 32)
      return NormalCode(random);
    return std::clamp(
        base[column] + static_cast<int>(std::lround(6 * random.Normal())), 0,
        63);
  });
  const std::size_t row_bytes = (k / 256) * kBlockBytes;
  std::memcpy(head.data() + kTwin * row_bytes, head.data() + 4 * row_bytes,
              row_bytes);
  Fixture f(head, kRows, k);
  const std::string name = "candidates K=" + std::to_string(k);
  superroc::sampling::PartialLogitRow kept;

  f.Input(PeakedInput(head, kRows, 1, k, random));  // towards row 4
  for (const int best : {1, 2, 20}) {
    f.Run(1, kSlack, best);
    const auto top = std::make_unique<SplitHeadTop>(f.top.Read()[0]);
    const auto full = f.full.Read();
    const std::span<const float> whole(full.data(), kRows);
    RequireRealRow(whole, name);
    Require(std::ranges::max_element(whole) - whole.begin() == 4 &&
                whole[4] == whole[kTwin],
            name + ": the twins should lead");
    // Past the row limit the whole head runs: exact, and nothing is kept.
    Require(best > 2 || top->open == 0, name + ": the twins' pass is open");
    if (top->open != 0)
      continue;
    split::ReadKept(*top, 0, whole.size(), &kept);
    Require(superroc::testing::KeptMatches(kept, whole) &&
                std::ranges::binary_search(kept.ids, 4U) &&
                std::ranges::binary_search(kept.ids,
                                           static_cast<std::uint32_t>(kTwin)),
            name + ": a twin is missing");
    Require(best > 2 || kept.ids.size() == 2,
            name + ": the twins alone are the best two");
    CheckDraw(kept, whole, best, name + " twins");
  }

  int missed = 0, closed = 0;
  Buffer<float> estimate(kRows);
  for (int trial = 0; trial < 32; ++trial) {
    const auto w = HeadRow(head, kCrowd + trial, k);
    double norm = 0.0;
    for (const float value : w)
      norm += static_cast<double>(value) * value;
    std::vector<float> x(k);
    for (int c = 0; c < k; ++c)
      x[c] = random.Normal() + static_cast<float>(8.0 / std::sqrt(norm)) * w[c];
    f.Input(x);
    std::vector<float> whole;
    for (const int top_k : {20, 1}) {
      f.Run(1, kSlack, top_k);
      const auto top = std::make_unique<SplitHeadTop>(f.top.Read()[0]);
      whole = f.full.Read();
      whole.resize(kRows);
      RequireRealRow(whole, name);
      if (top->open != 0)
        continue;
      ++closed;
      split::ReadKept(*top, 0, whole.size(), &kept);
      Require(superroc::testing::KeptMatches(kept, whole),
              name + ": a token of the crowd is missing");
      CheckDraw(kept, whole, top_k, name + " crowd");
    }
    Require(SplitHeadEstimate(f.copy.data(), f.q8.data(), estimate.data(),
                              kRows, k, f.scratch.data(), nullptr),
            "estimate launch");
    const auto guess = estimate.Read();
    const auto best = std::ranges::max_element(whole) - whole.begin();
    const auto part = guess.begin() + best / 32 * 32;
    missed += std::max_element(part, part + 32) - guess.begin() != best;
  }
  std::cout << name << ": the best token was no candidate in " << missed
            << " of 32 rows; " << closed << " of 64 passes closed\n";
  Require(closed >= 32, name + ": too few passes closed to test the floor");
  Require(missed > 0, name + ": no row whose best token is no candidate");
}

void CheckQ8Heads() {
  Random random{731};
  for (const int k : {2048, 2560}) {
    constexpr int rows = 4099;
    const int pitch = (k / 32) * 34;
    std::vector<std::uint8_t> weights(rows * pitch);
    for (int i = 0; i < rows * pitch; i += 34) {
      const std::uint16_t scale = (random() & 1) ? 0x2000 : 0x1C00;
      std::memcpy(weights.data() + i, &scale, 2);
      for (int c = 0; c < 32; ++c)
        weights[i + 2 + c] = static_cast<std::uint8_t>(random());
    }
    std::memcpy(weights.data() + 5 * pitch, weights.data() + 4 * pitch, pitch);
    Fixture f(weights, rows, k, true);
    Require(SplitHeadMatchesFull(f.head.data(), rows, k, nullptr, true),
            "Q8 full row parity");
    for (int n = 1; n <= kSplitHeadInputs; ++n) {
      std::vector<float> input(n * k);
      for (int j = 0; j < n; ++j) {
        const int row = j == 0 ? 4 : rows - j;
        for (int c = 0; c < k; ++c) {
          const auto code = weights[row * pitch + (c / 32) * 34 + 2 + c % 32];
          input[j * k + c] =
              static_cast<std::int8_t>(code) / 256.f + 0.1f * random.Normal();
        }
      }
      f.Input(input);
      CheckKept(f, n, 1.5F, "Q8 K=" + std::to_string(k));
      const auto top = std::make_unique<SplitHeadTop>(f.top.Read()[0]);
      Require(!top->open && top->count[0] >= 2, "Q8 tied winners missing");
      CheckKept(f, n, 1000000.0F, "Q8 full fallback");
      Require(f.top.Read()[0].open != 0, "Q8 should use the full head");
    }
  }
}

void CheckRandomHeads() {
  Random random{17};
  for (const int k : {2048, 2560}) {
    for (const int rows : {9, 1025, 20000}) {
      auto head = MakeHead(rows, k, random,
                           [&](int, int) { return NormalCode(random); });
      // Rows 5 and 6 equal row 4: ties keep every copy.
      const std::size_t row_bytes = (k / 256) * kBlockBytes;
      for (const int copy : {5, 6})
        std::memcpy(head.data() + copy * row_bytes, head.data() + 4 * row_bytes,
                    row_bytes);
      Fixture f(head, rows, k);
      for (int n = 1; n <= kSplitHeadInputs; ++n) {
        f.Input(PeakedInput(head, rows, n, k, random));
        for (const float slack : {0.0F, 1.5F, 7.0F})
          CheckKept(f, n, slack,
                    "random K=" + std::to_string(k) +
                        " rows=" + std::to_string(rows));
      }
      for (const int n : {1, 3, kSplitHeadInputs}) {
        std::vector<float> flat(static_cast<std::size_t>(n) * k);
        for (auto& value : flat)
          value = random.Normal();
        f.Input(flat);
        CheckRaisedByTop(
            f, n,
            "flat K=" + std::to_string(k) + " rows=" + std::to_string(rows));
      }
      if (rows == 1025)
        CheckRaisedFloor(f, "random K=" + std::to_string(k));
    }
  }
}

/// The error model the bound stands on, over a whole vocabulary: estimate
/// minus logit in units of its own deviation has unit variance and stays far
/// inside kSplitHeadSigmas.
void CheckErrorModel(int k, bool aligned) {
  Random random{static_cast<std::uint64_t>(k) + aligned};
  std::vector<std::int8_t> sign(k);
  for (auto& s : sign)
    s = (random() & 1) != 0 ? 1 : -1;
  // `aligned`: every weight lies as far from a level of an undithered
  // two-bit copy as it can, on the side of its input's sign, so that copy's
  // errors all add up and a bound for independent errors fails.
  std::vector<std::uint8_t> head;
  if (aligned) {
    head = MakeHead(4096, k, random, [&](int row, int column) {
      if (column % 16 == 0)
        return 62;  // the group's largest: 30, levels -30, -10, 10, 30
      const int away = row % 2 == 0 ? 19 : 1;
      return 32 + sign[column] * away;
    });
  } else {
    // 4,096 random rows, repeated with other scales up to the vocabulary.
    head =
        MakeHead(4096, k, random, [&](int, int) { return NormalCode(random); });
  }
  const std::size_t bytes = head.size();
  head.resize(static_cast<std::size_t>(kVocab) * (k / 256) * kBlockBytes);
  for (std::size_t at = bytes; at < head.size(); at += bytes)
    std::memcpy(head.data() + at, head.data(),
                std::min(bytes, head.size() - at));
  const std::size_t blocks = head.size() / kBlockBytes;
  for (std::size_t b = bytes / kBlockBytes; b < blocks; ++b)
    head[b * kBlockBytes + 192 + random() % 16] ^= 1;
  Fixture f(head, kVocab, k);
  if (!aligned) {
    // The full head's own kernels for this shape, at every pass size.
    Require(SplitHeadMatchesFull(f.head.data(), kVocab, k, nullptr),
            "the row code differs from the full head's");
    for (int n = 2; n <= kSplitHeadInputs; ++n) {
      f.Input(PeakedInput(head, kVocab, n, k, random));
      CheckKept(f, n, 1.5F, "vocabulary K=" + std::to_string(k));
    }
  }
  auto x = PeakedInput(head, kVocab, 1, k, random);
  if (aligned)
    std::ranges::transform(sign, x.begin(),
                           [](int s) { return static_cast<float>(s); });
  f.Input(x);
  if (!aligned) {
    CheckKept(f, 1, 0.0F, "vocabulary K=" + std::to_string(k));
  } else {
    f.Run(1, 0.0F);
  }
  const auto full = f.full.Read();
  std::vector<float> bound(kVocab);
  Require(hipMemcpy(bound.data(), split::Bounds(f.scratch.data(), kVocab),
                    bound.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "bounds download");
  Buffer<float> estimate(kVocab);
  Require(SplitHeadEstimate(f.copy.data(), f.q8.data(), estimate.data(), kVocab,
                            k, f.scratch.data(), nullptr),
          "estimate launch");
  const auto guess = estimate.Read();
  double squares = 0.0, largest = 0.0;
  for (int j = 0; j < kVocab; ++j) {
    const double deviation =
        (static_cast<double>(bound[j]) - guess[j]) / kSplitHeadSigmas;
    const double error = (static_cast<double>(full[j]) - guess[j]) / deviation;
    squares += error * error;
    largest = std::max(largest, std::fabs(error));
    Require(full[j] <= bound[j], "a logit above its bound");
  }
  const double variance = squares / kVocab;
  std::cout << "error model K=" << k << (aligned ? " aligned" : " random")
            << " variance " << variance << " largest " << largest << '\n';
  // One dither serves every row, so rows of one shape err alike: the aligned
  // head draws few independent errors and only its bound is checked.
  Require(aligned || (variance > 0.8 && variance < 1.2),
          "the error deviation is not the model's");
  Require(largest < kSplitHeadSigmas, "an error beyond the bound");
}

/// Passes that must keep nothing, and a row too long for the result.
void CheckOpenPasses() {
  Random random{5};
  constexpr int kK = 2048, kRows = 12000, kTies = kSplitHeadTop + 76;
  auto head =
      MakeHead(kRows, kK, random, [&](int, int) { return NormalCode(random); });
  const std::size_t row_bytes = (kK / 256) * kBlockBytes;
  for (int row = 100; row < 100 + kTies; ++row)
    std::memcpy(head.data() + row * row_bytes, head.data() + 11 * row_bytes,
                row_bytes);
  Fixture f(head, kRows, kK);
  const auto run = [&](int n, float slack) {
    f.Run(n, slack);
    return f.top.Read();
  };
  f.Input(std::vector<float>(kK, 0.0F));
  Require(run(1, 0.0F)[0].open != 0, "a zero input ties every token");
  for (const std::uint16_t bits : {0x7E00, 0x7C00}) {
    // A NaN or infinite scale in the second input's fifth block.
    f.Input(PeakedInput(head, 4, 3, kK, random));
    const std::uint8_t raw[2] = {static_cast<std::uint8_t>(bits & 0xFF),
                                 static_cast<std::uint8_t>(bits >> 8)};
    f.q8.Write(raw, 2, qfn_mmq_q8_1_bytes(1, kK) + 5 * 36);
    Require(run(3, 0.0F)[0].open != 0, "a non-finite input was accepted");
  }
  f.Input(PeakedInput(head, 4, 2, kK, random));
  Require(run(2, 1e6F)[0].open != 0, "a floor below the whole vocabulary");
  // The second input's best token, row 11, has more copies than a row holds.
  f.Input(PeakedInput(head, kRows, 2, kK, random));
  const auto top = run(2, 0.0F);
  Require(top[0].open == 0 && top[0].count[0] < kSplitHeadTop &&
              top[0].count[1] == kTies + 1,
          "a long row must report its true length");
  std::cout << "open passes ok\n";
}

/// What the bound's proof takes for granted, on every column of rows that hold
/// each of the 64 codes: the copy's weight is within half a step of the head's
/// (nothing clips, whatever the dither), and the errors in steps are uniform.
void CheckNothingClips(int k) {
  Random random{static_cast<std::uint64_t>(k) + 1};
  constexpr int kRows = 64;
  // Rows of random codes, rows of the two ends, and rows of one code beside
  // the group's largest.
  const auto head = MakeHead(kRows, k, random, [&](int row, int column) {
    if (row < 24)
      return static_cast<int>(random() % 64);
    if (row < 32)
      return (random() & 1) != 0 ? 0 : 63;
    return column % 16 == row % 16 ? (row < 48 ? 0 : 63) : row;
  });
  Fixture f(head, kRows, k);
  std::vector<std::vector<float>> w;
  for (int row = 0; row < kRows; ++row)
    w.push_back(HeadRow(head, row, k));
  // Unit inputs of either sign. Their two bounds give the copy's weight and
  // the step: b(+h) = w' h + 8 s, b(-h) = -w' h + 8 s, s = step h / sqrt(12).
  const float h = __half2float(__float2half(1.0F / 127.0F)) * 127.0F;
  constexpr int kPairs = kSplitHeadInputs / 2;
  std::vector<float> x(static_cast<std::size_t>(kSplitHeadInputs) * k);
  std::vector<float> bound(static_cast<std::size_t>(kSplitHeadInputs) * kRows);
  double sum = 0.0, squares = 0.0, neighbours = 0.0, largest = 0.0;
  std::vector<double> last(kRows);
  for (int c = 0; c < k; c += kPairs) {
    std::ranges::fill(x, 0.0F);
    for (int p = 0; p < kPairs; ++p) {
      x[static_cast<std::size_t>(2 * p) * k + c + p] = 1.0F;
      x[static_cast<std::size_t>(2 * p + 1) * k + c + p] = -1.0F;
    }
    f.Input(x);
    f.Run(kSplitHeadInputs, 0.0F);
    Require(hipMemcpy(bound.data(), split::Bounds(f.scratch.data(), kRows),
                      bound.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "bounds download");
    for (int p = 0; p < kPairs; ++p) {
      for (int row = 0; row < kRows; ++row) {
        const double up = bound[static_cast<std::size_t>(2 * p) * kRows + row];
        const double down =
            bound[static_cast<std::size_t>(2 * p + 1) * kRows + row];
        const double copied = (up - down) / 2.0;
        const double step = ((up + down) / 2.0 - 1e-6) / 1.002 /
                            kSplitHeadSigmas * std::sqrt(12.0);
        const double error =
            (copied - static_cast<double>(w[row][c + p]) * h) / step;
        Require(step > 0.0 && std::fabs(error) <= 0.5005,
                "a weight of the copy is further than half a step away");
        largest = std::max(largest, std::fabs(error));
        if (row < 24) {
          sum += error;
          squares += error * error;
          neighbours += error * last[row];
        }
        last[row] = error;
      }
    }
  }
  const double count = 24.0 * k;
  std::cout << "no clipping K=" << k << ": largest error " << largest
            << " steps, mean " << sum / count << ", variance x 12 "
            << 12.0 * squares / count << ", neighbours x 12 "
            << 12.0 * neighbours / count << '\n';
  // One dither serves the 24 rows, so a column's draw counts once: the mean
  // of k uniform draws has a deviation of 0.29 / sqrt(k), 0.0064 at 2048.
  Require(std::fabs(sum / count) < 0.032 &&
              std::fabs(12.0 * squares / count - 1.0) < 0.1 &&
              std::fabs(12.0 * neighbours / count) < 0.12,
          "the copy's errors are not uniform and independent");
}

/// The copy that does not fit: no memory, no pending error, and the full head
/// goes on.
void CheckNoRoom() {
  static std::size_t asked;
  const auto refuse = [](void** pointer, std::size_t bytes) {
    asked = bytes;
    return hipMalloc(pointer, std::size_t{1} << 50);
  };
  const split::Device full{nullptr, refuse};
  auto memory = split::Allocate(kVocab, 2048, 0, &full);
  Require(asked > split::CopyBytes(kVocab, 2048) + split::ScratchBytes(kVocab) +
                      sizeof(SplitHeadTop) &&
              memory.copy == nullptr && memory.scratch == nullptr &&
              memory.top == nullptr && memory.slack == nullptr &&
              memory.list == nullptr && memory.bytes == 0,
          "a refused allocation must leave nothing");
  Require(hipGetLastError() == hipSuccess, "a refused allocation's error");
  split::Free(&memory);
  Random random{23};
  Fixture f(
      MakeHead(9, 2048, random, [&](int, int) { return NormalCode(random); }),
      9, 2048);
  f.Input(std::vector<float>(2048, 1.0F));
  Require(qfn_mmq_q6_K_dense_vec_preq(f.head.data(), f.q8.data(), f.full.data(),
                                      9, 1, 2048, nullptr) == 0,
          "the full head after a refused allocation");
  // A card of its own memory: the copy only goes where a session still fits.
  constexpr std::size_t kSession = std::size_t{3} << 30;
  static std::size_t free_now;
  const split::Device card{[](std::size_t* free, std::size_t* total) {
                             *free = free_now;
                             *total = std::size_t{16} << 30;
                             return hipSuccess;
                           },
                           [](void** pointer, std::size_t bytes) {
                             return hipMalloc(pointer, bytes);
                           }};
  const std::size_t need = asked;
  std::size_t room = need;  // the least free memory the copy accepts alone
  while (!superroc::hip::HeapFitsAboveReserve(room, need))
    room += std::size_t{1} << 20;
  free_now = room;
  memory = split::Allocate(kVocab, 2048, 0, &card);
  Require(memory.copy != nullptr && memory.bytes == need, "a card with room");
  split::Free(&memory);
  memory = split::Allocate(kVocab, 2048, kSession, &card);
  Require(memory.copy == nullptr, "a card whose room the session needs");
  free_now = room + 2 * kSession;
  memory = split::Allocate(kVocab, 2048, kSession, &card);
  Require(memory.copy != nullptr, "a card with room for the session as well");
  split::Free(&memory);
  memory = split::Allocate(kVocab, 2048);
  Require(
      memory.copy != nullptr && memory.list > static_cast<void*>(memory.copy),
      "an allocation that fits");
  split::Free(&memory);
  std::cout << "no room ok\n";
}

/// `--rows FILE OFFSET K ROWS`: a model's own head (Q6_K, 248,320 rows of K
/// values at OFFSET of FILE) against rows of its hidden state (float32, the
/// head's inputs). Compares every logit with its estimate and reports the
/// errors in units of the bound's deviation: the check that a model's inputs
/// are as independent of the copy as the proof assumes.
void ReportModelRows(const std::string& file, std::size_t offset, int k,
                     const std::string& rows_file) {
  std::vector<std::uint8_t> head(static_cast<std::size_t>(kVocab) * (k / 256) *
                                 kBlockBytes);
  std::ifstream model(file, std::ios::binary);
  model.seekg(static_cast<std::streamoff>(offset));
  Require(
      static_cast<bool>(model.read(reinterpret_cast<char*>(head.data()),
                                   static_cast<std::streamsize>(head.size()))),
      "model file");
  std::ifstream rows(rows_file, std::ios::binary | std::ios::ate);
  std::vector<float> x(static_cast<std::size_t>(rows.tellg()) / sizeof(float));
  rows.seekg(0);
  Require(static_cast<bool>(rows.read(
              reinterpret_cast<char*>(x.data()),
              static_cast<std::streamsize>(x.size() * sizeof(float)))),
          "rows file");
  Fixture f(head, kVocab, k);
  Require(SplitHeadMatchesFull(f.head.data(), kVocab, k, nullptr),
          "the row code differs from the full head's");
  Buffer<float> estimate(kVocab);
  std::vector<float> bound(kVocab);
  const std::size_t inputs = x.size() / k;
  double sum = 0.0, squares = 0.0, largest = 0.0, least = 1e9, most = 0.0;
  std::array<std::uint64_t, 10> beyond{};
  std::uint64_t computed = 0, lost = 0;
  for (std::size_t i = 0; i < inputs; ++i) {
    const auto at = x.begin() + static_cast<std::ptrdiff_t>(i * k);
    f.Input(std::vector<float>(at, at + k));
    f.Run(1, 0.0F);
    Require(hipMemcpy(bound.data(), split::Bounds(f.scratch.data(), kVocab),
                      bound.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess &&
                SplitHeadEstimate(f.copy.data(), f.q8.data(), estimate.data(),
                                  kVocab, k, f.scratch.data(), nullptr),
            "bounds and estimates");
    const auto top = std::make_unique<SplitHeadTop>(f.top.Read()[0]);
    const auto guess = estimate.Read();
    std::vector<float> full(kVocab);
    Require(hipMemcpy(full.data(), f.full.data(), full.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "logits download");
    double row_squares = 0.0;
    int above = 0;
    for (int j = 0; j < kVocab; ++j) {
      const double error = (static_cast<double>(full[j]) - guess[j]) *
                           kSplitHeadSigmas * 1.002 /
                           (static_cast<double>(bound[j]) - guess[j]);
      sum += error;
      row_squares += error * error;
      largest = std::max(largest, std::fabs(error));
      for (std::size_t s = 3; s < beyond.size(); ++s)
        beyond[s] += std::fabs(error) > static_cast<double>(s);
      above += full[j] >= top->floor[0];
    }
    squares += row_squares;
    least = std::min(least, row_squares / kVocab);
    most = std::max(most, row_squares / kVocab);
    computed += static_cast<std::uint64_t>(top->computed);
    lost +=
        static_cast<std::uint64_t>(top->open == 0 && above != top->count[0]);
  }
  const double count = static_cast<double>(inputs) * kVocab;
  std::cout << "model rows K=" << k << ": " << inputs << " inputs, " << count
            << " logits, error in deviations: mean " << sum / count
            << ", variance " << squares / count << " (by input " << least
            << " to " << most << "), largest " << largest << '\n';
  for (std::size_t s = 3; s < beyond.size(); ++s)
    std::cout << "  beyond " << s << ": " << beyond[s] << " (normal "
              << count * std::erfc(static_cast<double>(s) / std::sqrt(2.0))
              << ")\n";
  std::cout << "  rows computed per greedy input "
            << static_cast<double>(computed) / static_cast<double>(inputs)
            << ", inputs that lost a token " << lost << '\n';
  Require(lost == 0 && largest < kSplitHeadSigmas, "a logit beyond its bound");
}

/// The case that gives a wrong token. The bound is a probability over the
/// copy's rounding errors and holds for inputs that know nothing of them. This
/// input is built from the errors of one row, all pulling its estimate down:
/// the full head puts that row first and the two-stage head loses it. A model
/// computes its inputs without the copy, so it cannot build one.
void CheckInputAgainstTheCopy(int k) {
  Random random{static_cast<std::uint64_t>(k) + 3};
  constexpr int kRows = 4096, kRow = 77;
  const auto head =
      MakeHead(kRows, k, random, [&](int, int) { return NormalCode(random); });
  Fixture f(head, kRows, k);
  // The copy's weights of that row, one unit input at a time.
  const auto w = HeadRow(head, kRow, k);
  double norm = 0.0;
  for (const float value : w)
    norm += static_cast<double>(value) * value;
  Buffer<float> estimate(kRow + 1);
  std::vector<float> x(k), adverse(k);
  for (int c = 0; c < k; ++c) {
    x[c] = 1.0F;
    f.Input(x);
    x[c] = 0.0F;
    Require(SplitHeadEstimate(f.copy.data(), f.q8.data(), estimate.data(),
                              kRow + 1, k, f.scratch.data(), nullptr),
            "estimate launch");
    const float error = estimate.Read(kRow)[0] - w[c];
    adverse[c] = (error > 0.0F ? -1.0F : 1.0F) +
                 static_cast<float>(8.0 / std::sqrt(norm)) * w[c];
  }
  f.Input(adverse);
  f.Run(1, 0.0F);
  const auto full = f.full.Read();
  const auto top = f.top.Read();
  Require(std::max_element(full.begin(), full.begin() + kRows) - full.begin() ==
              kRow,
          "the crafted input must put its row first");
  bool kept = false;
  for (int i = 0; i < std::min(top[0].count[0], kSplitHeadTop); ++i)
    kept |= top[0].entries[0][i].token == kRow;
  Require(top[0].open == 0 && !kept,
          "an input built from the copy's errors no longer defeats the bound: "
          "update the bound's description");
  std::cout << "crafted input K=" << k << ": the full head's best token "
            << kRow << " is lost, as documented\n";
}

/// A drafter's candidates: estimates over a prefix, then the full head's
/// values and order for the rows among them.
void CheckRescore(int k) {
  Random random{static_cast<std::uint64_t>(k)};
  constexpr int kRows = 6000, kPrefix = 5000, kCount = 64;
  const auto head =
      MakeHead(kRows, k, random, [&](int, int) { return NormalCode(random); });
  Fixture f(head, kRows, k);
  f.Input(PeakedInput(head, kRows, 1, k, random));
  Buffer<float> logits(kRows), scores(kCount);
  Require(
      qfn_mmq_q6_K_dense_vec_preq(f.head.data(), f.q8.data(), f.full.data(),
                                  kRows, 1, k, nullptr) == 0 &&
          qfn_mmq_q6_K_dense_vec_preq(f.head.data(), f.q8.data(), logits.data(),
                                      kRows, 1, k, nullptr) == 0 &&
          SplitHeadEstimate(f.copy.data(), f.q8.data(), logits.data(), kPrefix,
                            k, f.scratch.data(), nullptr),
      "estimate launch");
  const auto full = f.full.Read();
  const auto guess = logits.Read();
  Require(std::memcmp(full.data() + kPrefix, guess.data() + kPrefix,
                      (kRows - kPrefix) * sizeof(float)) == 0,
          "the estimate wrote past its prefix");
  const auto order = [](const std::vector<float>& v) {
    return [&v](std::uint32_t a, std::uint32_t b) {
      return v[a] > v[b] || (v[a] == v[b] && a < b);
    };
  };
  std::vector<std::uint32_t> all(kRows);
  for (int i = 0; i < kRows; ++i)
    all[i] = static_cast<std::uint32_t>(i);
  std::ranges::sort(all, order(guess));
  all.resize(kCount);
  Buffer<std::uint32_t> ids(all);
  Buffer<std::int32_t> token(1), scratch(66);
  Require(SplitHeadRescore(f.head.data(), f.q8.data(), logits.data(),
                           ids.data(), scores.data(), kCount, kPrefix, k,
                           token.data(), scratch.data(), nullptr),
          "rescore launch");
  std::ranges::sort(all, order(full));
  const auto got = ids.Read();
  const auto values = scores.Read();
  for (int i = 0; i < kCount; ++i)
    Require(got[i] == all[i] &&
                std::memcmp(&values[i], &full[all[i]], sizeof(float)) == 0,
            "a rescored candidate differs");
  Require(token.Read()[0] == static_cast<std::int32_t>(all[0]),
          "the draft token is not the best candidate");
  Require(all[0] == static_cast<std::uint32_t>(
                        std::max_element(full.begin(), full.begin() + kRows) -
                        full.begin()),
          "the candidates miss the best token");
  std::cout << "rescore K=" << k << " ok\n";
}

/// `--time`: milliseconds per pass of either head at vocabulary size.
void ReportTimes(int k) {
  Random random{static_cast<std::uint64_t>(k) + 7};
  auto head =
      MakeHead(4096, k, random, [&](int, int) { return NormalCode(random); });
  const std::size_t bytes = head.size();
  head.resize(static_cast<std::size_t>(kVocab) * (k / 256) * kBlockBytes);
  for (std::size_t at = bytes; at < head.size(); at += bytes)
    std::memcpy(head.data() + at, head.data(),
                std::min(bytes, head.size() - at));
  Fixture f(head, kVocab, k);
  const float slack = 7.0F;
  f.slack.Write(&slack, 1, 0);
  const auto time = [&](const auto& pass) {
    double best = 1e9;
    for (int round = 0; round < 5; ++round) {
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < 40; ++i)
        Require(pass(), "timed launch");
      Require(hipStreamSynchronize(nullptr) == hipSuccess, "timed passes");
      best = std::min(best, std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                    .count() /
                                40);
    }
    return best;
  };
  for (const int n : {1, 2, 4, 8}) {
    f.Input(PeakedInput(head, 4096, n, k, random));
    const double full = time([&] {
      return qfn_mmq_q6_K_dense_vec_preq(f.head.data(), f.q8.data(),
                                         f.full.data(), kVocab, n, k,
                                         nullptr) == 0;
    });
    const double split = time([&] {
      return SplitHeadLogits(f.head.data(), f.copy.data(), f.q8.data(), kVocab,
                             n, k, f.slack.data(), nullptr, f.scratch.data(),
                             f.top.data(), nullptr);
    });
    std::cout << "K=" << k << " inputs=" << n << " full " << full
              << " ms, two-stage " << split << " ms, computed "
              << f.top.Read()[0].computed << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  // The full head's serving forms at vocabulary size.
  (void)setenv("SUPERROC_Q4_HEAD68", "3", 0);
  (void)setenv("SUPERROC_FN_HEAD30", "1", 0);
  (void)setenv("SUPERROC_FN_HEAD47", "2", 0);
  try {
    Require(qfn_mmq_init(0) == 0, "prepare quantized kernels");
    if (argc > 1 && std::string(argv[1]) == "--time") {
      ReportTimes(2048);
      ReportTimes(2560);
      return 0;
    }
    if (argc == 6 && std::string(argv[1]) == "--rows") {
      ReportModelRows(argv[2], std::stoull(argv[3]), std::stoi(argv[4]),
                      argv[5]);
      return 0;
    }
    CheckQ8Heads();
    CheckRandomHeads();
    for (const float slack : {0.0F, 1.5F, 7.0F}) {
      std::cout << "slack " << slack << ": " << more_in_reach[slack]
                << " tokens in reach besides the best ones, all kept\n";
      Require(more_in_reach[slack] > 0, "no token to miss at this slack");
    }
    for (const int k : {2048, 2560}) {
      CheckErrorModel(k, false);
      CheckErrorModel(k, true);
      CheckTopCandidates(k);
      CheckRescore(k);
      CheckNothingClips(k);
      CheckInputAgainstTheCopy(k);
    }
    CheckOpenPasses();
    CheckNoRoom();
  } catch (const std::exception& error) {
    std::cerr << "FAILED: " << error.what() << '\n';
    return 1;
  }
  std::cout << "split head tests passed\n";
  return 0;
}
