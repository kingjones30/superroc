#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "src/core/sampling.hpp"
#include "tests/testing/parallel_ranges.hpp"

namespace {

using superroc::sampling::SamplerState;
using superroc::sampling::SamplingConfig;
using superroc::sampling::TokenId;

constexpr std::size_t kRealWidth = 200058;
constexpr std::size_t kStride = 201024;
constexpr int kDraws = 20000;
constexpr std::int64_t kSeed = 20261210;
// The draws read and write memory more than they calculate: four threads take
// 18 s, twelve take 23 s and 3.6 times the processor time.
constexpr std::size_t kMaxThreads = 4;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
  }
}

// A flat real prefix with a minus-infinity tail, as verify rows hand the
// sampler: the first 200058 entries are 0.0, the rest are -inf.
std::vector<float> PaddedRow() {
  std::vector<float> row(kStride, -std::numeric_limits<float>::infinity());
  for (std::size_t i = 0; i < kRealWidth; ++i) {
    row[i] = 0.0F;
  }
  return row;
}

SamplingConfig PaddedConfig(float temperature) {
  SamplingConfig config;
  config.temperature = temperature;
  config.top_k = 0;
  config.top_p = 1.0F;
  config.min_p = 0.0F;
  config.logprobs = true;
  config.seed = kSeed;
  return config;
}

void TestPaddedTailNeverSampled(float temperature) {
  const SamplingConfig config = PaddedConfig(temperature);
  const std::vector<float> row = PaddedRow();
  const std::string context =
      temperature == 1.0F ? "at temperature 1.0" : "at temperature 1.5";
  const std::string draw_message = "a padded id is never sampled " + context;
  // One sampler draws one random number per token, so the states before every
  // draw are known in advance and the draws can run side by side. Each thread
  // must end in the state the next one starts from: together they make the
  // draws of one sampler, in full.
  std::vector<std::uint64_t> states;
  states.reserve(kDraws + 1);
  SamplerState numbers(config);
  for (int draw = 0; draw < kDraws; ++draw) {
    states.push_back(numbers.rng_state());
    numbers.Uniform();
  }
  states.push_back(numbers.rng_state());
  superroc::test::ParallelRanges(
      kDraws,
      [&](std::size_t begin, std::size_t end) {
        SamplerState sampler(config);
        sampler.SetRngState(states[begin]);
        for (std::size_t draw = begin; draw < end; ++draw) {
          const TokenId token = sampler.Sample(row);
          Expect(token < kRealWidth, draw_message);
        }
        Expect(sampler.rng_state() == states[end],
               "one random number per draw " + context);
      },
      std::min(superroc::test::ReferenceThreads(), kMaxThreads));
  // The flat prefix is uniform, so the chosen id carries -log(200058).
  SamplerState probe(config);
  const TokenId chosen = 7;
  const auto captured = probe.CaptureLogprobs(row, chosen, 0);
  Expect(captured.token == chosen, "capture names the chosen id " + context);
  const double want = -std::log(static_cast<double>(kRealWidth));
  Expect(std::abs(captured.logprob - want) < 1e-6,
         "flat prefix reports -log(200058) " + context);
}

int Run() {
#if defined(__GLIBC__)
  // Every draw makes a distribution of a few MiB. Keep that memory in the
  // process: by default each one is mapped, cleared and unmapped again, which
  // takes most of the time, and the threads wait for each other.
  mallopt(M_MMAP_THRESHOLD, 32 << 20);
  mallopt(M_TRIM_THRESHOLD, 512 << 20);
#endif
  // The draws take several processors; other tests that run now go first.
  if (nice(10) == -1)
    std::cerr << "note: priority not lowered\n";
  TestPaddedTailNeverSampled(1.0F);
  TestPaddedTailNeverSampled(1.5F);
  std::cout << "All sampling padded tail tests passed.\n";
  return 0;
}

}  // namespace

int main() {
  return Run();
}
