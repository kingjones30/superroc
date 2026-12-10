#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/sampling.hpp"

namespace {

using superroc::sampling::SamplerState;
using superroc::sampling::SamplingConfig;
using superroc::sampling::TokenId;

constexpr std::size_t kRealWidth = 200058;
constexpr std::size_t kStride = 201024;
constexpr int kDraws = 20000;
constexpr std::int64_t kSeed = 20261210;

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
  SamplerState sampler(config);
  const std::vector<float> row = PaddedRow();
  const std::string context =
      temperature == 1.0F ? "at temperature 1.0" : "at temperature 1.5";
  const std::string draw_message = "a padded id is never sampled " + context;
  for (int draw = 0; draw < kDraws; ++draw) {
    const TokenId token = sampler.Sample(row);
    Expect(token < kRealWidth, draw_message);
  }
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
  TestPaddedTailNeverSampled(1.0F);
  TestPaddedTailNeverSampled(1.5F);
  std::cout << "All sampling padded tail tests passed.\n";
  return 0;
}

}  // namespace

int main() {
  return Run();
}
