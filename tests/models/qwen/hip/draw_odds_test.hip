// The odds of a sampled token. On fixed rows of logits, the draws from the kept
// tokens of a row (the two-stage output head, on the processor) and the draws
// from the whole row (on the device) are counted against the exact
// probabilities, and against each other: one random state gives one token.
// usage: draw_odds_test [draws [gguf]]; with a model its own last row is the
// third row, beside a sharp and a flat one.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/hip/detail/kept_draw.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/ops/token.hpp"

namespace {

using superroc::sampling::PartialLogitRow;
using superroc::sampling::SamplerState;
using superroc::sampling::SamplingConfig;
using Token = superroc::tokenization::TokenId;
namespace hip = superroc::hip;

void Expect(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Row {
  std::string name;
  std::vector<float> logits;
};

/// Token and probability by the definition: the best top-k, of these the
/// fewest that reach top-p, of these the ones at least min-p of the best.
std::vector<std::pair<Token, double>> Exact(const std::vector<float>& logits,
                                            const SamplingConfig& config) {
  std::vector<Token> order(logits.size());
  std::iota(order.begin(), order.end(), Token{0});
  std::ranges::sort(order, [&](Token a, Token b) {
    return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
  });
  if (config.top_k > 0)
    order.resize(
        std::min(order.size(), static_cast<std::size_t>(config.top_k)));
  const double best = logits[order.front()];
  std::vector<double> weight(order.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    weight[i] = std::exp((logits[order[i]] - best) / config.temperature);
  double sum = std::accumulate(weight.begin(), weight.end(), 0.0);
  std::size_t keep = 0;
  for (double reached = 0.0; keep < order.size();) {
    reached += weight[keep++];
    if (reached >= static_cast<double>(config.top_p) * sum)
      break;
  }
  if (config.min_p > 0.0F) {
    std::size_t near = 0;
    while (near < keep && weight[near] >= static_cast<double>(config.min_p))
      ++near;
    keep = near;
  }
  sum = std::accumulate(
      weight.begin(), weight.begin() + static_cast<std::ptrdiff_t>(keep), 0.0);
  std::vector<std::pair<Token, double>> odds;
  for (std::size_t i = 0; i < keep; ++i)
    odds.emplace_back(order[i], weight[i] / sum);
  return odds;
}

/// The chance of a sum of squares this large or larger, `freedom` terms: the
/// regularized upper incomplete gamma function.
double UpperGamma(double freedom, double chi) {
  const double a = freedom / 2;
  const double x = chi / 2;
  if (x <= 0.0)
    return 1.0;
  const double front = std::exp(-x + a * std::log(x) - std::lgamma(a));
  if (x < a + 1.0) {
    double term = 1.0 / a;
    double sum = term;
    for (double n = a + 1.0; std::fabs(term) > std::fabs(sum) * 1e-14; n += 1.0)
      sum += term *= x / n;
    return 1.0 - sum * front;
  }
  double b = x + 1.0 - a;
  double c = 1e300;
  double d = 1.0 / b;
  double h = d;
  for (int i = 1; i < 100000; ++i) {
    const double an = -i * (i - a);
    b += 2.0;
    d = 1.0 / (an * d + b);
    c = b + an / c;
    h *= d * c;
    if (std::fabs(d * c - 1.0) < 1e-14)
      break;
  }
  return front * h;
}

struct Fit {
  double p{1.0};
  int freedom{0};
};

/// Pearson's test; tokens expected fewer than five times are one group.
Fit Compare(const std::vector<std::pair<Token, double>>& odds,
            const std::vector<Token>& drawn, const std::string& what) {
  std::map<Token, std::size_t> seen;
  for (const Token token : drawn)
    ++seen[token];
  const auto n = static_cast<double>(drawn.size());
  double chi = 0.0;
  double rare = 0.0;
  std::size_t rare_seen = 0;
  std::size_t counted = 0;
  int groups = 0;
  for (const auto& [token, probability] : odds) {
    const auto found = seen.find(token);
    const std::size_t count = found == seen.end() ? 0 : found->second;
    counted += count;
    if (probability * n < 5.0) {
      rare += probability * n;
      rare_seen += count;
      continue;
    }
    const double off = static_cast<double>(count) - probability * n;
    chi += off * off / (probability * n);
    ++groups;
  }
  Expect(counted == drawn.size(), what + ": a token without a probability");
  if (rare >= 5.0) {
    const double off = static_cast<double>(rare_seen) - rare;
    chi += off * off / rare;
    ++groups;
  }
  if (groups < 2)
    return {};
  return {UpperGamma(groups - 1, chi), groups - 1};
}

std::vector<Token> FromKept(const Row& row, const SamplingConfig& config,
                            std::size_t draws) {
  SamplerState sampler(config);
  const auto slack = sampler.PartialLogitSlack();
  Expect(slack.has_value(), row.name + ": this request reads whole rows");
  PartialLogitRow kept;
  kept.complete = true;
  kept.vocab = row.logits.size();
  kept.floor = *std::ranges::max_element(row.logits) - *slack;
  for (std::size_t i = 0; i < row.logits.size(); ++i) {
    if (row.logits[i] >= kept.floor) {
      kept.ids.push_back(static_cast<Token>(i));
      kept.logits.push_back(row.logits[i]);
    }
  }
  std::vector<Token> drawn;
  for (std::size_t i = 0; i < draws; ++i) {
    const auto odds = hip::detail::KeptOdds(kept.View(), sampler);
    Expect(odds.has_value(), row.name + ": the kept tokens do not decide");
    drawn.push_back(hip::detail::DrawOnce(
        sampler, [&](std::uint64_t* state) { return odds->Sample(state); }));
  }
  return drawn;
}

std::vector<Token> FromDevice(const Row& row, const SamplingConfig& config,
                              std::size_t draws) {
  const std::size_t vocab = row.logits.size();
  hip::GpuSamplingWorkspace workspace;
  hip::AllocateGpuSamplingWorkspace(&workspace, vocab, 16);
  float* logits = nullptr;
  std::uint32_t* out = nullptr;
  Expect(hipMalloc(&logits, vocab * sizeof(float)) == hipSuccess &&
             hipMalloc(&out, draws * sizeof(std::uint32_t)) == hipSuccess &&
             hipMemcpy(logits, row.logits.data(), vocab * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess,
         "device memory");
  SamplerState sampler(config);
  hip::GpuSamplingParameters parameters{.temperature = config.temperature,
                                        .top_k = config.top_k,
                                        .top_p = config.top_p,
                                        .min_p = config.min_p,
                                        .min_keep = config.min_keep};
  for (std::size_t i = 0; i < draws; ++i) {
    parameters.uniform = sampler.Uniform();
    hip::LaunchGPUSampling(logits, out + i, vocab, parameters, nullptr, 0,
                           &workspace, nullptr);
    if (i % 512 == 511)
      Expect(hipStreamSynchronize(nullptr) == hipSuccess, "device draws");
  }
  std::vector<std::uint32_t> host(draws);
  Expect(hipStreamSynchronize(nullptr) == hipSuccess &&
             hipMemcpy(host.data(), out, draws * sizeof(std::uint32_t),
                       hipMemcpyDeviceToHost) == hipSuccess,
         "device draws");
  (void)hipFree(logits);
  (void)hipFree(out);
  hip::FreeGpuSamplingWorkspace(&workspace);
  return {host.begin(), host.end()};
}

std::vector<float> ModelRow(const char* file) {
  std::string error;
  auto owner = superroc::core::GgufReader::OpenFile(file, &error);
  Expect(owner != nullptr, error);
  auto shared = hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
      &error);
  Expect(shared != nullptr, error);
  auto executor = hip::QwenGpuExecutor::Create(shared, &error, 512);
  Expect(executor != nullptr, error);
  std::vector<Token> prompt(40);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<Token>(1000 + 37 * i);
  (void)executor->ForwardPromptBatch(prompt);
  const auto logits = executor->CopyLastLogits();
  return {logits.begin(), logits.end()};
}

}  // namespace

int main(int argc, const char* const* argv) {
  try {
    const std::size_t draws =
        argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20000;
    Expect(draws >= 1000, "too few draws to count");
    std::mt19937 random(5);
    std::normal_distribution<float> normal;
    // One token far ahead, with a few that top-p still lets in; and a row
    // whose best tokens are nearly equal.
    Row sharp{"sharp", std::vector<float>(4096)};
    Row flat{"flat", std::vector<float>(4096)};
    for (std::size_t i = 0; i < sharp.logits.size(); ++i) {
      sharp.logits[i] = normal(random);
      flat.logits[i] = 0.4F * normal(random);
    }
    sharp.logits[1234] = 12.0F;
    sharp.logits[77] = 10.5F;
    sharp.logits[3001] = 9.75F;
    std::vector<Row> rows{std::move(sharp), std::move(flat)};
    if (argc > 2)
      rows.push_back({"model", ModelRow(argv[2])});
    bool fits = true;
    std::size_t other = 0;
    std::size_t all = 0;
    for (const auto& row : rows) {
      for (const float temperature : {0.7F, 1.0F}) {
        for (const int form : {0, 1, 2}) {
          SamplingConfig config;
          config.temperature = temperature;
          config.seed = 4711;
          config.top_k = form == 1 ? 0 : 40;
          config.top_p = form == 1 ? 1.0F : 0.95F;
          config.min_p = form == 0 ? 0.0F : 0.05F;
          const char* const names[] = {"top-k 40, top-p 0.95", "min-p 0.05",
                                       "top-k 40, top-p 0.95, min-p 0.05"};
          const auto odds = Exact(row.logits, config);
          const auto kept = FromKept(row, config, draws);
          const auto device = FromDevice(row, config, draws);
          const auto one = Compare(odds, kept, row.name + " kept");
          const auto two = Compare(odds, device, row.name + " device");
          std::size_t differ = 0;
          for (std::size_t i = 0; i < draws; ++i)
            differ += kept[i] != device[i] ? 1 : 0;
          other += differ;
          all += draws;
          // A right sampler falls below this once in ten thousand tests; the
          // random numbers are the same on every run.
          const bool ok = one.p > 1e-4 && two.p > 1e-4;
          fits = fits && ok;
          std::printf(
              "ODDS %-5s T %.1f %-33s %4zu tokens, %zu draws: kept p %.4f, "
              "device p %.4f (%d degrees), other token on %zu%s\n",
              row.name.c_str(), temperature, names[form], odds.size(), draws,
              one.p, two.p, one.freedom, differ, ok ? "" : "  WRONG ODDS");
        }
      }
    }
    std::printf("the two ways drew another token on %zu of %zu draws\n", other,
                all);
    Expect(fits, "the draws do not follow the odds");
    // Both add the same odds up in the same order, one in float and one in
    // double: a draw may fall between the two sums, but hardly ever.
    Expect(other * 2000 <= all, "the two ways draw different tokens");
    std::printf("PASS\n");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
  }
}
