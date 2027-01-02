#include "src/cli/bench/served_bench.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/cli/bench/bench.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/model_family.hpp"

namespace superroc::cli {

namespace {

using Tokens = std::vector<tokenization::TokenId>;
using Result = server::TextGenerationBackend::Result;

// Tokens behind a cached depth start elsewhere in the pattern in each run, so
// a run never finds the prompt of the run before it.
constexpr std::size_t kRunShift = 37;

Result RunRequest(server::TextGenerationBackend& backend, Tokens prompt,
                  std::size_t max_tokens,
                  const sampling::SamplingConfig& sampling, bool cached) {
  auto result = backend
                    .start_tokens(std::move(prompt), max_tokens, sampling, {},
                                  /*stream_output=*/false, /*ignore_eos=*/true,
                                  "bench", {}, /*return_progress=*/false,
                                  /*cache_prompt=*/cached)
                    ->Wait();
  if (result.cancelled)
    throw std::runtime_error("the benchmark request was cancelled");
  return result;
}

}  // namespace

bool BenchRunsServed(std::string_view architecture,
                     std::string_view speculative_backend) {
  using core::ModelFamilyId;
  const auto* family = core::FindModelFamily(architecture);
  if (family == nullptr)
    return false;
  switch (family->id) {
    case ModelFamilyId::kGemma4:
    case ModelFamilyId::kHy4Flash:
    case ModelFamilyId::kNemoChonk:
    case ModelFamilyId::kRaon1:
    case ModelFamilyId::kBailingMoe3:
      return true;
    case ModelFamilyId::kInkling2Loop:
      return speculative_backend == "dspark";
    default:
      return false;
  }
}

std::string ServedBenchRefusal(const BenchOptions& options) {
  if (options.concurrency != std::vector<std::size_t>{1}) {
    return "concurrent model benchmarks support DS4 only; use the serving "
           "benchmark for this model";
  }
  if (options.validate_prefill_tokens != 0)
    return "--validate-prefill does not support this model";
  return {};
}

int RunServedBenchmark(const BenchOptions& options,
                       const BenchModelColumns& columns,
                       server::TextGenerationBackend& backend,
                       std::ostream& out, std::ostream& log) {
  const std::string mode = options.speculative_backend.empty()
                               ? std::string{}
                               : "-" + options.speculative_backend;
  PrintBenchHeader(out);
  for (const std::size_t depth : options.n_depths) {
    const auto depth_tokens = MakeBenchmarkTokens(depth);
    if (depth > 0) {
      (void)RunRequest(backend, depth_tokens, 1, options.sampling, true);
    }

    for (const std::size_t length : options.n_prompts) {
      std::vector<double> runs;
      std::size_t reread = 0;
      // Run 0 warms up and is not counted.
      for (std::size_t run = 0; run <= options.repetitions; ++run) {
        auto prompt = depth_tokens;
        const auto tail = MakeBenchmarkTokens(length, depth + run * kRunShift);
        prompt.insert(prompt.end(), tail.begin(), tail.end());
        const auto result = RunRequest(backend, std::move(prompt), 1,
                                       options.sampling, depth > 0);
        if (result.prefill_ms <= 0.0 || result.prefill_tokens == 0)
          throw std::runtime_error("the prompt run reported no time");
        if (run == 0)
          continue;
        reread = std::max(reread, result.prefill_tokens -
                                      std::min(result.prefill_tokens, length));
        runs.push_back(static_cast<double>(result.prefill_tokens) * 1000.0 /
                       result.prefill_ms);
      }
      const auto name = MakeTestName("pp", length, depth);
      // The cache of a family may keep an earlier position than the depth
      // itself. The row then covers these tokens as well, so it says so.
      if (reread > 0) {
        log << name << ": the prompt cache held " << depth - reread << " of "
            << depth << " tokens; the row counts the other " << reread
            << " too\n";
      }
      PrintBenchRow(out, columns, name, ComputeStats(runs));
      PrintBenchRuns(out, options.json, name, runs);
    }

    for (const std::size_t length : options.n_gens) {
      std::vector<double> runs;
      std::vector<double> acceptance;
      const auto prompt = depth > 0 ? depth_tokens : MakeBenchmarkTokens(16);
      for (std::size_t run = 0; run <= options.repetitions; ++run) {
        const auto result = RunRequest(backend, prompt, length + 1,
                                       options.sampling, depth > 0);
        if (result.completion_tokens != length + 1 || result.decode_ms <= 0.0) {
          throw std::runtime_error("the generation run ended after " +
                                   std::to_string(result.completion_tokens) +
                                   " of " + std::to_string(length + 1) +
                                   " tokens");
        }
        if (run == 0)
          continue;
        runs.push_back(static_cast<double>(length) * 1000.0 / result.decode_ms);
        if (result.draft_tokens > 0) {
          acceptance.push_back(
              static_cast<double>(result.draft_accepted_tokens) /
              static_cast<double>(result.draft_tokens));
        }
        if (options.verbose) {
          const auto* bytes =
              reinterpret_cast<const std::uint8_t*>(result.tokens.data());
          log << "[ServedBenchTrace]: depth=" << depth
              << " count=" << result.tokens.size() << " sha256="
              << crypto::Sha256Hex(std::span(
                     bytes, result.tokens.size() * sizeof(result.tokens[0])))
              << '\n';
        }
      }
      const auto name = MakeTestName("tg", length, depth) + mode;
      PrintBenchRow(out, columns, name, ComputeStats(runs));
      PrintBenchRuns(out, options.json, name, runs);
      if (!mode.empty() && acceptance.empty())
        log << name << ": the model drafted no token\n";
      if (options.verbose && !acceptance.empty()) {
        const auto stats = ComputeStats(acceptance);
        log << name << " acceptance=" << std::fixed << std::setprecision(3)
            << stats.mean << " +/- " << stats.stddev << '\n';
      }
    }
  }
  out << "\n";
  return 0;
}

}  // namespace superroc::cli
