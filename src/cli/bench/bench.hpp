#ifndef SUPERROC_CLI_BENCH_HPP_
#define SUPERROC_CLI_BENCH_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/sampling.hpp"

namespace superroc::cli {

struct BenchOptions {
  std::string model_path;
  std::vector<std::size_t> n_prompts{2048};
  std::vector<std::size_t> n_gens{128};
  std::vector<std::size_t> n_depths{0};
  std::vector<std::size_t> concurrency{1};
  std::size_t repetitions{1};
  std::size_t validate_prefill_tokens{0};
  std::string speculative_backend{""};
  std::string mtp_model_path;
  std::string dflash_model_path;
  std::string draft_policy;
  std::string dspark_model_path;
  std::uint32_t draft_tokens{7};
  std::uint32_t min_draft_tokens{1};
  sampling::SamplingConfig sampling{.seed = 0};
  bool verbose{false};
};

void PrintBenchHelp(std::string_view program_name);
std::optional<BenchOptions> ParseBenchOptions(std::span<const char* const> args,
                                              std::string* error_msg = nullptr);
/// GPU context the Qwen-chassis benchmark (Qwen, Flint, Glimmer, LFM2,
/// llama) must allocate for `opt`; nullopt when it exceeds 32-bit positions.
[[nodiscard]] std::optional<std::size_t> QwenBenchRequiredContext(
    const BenchOptions& opt);
int RunBench(std::span<const char* const> args);

}  // namespace superroc::cli

#endif  // SUPERROC_CLI_BENCH_HPP_
