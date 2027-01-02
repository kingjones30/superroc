#include "src/cli/bench/bench.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/bench/bench_report.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/cli/serve/recipe_drafter.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/diagnostics/linux_sysfs.h"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/model_family.hpp"
#include "src/core/sampling.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/testing/compare/logit_comparator.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"  // alias.
#include "src/core/speculative/alternating_draft_backend.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/mtp_reference.hpp"
#endif

namespace superroc::cli {

namespace {

void PrintModelLoadTime(std::chrono::steady_clock::time_point start,
                        bool success = true) {
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  auto& output = success ? std::cout : std::cerr;
  output << "[Model Load]: " << load_seconds << " s";
  if (!success) {
    output << " (failed)";
  }
  output << '\n';
}

std::optional<std::vector<std::size_t>> ParseCommaSeparatedSizes(
    std::string_view text, bool keep_zero = false) {
  if (text.empty() || text.back() == ',')
    return std::nullopt;
  std::vector<std::size_t> result;
  for (std::size_t start = 0; start < text.size();) {
    const auto comma = text.find(',', start);
    const auto end = comma == std::string_view::npos ? text.size() : comma;
    const auto part = text.substr(start, end - start);
    std::size_t value = 0;
    const auto [ptr, ec] =
        std::from_chars(part.data(), part.data() + part.size(), value);
    if (ec != std::errc{} || ptr != part.data() + part.size())
      return std::nullopt;
    if (value != 0 || keep_zero)
      result.push_back(value);
    start = end + 1;
  }
  return result;
}

void RegisterBenchOptions(ArgParser& parser, BenchOptions& opt,
                          bool& explicit_p, bool& explicit_n,
                          bool& speculative_explicit) {
  parser.AddOption("-m", "--model", "PATH",
                   "Path to GGUF model file (required)", "Model",
                   &opt.model_path);

  parser.AddCustomOption(
      "-p", "--n-prompt", "n,n,...",
      "Prompt token lengths to benchmark (default: 2048)", "Workload",
      [&opt, &explicit_p](std::string_view flag, std::string_view val,
                          std::string* error) -> bool {
        auto sizes = ParseCommaSeparatedSizes(val);
        if (!sizes) {
          if (error)
            *error = "Invalid token counts for " + std::string(flag);
          return false;
        }
        opt.n_prompts = std::move(*sizes);
        explicit_p = true;
        return true;
      });

  parser.AddCustomOption(
      "-n", "--n-gen", "n,n,...",
      "Number of text generation tokens to benchmark (default: 128)",
      "Workload",
      [&opt, &explicit_n](std::string_view flag, std::string_view val,
                          std::string* error) -> bool {
        auto sizes = ParseCommaSeparatedSizes(val);
        if (!sizes) {
          if (error)
            *error = "Invalid token counts for " + std::string(flag);
          return false;
        }
        opt.n_gens = std::move(*sizes);
        explicit_n = true;
        return true;
      });

  parser.AddCustomOption(
      "-d", "--n-depth", "n,n,...",
      "Context depths prepared before timed region (default: 0)", "Workload",
      [&opt](std::string_view flag_name, std::string_view val,
             std::string* err) -> bool {
        auto sizes = ParseCommaSeparatedSizes(val, true);
        if (!sizes) {
          if (err != nullptr) {
            *err = "Invalid argument for " + std::string(flag_name);
          }
          return false;
        }
        opt.n_depths = std::move(*sizes);
        return true;
      });

  parser.AddCustomOption(
      "-c", "--concurrency", "n,n,...",
      "DS4 simultaneous requests, 1..8 (default: 1); pp is aggregate, tg per "
      "user",
      "Workload",
      [&opt](std::string_view, std::string_view value, std::string* error) {
        auto sizes = ParseCommaSeparatedSizes(value, true);
        if (!sizes || sizes->empty() ||
            std::any_of(sizes->begin(), sizes->end(),
                        [](auto size) { return size < 1 || size > 8; })) {
          if (error)
            *error =
                "--concurrency requires DS4 request counts between 1 and 8";
          return false;
        }
        opt.concurrency = std::move(*sizes);
        return true;
      });

  parser.AddOption(
      "-r", "--repetitions", "N",
      "Repetitions per test point for variance reduction (default: 1)",
      "Workload", &opt.repetitions);

  parser.AddCustomOption(
      "", "--validate-prefill", "N",
      "Compare batched prefill logits against sequential reference",
      "Validation",
      [&opt](std::string_view, std::string_view val, std::string* err) -> bool {
        std::size_t num = 0;
        const auto [ptr, ec] =
            std::from_chars(val.data(), val.data() + val.size(), num);
        if (ec != std::errc{} || ptr != val.data() + val.size() || num == 0) {
          if (err != nullptr) {
            *err = "Invalid argument for --validate-prefill";
          }
          return false;
        }
        opt.validate_prefill_tokens = num;
        return true;
      });

  const auto parse_speculative_backend =
      [&opt, &speculative_explicit](std::string_view, std::string_view value,
                                    std::string* error) -> bool {
    speculative_explicit = true;
    if (value == "off") {
      opt.speculative_backend.clear();
    } else if (value == "dspark" || value == "dflash2" || value == "mtp" ||
               value == "dflash2+mtp") {
      opt.speculative_backend = value;
    } else {
      if (error != nullptr)
        *error = "Unknown speculative backend: " + std::string(value);
      return false;
    }
    return true;
  };
  parser.AddCustomOption(
      "", "--speculative", "MODE",
      "Draft backend: dflash2, mtp, dflash2+mtp, dspark, or off", "Speculative",
      parse_speculative_backend);
  parser.AddOption("", "--dflash-model", "PATH",
                   "Path to Qwen DFlash2 GGUF file", "Speculative",
                   &opt.dflash_model_path);
  parser.AddOption(
      "", "--draft-policy", "POLICY",
      "DFlash2 block length: fixed or adaptive (default: adaptive)",
      "Speculative", &opt.draft_policy);
  parser.AddOption("", "--dspark-model", "PATH",
                   "DeepSeek V4 Flash DSpark support GGUF", "Speculative",
                   &opt.dspark_model_path);
  parser.AddOption("", "--mtp-model", "PATH",
                   "Path to quantized Qwen MTP draft head GGUF file",
                   "Speculative", &opt.mtp_model_path);
  parser.AddCustomOption(
      "", "--draft-tokens", "N",
      "Maximum speculative draft tokens per verification step (default: 7)",
      "Speculative",
      [&opt](std::string_view, std::string_view value,
             std::string* error) -> bool {
        std::uint32_t count = 0;
        const auto [ptr, ec] =
            std::from_chars(value.data(), value.data() + value.size(), count);
        if (ec != std::errc{} || ptr != value.data() + value.size() ||
            count == 0) {
          if (error != nullptr) {
            *error = "Invalid argument for --draft-tokens";
          }
          return false;
        }
        opt.draft_tokens = count;
        opt.draft_tokens_given = true;
        return true;
      });

  parser.AddCustomOption(
      "", "--min-draft-tokens", "N", "Adaptive draft floor (default: 1)",
      "Speculative",
      [&opt](std::string_view, std::string_view value,
             std::string* error) -> bool {
        std::uint32_t count = 0;
        const auto [ptr, ec] =
            std::from_chars(value.data(), value.data() + value.size(), count);
        if (ec != std::errc{} || ptr != value.data() + value.size() ||
            count == 0) {
          if (error != nullptr) {
            *error = "Invalid argument for --min-draft-tokens";
          }
          return false;
        }
        opt.min_draft_tokens = count;
        return true;
      });
  RegisterSamplingOptions(parser, &opt.sampling, "Sampling", false);
  parser.AddFlag("-v", "--verbose",
                 "Print detailed timing, latency breakdown, and tok/s metrics",
                 "General", &opt.verbose);

  parser.AddFlag("", "--json",
                 "Also print each row's timed runs as one JSON line", "General",
                 &opt.json);

  parser.SetPositionalHandler(
      [&opt](std::string_view arg, std::string*) -> bool {
        opt.model_path = std::string(arg);
        return true;
      });
}

#if defined(ENGINE_ENABLE_HIP)
bool ValidatePrefill(hip::QwenGpuExecutor& executor,
                     std::size_t prompt_length) {
  if (prompt_length == 0 || prompt_length > executor.GetMaxPromptBatch()) {
    std::cerr << "Error: --validate-prefill must be between 1 and "
              << executor.GetMaxPromptBatch() << " tokens.\n";
    return false;
  }

  const auto prompt_tokens = MakeBenchmarkTokens(prompt_length);

  executor.Reset();
  tokenization::TokenId sequential_token = 0;
  for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
    sequential_token =
        executor.ForwardToken(prompt_tokens[i], static_cast<std::uint32_t>(i),
                              i + 1 == prompt_tokens.size());
  }
  const auto sequential_logits_view = executor.CopyLastLogits();
  const std::vector<float> sequential_logits(sequential_logits_view.begin(),
                                             sequential_logits_view.end());

  executor.Reset();
  const auto batched_token = executor.ForwardPromptBatch(prompt_tokens);
  const auto batched_logits = executor.CopyLastLogits();
  const auto comparison =
      testing::CompareLogits(sequential_logits, batched_logits);

  std::cout << std::fixed << std::setprecision(8)
            << "[Prefill Validation] tokens=" << prompt_length
            << " sequential_top1=" << sequential_token
            << " batched_top1=" << batched_token
            << " top1_match=" << (comparison.top1_match ? "yes" : "no")
            << " finite=" << (comparison.finite ? "yes" : "no") << '\n'
            << "  max_abs_diff=" << comparison.max_abs_diff
            << " mean_abs_diff=" << comparison.mean_abs_diff
            << " rmse=" << comparison.root_mean_square_error
            << " cosine_similarity=" << comparison.cosine_similarity << '\n';

  return comparison.finite && comparison.top1_match &&
         sequential_token == batched_token;
}

bool IsDeepSeekV4Flash(const core::GgufReader& reader) {
  return superroc::core::IsModelFamily(
      reader.GetMetadataString("general.architecture").value_or(""),
      superroc::core::ModelFamilyId::kDeepSeek4);
}

std::vector<int> MakeDeepSeekBenchmarkTokens(
    const models::deepseek_v4_flash::Model& model, std::size_t count) {
  const auto pattern = model.Tokenize(
      "The quick brown fox jumps over the lazy dog. "
      "Strix Halo executes this deterministic benchmark sequence. ");
  if (pattern.empty()) {
    throw std::runtime_error("DeepSeek benchmark token pattern is empty");
  }
  std::vector<int> tokens(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens[index] = pattern[index % pattern.size()];
  }
  return tokens;
}

int RunDeepSeekBenchmark(
    const BenchOptions& options,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start) {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cerr << "Error: no HIP GPU is available for DeepSeek V4 Flash\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }

  const auto max_or_zero = [](const std::vector<std::size_t>& values) {
    return values.empty() ? std::size_t{0}
                          : *std::max_element(values.begin(), values.end());
  };
  const std::size_t max_depth = max_or_zero(options.n_depths);
  const std::size_t max_prompt = max_or_zero(options.n_prompts);
  const std::size_t max_generation = max_or_zero(options.n_gens);
  constexpr std::size_t context_limit = std::numeric_limits<int>::max() - 1;
  if (max_depth > context_limit || max_prompt > context_limit - max_depth ||
      max_generation > context_limit - std::max<std::size_t>(max_depth, 16) ||
      options.validate_prefill_tokens > context_limit) {
    std::cerr << "Error: requested DeepSeek benchmark context is too large\n";
    return 1;
  }
  const std::size_t required_context =
      std::max({std::size_t{4096}, max_depth + max_prompt + 1,
                std::max<std::size_t>(max_depth, 16) + max_generation + 1,
                options.validate_prefill_tokens + 1});
  const bool dspark = options.speculative_backend == "dspark";
  if (!options.speculative_backend.empty() && !dspark) {
    std::cerr << "Error: DeepSeek supports only --speculative dspark or off\n";
    return 1;
  }
  if (dspark && options.dspark_model_path.empty()) {
    std::cerr << "Error: --speculative dspark requires --dspark-model\n";
    return 1;
  }
  if (dspark && options.min_draft_tokens != 1) {
    std::cerr << "Error: DSpark uses model-owned adaptive drafting; custom "
                 "draft floors are unsupported\n";
    return 1;
  }

  // Both paths use the server's target distribution. Stochastic DSpark
  // preserves that distribution, with its own reproducible RNG trace.
  const bool sampled = !options.sampling.can_use_unmodified_argmax();
  const auto sampling_config = options.sampling;
  const auto sample_next = [&](models::deepseek_v4_flash::Session& session,
                               sampling::SamplerState& sampler,
                               std::string* error_msg) -> int {
    int token = session.TakePendingDsparkToken();
    if (token < 0) {
      const auto logits = session.CopyLogits(error_msg);
      if (logits.empty())
        return -1;
      token = static_cast<int>(sampler.Sample(logits));
    }
    sampler.Accept(static_cast<sampling::TokenId>(token));
    return token;
  };

  std::string error;
  auto model = models::deepseek_v4_flash::Model::Load(
      options.model_path,
      models::deepseek_v4_flash::ModelOptions{
          .max_context = static_cast<std::uint32_t>(required_context),
          .dspark_model_path = dspark ? options.dspark_model_path : "",
      },
      &error);
  if (model == nullptr) {
    std::cerr << "Error creating DeepSeek V4 Flash model: " << error << '\n';
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  PrintModelLoadTime(model_load_start);

  const auto tokens = MakeDeepSeekBenchmarkTokens(*model, required_context);
  if (options.validate_prefill_tokens != 0) {
    auto sequential =
        model->CreateSession(options.speculative_backend.empty()
                                 ? superroc::core::SessionMode::kAutoregressive
                                 : superroc::core::SessionMode::kSpeculative,
                             required_context, &error);
    auto batched =
        model->CreateSession(options.speculative_backend.empty()
                                 ? superroc::core::SessionMode::kAutoregressive
                                 : superroc::core::SessionMode::kSpeculative,
                             required_context, &error);
    const auto prefix =
        std::span(tokens).first(options.validate_prefill_tokens);
    if (!sequential || !batched || !sequential->Sync(prefix.first(1), &error) ||
        !batched->Sync(prefix, &error)) {
      std::cerr << "DeepSeek prefill validation failed: " << error << '\n';
      return 1;
    }
    for (const int token : prefix.subspan(1)) {
      if (!sequential->Evaluate(token, &error)) {
        std::cerr << "DeepSeek scalar reference failed: " << error << '\n';
        return 1;
      }
    }
    const auto reference = sequential->CopyLogits(&error);
    const auto candidate = batched->CopyLogits(&error);
    if (reference.empty() || reference.size() != candidate.size()) {
      std::cerr << "DeepSeek validation logit readback failed: " << error
                << '\n';
      return 1;
    }
    const auto comparison = testing::CompareLogits(reference, candidate);
    const std::size_t rank =
        1 + std::count_if(candidate.begin(), candidate.end(), [&](float value) {
          return value > candidate[comparison.reference_argmax];
        });
    std::cout << "[Prefill Validation] tokens=" << prefix.size()
              << " finite=" << comparison.finite
              << " scalar_winner_rank=" << rank
              << " rmse=" << comparison.root_mean_square_error
              << " cosine=" << comparison.cosine_similarity
              << " max_error=" << comparison.max_abs_diff << '\n';
    if (!comparison.finite || rank > 3 ||
        comparison.root_mean_square_error > 1.12F ||
        comparison.cosine_similarity < 0.979F ||
        comparison.max_abs_diff > 5.0F) {
      return 1;
    }
  }
  const double size_gib =
      static_cast<double>(reader->GetSize()) / (1024.0 * 1024.0 * 1024.0);
  const auto model_name = model->ModelName();

  std::cout << "| " << std::left << std::setw(32) << "model"
            << " | " << std::right << std::setw(10) << "size"
            << " | " << std::left << std::setw(10) << "backend"
            << " | " << std::right << std::setw(18) << "test"
            << " | " << std::right << std::setw(21) << "t/s"
            << " |\n"
            << "| " << std::string(32, '-') << " | " << std::string(10, '-')
            << " | " << std::string(10, '-') << " | " << std::string(18, '-')
            << " | " << std::string(21, '-') << " |\n";

  std::ostringstream size_text;
  size_text << std::fixed << std::setprecision(2) << size_gib << " GiB";
  const auto print_result = [&](std::string_view test_name,
                                const BenchStats& stats) {
    std::ostringstream throughput;
    throughput << std::fixed << std::setprecision(2) << stats.mean << " ± "
               << stats.stddev;
    std::cout << "| " << std::left << std::setw(32) << model_name << " | "
              << std::right << std::setw(10) << size_text.str() << " | "
              << std::left << std::setw(10) << "ROCm (HIP)"
              << " | " << std::right << std::setw(18) << test_name << " | "
              << std::right << std::setw(21) << throughput.str() << " |\n"
              << std::flush;
  };

  for (const std::size_t concurrency : options.concurrency) {
    if (concurrency > 1) {
      using models::deepseek_v4_flash::Session;
      for (const std::size_t depth : options.n_depths) {
        auto base = model->CreateSession(
            options.speculative_backend.empty()
                ? superroc::core::SessionMode::kAutoregressive
                : superroc::core::SessionMode::kSpeculative,
            static_cast<uint32_t>(required_context), &error);
        const std::size_t prefix = depth > 0 ? depth : 16;
        if (!base || !base->Sync(std::span(tokens).first(prefix), &error)) {
          std::cerr << "Error preparing concurrent depth: " << error << '\n';
          return 1;
        }
        auto snapshot = base->SaveSnapshot(&error);
        if (!snapshot) {
          std::cerr << "Error preparing concurrent snapshot: " << error << '\n';
          return 1;
        }
        base.reset();
        for (const bool generate : {false, true}) {
          for (const std::size_t count :
               generate ? options.n_gens : options.n_prompts) {
            std::vector<double> runs;
            for (std::size_t repeat = 0; repeat < options.repetitions;
                 ++repeat) {
              std::vector<std::unique_ptr<Session>> sessions;
              std::vector<std::vector<int>> generated(concurrency);
              const std::vector<sampling::TokenId> history(
                  tokens.begin(), tokens.begin() + prefix);
              std::vector<sampling::SamplerState> samplers(
                  concurrency,
                  sampling::SamplerState(sampling_config, history));
              for (std::size_t i = 0; i < concurrency; ++i) {
                auto session = model->CreateSession(
                    options.speculative_backend.empty()
                        ? superroc::core::SessionMode::kAutoregressive
                        : superroc::core::SessionMode::kSpeculative,
                    static_cast<uint32_t>(required_context), &error);
                if (!session ||
                    ((generate || depth > 0) &&
                     !session->RestoreSnapshot(*snapshot, &error))) {
                  std::cerr << "Error restoring concurrent depth: " << error
                            << '\n';
                  return 1;
                }
                sessions.push_back(std::move(session));
                generated[i].reserve(count);
              }
              const auto start = std::chrono::steady_clock::now();
              if (!generate) {
                for (auto& session : sessions) {
                  if (!session->Sync(std::span(tokens).first(depth + count),
                                     &error)) {
                    std::cerr << "Error in concurrent prefill: " << error
                              << '\n';
                    return 1;
                  }
                }
              } else if (dspark) {
                std::vector<std::vector<int>> emitted(concurrency);
                while (true) {
                  std::vector<models::deepseek_v4_flash::SessionDsparkBatchItem>
                      items;
                  std::vector<std::size_t> active;
                  std::vector<std::unique_ptr<
                      models::deepseek_v4_flash::DsparkSamplerBridge>>
                      bridges;
                  for (std::size_t i = 0; i < concurrency; ++i) {
                    if (generated[i].size() == count)
                      continue;
                    active.push_back(i);
                    const ds4_dspark_sampler* hook = nullptr;
                    if (sampled) {
                      bridges.push_back(
                          std::make_unique<
                              models::deepseek_v4_flash::DsparkSamplerBridge>(
                              samplers[i]));
                      hook = bridges.back()->hook();
                    }
                    items.push_back({.session = sessions[i].get(),
                                     .max_tokens = count - generated[i].size(),
                                     .max_draft_tokens = options.draft_tokens,
                                     .emitted = &emitted[i],
                                     .sampler = hook});
                  }
                  if (items.empty())
                    break;
                  if (!model->DsparkStepBatch(items, &error)) {
                    std::cerr << "Error in concurrent DSpark: " << error
                              << '\n';
                    return 1;
                  }
                  for (std::size_t slot = 0; slot < active.size(); ++slot) {
                    const auto i = active[slot];
                    if (emitted[i].empty() ||
                        emitted[i].size() > count - generated[i].size()) {
                      std::cerr << "Error: DSpark returned an invalid "
                                   "benchmark token count\n";
                      return 1;
                    }
                    if (sampled) {
                      samplers[i].SetRngState(bridges[slot]->rng_state());
                      for (const int token : emitted[i]) {
                        samplers[i].Accept(
                            static_cast<sampling::TokenId>(token));
                      }
                    }
                    generated[i].insert(generated[i].end(), emitted[i].begin(),
                                        emitted[i].end());
                  }
                }
              } else {
                for (std::size_t step = 0; step < count; ++step) {
                  std::vector<models::deepseek_v4_flash::SessionBatchItem>
                      items;
                  for (std::size_t i = 0; i < concurrency; ++i) {
                    const int token =
                        sampled ? sample_next(*sessions[i], samplers[i], &error)
                                : sessions[i]->SelectNext(0.0F, nullptr);
                    if (token < 0) {
                      std::cerr << "Error in concurrent sampling: " << error
                                << '\n';
                      return 1;
                    }
                    generated[i].push_back(token);
                    items.push_back(
                        {.session = sessions[i].get(), .token = token});
                  }
                  if (!model->EvaluateBatch(items, &error)) {
                    std::cerr << "Error in concurrent target decode: " << error
                              << '\n';
                    return 1;
                  }
                }
              }
              const double seconds =
                  std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - start)
                      .count();
              runs.push_back(
                  static_cast<double>(count) *
                  (generate ? 1.0 : static_cast<double>(concurrency)) /
                  seconds);
              if (options.verbose && generate) {
                for (std::size_t i = 0; i < concurrency; ++i) {
                  const auto stats = sessions[i]->DsparkStatistics();
                  const auto* bytes =
                      reinterpret_cast<const uint8_t*>(generated[i].data());
                  std::cerr << "DeepSeek tg C=" << concurrency
                            << " depth=" << depth << " request=" << i
                            << " accepted=" << stats.support_accepted
                            << " drafted=" << stats.support_drafted
                            << " steps=" << stats.steps
                            << " skipped=" << stats.skipped << " output_sha256="
                            << crypto::Sha256Hex(std::span(
                                   bytes, generated[i].size() * sizeof(int)))
                            << '\n';
                }
              }
            }
            print_result(MakeTestName(generate ? "tg" : "pp", count, depth) +
                             " C" + std::to_string(concurrency),
                         ComputeStats(runs));
            PrintBenchRuns(std::cout, options.json,
                           MakeTestName(generate ? "tg" : "pp", count, depth) +
                               " C" + std::to_string(concurrency),
                           runs);
          }
        }
      }
      continue;
    }
    std::unique_ptr<models::deepseek_v4_flash::Session> prepared_session;
    std::size_t prepared_depth = 0;
    for (const std::size_t depth : options.n_depths) {
      std::unique_ptr<models::deepseek_v4_flash::SessionSnapshot> snapshot;
      if (depth > 0) {
        if (prepared_session == nullptr || depth < prepared_depth) {
          prepared_session = model->CreateSession(
              options.speculative_backend.empty()
                  ? superroc::core::SessionMode::kAutoregressive
                  : superroc::core::SessionMode::kSpeculative,
              static_cast<std::uint32_t>(required_context), &error);
          prepared_depth = 0;
        }
        if (prepared_session == nullptr ||
            !prepared_session->Sync(std::span(tokens.data(), depth), &error)) {
          std::cerr << "Error preparing DeepSeek depth " << depth << ": "
                    << error << '\n';
          return 1;
        }
        prepared_depth = depth;
        snapshot = prepared_session->SaveSnapshot(&error);
        if (snapshot == nullptr) {
          std::cerr << "Error snapshotting DeepSeek depth " << depth << ": "
                    << error << '\n';
          return 1;
        }
        if (options.verbose) {
          std::cerr << "Prepared DeepSeek depth " << depth
                    << " snapshot_bytes=" << snapshot->SizeBytes() << '\n';
        }
      }

      for (const std::size_t prompt_length : options.n_prompts) {
        if (depth + prompt_length >= required_context) {
          std::cerr << "Error: DeepSeek prompt benchmark exceeds context\n";
          return 1;
        }
        std::vector<double> runs;
        runs.reserve(options.repetitions);
        for (std::size_t repetition = 0; repetition < options.repetitions;
             ++repetition) {
          std::unique_ptr<models::deepseek_v4_flash::Session> local_session;
          models::deepseek_v4_flash::Session* session = prepared_session.get();
          if (snapshot == nullptr) {
            local_session = model->CreateSession(
                options.speculative_backend.empty()
                    ? superroc::core::SessionMode::kAutoregressive
                    : superroc::core::SessionMode::kSpeculative,
                static_cast<std::uint32_t>(required_context), &error);
            session = local_session.get();
            if (session != nullptr && depth > 0 &&
                !session->Sync(std::span(tokens).first(depth), &error)) {
              session = nullptr;
            }
          } else if (!prepared_session->RestoreSnapshot(*snapshot, &error)) {
            std::cerr << "Error restoring DeepSeek depth: " << error << '\n';
            return 1;
          }
          if (session == nullptr) {
            std::cerr << "Error creating DeepSeek session: " << error << '\n';
            return 1;
          }
          const auto start = std::chrono::steady_clock::now();
          if (!session->Sync(std::span(tokens.data(), depth + prompt_length),
                             &error)) {
            std::cerr << "Error running DeepSeek prefill: " << error << '\n';
            return 1;
          }
          const double seconds = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
          runs.push_back(static_cast<double>(prompt_length) / seconds);
          if (options.verbose) {
            std::cerr << "DeepSeek pp depth=" << depth
                      << " payload_bytes=" << session->PayloadBytes() << '\n';
          }
        }
        print_result(MakeTestName("pp", prompt_length, depth),
                     ComputeStats(runs));
        PrintBenchRuns(std::cout, options.json,
                       MakeTestName("pp", prompt_length, depth), runs);
      }

      for (const std::size_t generation_length : options.n_gens) {
        const std::size_t prefix_length = depth > 0 ? depth : 16;
        if (prefix_length + generation_length >= required_context) {
          std::cerr << "Error: DeepSeek generation benchmark exceeds context\n";
          return 1;
        }
        std::vector<double> runs;
        runs.reserve(options.repetitions);
        for (std::size_t repetition = 0; repetition < options.repetitions;
             ++repetition) {
          std::unique_ptr<models::deepseek_v4_flash::Session> local_session;
          models::deepseek_v4_flash::Session* session = prepared_session.get();
          if (snapshot == nullptr) {
            local_session = model->CreateSession(
                options.speculative_backend.empty()
                    ? superroc::core::SessionMode::kAutoregressive
                    : superroc::core::SessionMode::kSpeculative,
                static_cast<std::uint32_t>(required_context), &error);
            session = local_session.get();
            if (session != nullptr &&
                !session->Sync(std::span(tokens.data(), prefix_length),
                               &error)) {
              session = nullptr;
            }
          } else if (!prepared_session->RestoreSnapshot(*snapshot, &error)) {
            session = nullptr;
          }
          if (session == nullptr) {
            std::cerr << "Error preparing DeepSeek generation: " << error
                      << '\n';
            return 1;
          }

          std::vector<int> generated;
          generated.reserve(generation_length);
          const std::vector<sampling::TokenId> history(
              tokens.begin(), tokens.begin() + prefix_length);
          sampling::SamplerState sampler(sampling_config, history);
          const auto start = std::chrono::steady_clock::now();
          for (std::size_t step = 0; step < generation_length;) {
            if (dspark) {
              std::vector<int> emitted;
              std::optional<models::deepseek_v4_flash::DsparkSamplerBridge>
                  bridge;
              if (sampled)
                bridge.emplace(sampler);
              if (!session->DsparkStep(generation_length - step,
                                       options.draft_tokens, &emitted, &error,
                                       bridge ? bridge->hook() : nullptr) ||
                  emitted.empty()) {
                std::cerr << "Error running DSpark decode: " << error << '\n';
                return 1;
              }
              if (bridge) {
                sampler.SetRngState(bridge->rng_state());
                for (const int token : emitted) {
                  sampler.Accept(static_cast<sampling::TokenId>(token));
                }
              }
              generated.insert(generated.end(), emitted.begin(), emitted.end());
              step += emitted.size();
            } else {
              const int token = sampled ? sample_next(*session, sampler, &error)
                                        : session->SelectNext(0.0F, nullptr);
              if (token < 0 || !session->Evaluate(token, &error)) {
                std::cerr << "Error running DeepSeek decode: " << error << '\n';
                return 1;
              }
              generated.push_back(token);
              ++step;
            }
          }
          const double seconds = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
          runs.push_back(static_cast<double>(generation_length) / seconds);
          if (options.verbose) {
            const auto stats = session->DsparkStatistics();
            const auto* bytes =
                reinterpret_cast<const uint8_t*>(generated.data());
            std::cerr << "DeepSeek tg C=1 depth=" << depth
                      << " request=0 accepted=" << stats.support_accepted
                      << " drafted=" << stats.support_drafted
                      << " steps=" << stats.steps
                      << " skipped=" << stats.skipped << " output_sha256="
                      << crypto::Sha256Hex(
                             std::span(bytes, generated.size() * sizeof(int)))
                      << '\n';
          }
        }
        print_result(MakeTestName("tg", generation_length, depth),
                     ComputeStats(runs));
        PrintBenchRuns(std::cout, options.json,
                       MakeTestName("tg", generation_length, depth), runs);
      }

      if (snapshot && !prepared_session->RestoreSnapshot(*snapshot, &error)) {
        std::cerr << "Error restoring final DeepSeek depth: " << error << '\n';
        return 1;
      }
    }
  }
  std::cout << '\n';
  return 0;
}

int RunServed(const BenchOptions& options, const core::GgufReader& reader,
              const BenchModelLoader& load,
              std::chrono::steady_clock::time_point model_load_start) {
  if (const auto refusal = ServedBenchRefusal(options); !refusal.empty()) {
    std::cerr << "Error: " << refusal << '\n';
    return 1;
  }
  const auto workload = QwenBenchRequiredContext(options);
  if (!workload.has_value() ||
      *workload > std::numeric_limits<std::uint32_t>::max() - 16) {
    std::cerr << "Error: requested benchmark context is too large.\n";
    return 1;
  }
  if (!load) {
    std::cerr << "Error: this program has no loader for the model family\n";
    return 1;
  }
  // Each request also takes the first token of its reply.
  const auto context = static_cast<std::uint32_t>(*workload + 16);
  try {
    std::string error;
    const auto backend = load(options, context, &error);
    if (backend == nullptr) {
      std::cerr << "Error loading model '" << options.model_path
                << "': " << error << '\n';
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    PrintModelLoadTime(model_load_start);
    const std::string name(
        reader.GetMetadataString("general.name").value_or("model"));
    return RunServedBenchmark(options, DescribeBenchModel(reader, name),
                              *backend, std::cout, std::cerr);
  } catch (const std::exception& exception) {
    std::cerr << "Error: " << exception.what() << '\n';
    return 1;
  }
}

bool IsQwen38FlashNext(const core::GgufReader& reader) {
  return superroc::core::IsModelFamily(
      reader.GetMetadataString("general.architecture").value_or(""),
      superroc::core::ModelFamilyId::kQwen4Exp);
}

int RunQwen38FlashNextBenchmark(
    const BenchOptions& options,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start) {
  namespace qfn = models::qwen38_flash_next;
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cerr << "Error: no HIP GPU is available for Qwen3.8-Flash-Next\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  const auto max_or_zero = [](const std::vector<std::size_t>& values) {
    return values.empty() ? std::size_t{0}
                          : *std::max_element(values.begin(), values.end());
  };
  const std::size_t max_depth = max_or_zero(options.n_depths);
  const std::size_t max_prompt = max_or_zero(options.n_prompts);
  const std::size_t max_generation = max_or_zero(options.n_gens);
  if (std::max({max_depth, max_prompt, max_generation,
                options.validate_prefill_tokens}) >
      std::numeric_limits<std::uint32_t>::max()) {
    std::cerr << "Error: benchmark workload exceeds the context range\n";
    return 1;
  }
  const std::size_t required_context =
      std::max({std::size_t{4096}, max_depth + max_prompt + 1,
                std::max<std::size_t>(max_depth, 16) + max_generation + 1,
                options.validate_prefill_tokens + 1});
  const bool mtp = options.speculative_backend == "mtp";
  if (!options.speculative_backend.empty() && !mtp) {
    std::cerr << "Error: Qwen3.8-Flash-Next supports only --speculative mtp "
                 "or off\n";
    return 1;
  }
  if (mtp && options.mtp_model_path.empty()) {
    std::cerr << "Error: --speculative mtp requires --mtp-model\n";
    return 1;
  }
  if (options.concurrency != std::vector<std::size_t>{1}) {
    std::cerr << "Error: Flash-Next bench supports C1; use the serving "
                 "benchmark for concurrent requests\n";
    return 1;
  }
  if (mtp && options.min_draft_tokens != 1) {
    std::cerr << "Error: Flash-Next MTP requires --min-draft-tokens 1\n";
    return 1;
  }
  if (required_context > std::numeric_limits<std::uint32_t>::max()) {
    std::cerr << "Error: Flash-Next context is out of range\n";
    return 1;
  }

  std::string error;
  auto model = qfn::Model::Load(
      options.model_path,
      qfn::ModelOptions{
          .max_context = static_cast<std::uint32_t>(required_context),
          .mtp_model_path = mtp ? options.mtp_model_path : "",
          .max_draft_tokens = std::max<std::uint32_t>(1, options.draft_tokens),
      },
      &error);
  if (model == nullptr) {
    std::cerr << "Error creating Qwen3.8-Flash-Next model: " << error << '\n';
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  PrintModelLoadTime(model_load_start);

  // Repeat a fixed token pattern for reproducible timing. It uses far fewer
  // distinct PLE rows than varied requests.
  std::vector<std::int32_t> tokens;
  {
    const auto pattern = model->Tokenize(
        "The quick brown fox jumps over the lazy dog. "
        "Strix Halo executes this deterministic benchmark sequence. ");
    if (pattern.empty()) {
      std::cerr << "Error: benchmark token pattern is empty\n";
      return 1;
    }
    tokens.resize(required_context);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      tokens[i] = pattern[i % pattern.size()];
    }
  }

  if (options.validate_prefill_tokens != 0) {
    // Batched prefill against one-token-at-a-time evaluation of the same
    // prefix; both run on the GPU, so this checks the batched kernels.
    auto sequential = model->CreateSession(
        options.speculative_backend.empty()
            ? superroc::core::SessionMode::kAutoregressive
            : superroc::core::SessionMode::kSpeculative,
        static_cast<std::uint32_t>(required_context), &error);
    auto batched = model->CreateSession(
        options.speculative_backend.empty()
            ? superroc::core::SessionMode::kAutoregressive
            : superroc::core::SessionMode::kSpeculative,
        static_cast<std::uint32_t>(required_context), &error);
    const auto prefix =
        std::span(tokens).first(options.validate_prefill_tokens);
    if (!sequential || !batched || !sequential->Sync(prefix.first(1), &error) ||
        !batched->Sync(prefix, &error)) {
      std::cerr << "Qwen3.8-Flash-Next prefill validation failed: " << error
                << '\n';
      return 1;
    }
    for (const std::int32_t token : prefix.subspan(1)) {
      if (!sequential->Evaluate(token, &error)) {
        std::cerr << "Qwen3.8-Flash-Next sequential reference failed: " << error
                  << '\n';
        return 1;
      }
    }
    const auto reference = sequential->Logits();
    const auto candidate = batched->Logits();
    const auto comparison = testing::CompareLogits(reference, candidate);
    const std::size_t rank =
        1 + std::count_if(candidate.begin(), candidate.end(), [&](float value) {
          return value > candidate[comparison.reference_argmax];
        });
    std::cout << "[Prefill Validation] tokens=" << prefix.size()
              << " finite=" << comparison.finite
              << " scalar_winner_rank=" << rank
              << " rmse=" << comparison.root_mean_square_error
              << " cosine=" << comparison.cosine_similarity
              << " max_error=" << comparison.max_abs_diff << '\n';
    if (!comparison.finite || rank > 3 ||
        comparison.root_mean_square_error > 1.12F ||
        comparison.cosine_similarity < 0.979F ||
        comparison.max_abs_diff > 5.0F) {
      return 1;
    }
  }

  const double size_gib =
      static_cast<double>(reader->GetSize()) / (1024.0 * 1024.0 * 1024.0);
  const auto model_name = model->ModelName();
  std::cout << "| " << std::left << std::setw(32) << "model"
            << " | " << std::right << std::setw(10) << "size"
            << " | " << std::left << std::setw(10) << "backend"
            << " | " << std::right << std::setw(18) << "test"
            << " | " << std::right << std::setw(21) << "t/s"
            << " |\n"
            << "| " << std::string(32, '-') << " | " << std::string(10, '-')
            << " | " << std::string(10, '-') << " | " << std::string(18, '-')
            << " | " << std::string(21, '-') << " |\n";
  std::ostringstream size_text;
  size_text << std::fixed << std::setprecision(2) << size_gib << " GiB";
  const auto print_result = [&](std::string_view test_name,
                                const BenchStats& stats) {
    std::ostringstream throughput;
    throughput << std::fixed << std::setprecision(2) << stats.mean << " ± "
               << stats.stddev;
    std::cout << "| " << std::left << std::setw(32) << model_name << " | "
              << std::right << std::setw(10) << size_text.str() << " | "
              << std::left << std::setw(10) << "ROCm (HIP)"
              << " | " << std::right << std::setw(18) << test_name << " | "
              << std::right << std::setw(21) << throughput.str() << " |\n"
              << std::flush;
  };

  for (const std::size_t depth : options.n_depths) {
    for (const std::size_t prompt_length : options.n_prompts) {
      if (depth + prompt_length >= required_context) {
        std::cerr << "Error: prompt benchmark exceeds context\n";
        return 1;
      }
      std::vector<double> runs;
      // A full aligned prefix already warms the same chunk shapes and GEMM
      // plans. Other shapes still need an untimed pass before measurement.
      const auto chunk = model->PrefillCapacity();
      const bool warm_prefix = chunk > 0 && depth >= chunk &&
                               depth % chunk == 0 && prompt_length > 0 &&
                               prompt_length % chunk == 0;
      for (std::size_t repetition = warm_prefix ? 1 : 0;
           repetition <= options.repetitions; ++repetition) {
        auto session = model->CreateSession(
            options.speculative_backend.empty()
                ? superroc::core::SessionMode::kAutoregressive
                : superroc::core::SessionMode::kSpeculative,
            static_cast<std::uint32_t>(required_context), &error);
        if (!session ||
            (depth > 0 &&
             !session->Sync(std::span(tokens).first(depth), &error))) {
          std::cerr << "Error preparing depth: " << error << '\n';
          return 1;
        }
        const auto start = std::chrono::steady_clock::now();
        if (!session->Sync(std::span(tokens).first(depth + prompt_length),
                           &error)) {
          std::cerr << "Error running prefill: " << error << '\n';
          return 1;
        }
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        if (repetition > 0) {
          runs.push_back(static_cast<double>(prompt_length) / seconds);
        }
      }
      print_result(MakeTestName("pp", prompt_length, depth),
                   ComputeStats(runs));
      PrintBenchRuns(std::cout, options.json,
                     MakeTestName("pp", prompt_length, depth), runs);
    }

    for (const std::size_t generation_length : options.n_gens) {
      const std::size_t prefix_length = depth > 0 ? depth : 16;
      if (prefix_length + generation_length >= required_context) {
        std::cerr << "Error: generation benchmark exceeds context\n";
        return 1;
      }
      std::vector<double> runs;
      for (std::size_t repetition = 0; repetition < options.repetitions;
           ++repetition) {
        auto session = model->CreateSession(
            options.speculative_backend.empty()
                ? superroc::core::SessionMode::kAutoregressive
                : superroc::core::SessionMode::kSpeculative,
            static_cast<std::uint32_t>(required_context), &error);
        if (!session ||
            !session->Sync(std::span(tokens).first(prefix_length), &error)) {
          std::cerr << "Error preparing generation: " << error << '\n';
          return 1;
        }
        std::vector<std::int32_t> generated;
        const std::vector<sampling::TokenId> history(
            tokens.begin(), tokens.begin() + prefix_length);
        sampling::SamplerState sampler(options.sampling, history);
        const auto start = std::chrono::steady_clock::now();
        while (generated.size() < generation_length) {
          qfn::Session::DecodeResult decoded;
          if (!session->DecodeStep(generation_length - generated.size(),
                                   sampler, &decoded, &error, false) ||
              decoded.tokens.empty()) {
            std::cerr << "Error running Flash-Next decode: " << error << '\n';
            return 1;
          }
          generated.insert(generated.end(), decoded.tokens.begin(),
                           decoded.tokens.end());
        }
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        runs.push_back(static_cast<double>(generation_length) / seconds);
        if (options.verbose) {
          const auto stats = session->Statistics();
          std::cerr << "Qwen3.8-Flash-Next tg depth=" << depth
                    << " cycles=" << stats.cycles
                    << " drafted=" << stats.drafted
                    << " accepted=" << stats.accepted
                    << " lookup_proposed=" << stats.lookup
                    << " lookup_accepted=" << stats.lookup_accepted
                    << " output_sha256="
                    << crypto::Sha256Hex(
                           std::span(reinterpret_cast<const std::uint8_t*>(
                                         generated.data()),
                                     generated.size() * sizeof(std::int32_t)))
                    << " text="
                    << model->Decode(std::span(generated).first(
                           std::min<std::size_t>(generated.size(), 48)))
                    << '\n';
        }
      }
      print_result(MakeTestName("tg", generation_length, depth),
                   ComputeStats(runs));
      PrintBenchRuns(std::cout, options.json,
                     MakeTestName("tg", generation_length, depth), runs);
    }
  }
  std::cout << '\n';
  return 0;
}

#endif

}  // namespace

void PrintBenchHelp(std::string_view program_name) {
  BenchOptions opt;
  bool explicit_p = false;
  bool explicit_n = false;
  bool speculative_explicit = false;
  ArgParser parser(
      std::string(program_name) + " bench",
      "Benchmark prompt processing (pp) and token generation (tg) throughput.");
  RegisterBenchOptions(parser, opt, explicit_p, explicit_n,
                       speculative_explicit);
  parser.PrintHelp();
}

std::optional<BenchOptions> ParseBenchOptions(std::span<const char* const> args,
                                              std::string* error_msg) {
  BenchOptions opt;
  bool explicit_p = false;
  bool explicit_n = false;

  superroc::cli::ArgParser parser(
      "superroc bench",
      "Benchmark prompt processing (pp) and token generation (tg) "
      "throughput.");
  bool speculative_explicit = false;
  RegisterBenchOptions(parser, opt, explicit_p, explicit_n,
                       speculative_explicit);

  if (!parser.Parse(args, error_msg)) {
    return std::nullopt;
  }
  if (parser.IsHelpRequested()) {
    return std::nullopt;
  }

  if (explicit_p && !explicit_n) {
    opt.n_gens.clear();
  } else if (!explicit_p && explicit_n) {
    opt.n_prompts.clear();
  }

  if (opt.repetitions == 0 || (opt.n_prompts.empty() && opt.n_gens.empty() &&
                               opt.validate_prefill_tokens == 0)) {
    if (error_msg)
      *error_msg =
          "Benchmark needs positive repetitions and at least one workload";
    return std::nullopt;
  }

  if (!speculative_explicit && !opt.dspark_model_path.empty()) {
    opt.speculative_backend = "dspark";
  }

  if (opt.draft_tokens == 0 || opt.min_draft_tokens == 0 ||
      opt.min_draft_tokens > opt.draft_tokens) {
    if (error_msg != nullptr) {
      *error_msg = "min-draft-tokens cannot exceed draft-tokens";
    }
    return std::nullopt;
  }
  try {
    opt.sampling.Validate();
    if (opt.sampling.seed < 0) {
      throw std::invalid_argument("benchmark seed must be non-negative");
    }
  } catch (const std::invalid_argument& error) {
    if (error_msg)
      *error_msg = error.what();
    return std::nullopt;
  }
  if (!opt.draft_policy.empty() &&
      ((opt.draft_policy != "fixed" && opt.draft_policy != "adaptive") ||
       (opt.speculative_backend != "dflash2" &&
        opt.speculative_backend != "dflash2+mtp"))) {
    if (error_msg != nullptr)
      *error_msg = "--draft-policy requires DFlash2 and fixed or adaptive";
    return std::nullopt;
  }
  if (opt.min_draft_tokens != 1 && (opt.speculative_backend == "dflash2" ||
                                    opt.speculative_backend == "dflash2+mtp")) {
    if (error_msg != nullptr)
      *error_msg =
          "DFlash2 requires --min-draft-tokens 1; bound blocks with "
          "--draft-tokens";
    return std::nullopt;
  }

  return opt;
}

std::optional<std::size_t> QwenBenchRequiredContext(const BenchOptions& opt) {
  const auto max_or_zero = [](const std::vector<std::size_t>& values) {
    return values.empty() ? std::size_t{0}
                          : *std::max_element(values.begin(), values.end());
  };
  const std::size_t max_depth = max_or_zero(opt.n_depths);
  const std::size_t max_prompt = max_or_zero(opt.n_prompts);
  const std::size_t max_gen = max_or_zero(opt.n_gens);
  // A depth-0 generation run first primes 16 prompt tokens, so its decode
  // positions run from 16 (or the depth) up to that start plus the length.
  const std::size_t gen_start = std::max<std::size_t>(max_depth, 16);
  // A speculative step verifies up to draft_tokens + 1 rows past the cursor.
  const std::size_t spec_pad =
      opt.speculative_backend.empty()
          ? std::size_t{0}
          : static_cast<std::size_t>(opt.draft_tokens) + 1;
  constexpr std::size_t kLimit = std::numeric_limits<std::uint32_t>::max();
  if (max_depth > kLimit || max_prompt > kLimit - max_depth ||
      max_gen > kLimit - gen_start || spec_pad > kLimit - gen_start - max_gen ||
      opt.validate_prefill_tokens > kLimit) {
    return std::nullopt;
  }
  return std::max({std::size_t{4096}, max_depth + max_prompt,
                   gen_start + max_gen + spec_pad,
                   opt.validate_prefill_tokens});
}

int RunBench(std::span<const char* const> args,
             const BenchModelLoader& load_served) {
  std::string parse_err;
  const auto opt_res = ParseBenchOptions(args, &parse_err);
  if (!opt_res.has_value()) {
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintBenchHelp("superroc");
      return 2;
    }
    PrintBenchHelp("superroc");
    return 0;
  }

  const auto& opt = *opt_res;
  // A drafter file the mode never reads is otherwise silent: one line says
  // which --speculative would read it. The parser clears an explicit "off",
  // so recover it from the raw args to keep "off" silent.
  {
    std::string note_mode = opt.speculative_backend;
    if (note_mode.empty() && DraftingSwitchedOff(args)) {
      note_mode = "off";
    }
    if (const std::string unused =
            UnusedDrafterNote(note_mode, opt.dflash_model_path,
                              opt.dspark_model_path, opt.mtp_model_path);
        !unused.empty()) {
      std::cerr << unused << "\n";
    }
  }
  if (opt.model_path.empty()) {
    std::cerr << "Error: --model <PATH> is required\n";
    return 2;
  }

  const auto model_load_start = std::chrono::steady_clock::now();
  std::string err;
  auto reader_owner =
      superroc::core::GgufReader::OpenFile(opt.model_path, &err);
  if (!reader_owner) {
    std::cerr << "Error loading GGUF model '" << opt.model_path << "': " << err
              << "\n";
    PrintModelLoadTime(model_load_start, false);
    return 1;
  }
  const std::shared_ptr<const superroc::core::GgufReader> reader(
      std::move(reader_owner));

  const auto power_profile = diagnostics::LinuxSysfs().QueryPowerProfile();
  std::cout << "[Power Profile]: " << power_profile << '\n';
  if (const auto advice = diagnostics::PowerProfileAdvice(power_profile);
      !advice.empty()) {
    std::cout << advice << '\n';
  }

#if defined(ENGINE_ENABLE_HIP)
  const std::string architecture(
      reader->GetMetadataString("general.architecture").value_or(""));
  if (BenchRunsServed(architecture, opt.speculative_backend)) {
    return RunServed(opt, *reader, load_served, model_load_start);
  }
  if (IsDeepSeekV4Flash(*reader)) {
    return RunDeepSeekBenchmark(opt, reader, model_load_start);
  }
  if (IsQwen38FlashNext(*reader)) {
    return RunQwen38FlashNextBenchmark(opt, reader, model_load_start);
  }

  // The qwen prefill path throws (the baseline LDS guard's
  // length_error for a long span, backend init failures). Catch it like the
  // prompt CLI's Flash-Next path does: print the message, exit non-zero.
  try {
    if (opt.concurrency != std::vector<std::size_t>{1}) {
      std::cerr << "Error: concurrent model benchmarks currently support DS4 "
                   "only; use the serving benchmark for Qwen\n";
      return 1;
    }
    if (!opt.sampling.can_use_unmodified_argmax()) {
      std::cerr
          << "Error: sampled model benchmarks support DS4 and Flash-Next; "
             "use the serving benchmark for Qwen\n";
      return 1;
    }

    if (opt.speculative_backend == "dspark") {
      std::cerr << "Error: DSpark requires a DeepSeek or an Inkling 2 model\n";
      return 2;
    }

    // Argument errors are reported before the weights load. Serve's
    // embedded-MTP detection, decided from the file's metadata so an empty
    // --mtp-model can be resolved the way serve resolves it.
    const bool mtp_mode = opt.speculative_backend == "mtp" ||
                          opt.speculative_backend == "dflash2+mtp";
    std::string config_error;
    const auto model_config = reader->ExtractModelConfig(&config_error);
    if (!model_config.has_value()) {
      std::cerr << "Error reading model config: " << config_error << "\n";
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    // KAT-MTP: a KAT qwen35moe carries its nextn block in the model file, so
    // an empty --mtp-model selects the embedded path instead of being
    // refused. The weights loader refuses the file when the block it
    // announces cannot be bound, so the metadata check matches the load.
    const bool embedded_mtp =
        model_config->is_moe && model_config->mtp_num_layers > 0;
    // A dense file that carries its own MTP block is its own MTP file.
    bool own_file_mtp = false;
    if (mtp_mode && !embedded_mtp && !model_config->is_moe) {
      std::string block_error;
      own_file_mtp = speculative::QwenMtpWeights::LoadFromGguf(
                         *reader, &block_error, false)
                         .has_value();
    }
    if (mtp_mode && opt.mtp_model_path.empty() && !embedded_mtp &&
        !own_file_mtp) {
      std::cerr << "Error: MTP requires --mtp-model\n";
      return 2;
    }
    if (opt.speculative_backend == "dflash2" && opt.dflash_model_path.empty()) {
      std::cerr << "Error: DFlash2 requires --dflash-model\n";
      return 2;
    }

    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
      std::cerr << "Error: No HIP GPU devices available for benchmarking.\n";
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const double total_vram_mib =
        static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);

    std::cout << "HIP: found " << device_count << " ROCm devices (Total VRAM: "
              << static_cast<std::size_t>(total_vram_mib) << " MiB):\n"
              << "  Device 0: " << prop.name << ", " << prop.gcnArchName
              << ", Wave Size: " << prop.warpSize
              << ", VRAM: " << static_cast<std::size_t>(total_vram_mib)
              << " MiB\n";

    const auto required_context_res = QwenBenchRequiredContext(opt);
    if (!required_context_res.has_value()) {
      std::cerr << "Error: requested benchmark context is too large.\n";
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    const std::size_t required_context = *required_context_res;

    // The KV policy serve picks for this model's family (Flint, Glimmer and
    // llama need the fp32 KV cache; LFM2 its own KV), then the executor's
    // central adjustments, so the benchmark runs the served path.
    auto gpu_model = hip::QwenGpuModel::CreateFromGguf(reader, &err);
    if (gpu_model == nullptr) {
      std::cerr << "Error creating Qwen GPU executor: " << err << "\n";
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    auto policy = hip::QwenExecutionPolicy::Production();
    hip::ApplyFamilyExecutionPolicy(gpu_model->GetConfig(), policy);
    auto gpu_exec = hip::QwenGpuExecutor::Create(
        gpu_model, &err, static_cast<std::uint32_t>(required_context), policy);
    if (!gpu_exec) {
      std::cerr << "Error creating Qwen GPU executor: " << err << "\n";
      PrintModelLoadTime(model_load_start, false);
      return 1;
    }
    PrintModelLoadTime(model_load_start);
    const hip::QwenExecutionPolicy& used = gpu_exec->GetExecutionPolicy();
    std::cout << "[Policy] kv="
              << hip::QwenKvCacheStorageName(used.kv_cache_storage)
              << " fuse_qk_norm_rope_kv=" << used.fuse_qk_norm_rope_kv
              << " glimmer_fp16_kv=" << used.glimmer_fp16_kv << "\n";

    const auto& config = gpu_exec->GetConfig();
    std::shared_ptr<const hip::QwenMtpGpuModel> mtp_gpu_model;
    if (opt.speculative_backend == "mtp" ||
        opt.speculative_backend == "dflash2+mtp") {
      std::string mtp_error;
      auto target_model = gpu_exec->GetSharedModel();
      if (opt.mtp_model_path.empty()) {
        // Serve's detection: an empty --mtp-model selects the target's own
        // MTP block — embedded for a KAT MoE file, the file's own block for
        // a dense file. Only a sidecar path opens a second GGUF.
        mtp_gpu_model = embedded_mtp ? hip::QwenMtpGpuModel::CreateFromEmbedded(
                                           target_model, &mtp_error)
                                     : hip::QwenMtpGpuModel::Create(
                                           reader, target_model, &mtp_error);
      } else {
        auto mtp_reader_owner = core::GgufReader::OpenFile(
            opt.mtp_model_path, &mtp_error,
            core::GgufReader::SidecarRole(opt.mtp_model_path, opt.model_path));
        if (mtp_reader_owner == nullptr) {
          std::cerr << "Error loading MTP GGUF model: " << mtp_error << '\n';
          return 1;
        }
        std::shared_ptr<const core::GgufReader> mtp_reader(
            std::move(mtp_reader_owner));
        // A MoE target binds the sidecar's own nextn block; a dense target
        // keeps the standalone-sidecar pack.
        mtp_gpu_model =
            target_model->GetConfig().is_moe
                ? hip::QwenMtpGpuModel::CreateFromMoeSidecar(
                      std::move(mtp_reader), target_model, &mtp_error)
                : hip::QwenMtpGpuModel::Create(std::move(mtp_reader),
                                               target_model, &mtp_error);
      }
      if (mtp_gpu_model == nullptr) {
        std::cerr << "Error creating GPU MTP model: " << mtp_error << '\n';
        return 1;
      }
      if (opt.verbose) {
        std::cerr << "Packed GPU MTP view: "
                  << mtp_gpu_model->GetPackedWeightBytes() << " bytes in "
                  << mtp_gpu_model->GetPackTimeSeconds() << " s\n";
      }
    }
    // A DFlash2 pp row includes the same feature capture and draft injection as
    // prompt/serving. Keep one backend alive across warmup, depth restores and
    // TG.
    std::unique_ptr<speculative::SpeculativeVerifier> dflash_verifier;
    if (opt.speculative_backend == "dflash2" ||
        opt.speculative_backend == "dflash2+mtp") {
      hip::QwenDFlashGpuDraftConfig draft_config{
          .max_context = static_cast<std::uint32_t>(required_context),
          .max_draft_tokens = opt.draft_tokens,
          .policy = speculative::ParseDFlashDraftPolicy(opt.draft_policy),
      };
      auto draft = hip::QwenDFlashGpuDraftBackend::CreateFromGguf(
          opt.dflash_model_path, gpu_exec->GetSharedModel(), draft_config,
          &err);
      if (!draft) {
        throw std::runtime_error("DFlash2 initialization failed: " + err);
      }
      std::unique_ptr<speculative::IDraftBackend> draft_backend =
          std::move(draft);
      if (opt.speculative_backend == "dflash2+mtp") {
        hip::QwenMtpGpuDraftConfig mtp_cfg{
            .max_context = static_cast<std::uint32_t>(required_context),
            .max_draft_tokens = opt.draft_tokens,
            .vision_input = &gpu_exec->VisionInput(),
        };
        auto mtp_draft =
            hip::QwenMtpGpuDraftBackend::Create(mtp_gpu_model, mtp_cfg, &err);
        if (mtp_draft == nullptr) {
          throw std::runtime_error("MTP initialization failed: " + err);
        }
        if (superroc_fp4_slot_stream_alias(mtp_draft->DraftStream(),
                                           gpu_exec->ArenaStream()) < 0) {
          throw std::runtime_error("MTP draft stream alias failed: " + err);
        }
        auto pair = std::make_unique<speculative::AlternatingDraftBackend>(
            std::move(draft_backend), std::move(mtp_draft),
            config.num_layers > 0 ? config.num_layers - 1 : 0,
            config.hidden_size);
        if (pair->TargetHiddenLayerIds().size() > 6) {
          throw std::invalid_argument(
              "dflash2+mtp needs more target hidden-layer taps than the "
              "capture supports");
        }
        draft_backend = std::move(pair);
      }
      speculative::SpeculativeOptions options;
      options.max_draft_tokens = opt.draft_tokens;
      options.min_draft_tokens = opt.min_draft_tokens;
      options.initial_draft_tokens = opt.draft_tokens;
      options.enable_adaptive_draft_length =
          opt.speculative_backend != "dflash2";
      options.use_batched_verification = true;
      dflash_verifier = std::make_unique<speculative::SpeculativeVerifier>(
          *gpu_exec, std::move(draft_backend), options);
    }
    const auto columns = DescribeBenchModel(*reader, config.model_name);

    if (opt.validate_prefill_tokens > 0 &&
        !ValidatePrefill(*gpu_exec, opt.validate_prefill_tokens)) {
      return 1;
    }

    PrintBenchHeader(std::cout);

    // Warmup run
    {
      const auto warmup_tokens = MakeBenchmarkTokens(32);
      gpu_exec->Reset();
      (void)gpu_exec->ForwardPromptBatch(warmup_tokens);
      HIP_CHECK(hipDeviceSynchronize());
    }

    const auto print_result = [&](std::string_view test_name,
                                  const BenchStats& stats) {
      PrintBenchRow(std::cout, columns, test_name, stats);
    };

    // Verification owns the executor's SaveState rollback slot. A benchmark
    // prefix must have an independent snapshot across speculative TG repeats.
    std::unique_ptr<hip::QwenGpuSnapshot> prepared_target;
    std::unique_ptr<speculative::SpeculativeVerifierSnapshot> prepared_draft;
    std::size_t prepared_depth = 0;
    bool has_prepared_depth = false;
    tokenization::TokenId prepared_next_token = 0;
    bool has_prepared_next_token = false;
    for (const std::size_t depth : opt.n_depths) {
      if (depth > 0) {
        if (opt.verbose) {
          std::cerr << "Preparing context depth " << depth << "...\n";
        }
        std::size_t preparation_start = 0;
        double restore_ms = 0.0;
        if (has_prepared_depth && depth >= prepared_depth) {
          const auto restore_start = std::chrono::steady_clock::now();
          gpu_exec->RestoreSnapshot(*prepared_target);
          if (dflash_verifier)
            dflash_verifier->RestoreSnapshot(*prepared_draft);
          const auto restore_end = std::chrono::steady_clock::now();
          restore_ms = std::chrono::duration<double, std::milli>(restore_end -
                                                                 restore_start)
                           .count();
          preparation_start = prepared_depth;
        } else {
          gpu_exec->Reset();
        }
        HIP_CHECK(hipDeviceSynchronize());
        const auto depth_tokens =
            MakeBenchmarkTokens(depth - preparation_start, preparation_start);
        const auto preparation_begin = std::chrono::steady_clock::now();
        const bool compute_next_token = !opt.n_gens.empty();
        if (!depth_tokens.empty()) {
          const auto next_token =
              dflash_verifier
                  ? (preparation_start == 0
                         ? dflash_verifier->Prime(depth_tokens,
                                                  compute_next_token)
                         : dflash_verifier->ExtendPrompt(
                               depth_tokens,
                               static_cast<std::uint32_t>(preparation_start),
                               compute_next_token))
                  : gpu_exec->ForwardPromptBatch(
                        depth_tokens,
                        static_cast<std::uint32_t>(preparation_start),
                        compute_next_token);
          if (compute_next_token) {
            prepared_next_token = next_token;
            has_prepared_next_token = true;
          }
        }
        HIP_CHECK(hipDeviceSynchronize());
        const auto preparation_end = std::chrono::steady_clock::now();
        const auto cache_begin = preparation_end;
        prepared_target =
            gpu_exec->SaveSnapshot(static_cast<std::uint32_t>(depth));
        if (dflash_verifier)
          prepared_draft = dflash_verifier->Snapshot();
        const auto cache_end = std::chrono::steady_clock::now();
        if (opt.verbose) {
          const double preparation_seconds =
              std::chrono::duration<double>(preparation_end - preparation_begin)
                  .count();
          const double cache_ms =
              std::chrono::duration<double, std::milli>(cache_end - cache_begin)
                  .count();
          std::cerr << "Prepared " << (depth - preparation_start)
                    << " new tokens in " << std::fixed << std::setprecision(3)
                    << preparation_seconds << " s; cached depth " << depth
                    << " in " << std::setprecision(2) << cache_ms << " ms";
          if (preparation_start > 0) {
            std::cerr << " after restoring depth " << preparation_start
                      << " in " << restore_ms << " ms";
          }
          std::cerr << "\n";
        }
        prepared_depth = depth;
        has_prepared_depth = true;
      }

      const auto restore_depth = [&] {
        if (depth == 0) {
          gpu_exec->Reset();
        } else {
          gpu_exec->RestoreSnapshot(*prepared_target);
          if (dflash_verifier)
            dflash_verifier->RestoreSnapshot(*prepared_draft);
        }
        HIP_CHECK(hipDeviceSynchronize());
      };

      for (const std::size_t p_len : opt.n_prompts) {
        const auto prompt_tokens = MakeBenchmarkTokens(p_len, depth);

        const auto prefill = [&] {
          if (dflash_verifier) {
            if (depth == 0) {
              (void)dflash_verifier->Prime(prompt_tokens);
            } else {
              (void)dflash_verifier->ExtendPrompt(
                  prompt_tokens, static_cast<std::uint32_t>(depth));
            }
          } else {
            (void)gpu_exec->ForwardPromptBatch(
                prompt_tokens, static_cast<std::uint32_t>(depth));
          }
          HIP_CHECK(hipDeviceSynchronize());
        };
        restore_depth();
        prefill();

        std::vector<double> runs;
        runs.reserve(opt.repetitions);
        for (std::size_t r = 0; r < opt.repetitions; ++r) {
          restore_depth();

          const auto t0 = std::chrono::high_resolution_clock::now();
          prefill();
          const auto t1 = std::chrono::high_resolution_clock::now();

          const double elapsed_sec =
              std::chrono::duration<double>(t1 - t0).count();
          if (elapsed_sec > 0.0) {
            runs.push_back(static_cast<double>(p_len) / elapsed_sec);
          }
        }

        print_result(MakeTestName("pp", p_len, depth), ComputeStats(runs));
        PrintBenchRuns(std::cout, opt.json, MakeTestName("pp", p_len, depth),
                       runs);
      }

      for (const std::size_t g_len : opt.n_gens) {
        restore_depth();
        (void)gpu_exec->ForwardToken(
            static_cast<tokenization::TokenId>((depth % 1000) + 100),
            static_cast<std::uint32_t>(depth));
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<double> runs;
        runs.reserve(opt.repetitions);
        std::vector<double> acceptance_runs;
        acceptance_runs.reserve(opt.repetitions);
        for (std::size_t r = 0; r < opt.repetitions; ++r) {
          restore_depth();

          std::unique_ptr<speculative::IDraftBackend> draft_backend;
          if (opt.speculative_backend == "mtp") {
            hip::QwenMtpGpuDraftConfig cfg{
                .max_context = static_cast<std::uint32_t>(required_context),
                .max_draft_tokens = opt.draft_tokens,
            };
            draft_backend =
                hip::QwenMtpGpuDraftBackend::Create(mtp_gpu_model, cfg, &err);
            if (draft_backend == nullptr) {
              throw std::runtime_error("MTP initialization failed: " + err);
            }
            // The drafter's stream uses this session's set.
            if (superroc_fp4_slot_stream_alias(
                    static_cast<hip::QwenMtpGpuDraftBackend*>(
                        draft_backend.get())
                        ->DraftStream(),
                    gpu_exec->ArenaStream()) < 0) {
              throw std::runtime_error("MTP draft stream alias failed: " + err);
            }
          }

          std::unique_ptr<speculative::SpeculativeVerifier> owned_spec_verifier;
          auto* spec_verifier = dflash_verifier.get();
          if (draft_backend) {
            speculative::SpeculativeOptions s_opts;
            s_opts.max_draft_tokens = opt.draft_tokens;
            s_opts.min_draft_tokens = opt.min_draft_tokens;
            s_opts.initial_draft_tokens = opt.draft_tokens;
            s_opts.use_batched_verification = true;
            owned_spec_verifier =
                std::make_unique<speculative::SpeculativeVerifier>(
                    *gpu_exec, std::move(draft_backend), s_opts);
            spec_verifier = owned_spec_verifier.get();
          }

          std::vector<tokenization::TokenId> speculative_sequence;
          tokenization::TokenId speculative_current_token = 0;
          std::uint32_t speculative_current_pos = 0;
          if (spec_verifier) {
            speculative_sequence =
                MakeBenchmarkTokens(depth > 0 ? depth : std::size_t{16});
            speculative_current_token =
                dflash_verifier && depth > 0
                    ? prepared_next_token
                    : spec_verifier->Prime(speculative_sequence);
            speculative_current_pos =
                static_cast<std::uint32_t>(speculative_sequence.size());
            speculative_sequence.push_back(speculative_current_token);
          }
          tokenization::TokenId greedy_current_token = 0;
          std::uint32_t greedy_current_pos = 0;
          if (!spec_verifier) {
            if (depth > 0) {
              if (!has_prepared_next_token) {
                throw std::logic_error(
                    "prepared generation depth has no target token");
              }
              greedy_current_token = prepared_next_token;
              greedy_current_pos = static_cast<std::uint32_t>(depth);
            } else {
              const auto prompt = MakeBenchmarkTokens(16);
              greedy_current_token = gpu_exec->ForwardPromptBatch(prompt);
              greedy_current_pos = static_cast<std::uint32_t>(prompt.size());
            }
          }
          HIP_CHECK(hipDeviceSynchronize());

          std::vector<tokenization::TokenId> generated;
          if (opt.verbose)
            generated.reserve(g_len);
          const auto t0 = std::chrono::high_resolution_clock::now();
          if (spec_verifier) {
            std::size_t emitted = 0;
            while (emitted < g_len) {
              const auto step_res = spec_verifier->VerifyStep(
                  speculative_sequence, speculative_current_pos,
                  speculative_current_token, 999999,
                  static_cast<std::uint32_t>(g_len - emitted));
              for (const auto t : step_res.emitted_tokens) {
                speculative_sequence.push_back(t);
                if (opt.verbose)
                  generated.push_back(t);
                ++speculative_current_pos;
                ++emitted;
                if (emitted >= g_len) {
                  break;
                }
              }
              speculative_current_token = step_res.next_token;
            }
            acceptance_runs.push_back(
                spec_verifier->GetStats().AcceptanceRate());
          } else {
            for (std::size_t step = 0; step < g_len; ++step) {
              greedy_current_token = gpu_exec->ForwardToken(
                  greedy_current_token, greedy_current_pos);
              ++greedy_current_pos;
              if (opt.verbose)
                generated.push_back(greedy_current_token);
            }
          }
          HIP_CHECK(hipDeviceSynchronize());
          const auto t1 = std::chrono::high_resolution_clock::now();
          if (opt.verbose) {
            const auto* bytes =
                reinterpret_cast<const std::uint8_t*>(generated.data());
            std::cerr << "[QwenBenchTrace]: depth=" << depth
                      << " count=" << generated.size() << " sha256="
                      << crypto::Sha256Hex(std::span(
                             bytes,
                             generated.size() * sizeof(tokenization::TokenId)))
                      << '\n';
          }

          const double elapsed_sec =
              std::chrono::duration<double>(t1 - t0).count();
          if (elapsed_sec > 0.0) {
            runs.push_back(static_cast<double>(g_len) / elapsed_sec);
          }
        }

        std::string test_name = MakeTestName("tg", g_len, depth);
        if (!opt.speculative_backend.empty()) {
          test_name += "-" + opt.speculative_backend;
        }
        print_result(test_name, ComputeStats(runs));
        PrintBenchRuns(std::cout, opt.json, test_name, runs);
        if (opt.verbose && !acceptance_runs.empty()) {
          const auto acceptance = ComputeStats(acceptance_runs);
          std::cerr << test_name << " acceptance=" << std::fixed
                    << std::setprecision(3) << acceptance.mean << " +/- "
                    << acceptance.stddev << '\n';
        }
      }
    }

    std::cout << "\n";
    return 0;
  } catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    return 1;
  }
#else
  std::cerr << "Error: SuperROC GPU benchmark requires ENGINE_ENABLE_HIP=ON\n";
  PrintModelLoadTime(model_load_start, false);
  return 1;
#endif
}

}  // namespace superroc::cli
