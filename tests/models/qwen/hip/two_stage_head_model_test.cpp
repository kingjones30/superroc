// The two-stage output head in the Qwen runtime: with a slack announced, every
// token, every sampled draw and every whole row read afterwards must be what
// the whole head gives. Runs on any model file of this runtime.
// usage: qwen_two_stage_head_model_test [gguf]  (or QWEN_TWO_STAGE_GGUF)
// Exit 0 pass, 1 fail, 77 skipped (no file named, or the output type
// is not one the split head supports).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

using superroc::sampling::SamplerState;
using superroc::sampling::SamplingConfig;
using Token = superroc::tokenization::TokenId;
using Executor = superroc::hip::QwenGpuExecutor;
using Rows = std::vector<std::vector<float>>;

/// A floor below every token: no pass can decide, the whole head must answer.
constexpr float kHopeless = 1000.0F;

constexpr std::uint32_t kPrompt = 24;
constexpr std::size_t kSteps = 24;

void Expect(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

bool Same(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

std::vector<float> Copy(std::span<const float> row) {
  return {row.begin(), row.end()};
}

std::vector<SamplingConfig> Samplers() {
  std::vector<SamplingConfig> configs(4);
  configs[0].temperature = 0.6F;
  configs[0].top_k = 20;
  configs[0].top_p = 0.95F;
  configs[1].temperature = 0.8F;
  configs[1].top_k = 0;
  configs[1].top_p = 1.0F;
  configs[1].min_p = 0.05F;
  configs[2] = configs[0];
  configs[2].presence_penalty = 0.5F;
  // Every token of the vocabulary may be drawn: always the whole row.
  configs[3].temperature = 1.0F;
  configs[3].top_k = 0;
  configs[3].top_p = 1.0F;
  for (std::size_t i = 0; i < configs.size(); ++i)
    configs[i].seed = 17 + i;
  return configs;
}

constexpr std::uint64_t kSeeds = 24;

SamplingConfig Seeded(SamplingConfig config, std::uint64_t seed) {
  config.seed = 1000 + seed;
  return config;
}

/// A sampler that has seen `token`: without a past no penalty does anything.
SamplerState After(const SamplingConfig& config, Token token) {
  SamplerState state(config);
  if (config.presence_penalty != 0.0F)
    state.Accept(token);
  return state;
}

struct Counts {
  int rows{0};     ///< rows whose top alone was computed
  int decided{0};  ///< draws that needed no more than that
  int draws{0};
};

/// Plain steps, one session. Returns the tokens of the reply: in the passes
/// below they are rows as a drafter proposes them, and the model is as sure of
/// the next one as it is in use. Behind random rows nearly all of the
/// vocabulary is in reach and no pass is ever decided.
std::vector<Token> Steps(Executor& executor, std::span<const Token> prompt,
                         Counts* counts) {
  std::vector<Token> tokens{prompt.back()};
  Rows whole;
  const auto start = [&] {
    executor.SetHeadSlack(std::nullopt);
    executor.Reset();
    return executor.ForwardPromptBatch(prompt.first(kPrompt));
  };
  Token next = start();
  std::vector<Token> greedy;
  for (std::size_t i = 0; i < kSteps; ++i) {
    greedy.push_back(next);
    next = executor.ForwardToken(next, kPrompt + static_cast<std::uint32_t>(i));
    whole.push_back(Copy(executor.CopyLastLogits()));
    Expect(executor.LastHeadInput().empty(), "a whole step keeps its row");
  }
  for (const float slack : {0.0F, 8.0F, kHopeless}) {
    next = start();
    for (std::size_t i = 0; i < kSteps; ++i) {
      Expect(next == greedy[i], "step " + std::to_string(i) + ": token");
      executor.SetHeadSlack(slack);
      next =
          executor.ForwardToken(next, kPrompt + static_cast<std::uint32_t>(i));
      const auto input = Copy(executor.LastHeadInput());
      counts->rows += input.empty() ? 0 : 1;
      Expect(slack < kHopeless || input.empty(),
             "step " + std::to_string(i) + ": undecided and not reported");
      // Read the row on one of the two ways, and the other in turn.
      if (!input.empty() && i % 2 == 0) {
        Expect(Same(executor.LogitsFromHeadInput(input), whole[i]),
               "step " + std::to_string(i) + ": row from its head input");
      }
      Expect(Same(executor.CopyLastLogits(), whole[i]),
             "step " + std::to_string(i) + ": whole row");
      Expect(executor.LastHeadInput().empty(), "a completed row is whole");
    }
  }
  return greedy;
}

/// A saved row of a prompt pass that follows a step whose row was never read
/// whole: the logits are those of the saved row, not of that step.
/// Returns whether the step before did leave a row of its top alone.
bool StandAfterStep(Executor& executor, std::span<const Token> prompt) {
  constexpr std::uint32_t kRows = 16;
  constexpr std::uint32_t kStand = kPrompt + 1 + kRows / 2;
  const auto run = [&](std::optional<float> slack, bool* kept) {
    executor.SetHeadSlack(std::nullopt);
    executor.Reset();
    const Token next = executor.ForwardPromptBatch(prompt.first(kPrompt));
    executor.SetHeadSlack(slack);
    (void)executor.ForwardToken(next, kPrompt);
    *kept = !executor.LastHeadInput().empty();
    executor.SetHeadSlack(std::nullopt);
    const std::vector<std::uint32_t> at{kStand};
    Expect(executor.ArmPromptRows(at), "no memory for a prompt row");
    (void)executor.ForwardPromptBatch(prompt.first(kRows), kPrompt + 1, false);
    executor.StandAtPromptRow(kPrompt + 1, kStand);
    auto logits = Copy(executor.CopyLastLogits());
    executor.LeavePromptRows(kRows);
    return logits;
  };
  bool kept = false;
  const auto whole = run(std::nullopt, &kept);
  // A low floor: the step before has to leave a decided row behind.
  const auto top = run(0.5F, &kept);
  Expect(Same(whole, top), "a prompt row behind a step: logits of the step");
  return kept;
}

/// Verification passes of `width` rows from one state.
void Passes(Executor& executor, std::span<const Token> prompt,
            std::span<const Token> rows, Counts* counts) {
  const auto width = rows.size();
  const auto label = "width " + std::to_string(width) + " row ";
  const auto pass = [&](std::optional<float> slack) {
    executor.SetHeadSlack(std::nullopt);
    executor.Reset();
    (void)executor.ForwardPromptBatch(prompt.first(kPrompt));
    executor.SaveState(kPrompt);
    executor.SetHeadSlack(slack);
    auto predictions = executor.ForwardVerificationChunk(rows, kPrompt, false);
    executor.SetHeadSlack(std::nullopt);
    return predictions;
  };
  const auto expected = pass(std::nullopt);
  Rows whole;
  for (std::size_t row = 0; row < width; ++row)
    whole.push_back(Copy(executor.CopyVerificationLogits(row)));
  Expect(pass(kHopeless) == expected,
         "width " + std::to_string(width) + ": undecided predictions");
  for (std::size_t row = 0; row < width; ++row) {
    Expect(executor.VerificationHeadInput(row).empty(),
           label + std::to_string(row) + ": undecided and not reported");
    Expect(Same(executor.CopyVerificationLogits(row), whole[row]),
           label + std::to_string(row) + ": undecided row");
  }
  // A draft row for the accept test: the best token and two far ones.
  const auto candidates = [&](std::size_t row) {
    return std::vector<Token>{expected[row], 11, 12};
  };
  const std::vector<float> probabilities{0.5F, 0.3F, 0.2F};
  for (const auto& config : Samplers()) {
    // Draws of the whole rows first, then of the kept ones.
    std::vector<Token> drawn;
    std::vector<Token> draws;
    std::vector<superroc::hip::QwenSampledVerificationResult> verified;
    (void)pass(std::nullopt);
    for (std::size_t row = 0; row < width; ++row) {
      for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        SamplerState a = After(Seeded(config, seed), expected[row]);
        draws.push_back(executor.SampleVerificationLogits(row, a));
        draws.push_back(static_cast<Token>(a.rng_state() & 0xFFFFFFFFU));
      }
      SamplerState a = After(config, expected[row]);
      drawn.push_back(executor.SampleVerificationLogits(row, a));
      SamplerState b = After(config, expected[row]);
      verified.push_back(executor.VerifySampledToken(
          row, expected[row], candidates(row), probabilities, 0.5, b));
      drawn.push_back(static_cast<Token>(b.rng_state() & 0xFFFFFFFFU));
    }
    const auto slack = SamplerState(config).PartialLogitSlack();
    Expect(pass(slack) == expected,
           "width " + std::to_string(width) + ": predictions");
    for (std::size_t row = 0; row < width; ++row) {
      const bool top = !executor.VerificationHeadInput(row).empty();
      counts->rows += top ? 1 : 0;
      for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        SamplerState a = After(Seeded(config, seed), expected[row]);
        const auto at = 2 * (row * kSeeds + seed);
        Expect(executor.SampleVerificationLogits(row, a) == draws[at],
               label + std::to_string(row) + ": draw of another seed");
        Expect(static_cast<Token>(a.rng_state() & 0xFFFFFFFFU) == draws[at + 1],
               label + std::to_string(row) + ": random state behind a draw");
      }
      SamplerState a = After(config, expected[row]);
      const auto token = executor.SampleVerificationLogits(row, a);
      SamplerState b = After(config, expected[row]);
      const auto result = executor.VerifySampledToken(
          row, expected[row], candidates(row), probabilities, 0.5, b);
      Expect(token == drawn[2 * row], label + std::to_string(row) + ": draw");
      Expect(result.token == verified[row].token &&
                 result.accepted == verified[row].accepted,
             label + std::to_string(row) + ": accepted or corrected token");
      Expect(
          static_cast<Token>(b.rng_state() & 0xFFFFFFFFU) == drawn[2 * row + 1],
          label + std::to_string(row) + ": random state");
      counts->draws += top ? 1 : 0;
      counts->decided +=
          top && !executor.VerificationHeadInput(row).empty() ? 1 : 0;
      if (const auto input = Copy(executor.VerificationHeadInput(row));
          !input.empty()) {
        Expect(Same(executor.LogitsFromHeadInput(input), whole[row]),
               label + std::to_string(row) + ": row from its head input");
      }
      Expect(Same(executor.CopyVerificationLogits(row), whole[row]),
             label + std::to_string(row) + ": whole row");
    }
  }
}

/// Two sessions in one pass, one greedy and one that samples.
void TwoSessions(Executor& a, Executor& b, std::span<const Token> prompt,
                 Counts* counts) {
  const std::uint32_t other = kPrompt - 5;
  // One undecided row sends the pass to the whole head: a floor that every
  // model decides most rows with.
  constexpr float kNarrow = 2.0F;
  const auto start = [&] {
    for (auto* executor : {&a, &b}) {
      executor->SetHeadSlack(std::nullopt);
      executor->Reset();
    }
    return std::pair{a.ForwardPromptBatch(prompt.first(kPrompt)),
                     b.ForwardPromptBatch(prompt.first(other))};
  };
  const auto run = [&](std::optional<float> wide) {
    Rows rows;
    std::vector<Token> tokens;
    auto [x, y] = start();
    for (std::uint32_t i = 0; i < 6; ++i) {
      if (wide) {
        a.SetHeadSlack(0.0F);
        b.SetHeadSlack(*wide);
      }
      const std::vector<superroc::hip::QwenGpuBatchItem> items{
          {.executor = &a, .token_id = x, .position = kPrompt + i},
          {.executor = &b, .token_id = y, .position = other + i}};
      const auto next = a.GetConfig().inkling2
                            ? Executor::ForwardInkling2DecodeRowsBatch(items)
                            : Executor::ForwardTokenBatch(items);
      if (wide == kNarrow)
        counts->rows += (a.LastHeadInput().empty() ? 0 : 1) +
                        (b.LastHeadInput().empty() ? 0 : 1);
      x = next.at(0);
      y = next.at(1);
      tokens.insert(tokens.end(), {x, y});
      rows.push_back(Copy(a.CopyLastLogits()));
      rows.push_back(Copy(b.CopyLastLogits()));
    }
    return std::pair{tokens, rows};
  };
  const auto whole = run(std::nullopt);
  const auto top = run(kNarrow);
  const auto undecided = run(kHopeless);
  Expect(whole.first == top.first, "two sessions: tokens");
  Expect(whole.first == undecided.first, "two sessions: undecided tokens");
  for (std::size_t i = 0; i < whole.second.size(); ++i)
    Expect(Same(whole.second[i], top.second[i]) &&
               Same(whole.second[i], undecided.second[i]),
           "two sessions: row " + std::to_string(i));
}

}  // namespace

int main(int argc, const char* const* argv) {
  const char* model = argc > 1 ? argv[1] : std::getenv("QWEN_TWO_STAGE_GGUF");
  if (model == nullptr) {
    std::cout << "SKIP: QWEN_TWO_STAGE_GGUF is unset\n";
    return 77;
  }
  (void)setenv("SUPERROC_QWEN_SPLIT_HEAD", "1", 1);
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(model, &error);
    Expect(owner != nullptr, error);
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    if (shared->GetConfig().flint) {
      // The policy the server runs Flint with.
      policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
      policy.fuse_qk_norm_rope_kv = false;
      policy.glimmer_fp16_kv = true;
    }
    auto executor = Executor::Create(shared, &error, 512, policy);
    Expect(executor != nullptr, error);
    if (!executor->HasTwoStageHead()) {
      // The split head's row code is built for these four formats.
      const auto type = shared->GetWeights().output.type;
      if (type != superroc::core::GgmlType::kQ8_0 &&
          type != superroc::core::GgmlType::kQ6_K &&
          type != superroc::core::GgmlType::kQ5_K &&
          type != superroc::core::GgmlType::kQ4_K) {
        std::cout << "SKIP: this output matrix type is not one the split "
                     "head supports\n";
        return 77;
      }
      // Create already wrote its reason to stderr when it had one.
      std::cerr << "FAIL: the split head was asked for and was not made";
      if (!error.empty())
        std::cerr << ": " << error;
      std::cerr << "\n";
      return 1;
    }
    std::vector<Token> prompt(kPrompt);
    // A run of six tokens, four times: every model is sure how it goes on.
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = static_cast<Token>(1000 + 37 * (i % 6));
    Counts steps;
    const std::vector<Token> rows = Steps(*executor, prompt, &steps);
    std::cout << "steps: " << steps.rows << " of " << 2 * kSteps
              << " rows from the top alone\n";
    Counts passes;
    for (const std::size_t width : {1, 2, 3, 4, 8})
      Passes(*executor, prompt, std::span(rows).first(width), &passes);
    std::cout << "passes: " << passes.rows
              << " rows from the top alone, which decided " << passes.decided
              << " of " << passes.draws << " pairs of draws\n";
    Expect(steps.rows > static_cast<int>(kSteps), "few steps used the top");
    Expect(passes.rows > 0 && passes.decided * 10 >= passes.draws * 9,
           "few draws were decided by the top");
    const auto& config = shared->GetConfig();
    if (!config.llama && !config.lfm2 && !config.flint && !config.inkling2) {
      Expect(StandAfterStep(*executor, prompt),
             "the step before the prompt row used the whole head");
      std::cout << "a prompt row behind a step: its own logits\n";
    }
    if (!config.llama && !config.lfm2 && !config.flint) {
      auto second = Executor::Create(shared, &error, 512);
      Expect(second != nullptr, error);
      Counts both;
      TwoSessions(*executor, *second, prompt, &both);
      std::cout << "two sessions: " << both.rows
                << " of 12 rows from the top alone\n";
      Expect(both.rows > 6, "few batched steps used the top");
    }
    std::cout << "PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
