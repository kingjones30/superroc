// Sampled DFlash2 proposals on an Inkling 2 target: the backend must
// report lossless sampled support, and every sampled row must pass the
// verifier's row checks (normalized candidates, drawn token probable).
// Needs the DFlash2 sidecar and the target model:
//   inkling2_dflash_sampled_test <dflash2.gguf> <target.gguf>
// (or SUPERROC_INK_DFLASH_GGUF / SUPERROC_INK_GGUF). Exit 77 when a path
// is missing.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {

namespace fs = std::filesystem;

constexpr int kSkipped = 77;
constexpr std::uint32_t kPrimeRows = 16;
constexpr std::uint32_t kDrafts = 4;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dflash_sampled_test: " << msg << "\n";
  std::exit(1);
}

std::string ArgOrEnv(int argc, char** argv, int index, const char* env_key) {
  if (argc > index && argv[index] != nullptr && argv[index][0] != '\0') {
    return argv[index];
  }
  if (const char* env = std::getenv(env_key);
      env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

// Same predicates the verifier applies to a sampled proposal row: ids in
// vocab and unique, probabilities finite in [0, 1], the row summing to 1
// within 1e-5, and the drawn token carrying positive probability.
void CheckRow(const std::vector<superroc::tokenization::TokenId>& ids,
              const std::vector<float>& probs, std::size_t row,
              std::uint32_t vocab, superroc::tokenization::TokenId drawn) {
  if (ids.empty() || ids.size() != probs.size()) {
    Fail("row width is not the candidate width");
  }
  double row_sum = 0.0;
  double drawn_prob = 0.0;
  for (std::size_t index = 0; index < ids.size(); ++index) {
    const float prob = probs[index];
    if (!std::isfinite(prob) || prob < 0.0F || prob > 1.0F ||
        ids[index] >= vocab ||
        std::find(ids.begin(), ids.begin() + index, ids[index]) !=
            ids.begin() + index) {
      Fail("row " + std::to_string(row) + " has an invalid candidate");
    }
    row_sum += prob;
    if (ids[index] == drawn) {
      drawn_prob += prob;
    }
  }
  constexpr double kTolerance = 1e-5;
  if (std::abs(row_sum - 1.0) > kTolerance || !(drawn_prob > 0.0)) {
    Fail("row " + std::to_string(row) + " is not a normalized proposal");
  }
}

}  // namespace

int main(int argc, char** argv) {
  // The features below are noise, so the priced width would rightly check
  // nothing. This test is about the shape of a full proposal.
  setenv("SUPERROC_INK_DFLASH_WIDTH", "fixed", 0);
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DFLASH_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  if (draft_path.empty() || target_path.empty()) {
    std::cerr << "SKIP inkling2_dflash_sampled_test: need drafter, target\n";
    return kSkipped;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path)) {
    std::cerr << "SKIP inkling2_dflash_sampled_test: a path is missing\n";
    return kSkipped;
  }

  std::string error;
  auto target_owner = superroc::core::GgufReader::OpenFile(target_path, &error);
  if (target_owner == nullptr) {
    Fail("open target: " + error);
  }
  error.clear();
  auto draft_owner = superroc::core::GgufReader::OpenFile(
      draft_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (draft_owner == nullptr) {
    Fail("open drafter: " + error);
  }
  std::shared_ptr<const superroc::core::GgufReader> target_reader(
      std::move(target_owner));
  std::shared_ptr<const superroc::core::GgufReader> draft_reader(
      std::move(draft_owner));

  error.clear();
  auto target_model =
      superroc::hip::QwenGpuModel::CreateFromGguf(target_reader, &error);
  if (target_model == nullptr) {
    Fail("create target model: " + error);
  }
  if (!target_model->GetConfig().inkling2) {
    Fail("target is not an inkling2 model");
  }
  error.clear();
  auto dflash_model = superroc::hip::QwenDFlashGpuModel::Create(
      draft_reader, target_model, &error);
  if (dflash_model == nullptr) {
    Fail("create dflash model: " + error);
  }

  const superroc::hip::QwenDFlashGpuDraftConfig config{
      .max_context = 4096,
      .max_draft_tokens = kDrafts,
      .policy = superroc::speculative::DFlashDraftPolicy::kFixed,
  };
  error.clear();
  auto backend = superroc::hip::QwenDFlashGpuDraftBackend::Create(
      dflash_model, config, &error);
  if (backend == nullptr) {
    Fail("create backend: " + error);
  }
  if (!backend->SupportsSampledProposals()) {
    Fail("DFlash2 on an inkling2 target must support sampled proposals");
  }
  std::cout << "SUPPORTS sampled=1\n";

  const std::size_t feature_width =
      dflash_model->GetDFlashConfig().target_layer_ids.size() *
      target_model->GetConfig().hidden_size;
  if (feature_width == 0) {
    Fail("target feature width is zero");
  }
  // Deterministic synthetic taps: finite, small, reproducible.
  std::vector<float> taps(static_cast<std::size_t>(kPrimeRows) * feature_width);
  {
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (float& value : taps) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      value = static_cast<float>((state >> 33) % 2000) / 1000.0F - 1.0F;
    }
  }
  std::vector<superroc::tokenization::TokenId> prompt_tokens(kPrimeRows);
  for (std::uint32_t i = 0; i < kPrimeRows; ++i) {
    prompt_tokens[i] = i + 1;
  }
  if (!backend->PrimeTargetContext({
          .prompt_tokens = prompt_tokens,
          .prompt_hidden_states = taps,
          .hidden_size = feature_width,
          .first_token = prompt_tokens.front(),
      })) {
    Fail("prime target context");
  }

  std::uint64_t rng = 0x123456789ABCULL;
  superroc::speculative::DraftProposal proposal;
  try {
    proposal =
        backend->ProposeSampled(prompt_tokens, kPrimeRows, kDrafts, 1.0F, &rng);
  } catch (const std::exception& ex) {
    Fail(std::string("ProposeSampled threw: ") + ex.what());
  }
  const std::size_t rows = proposal.tokens.size();
  if (rows == 0 || rows > kDrafts) {
    Fail("sampled proposal has the wrong token count: " + std::to_string(rows));
  }
  if (proposal.candidates_per_token == 0 ||
      proposal.candidate_ids.size() != rows * proposal.candidates_per_token ||
      proposal.candidate_probabilities.size() !=
          proposal.candidate_ids.size()) {
    Fail("sampled proposal has the wrong candidate shape");
  }
  const std::uint32_t vocab = target_model->GetConfig().vocab_size;
  for (std::size_t row = 0; row < rows; ++row) {
    const std::size_t off = row * proposal.candidates_per_token;
    CheckRow(std::vector<superroc::tokenization::TokenId>(
                 proposal.candidate_ids.begin() + off,
                 proposal.candidate_ids.begin() + off +
                     proposal.candidates_per_token),
             std::vector<float>(proposal.candidate_probabilities.begin() + off,
                                proposal.candidate_probabilities.begin() + off +
                                    proposal.candidates_per_token),
             row, vocab, proposal.tokens[row]);
  }
  std::cout << "SAMPLED rows=" << rows << " K=" << proposal.candidates_per_token
            << " checks=pass\n";
  backend->AcceptFeedback({}, proposal.tokens.front());
  std::cout << "PASS inkling2_dflash_sampled_test\n";
  return 0;
}
