// Sampled draft proposals: the per-link rows through the shared sampler,
// and the per-link rows byte-identical to the chained greedy block rows.
// Needs the draft sidecar and the target model:
//   inkling2_dspark_sampled_test <drafter.gguf> <target.gguf>
// (or SUPERROC_INK_DSPARK_GGUF / SUPERROC_INK_GGUF). Exit 77 when a path is
// missing. SUPERROC_INK_DSPARK_SAMPLED=1 enables the sampled path; without
// it the backend reports unsupported and ProposeSampled degrades to an
// empty proposal. SUPERROC_INK_DSPARK_SAMPLED_TOPK sets the row width
// (default 16, clamped to 1..64).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/models/inkling2/dspark/dspark_backend.hpp"
#include "src/models/inkling2/dspark/dspark_forward.hpp"
#include "src/models/inkling2/dspark/dspark_gpu.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"

namespace {

namespace fs = std::filesystem;

constexpr int kSkipped = 77;
constexpr std::uint32_t kPrimeRows = 16;
constexpr std::uint32_t kLinks = 4;

void Fail(const std::string& msg) {
  std::cerr << "FAIL inkling2_dspark_sampled_test: " << msg << "\n";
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

bool SwitchOn(const char* key) {
  const char* env = std::getenv(key);
  if (env == nullptr || env[0] == '\0') {
    return false;
  }
  return (env[0] == '1' && env[1] == '\0') || (std::strcmp(env, "host") == 0);
}

std::size_t ExpectedTopK() {
  const char* env = std::getenv("SUPERROC_INK_DSPARK_SAMPLED_TOPK");
  if (env == nullptr || env[0] == '\0') {
    return 16;
  }
  return static_cast<std::size_t>(std::clamp(std::atoi(env), 1, 64));
}

// Same predicates the verifier applies to a sampled proposal row: ids in
// vocab and unique, probabilities finite in [0, 1], the row summing to 1
// within 1e-5, and the drawn token carrying positive probability.
void CheckRow(const std::vector<superroc::tokenization::TokenId>& ids,
              const std::vector<float>& probs, std::size_t row,
              std::size_t top_k, std::uint32_t vocab,
              superroc::tokenization::TokenId drawn) {
  if (ids.size() != top_k || probs.size() != top_k) {
    Fail("row width is not the top-K width");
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
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  if (draft_path.empty() || target_path.empty()) {
    std::cerr << "SKIP inkling2_dspark_sampled_test: need drafter, target\n";
    return kSkipped;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path)) {
    std::cerr << "SKIP inkling2_dspark_sampled_test: a path is missing\n";
    return kSkipped;
  }

  std::string error;
  const auto draft_reader = superroc::core::GgufReader::OpenFile(
      draft_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (draft_reader == nullptr) {
    Fail("open drafter: " + error);
  }
  error.clear();
  const auto target_reader = superroc::core::GgufReader::OpenFile(
      target_path, &error, superroc::core::GgufReader::FileRole::kSidecar);
  if (target_reader == nullptr) {
    Fail("open target: " + error);
  }
  error.clear();
  auto draft =
      superroc::models::InkDsparkWeights::LoadFromGguf(*draft_reader, &error);
  if (!draft.has_value()) {
    Fail("load drafter: " + error);
  }
  error.clear();
  auto head = superroc::models::InkDsparkTargetHead::Bind(
      *target_reader, draft->config, &error);
  if (!head.has_value()) {
    Fail("bind target head: " + error);
  }

  const std::uint32_t hidden = draft->config.hidden;
  const std::uint32_t vocab = draft->config.vocab_unpadded;
  const std::size_t width = 4U * static_cast<std::size_t>(hidden);

  // Deterministic synthetic taps: finite, small, reproducible.
  std::vector<float> taps(static_cast<std::size_t>(kPrimeRows) * width);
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

  std::string backend_error;
  auto backend = superroc::hip::InkDsparkGpuDraftBackend::Create(
      superroc::hip::InkDsparkGpuModel::CreateForTest(*draft, *head), {},
      &backend_error);
  if (backend == nullptr) {
    Fail("create backend: " + backend_error);
  }

  const bool sampled_on = SwitchOn("SUPERROC_INK_DSPARK_SAMPLED");
  if (backend->SupportsSampledProposals() != sampled_on) {
    Fail("SupportsSampledProposals does not follow the switch");
  }
  std::cout << "SUPPORTS sampled=" << (sampled_on ? 1 : 0) << "\n";

  superroc::speculative::DraftTargetContext context;
  context.prompt_tokens = prompt_tokens;
  context.prompt_hidden_states = taps;
  context.hidden_size = width;
  context.first_token = prompt_tokens.front();
  context.skip_tokens = 0;
  if (!backend->PrimeTargetContext(context)) {
    Fail("prime target context");
  }

  std::uint64_t rng = 0x123456789ABCULL;
  superroc::speculative::DraftProposal proposal;
  try {
    proposal =
        backend->ProposeSampled(prompt_tokens, kPrimeRows, kLinks, 1.0F, &rng);
  } catch (const std::exception& ex) {
    Fail(std::string("ProposeSampled threw: ") + ex.what());
  }

  if (!sampled_on) {
    if (!proposal.tokens.empty() || !proposal.candidate_ids.empty() ||
        !proposal.candidate_probabilities.empty()) {
      Fail("disabled switch must degrade to an empty proposal");
    }
    std::cout << "SAMPLED-OFF empty=1\nPASS inkling2_dspark_sampled_test\n";
    return 0;
  }

  const std::size_t top_k = ExpectedTopK();
  if (proposal.tokens.size() != kLinks) {
    Fail("sampled proposal has the wrong token count");
  }
  if (proposal.candidates_per_token != top_k ||
      proposal.candidate_ids.size() !=
          static_cast<std::size_t>(kLinks) * top_k ||
      proposal.candidate_probabilities.size() !=
          proposal.candidate_ids.size()) {
    Fail("sampled proposal has the wrong candidate shape");
  }
  for (std::uint32_t row = 0; row < kLinks; ++row) {
    const std::size_t off = static_cast<std::size_t>(row) * top_k;
    CheckRow(std::vector<superroc::tokenization::TokenId>(
                 proposal.candidate_ids.begin() + off,
                 proposal.candidate_ids.begin() + off + top_k),
             std::vector<float>(
                 proposal.candidate_probabilities.begin() + off,
                 proposal.candidate_probabilities.begin() + off + top_k),
             row, top_k, vocab, proposal.tokens[row]);
  }
  std::cout << "SAMPLED rows=" << proposal.tokens.size() << " K=" << top_k
            << " checks=pass\n";

  // The per-link rows against the chained greedy block on the same taps.
  // Both sessions are built after the backend, so they see the same forced
  // device switches the backend runs under.
  std::unique_ptr<superroc::models::InkDsparkGpuSession> greedy;
  std::unique_ptr<superroc::models::InkDsparkGpuSession> linked;
  try {
    greedy =
        std::make_unique<superroc::models::InkDsparkGpuSession>(*draft, *head);
    linked =
        std::make_unique<superroc::models::InkDsparkGpuSession>(*draft, *head);
  } catch (const std::exception& ex) {
    Fail(std::string("create session: ") + ex.what());
  }
  for (const auto session : {greedy.get(), linked.get()}) {
    for (std::uint32_t pos = 0; pos < kPrimeRows; ++pos) {
      if (!session->Inject(pos,
                           taps.data() + static_cast<std::size_t>(pos) * width,
                           nullptr, &error)) {
        Fail("inject: " + error);
      }
    }
  }
  const std::uint32_t anchor = prompt_tokens.back();
  std::vector<std::uint32_t> greedy_ids(kLinks);
  std::vector<float> greedy_rows(static_cast<std::size_t>(kLinks) * vocab);
  if (!greedy->DraftBlock(kPrimeRows, anchor, kLinks, greedy_ids.data(),
                          nullptr, greedy_rows.data(), nullptr, &error,
                          nullptr)) {
    Fail("greedy DraftBlock: " + error);
  }
  std::vector<float> link_row(vocab);
  std::size_t diff_bytes = 0;
  std::uint32_t id_prev = anchor;
  // Fixed draws keep both chains on the anchor path for comparability; the
  // row bytes, not the draws, are under test here.
  for (std::uint32_t link = 0; link < kLinks; ++link) {
    if (!linked->DraftLink(kPrimeRows, id_prev, link, link_row.data(),
                           &error)) {
      Fail("DraftLink: " + error);
    }
    const float* want =
        greedy_rows.data() + static_cast<std::size_t>(link) * vocab;
    if (std::memcmp(link_row.data(), want, sizeof(float) * vocab) != 0) {
      for (std::uint32_t v = 0; v < vocab; ++v) {
        if (link_row[v] != want[v]) {
          ++diff_bytes;
        }
      }
      std::cerr << "link " << link << " first_diff=" << diff_bytes << "\n";
      break;
    }
    id_prev = greedy_ids[link];
  }
  std::cout << "LINKMEMCMP diffbytes=" << diff_bytes << "\n";
  if (diff_bytes != 0) {
    Fail("per-link rows differ from the chained block rows");
  }
  std::cout << "PASS inkling2_dspark_sampled_test\n";
  return 0;
}
