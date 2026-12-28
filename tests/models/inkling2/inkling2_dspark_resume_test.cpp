// Follow-up resume: a snapshot restore rewinds to the restored position and
// drafting goes on, whatever text follows there: the rows below it belong to
// the same tokens. A follow-up turn renders the reply before it differently (a
// thinking channel left out, an edited answer). When the rows below belong to
// another conversation, the cold path is taken (floor, no drafts).
// Needs the draft sidecar and the target model:
//   inkling2_dspark_resume_test <drafter.gguf> <target.gguf>
// Exit 77 when a path is missing. Sets SUPERROC_INK_DSPARK_RESUME=1 itself.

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
  std::cerr << "FAIL inkling2_dspark_resume_test: " << msg << "\n";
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

std::vector<float> SyntheticTaps(std::size_t rows, std::size_t width,
                                 std::uint64_t seed) {
  std::vector<float> taps(rows * width);
  std::uint64_t state = seed;
  for (float& value : taps) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    value = static_cast<float>((state >> 33) % 2000) / 1000.0F - 1.0F;
  }
  return taps;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string draft_path =
      ArgOrEnv(argc, argv, 1, "SUPERROC_INK_DSPARK_GGUF");
  const std::string target_path = ArgOrEnv(argc, argv, 2, "SUPERROC_INK_GGUF");
  if (draft_path.empty() || target_path.empty()) {
    std::cerr << "SKIP inkling2_dspark_resume_test: need drafter, target\n";
    return kSkipped;
  }
  if (!fs::is_regular_file(draft_path) || !fs::is_regular_file(target_path)) {
    std::cerr << "SKIP inkling2_dspark_resume_test: a path is missing\n";
    return kSkipped;
  }
  ::setenv("SUPERROC_INK_DSPARK_RESUME", "1", 1);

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
  const std::size_t width = 4U * static_cast<std::size_t>(hidden);

  std::string backend_error;
  auto backend = superroc::hip::InkDsparkGpuDraftBackend::Create(
      superroc::hip::InkDsparkGpuModel::CreateForTest(*draft, *head), {},
      &backend_error);
  if (backend == nullptr) {
    Fail("create backend: " + backend_error);
  }

  // Turn 1: prime 16 rows, draft, commit two blocks of 5 rows each.
  std::vector<superroc::tokenization::TokenId> seq(kPrimeRows);
  for (std::uint32_t i = 0; i < kPrimeRows; ++i) {
    seq[i] = i + 1;
  }
  auto taps = SyntheticTaps(kPrimeRows, width, 0x9E3779B97F4A7C15ULL);
  superroc::speculative::DraftTargetContext prime;
  prime.prompt_tokens = seq;
  prime.prompt_hidden_states = taps;
  prime.hidden_size = width;
  prime.first_token = seq.front();
  prime.skip_tokens = 0;
  if (!backend->PrimeTargetContext(prime)) {
    Fail("prime target context");
  }
  auto commit_block = [&](std::uint64_t tap_seed,
                          superroc::tokenization::TokenId correction) {
    auto proposal =
        backend->Propose(seq, static_cast<std::uint32_t>(seq.size()), kLinks);
    if (proposal.tokens.empty()) {
      Fail("turn-1 propose returned no drafts");
    }
    auto rows = SyntheticTaps(proposal.tokens.size() + 1, width, tap_seed);
    const std::size_t w = width;
    for (std::size_t r = 0; r < proposal.tokens.size() + 1; ++r) {
      backend->UpdateTargetHidden(
          std::span<const float>(rows.data() + r * w, w));
    }
    backend->AcceptFeedback(proposal.tokens, correction);
    seq.insert(seq.end(), proposal.tokens.begin(), proposal.tokens.end());
    seq.push_back(correction);
  };
  commit_block(0x123456789ABCULL, 100);
  commit_block(0xFEDCBA987654ULL, 200);
  const std::uint32_t turn1_end = static_cast<std::uint32_t>(seq.size());
  std::cout << "TURN1 rows=" << turn1_end << "\n";

  // Turn 2, coherent prefix: restore, then re-feed rows [16, 21) verbatim.
  auto snapshot = backend->Snapshot();
  backend->RestoreSnapshot(*snapshot);
  const std::uint32_t resume_at = kPrimeRows;
  const std::uint32_t resume_rows = 5;
  std::vector<superroc::tokenization::TokenId> suffix(
      seq.begin() + resume_at, seq.begin() + resume_at + resume_rows);
  auto suffix_taps = SyntheticTaps(resume_rows, width, 0xABCDEF123456ULL);
  superroc::speculative::DraftTargetContext follow;
  follow.prompt_tokens = suffix;
  follow.prompt_hidden_states = suffix_taps;
  follow.hidden_size = width;
  follow.first_token = suffix.front();
  follow.skip_tokens = 0;
  if (!backend->AppendTargetContext(follow, resume_at)) {
    Fail("coherent append failed");
  }
  {
    auto proposal = backend->Propose(seq, resume_at + resume_rows, kLinks);
    if (proposal.tokens.empty()) {
      Fail("coherent restore did not resume drafting");
    }
    std::cout << "RESUME coherent drafts=" << proposal.tokens.size()
              << " floor=" << backend->TestInjectedFloor() << "\n";
    if (backend->TestInjectedFloor() != 0) {
      Fail("coherent restore raised the floor");
    }
    // Clear the active proposal the way decode would, so the edited leg
    // below exercises the prefix check rather than the active-proposal
    // fallback.
    auto rows = SyntheticTaps(proposal.tokens.size() + 1, width, 0x13579BDFULL);
    const std::size_t w = width;
    for (std::size_t r = 0; r < proposal.tokens.size() + 1; ++r) {
      backend->UpdateTargetHidden(
          std::span<const float>(rows.data() + r * w, w));
    }
    backend->AcceptFeedback(proposal.tokens, 300);
    seq.insert(seq.end(), proposal.tokens.begin(), proposal.tokens.end());
    seq.push_back(300);
  }

  // Turn 2, edited text: same restore point, one token behind it changed.
  auto snapshot2 = backend->Snapshot();
  backend->RestoreSnapshot(*snapshot2);
  suffix[2] ^= 0xFFFFU;
  if (suffix[2] >= draft->config.vocab_unpadded) {
    suffix[2] %= draft->config.vocab_unpadded;
  }
  if (!backend->AppendTargetContext(follow, resume_at)) {
    Fail("edited append failed");
  }
  {
    auto proposal = backend->Propose(seq, resume_at + resume_rows, kLinks);
    if (proposal.tokens.empty()) {
      Fail("edited text behind the restored position stopped drafting");
    }
    std::cout << "RESUME edited drafts=" << proposal.tokens.size()
              << " floor=" << backend->TestInjectedFloor() << "\n";
    if (backend->TestInjectedFloor() != 0) {
      Fail("edited text behind the restored position raised the floor");
    }
    auto rows = SyntheticTaps(proposal.tokens.size() + 1, width, 0x24681357ULL);
    for (std::size_t r = 0; r < proposal.tokens.size() + 1; ++r) {
      backend->UpdateTargetHidden(
          std::span<const float>(rows.data() + r * width, width));
    }
    backend->AcceptFeedback(proposal.tokens, 400);
  }

  // Another conversation used the drafter in between: the rows it holds below
  // the restored position are not this snapshot's.
  auto snapshot4 = backend->Snapshot();
  std::vector<superroc::tokenization::TokenId> other(kPrimeRows + 8U);
  for (std::size_t i = 0; i < other.size(); ++i) {
    other[i] = static_cast<superroc::tokenization::TokenId>(3001 + i);
  }
  auto other_taps = SyntheticTaps(other.size(), width, 0x5EED5EEDULL);
  superroc::speculative::DraftTargetContext between;
  between.prompt_tokens = other;
  between.prompt_hidden_states = other_taps;
  between.hidden_size = width;
  between.first_token = other.front();
  between.skip_tokens = 0;
  if (!backend->PrimeTargetContext(between)) {
    Fail("prime of the other conversation");
  }
  backend->RestoreSnapshot(*snapshot4);
  if (!backend->AppendTargetContext(follow, resume_at)) {
    Fail("append after the other conversation failed");
  }
  {
    auto proposal = backend->Propose(seq, resume_at + resume_rows, kLinks);
    if (!proposal.tokens.empty()) {
      Fail("drafted from the rows of another conversation");
    }
    std::cout << "RESUME other conversation drafts=0 floor="
              << backend->TestInjectedFloor() << "\n";
    if (backend->TestInjectedFloor() != resume_at) {
      Fail("rows of another conversation did not raise the floor");
    }
  }

  // Turn 3: thinking-prefix resume on a fresh backend. The recorded turn
  // opens with a thinking channel segment while the template re-feed
  // carries only the answer channel; the resume must skip the thinking
  // and draft instead of flooring.
  constexpr std::uint32_t kMsgModel = 200001U;
  constexpr std::uint32_t kThinking = 200008U;
  constexpr std::uint32_t kEndMessage = 200010U;
  constexpr std::uint32_t kContentText = 200004U;
  if (draft->config.vocab_unpadded <= kEndMessage) {
    Fail("thinking leg needs channel marker ids in vocab");
  }
  auto backend2 = superroc::hip::InkDsparkGpuDraftBackend::Create(
      superroc::hip::InkDsparkGpuModel::CreateForTest(*draft, *head), {},
      &backend_error);
  if (backend2 == nullptr) {
    Fail("create backend2: " + backend_error);
  }
  std::vector<superroc::tokenization::TokenId> seq3;
  for (std::uint32_t i = 1; i <= 8; ++i) {
    seq3.push_back(i);
  }
  const std::uint32_t gen_at = static_cast<std::uint32_t>(seq3.size());
  seq3.push_back(kMsgModel);
  seq3.push_back(kThinking);
  for (std::uint32_t i = 0; i < 10; ++i) {
    seq3.push_back(1001 + i);
  }
  seq3.push_back(kEndMessage);
  seq3.push_back(kMsgModel);
  seq3.push_back(kContentText);
  for (std::uint32_t i = 0; i < 20; ++i) {
    seq3.push_back(2001 + i);
  }
  auto taps3 = SyntheticTaps(seq3.size(), width, 0x0BADF00D15EEDULL);
  superroc::speculative::DraftTargetContext prime3;
  prime3.prompt_tokens = seq3;
  prime3.prompt_hidden_states = taps3;
  prime3.hidden_size = width;
  prime3.first_token = seq3.front();
  prime3.skip_tokens = 0;
  if (!backend2->PrimeTargetContext(prime3)) {
    Fail("thinking prime failed");
  }
  {
    auto proposal = backend2->Propose(
        seq3, static_cast<std::uint32_t>(seq3.size()), kLinks);
    if (proposal.tokens.empty()) {
      Fail("thinking turn-1 propose returned no drafts");
    }
    auto rows = SyntheticTaps(proposal.tokens.size() + 1, width, 0xC0FFEEULL);
    for (std::size_t r = 0; r < proposal.tokens.size() + 1; ++r) {
      backend2->UpdateTargetHidden(
          std::span<const float>(rows.data() + r * width, width));
    }
    backend2->AcceptFeedback(proposal.tokens, 500);
    seq3.insert(seq3.end(), proposal.tokens.begin(), proposal.tokens.end());
    seq3.push_back(500);
  }
  auto snapshot3 = backend2->Snapshot();
  // Re-feed from the recorded generation start with template framing plus
  // the answer ids only (no thinking): must resume and draft.
  backend2->RestoreSnapshot(*snapshot3);
  std::vector<superroc::tokenization::TokenId> answer_suffix;
  answer_suffix.push_back(kMsgModel);
  answer_suffix.push_back(kContentText);
  for (std::uint32_t i = 0; i < 20; ++i) {
    answer_suffix.push_back(2001 + i);
  }
  auto answer_taps =
      SyntheticTaps(answer_suffix.size(), width, 0xA755EED123ULL);
  superroc::speculative::DraftTargetContext follow3;
  follow3.prompt_tokens = answer_suffix;
  follow3.prompt_hidden_states = answer_taps;
  follow3.hidden_size = width;
  follow3.first_token = answer_suffix.front();
  follow3.skip_tokens = 0;
  if (!backend2->AppendTargetContext(follow3, gen_at)) {
    Fail("thinking append failed");
  }
  {
    auto proposal = backend2->Propose(
        seq3, gen_at + static_cast<std::uint32_t>(answer_suffix.size()),
        kLinks);
    if (proposal.tokens.empty()) {
      Fail("thinking-prefix restore did not resume drafting");
    }
    std::cout << "RESUME thinking drafts=" << proposal.tokens.size()
              << " floor=" << backend2->TestInjectedFloor() << "\n";
    if (backend2->TestInjectedFloor() != 0) {
      Fail("thinking-prefix restore raised the floor");
    }
    auto rows = SyntheticTaps(proposal.tokens.size() + 1, width, 0xBEADULL);
    for (std::size_t r = 0; r < proposal.tokens.size() + 1; ++r) {
      backend2->UpdateTargetHidden(
          std::span<const float>(rows.data() + r * width, width));
    }
    backend2->AcceptFeedback(proposal.tokens, 600);
    seq3.insert(seq3.end(), proposal.tokens.begin(), proposal.tokens.end());
    seq3.push_back(600);
  }
  // Turn 3, edited answer: same restore point, one answer token changed. The
  // rows below the restored position are the same as before.
  backend2->RestoreSnapshot(*snapshot3);
  answer_suffix[4] = 7004;
  if (!backend2->AppendTargetContext(follow3, gen_at)) {
    Fail("thinking-edited append failed");
  }
  {
    auto proposal = backend2->Propose(
        seq3, gen_at + static_cast<std::uint32_t>(answer_suffix.size()),
        kLinks);
    if (proposal.tokens.empty()) {
      Fail("edited answer after thinking stopped drafting");
    }
    std::cout << "RESUME thinking-edited drafts=" << proposal.tokens.size()
              << " floor=" << backend2->TestInjectedFloor() << "\n";
    if (backend2->TestInjectedFloor() != 0) {
      Fail("edited answer after thinking raised the floor");
    }
  }
  std::cout << "PASS inkling2_dspark_resume_test\n";
  return 0;
}
