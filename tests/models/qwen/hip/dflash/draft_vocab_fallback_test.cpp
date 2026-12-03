// CPU test for the opt-in DFlash draft-vocab fallback selection rule
// (SUPERROC_DRAFT_VOCAB_FALLBACK=1, default off): the switch parser, the
// greedy eligibility gate, and the miss-window rule that chooses between
// the trimmed head plus the per-request rare-token table and the full head.
// The table/miss machinery itself is the in-tree MtpDraftVocab, covered in
// depth by qwen38_flash_next_draft_vocab_test; this test pins the DFlash
// glue (prefix-or-tail "common", tail tokens never tabled).

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "src/models/qwen/hip/dflash/draft_vocab_gate.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"

namespace hip_ns = superroc::hip;
namespace qfn = superroc::models::qwen38_flash_next;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

namespace {

// Toy trim: prefix [0, 100), rare gap [100, 900), special tail [900, 1000).
constexpr std::uint32_t kHead = 100;
constexpr std::uint32_t kTail = 900;

bool Common(std::int32_t id) {
  return hip_ns::DFlashDraftCommon(id, kHead, kTail);
}

}  // namespace

// Only the exact string "1" enables the switch.
void CheckSwitch() {
  Require(hip_ns::DraftVocabFallbackEnvOn("1"), "switch on value refused");
  const char* const kOffValues[] = {nullptr, "", "0", "10", "true", " 1"};
  for (const char* value : kOffValues) {
    Require(!hip_ns::DraftVocabFallbackEnvOn(value),
            "switch enabled by a non-\"1\" value");
  }
}

// Sampled requests never trim; greedy requests need to decode alone or in
// a jointly planned batch.
void CheckEligibility() {
  Require(!hip_ns::DFlashDraftSubsetAllowed(true, true),
          "a sampled request reached the trimmed head");
  Require(!hip_ns::DFlashDraftSubsetAllowed(true, false),
          "a sampled request reached the trimmed head");
  Require(hip_ns::DFlashDraftSubsetAllowed(false, true),
          "an alone/planned greedy request lost eligibility");
  Require(!hip_ns::DFlashDraftSubsetAllowed(false, false),
          "an unplanned greedy batch reached the trimmed head");
}

// The prefix and the tail are already scored; only gap tokens are rare.
void CheckCommon() {
  Require(Common(0) && Common(99), "prefix token not common");
  Require(Common(900) && Common(999), "tail token not common");
  Require(!Common(100) && !Common(899), "gap token marked common");
  Require(!Common(-1), "negative id marked common");
}

// A gap token is tabled in first-use order and a tail token never is. One
// miss in the last 32 committed tokens keeps the trimmed head; a second
// one falls back to the full head until the earlier miss leaves the
// window. An untabled anchor always falls back.
void CheckSelectionRule() {
  qfn::MtpDraftVocab vocab(hip_ns::kDFlashDraftTableRows);
  std::vector<std::int32_t> tokens{1, 500, 950, 1};
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(added == std::vector<std::int32_t>{500},
          "tail token tabled or gap token missed");
  Require(vocab.Fits(1, Common) && vocab.Fits(500, Common) &&
              vocab.Fits(950, Common),
          "a lone miss left the trimmed head");
  Require(!vocab.Fits(600, Common), "an untabled anchor drafted trimmed");
  tokens.push_back(600);
  vocab.CatchUp(tokens, Common, &added);
  Require(added == std::vector<std::int32_t>({500, 600}), "tabled order");
  Require(!vocab.Fits(1, Common),
          "trimmed head kept right after a second miss");
  // The earlier miss (500, index 1) leaves the window once 34 tokens have
  // been scanned: prior_miss + 32 < scanned.
  tokens.resize(33, 1);
  vocab.CatchUp(tokens, Common, &added);
  Require(!vocab.Fits(1, Common), "miss left the window too early");
  tokens.push_back(1);
  vocab.CatchUp(tokens, Common, &added);
  Require(vocab.Fits(1, Common) && vocab.Fits(600, Common),
          "known text did not return to the trimmed head");
}

// A full table turns every further gap token into a miss, so sustained new
// rare text stays on the full head.
void CheckCapacity() {
  qfn::MtpDraftVocab vocab(2);
  std::vector<std::int32_t> tokens{500, 600, 700};
  tokens.resize(3 + qfn::kMtpDraftVocabWindow, 1);
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(added == std::vector<std::int32_t>({500, 600}), "table overfilled");
  Require(vocab.Fits(600, Common) && !vocab.Fits(700, Common),
          "untabled token proposed through the trimmed head");
  tokens.insert(tokens.end(), {700, 700});
  vocab.CatchUp(tokens, Common, &added);
  Require(!vocab.Fits(1, Common), "overflow token is not a miss");
}

int main() {
  try {
    CheckSwitch();
    CheckEligibility();
    CheckCommon();
    CheckSelectionRule();
    CheckCapacity();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
