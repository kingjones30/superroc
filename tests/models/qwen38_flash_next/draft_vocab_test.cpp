#include "src/models/qwen38_flash_next/draft_vocab.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qfn = superroc::models::qwen38_flash_next;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

namespace {

// IDs below 100 stand for the prefix and the special tokens.
bool Common(std::int32_t id) {
  return id >= 0 && id < 100;
}

}  // namespace

// Text inside the prefix needs no table rows and keeps the small head.
void CheckCommonText() {
  qfn::MtpDraftVocab vocab(8);
  std::vector<std::int32_t> tokens(qfn::kMtpDraftVocabWindow + 10, 1);
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(added.empty() && vocab.rare().empty(), "common tokens were tabled");
  Require(vocab.Fits(2, Common), "common text left the small head");
  Require(qfn::MtpDraftVocab(8).Fits(2, Common), "empty history");
}

// A new rare token is tabled in first-use order. One miss in the window
// keeps the small head; a second one leaves it until the earlier of the two
// has left the window.
void CheckMissWindow() {
  qfn::MtpDraftVocab vocab(8);
  std::vector<std::int32_t> tokens{1, 500, 1};
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(vocab.Fits(1, Common) && vocab.Fits(500, Common),
          "a lone miss left the small head");
  tokens.insert(tokens.end(), {700, 500});
  vocab.CatchUp(tokens, Common, &added);
  Require(added == std::vector<std::int32_t>{500, 700}, "tabled order");
  Require(!vocab.Fits(1, Common), "small head right after a second miss");
  // The earlier miss (500, index 1) stays in the window until W more tokens.
  tokens.resize(1 + qfn::kMtpDraftVocabWindow, 500);
  added.clear();
  vocab.CatchUp(tokens, Common, &added);
  Require(added.empty(), "a known token was tabled again");
  Require(!vocab.Fits(1, Common), "miss left the window too early");
  tokens.push_back(1);
  vocab.CatchUp(tokens, Common, &added);
  Require(vocab.Fits(1, Common) && vocab.Fits(700, Common),
          "known text did not return to the small head");
  Require(!vocab.Fits(900, Common), "an untabled anchor drafted small");
}

// A full table turns every further rare token into a miss.
void CheckCapacity() {
  qfn::MtpDraftVocab vocab(2);
  std::vector<std::int32_t> tokens{500, 600, 700};
  tokens.resize(3 + qfn::kMtpDraftVocabWindow, 1);
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(added == std::vector<std::int32_t>{500, 600}, "table overfilled");
  Require(vocab.Fits(600, Common) && !vocab.Fits(700, Common),
          "untabled token proposed");
  tokens.insert(tokens.end(), {700, 700});
  vocab.CatchUp(tokens, Common, &added);
  Require(!vocab.Fits(1, Common), "overflow token is not a miss");
}

// Reset forgets the table and the history.
void CheckReset() {
  qfn::MtpDraftVocab vocab(8);
  std::vector<std::int32_t> tokens{500};
  vocab.CatchUp(tokens, Common, nullptr);
  vocab.Reset();
  Require(vocab.scanned() == 0 && vocab.rare().empty() && vocab.Fits(1, Common),
          "reset kept state");
  Require(!vocab.Fits(500, Common), "reset kept a tabled token");
}

// Sampled requests may use the small head at any session count, in or out of
// a batch, so a seeded request drafts the same way whatever overlaps it.
// Greedy eligibility is unchanged: plain greedy needs one session or a
// jointly planned batch, and greedy penalties/constraints never qualify.
void CheckEligibility() {
  for (const std::uint32_t sessions : {1U, 2U, 8U}) {
    for (const bool planned : {false, true}) {
      Require(qfn::MtpDraftSubsetAllowed(true, false, sessions, planned),
              "a sampled request lost the small head");
      Require(!qfn::MtpDraftSubsetAllowed(false, false, sessions, planned),
              "greedy penalties or constraints reached the small head");
      Require(qfn::MtpDraftSubsetAllowed(false, true, sessions, planned) ==
                  (sessions == 1 || planned),
              "plain greedy eligibility changed");
    }
  }
}

// Drafts read the sidecar's own output head when it carries one, and that
// head must have the trunk head's exact shape. Without one, drafts keep
// reading the trunk head, so a stock sidecar behaves as before.
void CheckDraftHeadPlan() {
  using qfn::DraftHeadSource;
  const auto trunk = qfn::PlanDraftHead(false, 248320, 2560, 0, 0);
  Require(trunk.valid && trunk.source == DraftHeadSource::kTrunk &&
              trunk.rows == 248320 && trunk.cols == 2560,
          "drafts left the trunk head");
  const auto sidecar = qfn::PlanDraftHead(true, 248320, 2560, 248320, 2560);
  Require(sidecar.valid && sidecar.source == DraftHeadSource::kMtp &&
              sidecar.rows == 248320 && sidecar.cols == 2560,
          "a matching sidecar head was not chosen");
  Require(!qfn::PlanDraftHead(true, 248320, 2560, 248320, 2048).valid,
          "a sidecar head with another hidden size was accepted");
  Require(!qfn::PlanDraftHead(true, 248320, 2560, 151936, 2560).valid,
          "a sidecar head with another vocabulary was accepted");
  Require(!qfn::PlanDraftHead(true, 248320, 2560, 0, 0).valid,
          "an empty sidecar head passed as a matching one");
}

// SUPERROC_FN_DRAFT_HEAD=sidecar keeps the sidecar head; unset or anything
// else reads the trunk head (the faster default).
void CheckDraftHeadSwitch() {
  Require(!qfn::ParseDraftHeadSidecar(nullptr), "unset left the trunk head");
  Require(!qfn::ParseDraftHeadSidecar(""), "empty left the trunk head");
  Require(!qfn::ParseDraftHeadSidecar("trunk"), "trunk left the trunk head");
  Require(!qfn::ParseDraftHeadSidecar("0"), "0 left the trunk head");
  Require(!qfn::ParseDraftHeadSidecar("SIDECAR"),
          "uppercase kept the sidecar head");
  Require(qfn::ParseDraftHeadSidecar("sidecar"),
          "sidecar did not keep the sidecar head");
}

int main() {
  try {
    CheckCommonText();
    CheckMissWindow();
    CheckCapacity();
    CheckReset();
    CheckEligibility();
    CheckDraftHeadPlan();
    CheckDraftHeadSwitch();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
