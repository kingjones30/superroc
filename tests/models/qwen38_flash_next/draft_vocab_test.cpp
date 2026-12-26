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

// Unset takes the head with fewer bytes per row; `sidecar` and `trunk` name a
// head whatever its size; another value is no choice, so the loader says so.
void CheckDraftHeadSwitch() {
  using qfn::DraftHeadSwitch;
  using qfn::DraftsReadSidecar;
  for (const char* unset : {static_cast<const char*>(nullptr), ""})
    Require(qfn::ParseDraftHeadSwitch(unset) == DraftHeadSwitch::kSmaller,
            "unset did not compare the heads");
  for (const char* trunk : {"trunk", "0"})
    Require(qfn::ParseDraftHeadSwitch(trunk) == DraftHeadSwitch::kTrunk,
            "trunk did not keep the trunk head");
  for (const char* unknown : {"SIDECAR", "1", "sidecar ", "target"})
    Require(!qfn::ParseDraftHeadSwitch(unknown).has_value(),
            "an unknown value passed as a choice");
  Require(qfn::ParseDraftHeadSwitch("sidecar") == DraftHeadSwitch::kSidecar,
          "sidecar did not keep the sidecar head");

  // Bytes of a 2560-wide row in the formats the heads ship in.
  constexpr std::size_t kQ8 = 2720, kQ6K = 2100, kFp4 = 1360, kF32 = 10240;
  constexpr auto kAuto = DraftHeadSwitch::kSmaller;
  Require(DraftsReadSidecar(kAuto, kQ6K, kFp4),
          "a 4-bit sidecar head lost against a Q6_K trunk head");
  Require(!DraftsReadSidecar(kAuto, kQ6K, kQ8),
          "a Q8_0 sidecar head won against a Q6_K trunk head");
  Require(DraftsReadSidecar(kAuto, kF32, kQ8),
          "a Q8_0 sidecar head lost against an expanded trunk head");
  Require(!DraftsReadSidecar(kAuto, kFp4, kFp4),
          "equal heads left the trunk head");
  Require(!DraftsReadSidecar(kAuto, kQ6K, 0),
          "a sidecar head in an unreadable format was chosen");
  Require(!DraftsReadSidecar(DraftHeadSwitch::kTrunk, kQ6K, kFp4),
          "the trunk head was named and the sidecar read");
  Require(DraftsReadSidecar(DraftHeadSwitch::kSidecar, kQ6K, kQ8),
          "the sidecar head was named and the trunk read");
}

static_assert(qfn::Q4Mtp64Mode(nullptr) == 0 && qfn::Q4Mtp64Mode("") == 0);
static_assert(qfn::Q4Mtp64Mode("0") == 0 && qfn::Q4Mtp64Mode("1x") == 0);
static_assert(qfn::Q4Mtp64Mode("4") == 0 && qfn::Q4Mtp64Mode("3") == 3);
static_assert(qfn::Q4Mtp64Rows(0, false) == 0);
static_assert(qfn::Q4Mtp64Rows(1, false) == 32768);
static_assert(qfn::Q4Mtp64Rows(1, true) == 16384);
static_assert(qfn::Q4Mtp64Rows(2, false) == 16384);
static_assert(qfn::Q4Mtp64Rows(2, true) == 8192);
static_assert(qfn::Q4Mtp64Rows(3, false) == 98304);
static_assert(qfn::Q4Mtp64Rows(3, true) == 32768);

void CheckQ4Mtp64() {
  for (unsigned mode : {1U, 2U, 3U}) {
    const auto lo = static_cast<std::int32_t>(qfn::Q4Mtp64Rows(mode, true));
    const auto hi = static_cast<std::int32_t>(qfn::Q4Mtp64Rows(mode, false));
    const auto ordinary = [](std::int32_t id) {
      return (id >= 0 && id < 98304) || id == 248100;
    };
    const auto compact = [&](std::int32_t id) {
      return qfn::Q4Mtp64Common(id, ordinary(id), mode);
    };
    std::vector<std::int32_t> ids{lo - 1, lo, hi - 1, hi, 120000, lo, 248100};
    qfn::MtpDraftVocab vocab(5);
    std::vector<std::int32_t> added;
    vocab.CatchUp(ids, compact, &added);
    Require(added == std::vector<std::int32_t>{lo, hi - 1, hi, 120000},
            "outlier order or duplicate");
    Require(!vocab.Quiet() && vocab.Q4Mtp64Room(),
            "paid outliers expanded head");
    for (auto prefix : {lo, hi}) {
      for (auto id : ids) {
        int hits = (id < prefix) + (id == 248100);
        for (auto row : vocab.rare())
          hits += row >= prefix && row == id;
        Require(hits == 1, "tabled duplicate altered top-k");
      }
    }
    ids.push_back(180000);
    vocab.CatchUp(ids, compact, nullptr);
    Require(!vocab.Q4Mtp64Room(), "saturation failed to disable the tier");
    added.clear();
    vocab.Reset();
    vocab.CatchUp(
        ids,
        [&](std::int32_t id) {
          return qfn::Q4Mtp64Common(id, ordinary(id), 0);
        },
        &added);
    Require(added.size() == (mode == 3 ? 3U : 2U), "stock table not restored");
  }
}

static_assert(qfn::MtpPrefixRows(2048, 248320, "32768", "65536") == 32768);
static_assert(qfn::MtpPrefixRows(2560, 248320, "32768", nullptr) == 98304);
static_assert(qfn::MtpPrefixRows(2048, 248320, nullptr, "65536") == 98304);
static_assert(qfn::MtpPrefixRows(2560, 248320, nullptr, "65536") == 65536);
static_assert(qfn::MtpPrefixRows(2560, 248320, nullptr, "32768") == 32768);
static_assert(qfn::MtpPrefixRows(2560, 248320, nullptr, "32768x") == 98304);
static_assert(qfn::MtpPrefixRows(2560, 248319, nullptr, "65536") == 98304);
static_assert(qfn::MtpPrefixRows(4096, 248320, "32768", "65536") == 98304);

int main() {
  try {
    CheckCommonText();
    CheckMissWindow();
    CheckCapacity();
    CheckReset();
    CheckEligibility();
    CheckQ4Mtp64();
    CheckDraftHeadPlan();
    CheckDraftHeadSwitch();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
