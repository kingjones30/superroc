#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/speculative/alternating_draft_backend.hpp"
#include "src/core/speculative/draft_chooser.hpp"

namespace {

using superroc::speculative::AlternatingDraftBackend;
using superroc::speculative::DraftChooser;
using superroc::speculative::DraftProposal;
using superroc::speculative::DraftTargetContext;
using superroc::speculative::IDraftBackend;
using superroc::speculative::IDraftBackendSnapshot;
using superroc::tokenization::TokenId;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

void TestChooser() {
  DraftChooser chooser({.probe_steps = 3, .ema_alpha = 1.0F});
  Expect(chooser.Choose() == 0 && !chooser.Probing(), "chooser starts on 0");
  chooser.Observe(0, 2);  // EMA0 = 2
  chooser.Observe(0, 2);
  Expect(chooser.Choose() == 0, "incumbent before probe cadence");
  chooser.Observe(0, 2);  // third proposer step arms the probe
  Expect(chooser.Probing() && chooser.Choose() == 1, "probe picks drafter 1");
  Expect(chooser.Incumbent() == 0, "incumbent unchanged during probe");
  chooser.Observe(1, 1);  // probe worse: stay on 0
  Expect(!chooser.Probing() && chooser.Incumbent() == 0,
         "worse probe keeps incumbent");
  Expect(chooser.Ema(1).has_value() && *chooser.Ema(1) == 1.0F,
         "probe seeds the other EMA");
  chooser.Observe(0, 2);
  chooser.Observe(0, 2);
  chooser.Observe(0, 2);
  Expect(chooser.Choose() == 1, "second probe armed");
  chooser.Observe(1, 5);  // probe better: switch
  Expect(chooser.Incumbent() == 1 && chooser.Choose() == 1,
         "better probe switches incumbent");
  chooser.Reset();
  Expect(chooser.Choose() == 0 && !chooser.Ema(0).has_value() &&
             !chooser.Ema(1).has_value(),
         "reset returns to the start");

  // Ties keep the incumbent; invalid config values fall back.
  DraftChooser tied({.probe_steps = 1, .ema_alpha = 0.0F});
  tied.Observe(0, 3);
  Expect(tied.Choose() == 1, "probe after one step");
  tied.Observe(1, 3);
  Expect(tied.Incumbent() == 0, "tie keeps the incumbent");
}

/// A child with the real backends' preconditions: feedback needs an
/// active proposal, appends must land exactly at the next position,
/// update rows queue while a proposal is active, and snapshots persist.
class FakeChild final : public IDraftBackend {
public:
  FakeChild(std::string name, std::size_t row_width,
            std::vector<std::uint32_t> taps,
            std::vector<TokenId> proposal_tokens)
      : name_(std::move(name)),
        row_width_(row_width),
        taps_(std::move(taps)),
        proposal_tokens_(std::move(proposal_tokens)) {}

  [[nodiscard]] std::string_view Name() const noexcept override {
    return name_;
  }
  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }
  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    return taps_;
  }
  [[nodiscard]] std::uint32_t TargetHistoryCapacity() const noexcept override {
    return capacity_;
  }
  [[nodiscard]] std::optional<std::uint32_t> TargetContextPosition()
      const noexcept override {
    return primed_ && !proposal_active_
               ? std::optional<std::uint32_t>(next_position_)
               : std::nullopt;
  }
  [[nodiscard]] bool PrimeTargetContext(
      const DraftTargetContext& context) override {
    if (context.hidden_size != row_width_ ||
        context.prompt_hidden_states.size() !=
            context.prompt_tokens.size() * row_width_) {
      return false;
    }
    primed_ = true;
    next_position_ += static_cast<std::uint32_t>(context.prompt_tokens.size());
    injected_position_ = next_position_;
    prime_rows_ = context.prompt_hidden_states.size() / row_width_;
    prime_first_ = context.prompt_hidden_states.empty()
                       ? 0.0F
                       : context.prompt_hidden_states.front();
    return true;
  }
  [[nodiscard]] bool AppendTargetContext(const DraftTargetContext& context,
                                         std::uint32_t position) override {
    // The real guards, combined: new rows land at the committed
    // frontier (MTP) which is also injected + queued (DFlash2 pending
    // accounting); a zero-token flush lands at either reading.
    const bool position_ok = position == next_position_ ||
                             position == injected_position_ + queued_rows_;
    if (!primed_ || proposal_active_ || !position_ok ||
        context.hidden_size != row_width_ ||
        context.prompt_hidden_states.size() !=
            context.prompt_tokens.size() * row_width_) {
      return false;
    }
    injected_position_ =
        position + static_cast<std::uint32_t>(context.prompt_tokens.size());
    queued_rows_ = 0;
    next_position_ = std::max(next_position_, injected_position_);
    appends_.push_back({std::vector<TokenId>(context.prompt_tokens.begin(),
                                             context.prompt_tokens.end()),
                        position,
                        context.prompt_hidden_states.size() / row_width_,
                        context.prompt_hidden_states.empty()
                            ? 0.0F
                            : context.prompt_hidden_states.front()});
    return true;
  }
  [[nodiscard]] DraftProposal Propose(std::span<const TokenId>,
                                      std::uint32_t current_pos,
                                      std::uint32_t max_tokens) override {
    if (!primed_ || proposal_active_ || current_pos != next_position_) {
      throw std::logic_error(name_ + " propose out of position");
    }
    DraftProposal proposal;
    proposal.start_pos = current_pos;
    const std::size_t count =
        std::min<std::size_t>(max_tokens, proposal_tokens_.size());
    proposal.tokens.assign(
        proposal_tokens_.begin(),
        proposal_tokens_.begin() + static_cast<std::ptrdiff_t>(count));
    proposal_active_ = !proposal.tokens.empty();
    queued_rows_ = 0;
    return proposal;
  }
  void UpdateTargetHidden(std::span<const float> hidden) override {
    if (hidden.size() != row_width_) {
      throw std::invalid_argument(name_ + " row width");
    }
    ++queued_rows_;
    if (queued_rows_ == 1) {
      last_first_ = hidden.front();
    }
  }
  void AcceptFeedback(std::span<const TokenId> accepted, TokenId) override {
    if (!proposal_active_) {
      throw std::logic_error(name_ + " feedback without a proposal");
    }
    feedbacks_.push_back(accepted.size());
    // Committed inputs are the current token plus the accepted drafts.
    next_position_ += static_cast<std::uint32_t>(accepted.size()) + 1;
    proposal_active_ = false;
  }

  struct FakeSnapshot final : IDraftBackendSnapshot {
    explicit FakeSnapshot(std::vector<std::uint8_t> bytes, bool primed,
                          std::uint32_t position)
        : bytes(std::move(bytes)), primed(primed), position(position) {}
    [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
      return bytes.size();
    }
    [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
      return bytes.size();
    }
    [[nodiscard]] std::size_t SerializePersistent(
        std::span<std::uint8_t> destination) const override {
      std::memcpy(destination.data(), bytes.data(), bytes.size());
      return bytes.size();
    }
    std::vector<std::uint8_t> bytes;
    bool primed{false};
    std::uint32_t position{0};
  };
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override {
    return name_.size();
  }
  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t) const override {
    return name_.size();
  }
  [[nodiscard]] std::unique_ptr<IDraftBackendSnapshot> Snapshot()
      const override {
    return std::make_unique<FakeSnapshot>(
        std::vector<std::uint8_t>(name_.begin(), name_.end()), primed_,
        next_position_);
  }
  void RestoreSnapshot(const IDraftBackendSnapshot& snapshot) override {
    const auto* fake = dynamic_cast<const FakeSnapshot*>(&snapshot);
    restored_ = fake != nullptr && fake->bytes.size() == name_.size();
    if (restored_) {
      primed_ = fake->primed;
      next_position_ = fake->position;
    }
  }
  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override {
    restored_ = payload.size() == name_.size() &&
                std::string(payload.begin(), payload.end()) == name_;
  }
  void Reset() noexcept override {
    primed_ = false;
    proposal_active_ = false;
    next_position_ = 0;
  }
  void BeginRequest() noexcept override { ++begin_requests_; }
  [[nodiscard]] bool CanStartInsidePrompt() const noexcept override {
    return starts_inside_;
  }

  struct Append {
    std::vector<TokenId> tokens;
    std::uint32_t position;
    std::size_t rows;
    float first;
  };
  std::string name_;
  std::size_t row_width_;
  std::uint32_t capacity_{0};
  std::vector<std::uint32_t> taps_;
  std::vector<TokenId> proposal_tokens_;
  bool primed_{false};
  bool proposal_active_{false};
  bool restored_{false};
  bool starts_inside_{false};
  std::uint32_t next_position_{0};
  std::uint32_t injected_position_{0};
  std::size_t queued_rows_{0};
  std::size_t prime_rows_{0};
  float prime_first_{0.0F};
  float last_first_{0.0F};
  std::vector<Append> appends_;
  std::vector<std::size_t> feedbacks_;
  int begin_requests_{0};
};

constexpr std::size_t kHidden = 4;
// Captured row for position p: layer slices in capture order
// {1, 3, 5} (taps {1, 5} plus final layer 3), each float tagged
// layer * 1000 + p * 10 + element.
std::vector<float> Row(std::uint32_t p) {
  std::vector<float> row;
  for (const std::uint32_t layer : {1U, 3U, 5U}) {
    for (std::size_t i = 0; i < kHidden; ++i) {
      row.push_back(static_cast<float>(layer * 1000 + p * 10 + i));
    }
  }
  return row;
}

std::vector<float> Rows(std::uint32_t first, std::uint32_t count) {
  std::vector<float> out;
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto row = Row(first + i);
    out.insert(out.end(), row.begin(), row.end());
  }
  return out;
}

void TestWrapper() {
  // Tap child: taps {1, 5}, width 2 * hidden. Final child: final layer
  // 3, width hidden. Capture union is {1, 3, 5}: the final layer sits
  // between the taps, so the tap rows need a real repack.
  auto tap_owner = std::make_unique<FakeChild>("tap", 2 * kHidden,
                                               std::vector<std::uint32_t>{1, 5},
                                               std::vector<TokenId>{20, 21});
  auto fin_owner = std::make_unique<FakeChild>("final", kHidden,
                                               std::vector<std::uint32_t>{},
                                               std::vector<TokenId>{30, 31});
  FakeChild* tap = tap_owner.get();
  FakeChild* fin = fin_owner.get();
  // Probe after a single proposer step, so step 2 below is a probe.
  // This test pins the round-1 per-step chooser explicitly: per-request
  // (the default) is covered by TestPerRequestChoice below.
  (void)::setenv("SUPERROC_PAIR_CHOICE", "per-step", 1);
  (void)::setenv("SUPERROC_DRAFT_CHOICE_PROBE_STEPS", "1", 1);
  AlternatingDraftBackend pair(std::move(tap_owner), std::move(fin_owner),
                               /*final_layer=*/3, kHidden);
  const auto ids = pair.TargetHiddenLayerIds();
  Expect(ids.size() == 3 && ids[0] == 1 && ids[1] == 3 && ids[2] == 5,
         "capture set is the sorted union");
  Expect(pair.CaptureWidth() == 3 * kHidden, "capture width");
  Expect(pair.TargetHistoryCapacity() == 0, "pair never skips prompt rows");

  // Prime 8 tokens: each child sees its own row layout.
  const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  const auto prime_rows = Rows(0, 8);
  Expect(pair.PrimeTargetContext({.prompt_tokens = prompt,
                                  .prompt_hidden_states = prime_rows,
                                  .hidden_size = 3 * kHidden,
                                  .first_token = 9}),
         "prime fans out");
  Expect(tap->prime_rows_ == 8 && fin->prime_rows_ == 8, "prime row counts");
  Expect(tap->prime_first_ == 1000.0F, "tap prime starts at layer 1");
  Expect(fin->prime_first_ == 3000.0F, "final prime starts at layer 3");

  // Step 1: child 0 proposes {20, 21}; verifier feeds 2 committed rows
  // (current + one accepted) and accepts 1. The bystander must be
  // appended [8, 20] at position 8; the proposer gets the feedback.
  const std::vector<TokenId> sequence{1, 2, 3, 4, 5, 6, 7, 8};
  auto proposal = pair.Propose(sequence, 8, 4);
  Expect(proposal.tokens.size() == 2 && proposal.tokens[0] == 20,
         "step 1 routed to the tap child");
  Expect(!pair.ProposalBypassesAdaptiveLength(), "step 1 is no probe");
  pair.UpdateTargetHidden(Row(8));
  pair.UpdateTargetHidden(Row(9));
  Expect(tap->queued_rows_ == 2 && tap->last_first_ == 1080.0F,
         "proposer got repacked tap rows");
  const TokenId accepted1[] = {20};
  pair.AcceptFeedback(accepted1, 42);
  Expect(tap->feedbacks_.size() == 1 && fin->feedbacks_.empty(),
         "feedback only to the proposer");
  Expect(fin->appends_.size() == 1 && fin->appends_[0].position == 8 &&
             fin->appends_[0].rows == 2 &&
             fin->appends_[0].tokens == std::vector<TokenId>({8, 20}) &&
             fin->appends_[0].first == 3080.0F,
         "bystander advanced by the committed span");
  Expect(tap->next_position_ == 10 && fin->next_position_ == 10,
         "both children at the committed position");
  Expect(tap->injected_position_ == 8,
         "tap rows stay pending after its own step (cancel frontier)");

  // Step 2 is the armed probe: the final child proposes {30, 31}. The
  // wrapper first flushes the tap bystander's backlog to the step
  // start (10), exactly as its own Propose would; this step's rows then
  // queue as pending, so at the step boundary the injected length is
  // the step start -- the position a cancellation rolls back to.
  const std::vector<TokenId> sequence2{1, 2, 3, 4, 5, 6, 7, 8, 20, 42};
  auto probe = pair.Propose(sequence2, 10, 4);
  Expect(probe.tokens.size() == 2 && probe.tokens[0] == 30,
         "step 2 routed to the final child");
  Expect(pair.ProposalBypassesAdaptiveLength(), "step 2 is a probe");
  Expect(tap->appends_.size() == 1 && tap->appends_[0].rows == 0 &&
             tap->appends_[0].position == 10 && tap->injected_position_ == 10,
         "probe flushed the tap backlog to the step start");
  pair.UpdateTargetHidden(Row(10));
  pair.UpdateTargetHidden(Row(11));
  pair.UpdateTargetHidden(Row(12));
  Expect(fin->queued_rows_ == 3 && fin->last_first_ == 3100.0F,
         "probe proposer got final-layer rows");
  Expect(tap->queued_rows_ == 3, "tap bystander queued this step's rows");
  const TokenId accepted2[] = {30, 31};
  pair.AcceptFeedback(accepted2, 43);
  Expect(fin->feedbacks_.size() == 1, "probe feedback to the proposer");
  Expect(tap->injected_position_ == 10 && fin->next_position_ == 13,
         "injected length stays at the step start after the step");

  // Target-only appends fan out with repacking and keep both positions.
  const std::vector<TokenId> more{43};
  const auto more_rows = Rows(13, 1);
  Expect(pair.AppendTargetContext({.prompt_tokens = more,
                                   .prompt_hidden_states = more_rows,
                                   .hidden_size = 3 * kHidden,
                                   .first_token = 44},
                                  13),
         "target-only append fans out");
  Expect(tap->next_position_ == 14 && fin->next_position_ == 14,
         "append advanced both");
  Expect(tap->appends_.back().first == 1130.0F, "tap append rows repacked");
  Expect(fin->appends_.back().first == 3130.0F, "final append rows repacked");

  // Snapshot: sizes compose, persistent payload round-trips per child.
  Expect(pair.SnapshotPayloadBytes() == 20 + 3 + 5, "snapshot byte count");
  auto snapshot = pair.Snapshot();
  Expect(snapshot->PayloadBytes() == 28, "snapshot payload bytes");
  std::vector<std::uint8_t> payload(snapshot->PersistentPayloadBytes());
  Expect(snapshot->SerializePersistent(payload) == payload.size(),
         "persistent serialize fills the destination");
  pair.RestorePersistentSnapshot(payload);
  Expect(tap->restored_ && fin->restored_, "persistent restore per child");
  auto snapshot2 = pair.Snapshot();
  pair.RestoreSnapshot(*snapshot2);
  Expect(tap->restored_ && fin->restored_, "snapshot restore per child");

  // A short row must be refused, not sliced.
  bool threw = false;
  try {
    pair.UpdateTargetHidden(std::span<const float>{});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "bad row width throws");

  pair.BeginRequest();
  Expect(tap->begin_requests_ == 1 && fin->begin_requests_ == 1,
         "BeginRequest fans out without Reset");
  pair.Reset();
  Expect(!tap->primed_ && !fin->primed_, "Reset fans out");
}

// Rows in the chosen child's own layout: the tap child's two layers
// (layers 1 and 5) or the final child's one layer (layer 3).
std::vector<float> ChildRows(std::uint32_t first, std::uint32_t count,
                             std::size_t width) {
  std::vector<float> out;
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::uint32_t p = first + i;
    for (const std::uint32_t layer : width == 2 * kHidden
                                         ? std::vector<std::uint32_t>{1U, 5U}
                                         : std::vector<std::uint32_t>{3U}) {
      for (std::size_t e = 0; e < kHidden; ++e) {
        out.push_back(static_cast<float>(layer * 1000 + p * 10 + e));
      }
    }
  }
  return out;
}

void TestPerRequestChoice() {
  // Per-request is the default; a small threshold makes the rule testable.
  (void)::unsetenv("SUPERROC_PAIR_CHOICE");
  (void)::setenv("SUPERROC_PAIR_MTP_MIN_PROMPT", "100", 1);
  auto tap_owner = std::make_unique<FakeChild>("tap", 2 * kHidden,
                                               std::vector<std::uint32_t>{1, 5},
                                               std::vector<TokenId>{20, 21});
  auto fin_owner = std::make_unique<FakeChild>("final", kHidden,
                                               std::vector<std::uint32_t>{},
                                               std::vector<TokenId>{30, 31});
  tap_owner->capacity_ = 7;
  FakeChild* tap = tap_owner.get();
  FakeChild* fin = fin_owner.get();
  AlternatingDraftBackend pair(std::move(tap_owner), std::move(fin_owner),
                               /*final_layer=*/3, kHidden);

  // Unlatched answers are the round-1 union, both children active.
  auto ids = pair.TargetHiddenLayerIds();
  Expect(ids.size() == 3, "unlatched capture set is the union");
  Expect(pair.TargetHistoryCapacity() == 0, "unlatched never skips");
  Expect(pair.ChildActiveThisRequest(0) && pair.ChildActiveThisRequest(1),
         "unlatched runs both children");
  tap->starts_inside_ = true;
  Expect(!pair.CanStartInsidePrompt(),
         "both children have to take a prompt up in the middle");

  // Short prompt -> the tap child; capture and window follow it alone.
  pair.SetRequestPromptTokens(99, 0);
  ids = pair.TargetHiddenLayerIds();
  Expect(ids.size() == 2 && ids[0] == 1 && ids[1] == 5,
         "short prompt captures the tap child's taps");
  Expect(pair.TargetHistoryCapacity() == 7, "tap child's window applies");
  Expect(pair.ChildActiveThisRequest(0) && !pair.ChildActiveThisRequest(1),
         "short prompt runs the tap child only");
  Expect(pair.CanStartInsidePrompt(), "then its answer counts");
  const std::vector<TokenId> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  Expect(pair.PrimeTargetContext(
             {.prompt_tokens = prompt,
              .prompt_hidden_states = ChildRows(0, 8, 2 * kHidden),
              .hidden_size = 2 * kHidden,
              .first_token = 9}),
         "latched prime forwards unchanged");
  Expect(tap->prime_rows_ == 8 && !fin->primed_,
         "latched prime feeds one child");
  auto proposal = pair.Propose(prompt, 8, 4);
  Expect(proposal.tokens.size() == 2 && proposal.tokens[0] == 20,
         "latched propose routes to the tap child");
  const std::vector<float> row = ChildRows(8, 1, 2 * kHidden);
  pair.UpdateTargetHidden(row);
  Expect(tap->queued_rows_ == 1, "latched rows go to the tap child");
  const TokenId accepted[] = {20};
  pair.AcceptFeedback(accepted, 42);
  Expect(tap->feedbacks_.size() == 1 && fin->feedbacks_.empty() &&
             fin->appends_.empty(),
         "latched feedback feeds one child, no bystander upkeep");
  Expect(!pair.ProposalBypassesAdaptiveLength(), "no probes when latched");

  // The verifier's Prime resets the draft state right after the serving
  // state fixed this request's child; the latch must survive that reset
  // or the request's decode falls to the per-step chooser.
  pair.Reset();
  ids = pair.TargetHiddenLayerIds();
  Expect(ids.size() == 2, "latch survives the pre-prime reset");
  Expect(pair.PrimeTargetContext(
             {.prompt_tokens = prompt,
              .prompt_hidden_states = ChildRows(0, 8, 2 * kHidden),
              .hidden_size = 2 * kHidden,
              .first_token = 9}),
         "re-prime after the reset feeds the latched child");
  Expect(tap->prime_rows_ == 8 && !fin->primed_,
         "pre-prime reset keeps the one-child capture");
  proposal = pair.Propose(prompt, 8, 4);
  Expect(proposal.tokens.size() == 2 && proposal.tokens[0] == 20,
         "decode stays latched after the pre-prime reset");
  // Consume the proposal so both children sit in sync at 10 again (the
  // sticky check below relies on that premise).
  pair.UpdateTargetHidden(ChildRows(8, 1, 2 * kHidden));
  const TokenId accepted3[] = {20};
  pair.AcceptFeedback(accepted3, 44);
  Expect(tap->next_position_ == 10, "regression block commits to 10");

  // BeginRequest keeps the latch (a passless request inherits the same
  // prompt's choice); a pass with a total re-latches.
  pair.BeginRequest();
  ids = pair.TargetHiddenLayerIds();
  Expect(ids.size() == 2, "passless request inherits the latch");
  pair.SetRequestPromptTokens(101, 0);
  ids = pair.TargetHiddenLayerIds();
  Expect(ids.empty(), "long prompt captures the final layer only");
  Expect(pair.TargetHistoryCapacity() == 0, "final child never skips");
  Expect(!pair.ChildActiveThisRequest(0) && pair.ChildActiveThisRequest(1),
         "long prompt runs the final child only");
  Expect(!pair.CanStartInsidePrompt(), "and there the final child's");
  tap->prime_rows_ = 0;  // proves the next prime reaches the final child only
  Expect(
      pair.PrimeTargetContext({.prompt_tokens = prompt,
                               .prompt_hidden_states = ChildRows(0, 8, kHidden),
                               .hidden_size = kHidden,
                               .first_token = 9}),
      "final prime forwards unchanged");
  Expect(fin->prime_rows_ == 8 && tap->prime_rows_ == 0,
         "final prime feeds the final child only");
  proposal = pair.Propose(prompt, 8, 4);
  Expect(proposal.tokens.size() == 2 && proposal.tokens[0] == 30,
         "long prompt routes to the final child");
  pair.UpdateTargetHidden(ChildRows(8, 1, kHidden));
  const TokenId accepted2[] = {30};
  pair.AcceptFeedback(accepted2, 43);
  Expect(fin->feedbacks_.size() == 1 && tap->feedbacks_.size() == 2,
         "final child gets its own feedback");

  // Total 0 keeps the live latch; the threshold boundary itself goes to
  // the final child (the rule is >=).
  (void)pair.SetRequestPromptTokens(0, 55);
  Expect(pair.TargetHiddenLayerIds().empty(),
         "unknown total keeps the live latch");
  pair.SetRequestPromptTokens(100, 0);
  Expect(pair.TargetHiddenLayerIds().empty(),
         "threshold boundary chooses the final child");
  // Sticky, no wrongful flip: both children are in sync at 10, so the
  // rule child keeps the request even though the other could serve it.
  pair.SetRequestPromptTokens(101, 10);
  Expect(pair.TargetHiddenLayerIds().empty(),
         "in-sync rule child keeps the request");
  // Push the final child ahead (12 > 10) and restore: the latch follows
  // the restored entry's drafting child, not the live one.
  Expect(pair.AppendTargetContext(
             {.prompt_tokens = std::vector<TokenId>{44, 45},
              .prompt_hidden_states = ChildRows(10, 2, kHidden),
              .hidden_size = kHidden,
              .first_token = 46},
             10),
         "final child advances");
  auto restored = pair.Snapshot();
  pair.Reset();
  // Reset keeps the request latch (Prime resets the draft state right
  // after the serving state fixed the request's child); the latch stays
  // with the final child until the next pass re-derives it.
  Expect(pair.TargetHiddenLayerIds().empty(), "reset keeps the request latch");
  pair.SetRequestPromptTokens(50, 0);
  Expect(pair.TargetHiddenLayerIds().size() == 2,
         "fresh short prompt latches the tap child");
  pair.RestoreSnapshot(*restored);
  Expect(pair.TargetHiddenLayerIds().empty(),
         "restore re-derives the entry's drafting child");

  // Fallback: after a reset the rule's child is cold at a cached prefix;
  // the in-sync child keeps the request.
  const std::size_t appends_before_fallback = fin->appends_.size();
  pair.Reset();
  // The restore latched the final child; Reset keeps that latch.
  Expect(pair.TargetHiddenLayerIds().empty(), "reset keeps the restored latch");
  pair.SetRequestPromptTokens(50, 0);
  Expect(pair.PrimeTargetContext(
             {.prompt_tokens = prompt,
              .prompt_hidden_states = ChildRows(0, 8, 2 * kHidden),
              .hidden_size = 2 * kHidden,
              .first_token = 9}),
         "fresh request primes the rule child");
  (void)pair.Propose(prompt, 8, 4);
  pair.UpdateTargetHidden(ChildRows(8, 1, 2 * kHidden));
  pair.AcceptFeedback(accepted, 42);
  Expect(tap->next_position_ == 10, "tap child committed to 10");
  pair.BeginRequest();
  // Rule says the final child (101 >= 100) at position 10, but only the
  // tap child can consume a pass there: it keeps the request.
  pair.SetRequestPromptTokens(101, 10);
  ids = pair.TargetHiddenLayerIds();
  Expect(ids.size() == 2, "out-of-sync rule child falls back");
  Expect(pair.AppendTargetContext(
             {.prompt_tokens = std::vector<TokenId>{9, 20},
              .prompt_hidden_states = ChildRows(9, 2, 2 * kHidden),
              .hidden_size = 2 * kHidden,
              .first_token = 44},
             10),
         "fallback append feeds the in-sync child");
  Expect(tap->appends_.size() == 1 &&
             fin->appends_.size() == appends_before_fallback,
         "no rows reach the idle child");

  // per-step ignores the rule and keeps the union.
  (void)::setenv("SUPERROC_PAIR_CHOICE", "per-step", 1);
  auto step_tap = std::make_unique<FakeChild>("tap", 2 * kHidden,
                                              std::vector<std::uint32_t>{1, 5},
                                              std::vector<TokenId>{20, 21});
  auto step_fin = std::make_unique<FakeChild>("final", kHidden,
                                              std::vector<std::uint32_t>{},
                                              std::vector<TokenId>{30, 31});
  AlternatingDraftBackend step_pair(std::move(step_tap), std::move(step_fin), 3,
                                    kHidden);
  step_pair.SetRequestPromptTokens(101, 0);
  Expect(step_pair.TargetHiddenLayerIds().size() == 3,
         "per-step keeps the union");
  Expect(step_pair.ChildActiveThisRequest(0) &&
             step_pair.ChildActiveThisRequest(1),
         "per-step runs both children");
  (void)::unsetenv("SUPERROC_PAIR_CHOICE");
}

}  // namespace

int main() {
  try {
    TestChooser();
    TestWrapper();
    TestPerRequestChoice();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "alternating draft backend test passed\n";
  return 0;
}
