#ifndef SUPERROC_CORE_SPECULATIVE_ALTERNATING_DRAFT_BACKEND_HPP_
#define SUPERROC_CORE_SPECULATIVE_ALTERNATING_DRAFT_BACKEND_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/core/speculative/draft_chooser.hpp"
#include "src/core/speculative/request_draft_choice.hpp"

namespace superroc::speculative {

/// Serve's disk-cache identity needs the pair's choice mode without the
/// instance: `SUPERROC_PAIR_CHOICE=per-step` is the round-1 chooser, every
/// other value (and unset) is per-request. Like every other engine switch,
/// the environment is constant for the process; both readers see the same
/// value.
[[nodiscard]] inline bool PairChoiceIsPerRequest() {
  const char* value = ::superroc::core::GetEnv("SUPERROC_PAIR_CHOICE");
  return !(value != nullptr && std::string_view(value) == "per-step");
}

/// Runs two draft backends against one target and lets a DraftChooser
/// pick the proposer per step. Child 0 is the tap-fed drafter (its rows
/// are `TargetHiddenLayerIds` slices), child 1 the final-hidden drafter
/// (its rows are the final layer's slice). Verification is the caller's,
/// so output is whatever the target verifies, as with either child alone.
///
/// Bystander upkeep differs per child because their cancellation
/// contracts do: the tap-fed child only queues committed rows through
/// UpdateTargetHidden (injected at its next proposal, so a cancel still
/// finds its pre-step frontier), while the final-hidden child is advanced
/// eagerly with AppendTargetContext at feedback time (its cancel path
/// rewinds). Neither child ever sees feedback for a proposal it did not
/// make.
class AlternatingDraftBackend final : public IDraftBackend {
public:
  /// `tap_child` consumes TargetHiddenLayerIds rows; `final_child`
  /// consumes final-layer rows. `final_layer` is the target's last layer
  /// index, added to the capture set when the tap child does not already
  /// tap it. `hidden_size` is the target's per-layer row width.
  AlternatingDraftBackend(std::unique_ptr<IDraftBackend> tap_child,
                          std::unique_ptr<IDraftBackend> final_child,
                          std::uint32_t final_layer, std::size_t hidden_size)
      : children_{std::move(tap_child), std::move(final_child)},
        hidden_size_(hidden_size),
        chooser_(ReadChooserConfig()),
        per_step_(!PairChoiceIsPerRequest()),
        mtp_min_prompt_(ReadMtpMinPrompt()),
        name_("Alternating+" + std::string(children_[0]->Name()) + "+" +
              std::string(children_[1]->Name())) {
    const auto taps = children_[0]->TargetHiddenLayerIds();
    layer_ids_.assign(taps.begin(), taps.end());
    tap_count_ = layer_ids_.size();
    if (std::find(layer_ids_.begin(), layer_ids_.end(), final_layer) ==
        layer_ids_.end()) {
      layer_ids_.push_back(final_layer);
      std::sort(layer_ids_.begin(), layer_ids_.end());
    }
    final_index_ = static_cast<std::size_t>(
        std::find(layer_ids_.begin(), layer_ids_.end(), final_layer) -
        layer_ids_.begin());
  }

  [[nodiscard]] std::string_view Name() const noexcept override {
    return name_;
  }

  /// Rows in one captured buffer row, in layer_ids_ order.
  [[nodiscard]] std::size_t CaptureWidth() const noexcept {
    return layer_ids_.size() * hidden_size_;
  }

  [[nodiscard]] DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override {
    if (latched_) {
      last_proposer_child_ = request_child_;
      return children_[request_child_]->Propose(prompt_tokens, current_pos,
                                                max_tokens);
    }
    BeginStep(prompt_tokens, current_pos);
    last_proposer_child_ = step_child_;
    DraftProposal proposal;
    try {
      FlushTapChild();
      proposal = Active()->Propose(prompt_tokens, current_pos, max_tokens);
    } catch (...) {
      ClearStep();
      throw;
    }
    FinishProposal(proposal);
    return proposal;
  }

  [[nodiscard]] DraftProposal ProposeSampled(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) override {
    if (latched_) {
      last_proposer_child_ = request_child_;
      return children_[request_child_]->ProposeSampled(
          prompt_tokens, current_pos, max_tokens, temperature, rng_state);
    }
    BeginStep(prompt_tokens, current_pos);
    last_proposer_child_ = step_child_;
    DraftProposal proposal;
    try {
      FlushTapChild();
      proposal = Active()->ProposeSampled(prompt_tokens, current_pos,
                                          max_tokens, temperature, rng_state);
    } catch (...) {
      ClearStep();
      throw;
    }
    FinishProposal(proposal);
    return proposal;
  }

  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return children_[0]->SupportsSampledProposals() &&
           children_[1]->SupportsSampledProposals();
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] bool CanStartInsidePrompt() const noexcept override {
    return latched_ ? children_[request_child_]->CanStartInsidePrompt()
                    : children_[0]->CanStartInsidePrompt() &&
                          children_[1]->CanStartInsidePrompt();
  }

  [[nodiscard]] std::uint32_t TargetHistoryCapacity() const noexcept override {
    // Unlatched: zero, no prompt chunk may be skipped, because the
    // final-hidden child needs a captured row for every token. Latched:
    // the chosen child's own window.
    return latched_ ? children_[request_child_]->TargetHistoryCapacity() : 0U;
  }

  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    if (latched_) {
      return children_[request_child_]->TargetHiddenLayerIds();
    }
    return layer_ids_;
  }

  /// True when `child` (0 or 1) is active for the current request. Both are
  /// active while unlatched or in per-step mode; a latched request runs one.
  [[nodiscard]] bool ChildActiveThisRequest(
      std::uint32_t child) const noexcept {
    return !latched_ || (child & 1U) == request_child_;
  }

  /// Fixes this request's drafter from the templated prompt total before the
  /// request's first prompt pass (the serving state calls this with the
  /// request's full token count and the position the pass starts at; the
  /// runner hands passes a prompt truncated at the next checkpoint, so the
  /// total cannot be read from the pass span). The rule: total >=
  /// SUPERROC_PAIR_MTP_MIN_PROMPT -> the final child, else the tap child. A
  /// pass at a nonzero position additionally needs its child in sync there;
  /// rows an idle child missed cannot be recovered without reprocessing the
  /// cached prefix, so the in-sync child takes the request.
  void SetRequestPromptTokens(std::uint32_t total_prompt_tokens,
                              std::uint32_t prefix_position) noexcept {
    if (per_step_ || total_prompt_tokens == 0) {
      if (TraceEnabled() && !per_step_) {
        std::fprintf(stderr, "[PairLatch] keep latched=%d child=%u total=0\n",
                     latched_ ? 1 : 0, request_child_);
      }
      return;  // per-step keeps the chooser; unknown total keeps the latch.
    }
    const auto [chosen, fell_back] = SelectRequestChild(
        total_prompt_tokens, mtp_min_prompt_, prefix_position,
        prefix_position == 0 || InSyncAt(0, prefix_position),
        prefix_position == 0 || InSyncAt(1, prefix_position));
    latched_ = true;
    request_child_ = chosen;
    if (TraceEnabled()) {
      std::fprintf(stderr,
                   "[PairLatch] set total=%u prefix=%u child=%u "
                   "fallback=%d\n",
                   total_prompt_tokens, prefix_position, chosen,
                   fell_back ? 1 : 0);
    }
  }

  [[nodiscard]] bool SupportsDeviceTargetHidden() const noexcept override {
    return false;
  }

  [[nodiscard]] bool PrimeTargetContext(
      const DraftTargetContext& context) override {
    if (latched_) {
      // The pass captured this child's own layout; no repack, one child.
      return children_[request_child_]->PrimeTargetContext(context);
    }
    ClearStep();
    const auto parts = SplitRows(context);
    if (!parts.has_value()) {
      return false;
    }
    DraftTargetContext tap = context;
    tap.prompt_hidden_states = parts->tap_rows;
    tap.hidden_size = parts->tap_width;
    tap.hidden_device = nullptr;
    DraftTargetContext fin = context;
    fin.prompt_hidden_states = parts->final_rows;
    fin.hidden_size = hidden_size_;
    fin.hidden_device = nullptr;
    return children_[0]->PrimeTargetContext(tap) &&
           children_[1]->PrimeTargetContext(fin);
  }

  [[nodiscard]] bool AppendTargetContext(const DraftTargetContext& context,
                                         std::uint32_t position) override {
    if (latched_) {
      return children_[request_child_]->AppendTargetContext(context, position);
    }
    ClearStep();
    const auto parts = SplitRows(context);
    if (!parts.has_value()) {
      return false;
    }
    DraftTargetContext tap = context;
    tap.prompt_hidden_states = parts->tap_rows;
    tap.hidden_size = parts->tap_width;
    tap.hidden_device = nullptr;
    DraftTargetContext fin = context;
    fin.prompt_hidden_states = parts->final_rows;
    fin.hidden_size = hidden_size_;
    fin.hidden_device = nullptr;
    return children_[0]->AppendTargetContext(tap, position) &&
           children_[1]->AppendTargetContext(fin, position);
  }

  void UpdateTargetHidden(std::span<const float> hidden) override {
    if (latched_) {
      children_[request_child_]->UpdateTargetHidden(hidden);
      return;
    }
    if (hidden.size() != CaptureWidth()) {
      throw std::invalid_argument(
          "alternating draft target feature width is invalid");
    }
    if (!step_active_) {
      throw std::logic_error(
          "alternating draft target row arrived outside a proposal");
    }
    RowSlices slices = SliceRow(hidden);
    // The proposer consumes its rows now. The tap-fed bystander also
    // takes its rows now: its backend only queues them as pending, so
    // its cancellation frontier stays at the pre-step position. The
    // final-hidden bystander's rows wait in step_final_rows_ for the
    // eager append at feedback time.
    Active()->UpdateTargetHidden(step_child_ == 0 ? slices.tap : slices.fin);
    if (step_child_ == 1) {
      children_[0]->UpdateTargetHidden(slices.tap);
    } else {
      step_final_rows_.insert(step_final_rows_.end(), slices.fin.begin(),
                              slices.fin.end());
      ++step_rows_;
    }
  }

  void AcceptFeedback(std::span<const tokenization::TokenId> accepted,
                      tokenization::TokenId correction_token) override {
    if (latched_) {
      children_[request_child_]->AcceptFeedback(accepted, correction_token);
      return;
    }
    if (!step_active_ || accepted.size() > step_tokens_.size()) {
      throw std::logic_error("alternating draft proposal feedback is invalid");
    }
    if (step_child_ == 0) {
      if (step_rows_ != accepted.size() + 1) {
        throw std::logic_error(
            "alternating draft bystander rows do not match the commit");
      }
      std::vector<tokenization::TokenId> rows;
      rows.reserve(accepted.size() + 1);
      rows.push_back(step_input_);
      rows.insert(rows.end(), accepted.begin(), accepted.end());
      if (!children_[1]->AppendTargetContext(
              {.prompt_tokens = rows,
               .prompt_hidden_states = step_final_rows_,
               .hidden_size = hidden_size_,
               .first_token = correction_token},
              step_position_)) {
        throw std::runtime_error(
            "alternating draft failed to advance the bystander drafter");
      }
    }
    children_[step_child_]->AcceptFeedback(accepted, correction_token);
    chooser_.Observe(step_child_, static_cast<std::uint32_t>(accepted.size()));
    ClearStep();
  }

  void SetRepeatable(bool repeatable) noexcept override {
    children_[0]->SetRepeatable(repeatable);
    children_[1]->SetRepeatable(repeatable);
  }
  void SetAdaptiveDraftLimit(std::uint32_t limit) noexcept override {
    children_[0]->SetAdaptiveDraftLimit(limit);
    children_[1]->SetAdaptiveDraftLimit(limit);
  }
  void SetTargetRowLimit(std::uint32_t rows) noexcept override {
    children_[0]->SetTargetRowLimit(rows);
    children_[1]->SetTargetRowLimit(rows);
  }
  void SetWideCheck(const WideCheck& check) noexcept override {
    children_[0]->SetWideCheck(check);
    children_[1]->SetWideCheck(check);
  }
  [[nodiscard]] bool ProposalBypassesAdaptiveLength() const noexcept override {
    return step_active_ && step_probe_;
  }

  [[nodiscard]] std::uint32_t LastProposerChild() const noexcept override {
    return last_proposer_child_;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override {
    return kHeaderBytes + children_[0]->SnapshotPayloadBytes() +
           children_[1]->SnapshotPayloadBytes();
  }
  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t position) const override {
    if (latched_) {
      // The active child reaches `position`; the idle child keeps its own
      // (stale) state, so its payload is its current bytes, unchanged by
      // the pass. This keeps the reservation equal to the object the pass
      // will build, which the caller's equality check requires.
      const auto active =
          children_[request_child_]->SnapshotPayloadBytesAt(position);
      if (!active.has_value()) {
        return std::nullopt;
      }
      return kHeaderBytes + *active +
             children_[1U - request_child_]->SnapshotPayloadBytes();
    }
    const auto first = children_[0]->SnapshotPayloadBytesAt(position);
    const auto second = children_[1]->SnapshotPayloadBytesAt(position);
    if (!first.has_value() || !second.has_value()) {
      return std::nullopt;
    }
    return kHeaderBytes + *first + *second;
  }
  [[nodiscard]] std::unique_ptr<IDraftBackendSnapshot> Snapshot()
      const override {
    return std::make_unique<PairSnapshot>(children_[0]->Snapshot(),
                                          children_[1]->Snapshot());
  }
  void RestoreSnapshot(const IDraftBackendSnapshot& snapshot) override {
    const auto* pair = dynamic_cast<const PairSnapshot*>(&snapshot);
    if (pair == nullptr) {
      throw std::invalid_argument(
          "alternating draft snapshot has the wrong type");
    }
    ClearStep();
    children_[0]->RestoreSnapshot(*pair->first_);
    children_[1]->RestoreSnapshot(*pair->second_);
    RelatchAfterRestore();
  }
  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override {
    const auto parts = ParsePersistent(payload);
    ClearStep();
    children_[0]->RestorePersistentSnapshot(parts.first);
    children_[1]->RestorePersistentSnapshot(parts.second);
    RelatchAfterRestore();
  }

  void Reset() noexcept override {
    ClearStep();
    chooser_.Reset();
    // The latch is request metadata, fixed before the pass that is about
    // to re-prime: the verifier's Prime resets the draft state right
    // after the serving state set this request's child, so clearing the
    // latch here would hand every single-pass request to the per-step
    // chooser. Every pass re-derives the latch (the serving state calls
    // SetRequestPromptTokens before each one) and a restore re-derives
    // it from the children's positions.
    children_[0]->Reset();
    children_[1]->Reset();
  }
  void BeginRequest() noexcept override {
    // Keeps the latch: a passless request (identical cached prompt) inherits
    // the same choice and the matching capture layout. The next prompt pass
    // re-latches from its own total.
    ClearStep();
    chooser_.Reset();
    children_[0]->BeginRequest();
    children_[1]->BeginRequest();
  }

private:
  // Persistent layout: magic "ALT1", u64 first length, u64 second
  // length, then the two child payloads in order.
  static constexpr std::size_t kHeaderBytes = 4 + 8 + 8;

  class PairSnapshot final : public IDraftBackendSnapshot {
  public:
    PairSnapshot(std::unique_ptr<IDraftBackendSnapshot> first,
                 std::unique_ptr<IDraftBackendSnapshot> second)
        : first_(std::move(first)), second_(std::move(second)) {}
    [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
      return kHeaderBytes + first_->PayloadBytes() + second_->PayloadBytes();
    }
    [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
      return kHeaderBytes + first_->PersistentPayloadBytes() +
             second_->PersistentPayloadBytes();
    }
    [[nodiscard]] std::size_t SerializePersistent(
        std::span<std::uint8_t> destination) const override {
      const std::size_t first_bytes = first_->PersistentPayloadBytes();
      const std::size_t second_bytes = second_->PersistentPayloadBytes();
      if (destination.size() != kHeaderBytes + first_bytes + second_bytes) {
        throw std::invalid_argument(
            "alternating draft persistent destination is the wrong size");
      }
      std::memcpy(destination.data(), "ALT1", 4);
      WriteU64(destination.subspan(4, 8), first_bytes);
      WriteU64(destination.subspan(12, 8), second_bytes);
      std::size_t written = kHeaderBytes;
      written += first_->SerializePersistent(
          destination.subspan(written, first_bytes));
      written += second_->SerializePersistent(
          destination.subspan(written, second_bytes));
      return written;
    }
    std::unique_ptr<IDraftBackendSnapshot> first_;
    std::unique_ptr<IDraftBackendSnapshot> second_;
  };

  struct RowSlices {
    std::span<const float> tap;
    std::span<const float> fin;
  };
  struct SplitBuffer {
    std::vector<float> tap_storage;
    std::vector<float> final_storage;
    std::span<const float> tap_rows;
    std::span<const float> final_rows;
    std::size_t tap_width{0};
  };

  static void WriteU64(std::span<std::uint8_t> out, std::uint64_t value) {
    for (std::size_t i = 0; i < 8; ++i) {
      out[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
    }
  }
  static std::uint64_t ReadU64(std::span<const std::uint8_t> in) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < 8; ++i) {
      value |= static_cast<std::uint64_t>(in[i]) << (8 * i);
    }
    return value;
  }

  static DraftChooserConfig ReadChooserConfig() {
    DraftChooserConfig config;
    if (const char* e =
            ::superroc::core::GetEnv("SUPERROC_DRAFT_CHOICE_PROBE_STEPS");
        e != nullptr && *e != '\0') {
      const long value = std::strtol(e, nullptr, 10);
      if (value >= 1 && value <= 100000) {
        config.probe_steps = static_cast<std::uint32_t>(value);
      }
    }
    if (const char* e = ::superroc::core::GetEnv("SUPERROC_DRAFT_CHOICE_EMA");
        e != nullptr && *e != '\0') {
      const float value = std::strtof(e, nullptr);
      if (value > 0.0F && value <= 1.0F) {
        config.ema_alpha = value;
      }
    }
    return config;
  }

  static std::uint32_t ReadMtpMinPrompt() {
    if (const char* e =
            ::superroc::core::GetEnv("SUPERROC_PAIR_MTP_MIN_PROMPT");
        e != nullptr && *e != '\0') {
      const long value = std::strtol(e, nullptr, 10);
      if (value >= 1 && value <= 100000000L) {
        return static_cast<std::uint32_t>(value);
      }
    }
    // The measured crossover: the two drafters tie at ~1.5K prompt tokens
    // and the MTP head leads from ~2.5K on, while DFlash2 keeps the code
    // prompts (~40 tokens) by a wide margin.
    return 2048;
  }

  /// The same switch as the verifier's [DraftStep] rows: latch and chooser
  /// decisions print to stderr for the parity diff. Off by default.
  [[nodiscard]] static bool TraceEnabled() {
    static const bool on =
        ::superroc::core::GetEnv("SUPERROC_DRAFT_STEP_TRACE") != nullptr;
    return on;
  }

  [[nodiscard]] bool InSyncAt(std::uint32_t child,
                              std::uint32_t position) const noexcept {
    const auto sync = children_[child & 1U]->TargetContextPosition();
    return sync.has_value() && *sync == position;
  }

  // A restored pair entry was written by the request that drafted it: its
  // chosen child sits at the entry's boundary, the idle child below it or
  // cold. Per-request mode re-derives the latch from that, so a pooled
  // state never keeps a stale choice across a restore (the verifier
  // restores the draft before reading the capture set, so the staged
  // layer ids match). Equal or unknown positions keep the live latch.
  void RelatchAfterRestore() noexcept {
    if (per_step_) {
      return;
    }
    const auto first = children_[0]->TargetContextPosition();
    const auto second = children_[1]->TargetContextPosition();
    if (first.has_value() && (!second.has_value() || *first > *second)) {
      latched_ = true;
      request_child_ = 0;
    } else if (second.has_value() && (!first.has_value() || *second > *first)) {
      latched_ = true;
      request_child_ = 1;
    }
    if (TraceEnabled()) {
      std::fprintf(stderr,
                   "[PairLatch] restore first=%lld second=%lld latched=%d "
                   "child=%u\n",
                   first.has_value() ? static_cast<long long>(*first) : -1LL,
                   second.has_value() ? static_cast<long long>(*second) : -1LL,
                   latched_ ? 1 : 0, request_child_);
    }
  }

  [[nodiscard]] IDraftBackend* Active() noexcept {
    return children_[step_child_].get();
  }

  void BeginStep(std::span<const tokenization::TokenId> prompt_tokens,
                 std::uint32_t current_pos) {
    if (step_active_) {
      throw std::logic_error("alternating draft proposal is already active");
    }
    step_child_ = chooser_.Choose();
    step_probe_ = chooser_.Probing();
    if (TraceEnabled()) {
      std::fprintf(stderr, "[PairChoose] pos=%u child=%u probe=%d\n",
                   current_pos, step_child_, step_probe_ ? 1 : 0);
    }
    step_position_ = current_pos;
    step_input_ =
        prompt_tokens.empty() ? tokenization::TokenId{0} : prompt_tokens.back();
    step_tokens_.clear();
    step_final_rows_.clear();
    step_rows_ = 0;
    step_active_ = true;
  }

  void ClearStep() noexcept {
    step_active_ = false;
    step_probe_ = false;
    step_tokens_.clear();
    step_final_rows_.clear();
    step_rows_ = 0;
  }

  // When the final-hidden child proposes, first flush the tap child's
  // queued rows up to this step's start, exactly as its own Propose
  // would. A zero-token append runs that injection and nothing else,
  // so at every step boundary the tap child's injected length is the
  // last step's start -- the position serve cancellation rolls back to.
  void FlushTapChild() {
    if (step_child_ != 1) {
      return;
    }
    if (!children_[0]->AppendTargetContext(
            {.prompt_tokens = {},
             .prompt_hidden_states = {},
             .hidden_size = tap_count_ * hidden_size_,
             .first_token = step_input_},
            step_position_)) {
      throw std::runtime_error(
          "alternating draft failed to flush the bystander drafter");
    }
  }

  // An empty proposal never reaches AcceptFeedback: the verifier
  // commits the step through AppendTargetContext instead. The chooser
  // still observes it (zero accepted), so a drafter that keeps
  // proposing nothing cannot hold the seat or starve a probe.
  void FinishProposal(const DraftProposal& proposal) {
    if (proposal.tokens.empty()) {
      chooser_.Observe(step_child_, 0);
      ClearStep();
    } else {
      step_tokens_ = proposal.tokens;
    }
  }

  // Slices one captured row (layer_ids_ order) into the tap child's row
  // (its own taps, in order) and the final-hidden child's row. When the
  // final layer sits after every tap the tap row is a prefix slice; a
  // final layer between taps needs the scratch repack in tap_scratch_.
  [[nodiscard]] RowSlices SliceRow(std::span<const float> row) {
    RowSlices slices;
    slices.fin = row.subspan(final_index_ * hidden_size_, hidden_size_);
    if (final_index_ == tap_count_) {
      slices.tap = row.first(tap_count_ * hidden_size_);
      return slices;
    }
    tap_scratch_.clear();
    tap_scratch_.reserve(tap_count_ * hidden_size_);
    const auto taps = children_[0]->TargetHiddenLayerIds();
    for (const std::uint32_t id : taps) {
      const auto index = static_cast<std::size_t>(
          std::find(layer_ids_.begin(), layer_ids_.end(), id) -
          layer_ids_.begin());
      const auto part = row.subspan(index * hidden_size_, hidden_size_);
      tap_scratch_.insert(tap_scratch_.end(), part.begin(), part.end());
    }
    slices.tap = tap_scratch_;
    return slices;
  }

  // Splits a prime/append context's captured rows per child. Returns
  // nothing when the context does not carry full captured rows (the
  // verifier only does that for skipped chunks, which capacity 0 rules
  // out; a device-row context likewise cannot be repacked here).
  [[nodiscard]] std::optional<SplitBuffer> SplitRows(
      const DraftTargetContext& context) const {
    if (context.hidden_size != CaptureWidth() ||
        context.prompt_hidden_states.size() !=
            context.prompt_tokens.size() * context.hidden_size) {
      return std::nullopt;
    }
    SplitBuffer out;
    const std::size_t rows = context.prompt_tokens.size();
    out.tap_width = tap_count_ * hidden_size_;
    if (tap_count_ == layer_ids_.size()) {
      // The final layer is already one of the taps: the captured rows
      // are the tap child's rows as they stand.
      out.tap_rows = context.prompt_hidden_states;
      out.tap_width = CaptureWidth();
    } else {
      out.tap_storage.resize(rows * out.tap_width);
      const auto taps = children_[0]->TargetHiddenLayerIds();
      for (std::size_t r = 0; r < rows; ++r) {
        const auto src = context.prompt_hidden_states.subspan(
            r * CaptureWidth(), CaptureWidth());
        float* dst = out.tap_storage.data() + r * out.tap_width;
        for (const std::uint32_t id : taps) {
          const auto index = static_cast<std::size_t>(
              std::find(layer_ids_.begin(), layer_ids_.end(), id) -
              layer_ids_.begin());
          std::memcpy(dst, src.data() + index * hidden_size_,
                      hidden_size_ * sizeof(float));
          dst += hidden_size_;
        }
      }
      out.tap_rows = out.tap_storage;
    }
    out.final_storage.resize(rows * hidden_size_);
    for (std::size_t r = 0; r < rows; ++r) {
      std::memcpy(out.final_storage.data() + r * hidden_size_,
                  context.prompt_hidden_states.data() + r * CaptureWidth() +
                      final_index_ * hidden_size_,
                  hidden_size_ * sizeof(float));
    }
    out.final_rows = out.final_storage;
    return out;
  }

  struct PersistentParts {
    std::span<const std::uint8_t> first;
    std::span<const std::uint8_t> second;
  };
  [[nodiscard]] static PersistentParts ParsePersistent(
      std::span<const std::uint8_t> payload) {
    if (payload.size() < kHeaderBytes ||
        std::memcmp(payload.data(), "ALT1", 4) != 0) {
      throw std::invalid_argument(
          "alternating draft persistent payload is invalid");
    }
    const std::uint64_t first = ReadU64(payload.subspan(4, 8));
    const std::uint64_t second = ReadU64(payload.subspan(12, 8));
    if (first > payload.size() || second > payload.size() ||
        kHeaderBytes + first + second != payload.size()) {
      throw std::invalid_argument(
          "alternating draft persistent payload lengths are invalid");
    }
    return {
        .first = payload.subspan(kHeaderBytes, static_cast<std::size_t>(first)),
        .second =
            payload.subspan(kHeaderBytes + static_cast<std::size_t>(first),
                            static_cast<std::size_t>(second))};
  }

  std::unique_ptr<IDraftBackend> children_[2];
  std::size_t hidden_size_{0};
  std::vector<std::uint32_t> layer_ids_;
  std::size_t tap_count_{0};
  std::size_t final_index_{0};
  DraftChooser chooser_;
  // Per-request choice mode (R2): false = per-request (default), true =
  // per-step (the round-1 chooser). The latch holds the request's child.
  bool per_step_{false};
  std::uint32_t mtp_min_prompt_{2048};
  bool latched_{false};
  std::uint32_t request_child_{0};
  std::string name_;
  bool step_active_{false};
  bool step_probe_{false};
  std::uint32_t step_child_{0};
  std::uint32_t last_proposer_child_{0};
  std::uint32_t step_position_{0};
  tokenization::TokenId step_input_{0};
  std::vector<tokenization::TokenId> step_tokens_;
  std::vector<float> step_final_rows_;
  std::size_t step_rows_{0};
  std::vector<float> tap_scratch_;
};

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_ALTERNATING_DRAFT_BACKEND_HPP_
