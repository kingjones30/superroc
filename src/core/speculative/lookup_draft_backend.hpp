#ifndef SUPERROC_CORE_SPECULATIVE_LOOKUP_DRAFT_BACKEND_HPP_
#define SUPERROC_CORE_SPECULATIVE_LOOKUP_DRAFT_BACKEND_HPP_

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
#include "src/models/qwen38_flash_next/prompt_lookup.hpp"

namespace superroc::speculative {

/// Copies draft tokens from the session's own committed tokens when the
/// recent output repeats them, and asks the inner drafter (may be null)
/// otherwise. Verification decides every token, so output is unchanged.
class LookupDraftBackend final : public IDraftBackend {
public:
  /// `numbered` also copies from files the prompt shows with line numbers.
  explicit LookupDraftBackend(std::unique_ptr<IDraftBackend> inner,
                              std::unique_ptr<NumberedSource> numbered = {})
      : inner_(std::move(inner)),
        name_(inner_ != nullptr ? "PromptLookup+" + std::string(inner_->Name())
                                : std::string("PromptLookup")) {
    if (const char* e = ::superroc::core::GetEnv("SUPERROC_LOOKUP_DEPTH");
        e && *e)
      depth_ = static_cast<std::uint32_t>(
          std::clamp(std::atoi(e), 1, static_cast<int>(kMaxDepth)));
    if (const char* e = ::superroc::core::GetEnv("SUPERROC_LOOKUP_MIN_MATCH");
        e && *e)
      min_match_ = static_cast<std::size_t>(
          std::clamp(std::strtol(e, nullptr, 10), 3L,
                     static_cast<long>(
                         models::qwen38_flash_next::PromptLookup::kMaxMatch)));
    trace_ = ::superroc::core::GetEnv("SUPERROC_LOOKUP_TRACE") != nullptr;
    if (const char* e = ::superroc::core::GetEnv("SUPERROC_LOOKUP_BATCH");
        e && std::string_view(e) == "0")
      batch_ = false;
    if (const char* e = ::superroc::core::GetEnv("SUPERROC_LOOKUP_PERIODIC");
        e && std::string_view(e) == "0")
      periodic_ = false;
    if (const char* e = ::superroc::core::GetEnv("SUPERROC_LOOKUP_SAMPLED");
        e && std::string_view(e) == "0")
      sampled_ = false;
    lookup_.UseNumberedSource(std::move(numbered));
  }
  ~LookupDraftBackend() override {
    if (trace_)
      std::fprintf(stderr,
                   "[PromptLookup] rounds=%llu proposed=%llu accepted=%llu\n",
                   static_cast<unsigned long long>(rounds_),
                   static_cast<unsigned long long>(proposed_total_),
                   static_cast<unsigned long long>(accepted_total_));
  }

  [[nodiscard]] std::string_view Name() const noexcept override {
    return name_;
  }

  [[nodiscard]] bool IsStandaloneLookup() const noexcept override {
    return inner_ == nullptr;
  }

  [[nodiscard]] std::uint32_t ExtraDraftCapacity() const noexcept override {
    return depth_;
  }
  void SetRepeatable(bool repeatable) noexcept override {
    if (inner_ != nullptr)
      inner_->SetRepeatable(repeatable);
  }
  void SetAdaptiveDraftLimit(std::uint32_t limit) noexcept override {
    neural_limit_ = limit;
  }
  void SetTargetRowLimit(std::uint32_t rows) noexcept override {
    // The floor stays the default depth: raising kMaxDepth for the lookup
    // switch must not widen targets that take today's narrow rows.
    wide_cap_ =
        std::clamp(rows > 0 ? rows - 1 : 0, kDefaultDepth, std::uint32_t{48});
    // Read the env here too so the order of the calls does not matter:
    // an explicit depth clamps to the wide cap, an unset one takes it.
    if (const char* e = ::superroc::core::GetEnv("SUPERROC_LOOKUP_DEPTH");
        e && *e)
      depth_ = static_cast<std::uint32_t>(
          std::clamp(std::atoi(e), 1, static_cast<int>(wide_cap_)));
    else
      depth_ = wide_cap_;
  }
  void SetWideCheck(const WideCheck& check) noexcept override {
    wide_check_ = check;
  }
  void SetAloneInPass(bool alone) noexcept override { alone_ = alone; }
  [[nodiscard]] bool ProposalBypassesAdaptiveLength() const noexcept override {
    return copying_ ||
           (inner_ != nullptr && inner_->ProposalBypassesAdaptiveLength());
  }
  [[nodiscard]] std::uint32_t LastProposerChild() const noexcept override {
    return copying_ ? kLookupProposer
                    : (inner_ != nullptr ? inner_->LastProposerChild() : 0U);
  }

  [[nodiscard]] DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override {
    copying_ = false;
    if (auto copied = TryCopy(prompt_tokens, current_pos, max_tokens))
      return std::move(*copied);
    if (inner_ != nullptr)
      return inner_->Propose(prompt_tokens, current_pos,
                             std::min(max_tokens, neural_limit_));
    DraftProposal empty;
    empty.start_pos = current_pos;
    return empty;
  }

  /// Batches the requests this backend can answer through its inner drafter,
  /// so a wrapping lookup session does not force one forward pass per request.
  [[nodiscard]] std::vector<DraftProposal> ProposeBatch(
      std::span<const DraftProposalRequest> requests) override {
    if (!batch_)
      return IDraftBackend::ProposeBatch(requests);
    std::vector<DraftProposal> out(requests.size());
    struct Pending {
      DraftProposalRequest request;
      std::size_t index{0};
    };
    std::vector<Pending> pending;
    pending.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto* self = dynamic_cast<LookupDraftBackend*>(requests[i].backend);
      if (self == nullptr)
        throw std::invalid_argument("lookup draft batch mixes backends");
      self->copying_ = false;
      // The rules of Propose and ProposeSampled: a request drafts the same
      // alone and in a batch.
      const bool random = requests[i].temperature > 0.0F;
      const bool strict = random && self->inner_ != nullptr;
      if (!strict || self->sampled_) {
        if (auto copied =
                self->TryCopy(requests[i].tokens, requests[i].position,
                              requests[i].max_tokens, strict)) {
          out[i] = random ? OneHot(std::move(*copied)) : std::move(*copied);
          continue;
        }
      }
      if (self->inner_ == nullptr) {
        out[i].start_pos = requests[i].position;
        if (random)
          out[i] = OneHot(std::move(out[i]));
        continue;
      }
      DraftProposalRequest request = requests[i];
      request.backend = self->inner_.get();
      request.max_tokens =
          std::min(requests[i].max_tokens, self->neural_limit_);
      pending.push_back({.request = request, .index = i});
    }
    if (!pending.empty()) {
      std::vector<DraftProposalRequest> collected;
      collected.reserve(pending.size());
      for (const auto& item : pending)
        collected.push_back(item.request);
      auto proposals = collected.front().backend->ProposeBatch(collected);
      if (proposals.size() != collected.size())
        throw std::runtime_error(
            "lookup draft batch returned the wrong number of proposals");
      for (std::size_t i = 0; i < proposals.size(); ++i)
        out[pending[i].index] = std::move(proposals[i]);
    }
    return out;
  }

  [[nodiscard]] DraftProposal ProposeSampled(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) override {
    if (inner_ == nullptr)
      return OneHot(Propose(prompt_tokens, current_pos, max_tokens));
    copying_ = false;
    if (sampled_) {
      if (auto copied = TryCopy(prompt_tokens, current_pos, max_tokens, true))
        return OneHot(std::move(*copied));
    }
    return inner_->ProposeSampled(prompt_tokens, current_pos,
                                  std::min(max_tokens, neural_limit_),
                                  temperature, rng_state);
  }

  /// Only the copy of this step, or nothing when it has no source: for a
  /// decode loop that runs its draft model itself. A request that samples
  /// (`random`) copies by the rules it has beside a draft model. Close every
  /// copy with AcceptFeedback().
  [[nodiscard]] std::optional<DraftProposal> Copy(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, bool random) {
    copying_ = false;
    if (random && !sampled_)
      return std::nullopt;
    return TryCopy(prompt_tokens, current_pos, max_tokens, random);
  }

  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return inner_ == nullptr || inner_->SupportsSampledProposals();
  }
  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return inner_ != nullptr && inner_->RequiresTargetHiddenStates();
  }
  [[nodiscard]] bool CanStartInsidePrompt() const noexcept override {
    return inner_ == nullptr || inner_->CanStartInsidePrompt();
  }
  [[nodiscard]] std::uint32_t TargetHistoryCapacity() const noexcept override {
    return inner_ != nullptr ? inner_->TargetHistoryCapacity() : 0U;
  }
  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    return inner_ != nullptr ? inner_->TargetHiddenLayerIds()
                             : std::span<const std::uint32_t>{};
  }
  [[nodiscard]] bool PrimeTargetContext(
      const DraftTargetContext& context) override {
    return inner_ == nullptr || inner_->PrimeTargetContext(context);
  }
  [[nodiscard]] bool AppendTargetContext(const DraftTargetContext& context,
                                         std::uint32_t position) override {
    return inner_ == nullptr || inner_->AppendTargetContext(context, position);
  }
  void UpdateTargetHidden(std::span<const float> hidden) override {
    if (copying_) {
      if (copy_hidden_device_ != nullptr)
        throw std::runtime_error(
            "copied draft received host rows after device rows");
      hidden_width_ = hidden.size();
      copy_hidden_.insert(copy_hidden_.end(), hidden.begin(), hidden.end());
      return;
    }
    if (inner_ != nullptr)
      inner_->UpdateTargetHidden(hidden);
  }
  // Device rows forward like host rows: straight to the inner drafter on a
  // neural round; on a copied round only their base is held, and the inner
  // drafter reads them from the device in AcceptFeedback. The rows must be
  // one contiguous run (one verify chunk); anything else fails closed.
  [[nodiscard]] bool SupportsDeviceTargetHidden() const noexcept override {
    return inner_ != nullptr && inner_->SupportsDeviceTargetHidden();
  }
  void UpdateTargetHiddenDevice(const float* device_row,
                                std::size_t width) override {
    if (!copying_) {
      if (inner_ != nullptr)
        inner_->UpdateTargetHiddenDevice(device_row, width);
      return;
    }
    if (!copy_hidden_.empty() ||
        (copy_hidden_device_ != nullptr &&
         (width != hidden_width_ ||
          device_row !=
              copy_hidden_device_ + copy_hidden_rows_ * hidden_width_)))
      throw std::runtime_error(
          "copied draft received non-contiguous device rows");
    if (copy_hidden_device_ == nullptr) {
      copy_hidden_device_ = device_row;
      hidden_width_ = width;
    }
    ++copy_hidden_rows_;
  }
  void AcceptFeedback(std::span<const tokenization::TokenId> accepted,
                      tokenization::TokenId correction_token) override {
    if (!copying_) {
      copy_stood_ = 0;  // the copy did not go on, the next one starts small
      record_.End();
      if (inner_ != nullptr)
        inner_->AcceptFeedback(accepted, correction_token);
      return;
    }
    copying_ = false;
    accepted_total_ += accepted.size();
    copy_stood_ = accepted.size() == copy_count_ ? copy_count_ : 0U;
    record_.Add(copy_count_, accepted.size());
    // (wide targets only): learn the accepted count of each copy verify.
    if (WidePolicy()) {
      verified_once_ = true;
      last_accepted_ = accepted.size();
      if (accepted.size() < 2)
        ++misses_;
      else
        misses_ = 0;
    }
    lookup_.Observe(copy_start_, copy_count_, accepted.size());
    if (inner_ == nullptr || !inner_->RequiresTargetHiddenStates()) {
      copy_hidden_device_ = nullptr;
      copy_hidden_rows_ = 0;
      return;
    }
    // The inner drafter never saw this round: give it the committed rows,
    // exactly as the verifier does for a step with no proposal.
    std::vector<tokenization::TokenId> rows;
    rows.reserve(accepted.size() + 1);
    rows.push_back(copy_input_);
    rows.insert(rows.end(), accepted.begin(), accepted.end());
    // Device rows carry no count of their own: the run must cover exactly
    // the committed rows, as the host span's size proves on the host path.
    if (copy_hidden_device_ != nullptr && copy_hidden_rows_ != rows.size()) {
      copy_hidden_device_ = nullptr;
      copy_hidden_rows_ = 0;
      throw std::runtime_error(
          "copied draft device rows do not cover the committed rows");
    }
    const float* hidden_device = copy_hidden_device_;
    copy_hidden_device_ = nullptr;
    copy_hidden_rows_ = 0;
    if (!inner_->AppendTargetContext({.prompt_tokens = rows,
                                      .prompt_hidden_states = copy_hidden_,
                                      .hidden_size = hidden_width_,
                                      .first_token = correction_token,
                                      .hidden_device = hidden_device,
                                      .verified_rows = true},
                                     copy_position_)) {
      throw std::runtime_error(
          "draft failed to append committed target tokens after a copied "
          "draft");
    }
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override {
    return inner_ != nullptr ? inner_->SnapshotPayloadBytes() : 0U;
  }
  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t position) const override {
    return inner_ != nullptr ? inner_->SnapshotPayloadBytesAt(position)
                             : std::optional<std::size_t>(0U);
  }
  [[nodiscard]] std::unique_ptr<IDraftBackendSnapshot> Snapshot()
      const override {
    if (inner_ != nullptr)
      return inner_->Snapshot();
    return std::make_unique<EmptySnapshot>();
  }
  void RestoreSnapshot(const IDraftBackendSnapshot& snapshot) override {
    lookup_.Clear();
    copying_ = false;
    copy_hidden_device_ = nullptr;
    copy_hidden_rows_ = 0;
    if (inner_ != nullptr)
      inner_->RestoreSnapshot(snapshot);
  }
  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override {
    lookup_.Clear();
    copying_ = false;
    copy_hidden_device_ = nullptr;
    copy_hidden_rows_ = 0;
    if (inner_ != nullptr)
      inner_->RestorePersistentSnapshot(payload);
  }
  // A request that reads its whole prompt resets the drafter, one that goes on
  // from cached state begins on it: neither inherits how the copies of the
  // reply before it held.
  void Reset() noexcept override {
    ClearRequest();
    if (inner_ != nullptr)
      inner_->Reset();
  }
  void BeginRequest() noexcept override {
    ClearRequest();
    if (inner_ != nullptr)
      inner_->BeginRequest();
  }

  // Back-off policy: only when the target takes wide rows (via the target
  // row limit). Every other target keeps exactly today's depth.
  // The threshold stays the default depth, as before the depth switch grew
  // kMaxDepth: only genuinely wide targets use the wide policy.
  [[nodiscard]] bool WidePolicy() const noexcept {
    return wide_cap_ > kDefaultDepth;
  }

private:
  void ClearRequest() noexcept {
    lookup_.Clear();
    copying_ = false;
    copy_hidden_device_ = nullptr;
    copy_hidden_rows_ = 0;
    misses_ = 0;
    last_accepted_ = 0;
    verified_once_ = false;
    backing_off_ = false;
    backoff_end_ = 0;
    copy_stood_ = 0;
    record_.Reset();
  }

  /// Whether more than eight rows cost this target a step up, and all widths
  /// above about the same: its rows beyond eight take another kernel. A check
  /// of 8, 9 and 16 rows takes 88, 124 and 135 ms on Muse Glimmer after 4,000
  /// tokens.
  [[nodiscard]] bool SteppedRows() const noexcept {
    return wide_cap_ == kMaxDepth || wide_check_.cost > 0;
  }

  /// Tokens to copy from a match that goes on (or not) with the last copy,
  /// before the source and the budget limit them.
  [[nodiscard]] std::size_t CopyTokens(bool goes_on,
                                       bool sampled) const noexcept {
    using models::qwen38_flash_next::PromptLookup;
    if (SteppedRows()) {
      // Seven tokens cost little more than three here, also for a new match.
      // A copy that stood in full earns fifteen, a rejected token starts over.
      // Where every row costs time, three show whether a new match holds.
      const auto few = static_cast<std::uint32_t>(
          std::min<std::size_t>(depth_, PromptLookup::kFreshCopyTokens));
      const std::uint32_t first = std::min(depth_, kDefaultDepth);
      if (!goes_on)
        return sampled || wide_check_.rows_cost ? few : first;
      return alone_ && copy_stood_ >= (wide_check_.rows_cost ? few : first)
                 ? depth_
                 : first;
    }
    // A copy earns its width: a wrong fresh match wastes only a few rows.
    // (wide targets only): after the first verify, the width is earned
    // from the last verify (8 + 2 per accepted token, capped at depth_).
    const std::uint32_t earned =
        !WidePolicy() || !verified_once_
            ? depth_
            : std::min(depth_,
                       static_cast<std::uint32_t>(8 + 2 * last_accepted_));
    return goes_on
               ? earned
               : std::min<std::size_t>(earned, PromptLookup::kFreshCopyTokens);
  }

  /// A copy is fixed before any draw, so it is a draft with probability one:
  /// the verifier's accept and residual rule then samples the target exactly.
  /// No random number is consumed here.
  [[nodiscard]] static DraftProposal OneHot(DraftProposal proposal) {
    proposal.candidate_ids = proposal.tokens;
    proposal.candidate_probabilities.assign(proposal.tokens.size(), 1.0F);
    proposal.candidates_per_token = 1;
    return proposal;
  }

  /// Copies the continuation of the best prompt match, or nothing when this
  /// step has no source. A copy near the end of the text has fewer source
  /// tokens than rows; when the text already shows its last tokens as two full
  /// periods of a pattern, the copy goes on with that pattern
  /// (SUPERROC_LOOKUP_PERIODIC=0 stops it at the end). A request that
  /// samples beside a draft model copies from its prompt only and after a
  /// longer match: common syntax says little about what follows at temperature,
  /// and a wrong copy displaces a useful draft.
  std::optional<DraftProposal> TryCopy(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens,
      bool sampled = false) {
    using models::qwen38_flash_next::PromptLookup;
    if (!lookup_.Step(current_pos))
      return std::nullopt;
    const std::span<const std::int32_t> committed(
        reinterpret_cast<const std::int32_t*>(prompt_tokens.data()),
        prompt_tokens.size());
    lookup_.Extend(committed, sampled);
    // Back-off (wide targets only): after 2 consecutive copy verifies
    // with accepted < 2, copy nothing for 16 positions, then resume.
    // The index above stays fresh, and an inner drafter answers meanwhile.
    if (WidePolicy()) {
      if (backing_off_) {
        if (current_pos < backoff_end_)
          return std::nullopt;
        misses_ = 0;
        backing_off_ = false;
      } else if (misses_ >= 2) {
        backing_off_ = true;
        backoff_end_ = current_pos + 16;
        return std::nullopt;
      }
    }
    const auto match = lookup_.Find(
        committed, {},
        sampled ? std::max(min_match_, PromptLookup::kSampledMinMatch)
                : min_match_);
    if (match.length == 0)
      return std::nullopt;
    const bool numbered =
        match.start >= models::qwen38_flash_next::PromptLookup::kNumberedBase;
    const std::size_t want = std::min<std::size_t>(
        CopyTokens(lookup_.Continues(match.start), sampled), max_tokens);
    const bool repeats = periodic_ && !numbered && !sampled &&
                         match.start < committed.size() &&
                         2 * (committed.size() - match.start) <= match.length;
    std::size_t count = repeats ? want : lookup_.Available(match.start, want);
    // Nine to eleven rows cost more per token than eight. They pay only where
    // they end the reply.
    if (SteppedRows() && count > kDefaultDepth && count < 11 &&
        count < max_tokens)
      count = kDefaultDepth;
    if (count > kDefaultDepth)
      count = record_.Width(wide_check_, count, kDefaultDepth);
    if (count == 0)
      return std::nullopt;
    DraftProposal proposal;
    proposal.start_pos = current_pos;
    for (std::size_t s = match.start; proposal.tokens.size() < count; ++s)
      proposal.tokens.push_back(
          numbered || s < prompt_tokens.size()
              ? static_cast<tokenization::TokenId>(lookup_.Token(committed, s))
              : proposal.tokens[s - prompt_tokens.size()]);
    copying_ = true;
    copy_start_ = match.start;
    copy_position_ = current_pos;
    copy_count_ = static_cast<std::uint32_t>(count);
    copy_input_ = prompt_tokens.back();
    copy_hidden_.clear();
    copy_hidden_device_ = nullptr;
    copy_hidden_rows_ = 0;
    hidden_width_ = 0;
    ++rounds_;
    proposed_total_ += count;
    return proposal;
  }

  // Copies default to 7 tokens (8 verify rows). The lookup depth switch raises
  // them to at most 15: a single sequence verifies up to 16 rows.
  static constexpr std::uint32_t kDefaultDepth = 7;
  static constexpr std::uint32_t kMaxDepth = 15;
  class EmptySnapshot final : public IDraftBackendSnapshot {
  public:
    [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
      return 0;
    }
    [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
      return 0;
    }
    [[nodiscard]] std::size_t SerializePersistent(
        std::span<std::uint8_t>) const override {
      return 0;
    }
  };

  std::unique_ptr<IDraftBackend> inner_;
  std::string name_;
  models::qwen38_flash_next::PromptLookup lookup_;
  std::uint32_t depth_{kDefaultDepth};
  std::uint32_t wide_cap_{kDefaultDepth};
  std::size_t min_match_{models::qwen38_flash_next::PromptLookup::kMinMatch};
  std::uint32_t neural_limit_{kDefaultDepth};
  bool copying_{false};
  bool batch_{true};     // SUPERROC_LOOKUP_BATCH=0: one request after another
  bool periodic_{true};  // SUPERROC_LOOKUP_PERIODIC=0: stop at the text's end
  bool sampled_{true};   // sampled requests copy beside an inner drafter
  bool trace_{false};
  std::size_t copy_start_{0};
  std::uint32_t copy_position_{0};
  std::uint32_t copy_count_{0};
  tokenization::TokenId copy_input_{0};
  std::vector<float> copy_hidden_;
  const float* copy_hidden_device_{nullptr};
  std::size_t copy_hidden_rows_{0};
  std::size_t hidden_width_{0};
  std::uint64_t rounds_{0}, proposed_total_{0}, accepted_total_{0};
  std::uint32_t copy_stood_{0};  // tokens of the last copy if it stood in full
  bool alone_{true};             // no other request shares this step's pass
  WideCheck wide_check_;         // what more than eight rows cost the target
  CopyRecord record_;            // how the copies of this request have held
  // Per-request learning (only read when WidePolicy()).
  std::size_t misses_{0};
  std::size_t last_accepted_{0};
  bool verified_once_{false};
  bool backing_off_{false};
  std::uint32_t backoff_end_{0};
};

/// The files a prompt shows with line numbers, read and written with
/// `tokenizer`, which must outlive the source. Null when
/// SUPERROC_LOOKUP_NUMBERED=0 turns such copies off.
template<class Tokenizer>
[[nodiscard]] std::unique_ptr<NumberedSource> MakeNumberedSource(
    const Tokenizer& tokenizer) {
  if (!CopiesNumberedFiles())
    return nullptr;
  return std::make_unique<NumberedSource>(
      [&tokenizer](std::span<const std::int32_t> tokens) {
        return tokenizer.Decode(
            {reinterpret_cast<const tokenization::TokenId*>(tokens.data()),
             tokens.size()});
      },
      [&tokenizer](std::string_view text) {
        // A control token spelled in a file is plain text there.
        const auto ids =
            tokenizer.Encode(text, {.parse_special_tokens = false});
        return std::vector<std::int32_t>(ids.begin(), ids.end());
      });
}

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_LOOKUP_DRAFT_BACKEND_HPP_
