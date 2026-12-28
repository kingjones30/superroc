#ifndef SUPERROC_CORE_SPECULATIVE_DRAFT_BACKEND_HPP_
#define SUPERROC_CORE_SPECULATIVE_DRAFT_BACKEND_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/speculative/wide_check.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::speculative {

/// Represents a speculative draft proposal block
struct DraftProposal {
  std::vector<tokenization::TokenId> tokens;
  std::vector<tokenization::TokenId> candidate_ids;
  std::vector<float> candidate_probabilities;
  std::size_t candidates_per_token{0};
  std::uint32_t start_pos{0};
};

struct DraftTargetContext {
  std::span<const tokenization::TokenId> prompt_tokens;
  std::span<const float> prompt_hidden_states;
  std::size_t hidden_size{0};
  tokenization::TokenId first_token{0};
  /// Leading prompt rows the caller knows can never enter the drafter's
  /// attention window (they fall below the final prompt length minus the
  /// backend's TargetHistoryCapacity). Backends with a bounded history window
  /// may advance over them without injecting; every other backend must ignore
  /// this and consume all rows. When skip_tokens covers the whole chunk the
  /// caller passes no features at all (empty hidden span, hidden_size zero).
  std::uint32_t skip_tokens{0};
  /// Device-drafter-round device taps: the same rows as prompt_hidden_states
  /// would hold, resident on the device ([row][hidden_size] F32, row-major),
  /// valid until the target's next verification pass. Null keeps today's
  /// host-span path. A backend that opts in via SupportsDeviceTargetHidden
  /// reads these instead of the host span whenever both are non-null.
  const float* hidden_device{nullptr};
  /// The rows one verification pass committed, for a drafter that did not
  /// propose them (a copied draft, text a grammar fixed). A request that is
  /// cancelled gives up its last pass, so a backend that keeps the rows of a
  /// pass pending until the next proposal keeps these pending too.
  bool verified_rows{false};
  /// The rows continue a pass whose first rows the backend already took with
  /// UpdateTargetHidden and AcceptFeedback: they stay pending together.
  bool same_pass{false};
};

/// What LastProposerChild returns when the proposal was copied from the
/// request's own text.
inline constexpr std::uint32_t kLookupProposer = 2U;

class IDraftBackend;

/// Independent requests that may share a draft-model forward pass. Each RNG
/// belongs to its request; batching must preserve its proposal distribution.
struct DraftProposalRequest {
  IDraftBackend* backend{nullptr};
  std::span<const tokenization::TokenId> tokens;
  std::uint32_t position{0};
  std::uint32_t max_tokens{0};
  float temperature{0.0F};
  std::uint64_t* rng_state{nullptr};
};

class IDraftBackendSnapshot {
public:
  IDraftBackendSnapshot() = default;
  virtual ~IDraftBackendSnapshot() = default;

  IDraftBackendSnapshot(const IDraftBackendSnapshot&) = delete;
  IDraftBackendSnapshot& operator=(const IDraftBackendSnapshot&) = delete;
  IDraftBackendSnapshot(IDraftBackendSnapshot&&) = delete;
  IDraftBackendSnapshot& operator=(IDraftBackendSnapshot&&) = delete;

  [[nodiscard]] virtual std::size_t PayloadBytes() const noexcept = 0;

  /// Stable model-owned byte payload used by persistent continuation caches.
  [[nodiscard]] virtual std::size_t PersistentPayloadBytes() const {
    throw std::logic_error(
        "draft backend snapshot does not support persistent sizing");
  }

  /// Serializes the persistent payload into an exactly sized destination.
  [[nodiscard]] virtual std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const {
    (void)destination;
    throw std::logic_error(
        "draft backend snapshot does not support persistence");
  }
};

/// Provider-neutral interface for draft token generators (MTP heads, small
/// model, heuristic)
class IDraftBackend {
public:
  virtual ~IDraftBackend() = default;

  /// Returns the name / type of the draft backend
  [[nodiscard]] virtual std::string_view Name() const noexcept = 0;

  /// Only a copy proposer with no inner drafter may use the strict route.
  [[nodiscard]] virtual bool IsStandaloneLookup() const noexcept {
    return false;
  }

  /// Proposes up to max_tokens draft tokens given the current sequence
  [[nodiscard]] virtual DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) = 0;

  /// Samples proposals from the draft distribution and returns each sparse
  /// proposal row needed by lossless speculative rejection sampling. A row
  /// must describe the distribution actually sampled, conditional on earlier
  /// proposals. Do not discard a sampled token based on its own probability:
  /// that conditions the proposal without updating its reported distribution.
  [[nodiscard]] virtual DraftProposal ProposeSampled(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) {
    (void)prompt_tokens;
    (void)current_pos;
    (void)max_tokens;
    (void)temperature;
    (void)rng_state;
    throw std::logic_error(
        "draft backend does not support lossless sampled proposals");
  }

  /// Returns true when ProposeSampled returns the exact proposal
  /// probabilities required by lossless speculative rejection sampling.
  [[nodiscard]] virtual bool SupportsSampledProposals() const noexcept {
    return false;
  }

  /// Providers can share projections while retaining separate request state.
  /// The default preserves the ordinary per-request proposal operations.
  [[nodiscard]] virtual std::vector<DraftProposal> ProposeBatch(
      std::span<const DraftProposalRequest> requests) {
    for (std::size_t index = 0; index < requests.size(); ++index) {
      if (requests[index].backend == nullptr)
        throw std::invalid_argument("draft batch contains a null backend");
      for (std::size_t previous = 0; previous < index; ++previous) {
        if (requests[index].backend == requests[previous].backend)
          throw std::invalid_argument("draft batch repeats a session");
      }
    }
    std::vector<DraftProposal> proposals;
    proposals.reserve(requests.size());
    for (const auto& request : requests) {
      proposals.push_back(
          request.temperature > 0.0F
              ? request.backend->ProposeSampled(
                    request.tokens, request.position, request.max_tokens,
                    request.temperature, request.rng_state)
              : request.backend->Propose(request.tokens, request.position,
                                         request.max_tokens));
    }
    return proposals;
  }

  /// Returns true when the backend consumes target-model hidden states.
  [[nodiscard]] virtual bool RequiresTargetHiddenStates() const noexcept {
    return false;
  }

  /// Rows of committed target history the drafter's attention can still read.
  /// Zero when the drafter has no bounded history window.
  [[nodiscard]] virtual std::uint32_t TargetHistoryCapacity() const noexcept {
    return 0U;
  }

  /// Exact zero-based target layer outputs required by the draft backend.
  /// An empty span means the final target layer only.
  [[nodiscard]] virtual std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept {
    return {};
  }

  /// Primes provider-specific state after target prompt prefill.
  [[nodiscard]] virtual bool PrimeTargetContext(
      const DraftTargetContext& context) {
    (void)context;
    return true;
  }

  /// The position this backend's next AppendTargetContext accepts with its
  /// own target-hidden layout, or nothing when no append can succeed now
  /// (cold, mid-proposal). A pure query: it must not mutate state.
  [[nodiscard]] virtual std::optional<std::uint32_t> TargetContextPosition()
      const noexcept {
    return std::nullopt;
  }

  /// Whether AppendTargetContext, after Reset, also takes a prompt up in the
  /// middle, without the rows before it. A state saved while such a backend
  /// had no rows can be continued; with any other one the next request that
  /// drafts would stop at its first append.
  [[nodiscard]] virtual bool CanStartInsidePrompt() const noexcept {
    return false;
  }

  /// Appends externally supplied tokens and their target features to an
  /// already primed draft. Position is the first new target input position.
  [[nodiscard]] virtual bool AppendTargetContext(
      const DraftTargetContext& context, std::uint32_t position) {
    (void)position;
    if (context.hidden_size == 0 ||
        context.prompt_hidden_states.size() !=
            context.prompt_tokens.size() * context.hidden_size) {
      return false;
    }
    for (std::size_t row = 0; row < context.prompt_tokens.size(); ++row) {
      UpdateTargetHidden(context.prompt_hidden_states.subspan(
          row * context.hidden_size, context.hidden_size));
    }
    return true;
  }

  /// True when the backend consumes device-resident target hidden states
  /// through UpdateTargetHiddenDevice (device drafter round). The default keeps
  /// the host span path for every existing backend.
  [[nodiscard]] virtual bool SupportsDeviceTargetHidden() const noexcept {
    return false;
  }

  /// Supplies the target hidden state paired with the next correction token.
  virtual void UpdateTargetHidden(std::span<const float> hidden) {
    (void)hidden;
  }

  /// Device variant of UpdateTargetHidden (device drafter round): one device
  /// row of `width` floats, valid until the target's next verification pass.
  /// Only called when SupportsDeviceTargetHidden is true and the target staged
  /// device rows. The default never runs.
  virtual void UpdateTargetHiddenDevice(const float* device_row,
                                        std::size_t width) {
    (void)device_row;
    (void)width;
    throw std::logic_error(
        "draft backend does not support device target hidden states");
  }

  /// Notifies the draft backend of which tokens were accepted and the target
  /// correction token
  virtual void AcceptFeedback(std::span<const tokenization::TokenId> accepted,
                              tokenization::TokenId correction_token) {
    (void)accepted;
    (void)correction_token;
  }

  /// Exact payload bytes that Snapshot() will allocate at the current
  /// committed boundary.
  [[nodiscard]] virtual std::size_t SnapshotPayloadBytes() const {
    throw std::logic_error("draft backend does not support snapshot sizing");
  }

  /// Exact payload bytes Snapshot() will allocate once the target context fed
  /// through PrimeTargetContext or AppendTargetContext reaches `position`.
  /// Empty when this backend cannot say before it is fed.
  [[nodiscard]] virtual std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t position) const {
    (void)position;
    return std::nullopt;
  }

  [[nodiscard]] virtual std::unique_ptr<IDraftBackendSnapshot> Snapshot()
      const {
    throw std::logic_error("draft backend does not support snapshots");
  }

  virtual void RestoreSnapshot(const IDraftBackendSnapshot&) {
    throw std::logic_error("draft backend does not support snapshot restore");
  }

  /// Restores a stable model-owned payload into this backend.
  virtual void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) {
    (void)payload;
    throw std::logic_error(
        "draft backend does not support persistent snapshot restore");
  }

  /// Resets internal draft generator state
  virtual void Reset() noexcept {}

  /// Starts a new generation over retained model state. Request-local proposal
  /// policies must reset so cache reuse does not change seeded generation.
  virtual void BeginRequest() noexcept {}

  /// Whether the coming request gives a seed, told before its prompt is read. A
  /// sampled reply draws again for every draft that is checked, so what a
  /// drafter learned from other replies must not move how many that are: with
  /// `repeatable` it proposes by this request alone.
  virtual void SetRepeatable(bool repeatable) noexcept { (void)repeatable; }

  /// Draft rows a backend can fill without its adaptive length (prompt lookup).
  /// Zero for neural drafters.
  [[nodiscard]] virtual std::uint32_t ExtraDraftCapacity() const noexcept {
    return 0U;
  }
  /// The verifier's current adaptive length, sent before each proposal.
  virtual void SetAdaptiveDraftLimit(std::uint32_t limit) noexcept {
    (void)limit;
  }
  /// Rows the target can verify in one chunk. Wide-capable targets let copy
  /// backends widen their drafts; the default keeps today's depth.
  virtual void SetTargetRowLimit(std::uint32_t rows) noexcept { (void)rows; }
  /// What a check of all those rows costs, see WideCheck. Not told, a copy that
  /// stood earns the full width.
  virtual void SetWideCheck(const WideCheck& check) noexcept { (void)check; }
  /// Whether the next proposal is checked in a pass of its own. Requests that
  /// share a pass hold eight rows each.
  virtual void SetAloneInPass(bool alone) noexcept { (void)alone; }
  /// True when the proposal being verified did not come from the adaptive
  /// drafter.
  [[nodiscard]] virtual bool ProposalBypassesAdaptiveLength() const noexcept {
    return false;
  }
  /// Identifies the proposer of the most recent proposal, for the
  /// draft-step trace switch and the prompt-lookup counters. A single drafter
  /// returns 0; a multi-child backend returns the child index that proposed; a
  /// wrapping copy backend returns kLookupProposer when its own copy proposed.
  [[nodiscard]] virtual std::uint32_t LastProposerChild() const noexcept {
    return 0;
  }
};

/// Mock / test draft backend for deterministic verification testing
class MockDraftBackend : public IDraftBackend {
public:
  explicit MockDraftBackend(std::vector<tokenization::TokenId> candidate_pool)
      : candidate_pool_(std::move(candidate_pool)) {}

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "MockDraftBackend";
  }

  [[nodiscard]] DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override {
    (void)prompt_tokens;
    DraftProposal proposal;
    proposal.start_pos = current_pos;
    const std::size_t count =
        std::min<std::size_t>(max_tokens, candidate_pool_.size());
    for (std::size_t i = 0; i < count; ++i) {
      proposal.tokens.push_back(candidate_pool_[i]);
    }
    return proposal;
  }

  void SetCandidates(std::vector<tokenization::TokenId> candidates) {
    candidate_pool_ = std::move(candidates);
  }

private:
  std::vector<tokenization::TokenId> candidate_pool_;
};

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_DRAFT_BACKEND_HPP_
