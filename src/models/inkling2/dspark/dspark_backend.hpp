#ifndef SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_BACKEND_HPP_
#define SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_BACKEND_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/speculative/draft_backend.hpp"
#include "src/core/speculative/round_cost.hpp"
#include "src/models/inkling2/dspark/dspark_gpu.hpp"
#include "src/models/inkling2/dspark/dspark_value.hpp"
#include "src/models/inkling2/dspark/dspark_weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace superroc::core {
class GgufReader;
}  // namespace superroc::core

namespace superroc::hip {

class QwenGpuModel;

/// Immutable Inkling DSpark drafter bindings shared by every session: the
/// sidecar weights plus the target token embedding and output head the
/// drafter borrows. The readers stay alive here because both weight structs
/// are non-owning tensor refs into their mappings.
class InkDsparkGpuModel final {
public:
  [[nodiscard]] static std::shared_ptr<const InkDsparkGpuModel> Create(
      std::shared_ptr<const core::GgufReader> draft_reader,
      std::shared_ptr<const QwenGpuModel> target_model,
      std::string* error_msg = nullptr);

  /// Test hook (dspark backend tests): binds an already-loaded sidecar and
  /// target head without a target model. The draft backend never consults the
  /// target model; the caller keeps the weights and head owners alive.
  [[nodiscard]] static std::shared_ptr<const InkDsparkGpuModel> CreateForTest(
      models::InkDsparkWeights weights, models::InkDsparkTargetHead head);

  [[nodiscard]] const models::InkDsparkWeights& GetWeights() const noexcept {
    return weights_;
  }
  [[nodiscard]] const models::InkDsparkTargetHead& GetHead() const noexcept {
    return head_;
  }
  [[nodiscard]] const QwenGpuModel& GetTargetModel() const noexcept {
    return *target_model_;
  }

private:
  InkDsparkGpuModel(std::shared_ptr<const core::GgufReader> draft_reader,
                    std::shared_ptr<const QwenGpuModel> target_model,
                    models::InkDsparkWeights weights,
                    models::InkDsparkTargetHead head)
      : draft_reader_(std::move(draft_reader)),
        target_model_(std::move(target_model)),
        weights_(weights),
        head_(head) {}

  std::shared_ptr<const core::GgufReader> draft_reader_;
  std::shared_ptr<const QwenGpuModel> target_model_;
  models::InkDsparkWeights weights_;
  models::InkDsparkTargetHead head_;
};

struct InkDsparkGpuDraftConfig {
  std::uint32_t max_context{4096};
  std::uint32_t max_draft_tokens{7};
};

/// Adapts one InkDsparkGpuSession to speculative::IDraftBackend.
/// Greedy by default; sampled proposals are behind
/// SUPERROC_INK_DSPARK_SAMPLED=1 (device draw) or =host (per-link draw),
/// and only then does SupportsSampledProposals report true. Without the
/// switch the verifier runs sampled / penalized / constrained requests
/// target-only.
/// Committed target tap rows are held in a host pending buffer and injected
/// into the drafter only after the verify pass has decided them (Q5), at
/// the next Propose or AppendTargetContext.
class InkDsparkGpuDraftBackend final : public speculative::IDraftBackend {
public:
  ~InkDsparkGpuDraftBackend() override;

  [[nodiscard]] static std::unique_ptr<InkDsparkGpuDraftBackend> Create(
      std::shared_ptr<const InkDsparkGpuModel> model,
      InkDsparkGpuDraftConfig config = {}, std::string* error_msg = nullptr);

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "InkDsparkGpuDraftBackend";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    return taps_;
  }

  /// Drafter history rows its window can still read (Q4: runtime window).
  [[nodiscard]] std::uint32_t TargetHistoryCapacity() const noexcept override {
    return model_->GetWeights().config.runtime_window;
  }

  [[nodiscard]] bool PrimeTargetContext(
      const speculative::DraftTargetContext& context) override;
  [[nodiscard]] bool AppendTargetContext(
      const speculative::DraftTargetContext& context,
      std::uint32_t position) override;
  void UpdateTargetHidden(std::span<const float> hidden) override;

  [[nodiscard]] speculative::DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override;

  /// Sampled proposals: each link's soft-capped row drawn at the request
  /// temperature (top-K renormalized) and the drawn token fed to the next
  /// link. The row reports the distribution actually sampled. The
  /// confidence gate never cuts this path; the governor may still skip a
  /// whole block before the first draw.
  [[nodiscard]] speculative::DraftProposal ProposeSampled(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) override;
  [[nodiscard]] bool SupportsSampledProposals() const noexcept override;
  [[nodiscard]] bool CanStartInsidePrompt() const noexcept override {
    return true;
  }

  [[nodiscard]] bool SupportsDeviceTargetHidden() const noexcept override;
  void UpdateTargetHiddenDevice(const float* device_row,
                                std::size_t width) override;

  // Width-auto (SUPERROC_DSPARK_WIDTH=auto): expected-tokens-per-ms draft
  // width. Chooses the draft count before the call from the global accept
  // mean, then truncates after the call from the per-row bin probabilities;
  // replaces P_MIN and GOVERN in this mode only. Verification stays exact.
  [[nodiscard]] bool WidthAutoActive() const noexcept { return width_auto_; }

  void AcceptFeedback(std::span<const tokenization::TokenId> accepted,
                      tokenization::TokenId correction_token) override;

  // Snapshots v1 (Q3): Snapshot writes an empty payload (0 bytes) and
  // Restore is Reset (a cold drafter), unless SUPERROC_INK_DSPARK_RESUME=1
  // keeps the device rows and the recorded token history: the next append
  // then rewinds over a matching restored prefix instead of counting it as
  // an undeclared gap. Correctness never depends on the drafter -- the
  // verify pass decides every token -- and the target's own prompt-cache
  // state is restored by the target snapshot next to it.
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override;
  [[nodiscard]] std::optional<std::size_t> SnapshotPayloadBytesAt(
      std::uint32_t position) const override;
  [[nodiscard]] std::unique_ptr<speculative::IDraftBackendSnapshot> Snapshot()
      const override;
  void RestoreSnapshot(
      const speculative::IDraftBackendSnapshot& snapshot) override;
  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override;

  void Reset() noexcept override;
  void BeginRequest() noexcept override;

  /// Request cancellation (Q5): no truncate API in v1, cancel is a full
  /// session Reset. The target rewinds through its own saved state and the
  /// resumed tokens re-prime the cold drafter through AppendTargetContext.
  void DiscardPendingTargetContext(std::uint32_t position);

private:
  InkDsparkGpuDraftBackend(std::shared_ptr<const InkDsparkGpuModel> model,
                           std::unique_ptr<models::InkDsparkGpuSession> session,
                           InkDsparkGpuDraftConfig config);

  [[nodiscard]] bool AdvanceTo(std::uint32_t position);
  [[nodiscard]] bool InjectRow(std::uint32_t position, const float* taps);
  [[nodiscard]] bool FlushPending(std::uint32_t position);
  [[nodiscard]] bool InjectRows(const float* rows, std::uint32_t first,
                                std::size_t count);
  [[nodiscard]] bool InjectDeviceRows(const float* dev_rows,
                                      std::uint32_t first, std::size_t count);
  // Device-drafter-round pending device rows: D2D-staged at
  // UpdateTargetHiddenDevice time (the verify stream already synced), flushed
  // at the next Propose/Append. `dev_pending_first_` is absolute; both pendings
  // flush in position order.
  [[nodiscard]] bool DevicePendingEmpty() const noexcept {
    return dev_pending_count_ == 0;
  }
  void ClearDevicePending() noexcept;
  // Forget every held-back row, host and device: a restore, a reset or a gap
  // leaves them describing an abandoned tail.
  void DropPendingRows() noexcept;
  [[nodiscard]] bool StageDeviceRow(const float* device_row);
  void ReportTraces() const;
  void ResetTraces() noexcept;
  [[nodiscard]] std::size_t FeatureWidth() const noexcept {
    return static_cast<std::size_t>(taps_.size()) *
           model_->GetWeights().config.hidden;
  }
  // Device-drafter-round width-auto pieces (SUPERROC_DSPARK_WIDTH=auto).
  [[nodiscard]] double WidthGlobalMean() const noexcept;
  [[nodiscard]] double WidthBinProb(unsigned bin) const noexcept;
  [[nodiscard]] std::uint32_t WidthChoosePost(
      std::uint32_t count) const noexcept;
  void WidthTrainFeedback(std::size_t accepted_count);
  void ValueResetRequest() noexcept;
  void ValueTrainFeedback(std::size_t accepted_count, double verify_ms);
  // A plain step follows: remember when and where it starts.
  void ValueMarkPlain(std::uint32_t pos) noexcept;
  // Follow-up coherence (SUPERROC_INK_DSPARK_RESUME=1): whether the rows the
  // device holds for a restored prefix match the tokens being re-fed, and
  // the rewind that reuses them.
  [[nodiscard]] bool ResumeOverlapMatches(
      std::span<const tokenization::TokenId> tokens,
      std::uint32_t position) const noexcept;
  void NoteCommittedTokens(std::span<const tokenization::TokenId> tokens,
                           std::uint32_t position);
  [[nodiscard]] bool TryResumeRewind(std::uint32_t position,
                                     std::string* error_msg);
  // Whether the recorded history below `position` equals the history the
  // restored snapshot carried (every position from valid_base_ known).
  [[nodiscard]] bool ResumePrefixMatchesSnapshot(
      std::uint32_t position) const noexcept;

public:
  /// Test hook: the lowest position a draft may trust. 0 means no gap.
  [[nodiscard]] std::uint32_t TestInjectedFloor() const noexcept {
    return injected_floor_;
  }

private:
  std::shared_ptr<const InkDsparkGpuModel> model_;
  std::unique_ptr<models::InkDsparkGpuSession> session_;
  InkDsparkGpuDraftConfig config_;
  std::array<std::uint32_t, 4> taps_{};
  std::vector<float> pending_target_features_;
  // Device-drafter-round device staging ([64][FeatureWidth] floats on the
  // device); the allocation persists, the count resets per request and per
  // flush.
  float* dev_pending_{nullptr};
  std::uint32_t dev_pending_first_{0};
  std::size_t dev_pending_count_{0};
  std::vector<tokenization::TokenId> proposed_tokens_;
  std::uint32_t next_inject_{0};
  bool primed_{false};
  // True once the current prime chain has injected at least one target row. A
  // fully skipped prompt chunk (a long prompt's leading rows, none inside the
  // window) primes the position bookkeeping but leaves nothing to draft from
  // until a later chunk injects the window.
  bool injected_any_{false};
  // Frontier where injection resumed after a target skip the caller did not
  // declare through skip_tokens. The skipped span was zeroed, so drafts stay
  // off until the frontier has moved at least one attention window past it and
  // no draft can read those zeros. 0 means no such hole in this chain.
  std::uint32_t injected_floor_{0};
  bool proposal_active_{false};
  // Acceptance governor (SUPERROC_DSPARK_GOVERN="<min>:<pause>"): EMA of
  // accepted tokens per round (starts 2.0) and the remaining pause length.
  // govern_paused_total_ is a cumulative measurement counter (never reset).
  double govern_ema_{2.0};
  unsigned long govern_pause_left_{0};
  std::uint64_t govern_paused_total_{0};
  // Device-drafter-round width-auto averages (one sample moves an average by at
  // most 5 %): verify ms per row count 1..8, draft ms as base + per draft, and
  // the accept probability per drafter-probability bin (halved past ~1000).
  bool width_auto_{false};
  double width_verify_ms_[9] = {0.0,  28.0, 36.0, 44.0, 52.0,
                                60.0, 68.0, 76.0, 84.0};
  double width_draft_base_ms_{5.0};
  double width_draft_per_ms_{0.7};
  double width_bin_acc_[10] = {};
  double width_bin_tot_[10] = {};
  // Last draft call, for the post-call choice and the feedback training.
  std::array<float, 7> width_last_pmax_{};
  std::uint32_t width_last_count_{0};
  double width_last_draft_ms_{0.0};
  std::uint64_t width_last_propose_ns_{0};
  // Consecutive-trigger pause: 8 bad-window steps, doubling to 64.
  double width_window_tok_{0.0};
  double width_window_ms_{0.0};
  unsigned width_window_n_{0};
  unsigned long width_pause_left_{0};
  unsigned long width_pause_len_{8};
  // SUPERROC_DSPARK_WIDTH=value: draft width by expected value (see
  // dspark_value.hpp).
  bool width_value_{false};
  double value_gain_{0.5};
  ValueProbe value_probe_;
  // Measured costs per depth bucket: a plain step (row 1) and a check pass of
  // 2 to 8 rows. The tables in dspark_value.hpp are their prior.
  std::array<speculative::RoundCosts<8>, 4> value_costs_{};
  std::uint64_t value_round_{0};
  double value_acc_[7][12] = {};
  double value_tot_[7][12] = {};
  std::array<float, 7> value_last_pmax_{};
  std::uint32_t value_last_keep_{0};
  std::uint32_t value_last_cnt_{0};
  std::uint32_t value_last_depth_{0};
  double value_last_draft_ms_{0.0};
  std::uint64_t value_last_propose_ns_{0};
  std::uint64_t value_last_empty_ns_{0};
  std::uint32_t value_last_empty_depth_{0};
  bool value_have_empty_{false};
  bool value_first_{true};
  bool value_paused_{false};
  // Past the device context cache: proposals stop and committed rows are
  // counted but not injected, until the next Reset.
  bool disabled_{false};
  // Follow-up coherence (SUPERROC_INK_DSPARK_RESUME=1, unset keeps
  // today's cold-restore behavior exactly). `token_hist_` records the
  // committed token at every absolute position the backend has seen, so a
  // restored prefix can be checked against the rows the device still holds;
  // unknown positions carry kInvalidTokenId and never compare equal.
  // `valid_base_` is the lowest position with trustworthy device rows.
  // `restored_` marks a snapshot restore since the last append.
  std::vector<tokenization::TokenId> token_hist_;
  // The history the last restored snapshot carried (empty without resume).
  std::vector<tokenization::TokenId> restored_tokens_;
  // Device row spans [begin, end) zeroed by AdvanceTo since the last Reset.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> zero_spans_;
  std::uint32_t valid_base_{0};
  bool restored_{false};
  // Per-request sampled-path outcome counts, reported when the matching
  // environment switch is set. Reset at each request boundary.
  std::uint64_t trace_blocks_{0};
  std::uint64_t trace_switch_off_{0};
  std::uint64_t trace_not_ready_{0};
  std::uint64_t trace_gap_{0};
  std::uint64_t trace_flush_{0};
  std::uint64_t trace_pos_{0};
  std::uint64_t trace_floor_{0};
  std::uint64_t trace_govern_{0};
  std::uint64_t trace_zero_{0};
  std::uint64_t trace_link_fail_{0};
  double trace_ms_{0.0};
  // Per-request greedy-path outcome counts, reported under the same switch.
  std::uint64_t trace_g_blocks_{0};
  std::uint64_t trace_g_floor_{0};
  std::uint64_t trace_g_govern_{0};
  std::uint64_t trace_g_other_{0};
  // Greedy proposals so far this request; the first five print their tokens
  // under the same switch (a same-state check against another engine).
  std::uint64_t trace_round_{0};
};

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_BACKEND_HPP_
