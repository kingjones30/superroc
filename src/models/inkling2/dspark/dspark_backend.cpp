#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling2/dspark/dspark_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace superroc::hip {
namespace {

// SUPERROC_DSPARK_RING (read once). Unset (or not exactly "1") keeps the
// 1024-position device cache limit (today's code path exactly). When "1" the
// session cache rolls (position p writes slot p % 1024) so AdvanceTo and
// InjectRow never disable drafting at the old capacity.
bool RingCacheEnabled() {
  static const bool ring = [] {
    const char* e = std::getenv("SUPERROC_DSPARK_RING");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return ring;
}

// SUPERROC_DSPARK_PRIME_BATCH (read once, default off). When "1" or "2",
// prefill appends go through the device batched inject (one copy + one launch
// per 512 rows) instead of one Inject per prompt row; the device picks its
// internal path (1 = batched mix + fused K/V, 2 = mix + GEMM). Unset keeps
// today's.
bool PrimeBatchEnabled() {
  static const bool batch = [] {
    const char* e = std::getenv("SUPERROC_DSPARK_PRIME_BATCH");
    return e != nullptr && ((e[0] == '1' || e[0] == '2') && e[1] == '\0');
  }();
  return batch;
}

// SUPERROC_DSPARK_P_MIN (read once). Unset or empty keeps every drafted
// row (today's code path exactly). When set, Propose keeps ids[0..j) where
// j is the first index with p_max[j] < P_MIN, at least 1.
struct PminGate {
  bool enabled = false;
  float value = 0.0F;
};

const PminGate& GetPminGate() {
  static const PminGate gate = [] {
    PminGate g;
    const char* e = std::getenv("SUPERROC_DSPARK_P_MIN");
    if (e == nullptr || e[0] == '\0') {
      return g;
    }
    g.enabled = true;
    g.value = std::strtof(e, nullptr);
    return g;
  }();
  return gate;
}

// SUPERROC_DSPARK_GOVERN (read once). Unset (or malformed) keeps today's code
// path exactly. When "<min>:<pause>", AcceptFeedback tracks an EMA of accepted
// tokens per round and Propose pauses drafting while the EMA is low.
struct GovernConfig {
  bool enabled = false;
  float min = 0.0F;
  unsigned long pause = 0;
};

const GovernConfig& GetGovernConfig() {
  static const GovernConfig cfg = [] {
    GovernConfig c;
    const char* e = std::getenv("SUPERROC_DSPARK_GOVERN");
    if (e == nullptr || e[0] == '\0') {
      return c;
    }
    char* end = nullptr;
    const float min = std::strtof(e, &end);
    if (end == e || !(min > 0.0F) || *end != ':') {
      return c;
    }
    char* pend = nullptr;
    const long pause = std::strtol(end + 1, &pend, 10);
    if (pend == end + 1 || *pend != '\0' || pause <= 0) {
      return c;
    }
    c.enabled = true;
    c.min = min;
    c.pause = static_cast<unsigned long>(pause);
    return c;
  }();
  return cfg;
}

// Snapshots v1 (Q3): the payload is empty and restore is a cold Reset, so
// the snapshot object itself carries no state.
class InkDsparkEmptySnapshot final : public speculative::IDraftBackendSnapshot {
public:
  [[nodiscard]] std::size_t PayloadBytes() const noexcept override { return 0; }
  [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
    return 0;
  }
  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t>) const override {
    return 0;
  }
};

void LogDraftFailureOnce(const std::string& error) {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true)) {
    std::fprintf(stderr,
                 "ink dspark: draft block failed (%s); this step runs "
                 "without drafting\n",
                 error.c_str());
  }
}

void LogCacheLimitOnce(std::uint32_t position, std::uint32_t capacity) {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true)) {
    std::fprintf(stderr,
                 "ink dspark: committed position %u reached the drafter "
                 "cache capacity %u; drafting is off until the session "
                 "resets\n",
                 position, capacity);
  }
}

}  // namespace

std::shared_ptr<const InkDsparkGpuModel> InkDsparkGpuModel::Create(
    std::shared_ptr<const core::GgufReader> draft_reader,
    std::shared_ptr<const QwenGpuModel> target_model, std::string* error_msg) {
  if (draft_reader == nullptr || target_model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "Ink DSpark needs a drafter reader and a target model";
    }
    return nullptr;
  }
  std::string error;
  auto weights = models::InkDsparkWeights::LoadFromGguf(*draft_reader, &error);
  if (!weights.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return nullptr;
  }
  auto head = models::InkDsparkTargetHead::Bind(target_model->GetReader(),
                                                weights->config, &error);
  if (!head.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return nullptr;
  }
  return std::shared_ptr<const InkDsparkGpuModel>(new InkDsparkGpuModel(
      std::move(draft_reader), std::move(target_model), *weights, *head));
}

std::shared_ptr<const InkDsparkGpuModel> InkDsparkGpuModel::CreateForTest(
    models::InkDsparkWeights weights, models::InkDsparkTargetHead head) {
  // The target reader/model are only used by Create's Bind step; the backend
  // itself reads weights and head only.
  return std::shared_ptr<const InkDsparkGpuModel>(new InkDsparkGpuModel(
      nullptr, nullptr, std::move(weights), std::move(head)));
}

InkDsparkGpuDraftBackend::InkDsparkGpuDraftBackend(
    std::shared_ptr<const InkDsparkGpuModel> model,
    std::unique_ptr<models::InkDsparkGpuSession> session,
    InkDsparkGpuDraftConfig config)
    : model_(std::move(model)),
      session_(std::move(session)),
      config_(config),
      taps_(model_->GetWeights().config.taps) {}

InkDsparkGpuDraftBackend::~InkDsparkGpuDraftBackend() = default;

std::unique_ptr<InkDsparkGpuDraftBackend> InkDsparkGpuDraftBackend::Create(
    std::shared_ptr<const InkDsparkGpuModel> model,
    InkDsparkGpuDraftConfig config, std::string* error_msg) {
  if (model == nullptr || config.max_draft_tokens == 0 ||
      model->GetWeights().config.block_size < 2) {
    if (error_msg != nullptr) {
      *error_msg = "Ink DSpark GPU draft configuration is invalid";
    }
    return nullptr;
  }
  config.max_draft_tokens = std::min(
      config.max_draft_tokens, model->GetWeights().config.block_size - 1U);
  // The backend sets the delivered configuration internally; no seat
  // environment is needed. The GPU session reads these at construction.
  ::setenv("SUPERROC_INK_GPU_BASIS", "f16", 1);
  ::setenv("SUPERROC_INK_GPU_FUSE", "0", 1);
  ::setenv("SUPERROC_INK_GPU_GEMM", "fp32", 1);
  std::unique_ptr<models::InkDsparkGpuSession> session;
  try {
    session = std::make_unique<models::InkDsparkGpuSession>(model->GetWeights(),
                                                            model->GetHead());
  } catch (const std::exception& ex) {
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return nullptr;
  }
  return std::unique_ptr<InkDsparkGpuDraftBackend>(new InkDsparkGpuDraftBackend(
      std::move(model), std::move(session), config));
}

bool InkDsparkGpuDraftBackend::AdvanceTo(std::uint32_t position) {
  if (position == next_inject_) {
    return true;
  }
  if (position < next_inject_) {
    return false;
  }
  if (disabled_) {
    next_inject_ = position;
    return true;
  }
  if (!RingCacheEnabled() && position > session_->max_positions()) {
    disabled_ = true;
    LogCacheLimitOnce(position, session_->max_positions());
    next_inject_ = position;
    return true;
  }
  std::string error;
  if (!session_->SkipTo(position, &error)) {
    return false;
  }
  next_inject_ = position;
  return true;
}

bool InkDsparkGpuDraftBackend::InjectRow(std::uint32_t position,
                                         const float* taps) {
  if (position != next_inject_) {
    return false;
  }
  if (!disabled_) {
    if (!RingCacheEnabled() && position >= session_->max_positions()) {
      disabled_ = true;
      LogCacheLimitOnce(position, session_->max_positions());
    } else {
      std::string error;
      if (!session_->Inject(position, taps, nullptr, &error)) {
        return false;
      }
    }
  }
  ++next_inject_;
  return true;
}

bool InkDsparkGpuDraftBackend::InjectRows(const float* rows,
                                          std::uint32_t first,
                                          std::size_t count) {
  // Opt-in prefill batch: one device call for the whole run when every row
  // fits the cache (or the ring is on). Falls through to the per-row loop
  // otherwise, which owns the mid-prompt cache-limit disable.
  if (PrimeBatchEnabled() && !disabled_ &&
      (RingCacheEnabled() ||
       static_cast<std::size_t>(first) + count <=
           static_cast<std::size_t>(session_->max_positions()))) {
    std::string error;
    if (!session_->InjectRows(first, static_cast<std::uint32_t>(count), rows,
                              &error)) {
      return false;
    }
    next_inject_ += static_cast<std::uint32_t>(count);
    return true;
  }
  const std::size_t width = FeatureWidth();
  for (std::size_t row = 0; row < count; ++row) {
    if (!InjectRow(first + static_cast<std::uint32_t>(row),
                   rows + row * width)) {
      return false;
    }
  }
  return true;
}

bool InkDsparkGpuDraftBackend::FlushPending(std::uint32_t position) {
  if (pending_target_features_.empty()) {
    // Nothing held back: a cold (restored / cancelled) session skips to the
    // caller's frontier, a warm one is already there.
    return AdvanceTo(position);
  }
  const std::size_t width = FeatureWidth();
  if (width == 0 || pending_target_features_.size() % width != 0) {
    return false;
  }
  const std::size_t rows = pending_target_features_.size() / width;
  if (static_cast<std::size_t>(next_inject_) + rows != position) {
    return false;
  }
  std::vector<float> held = std::move(pending_target_features_);
  pending_target_features_.clear();
  return InjectRows(held.data(), next_inject_, rows);
}

bool InkDsparkGpuDraftBackend::PrimeTargetContext(
    const speculative::DraftTargetContext& context) {
  Reset();
  if (context.prompt_tokens.empty()) {
    return false;
  }
  const std::size_t num_tokens = context.prompt_tokens.size();
  const std::size_t width = FeatureWidth();
  const bool skip_all = context.skip_tokens == num_tokens;
  if (context.skip_tokens > num_tokens ||
      (!skip_all &&
       (context.hidden_size != width ||
        context.prompt_hidden_states.size() != num_tokens * width))) {
    return false;
  }
  try {
    // Only the last runtime-window prompt rows are injected; the
    // verifier marks the leading rows that can never enter the window.
    if (context.skip_tokens > 0 && !AdvanceTo(context.skip_tokens)) {
      Reset();
      return false;
    }
    if (context.skip_tokens < num_tokens) {
      const std::size_t inject = num_tokens - context.skip_tokens;
      const float* rows = context.prompt_hidden_states.data() +
                          static_cast<std::size_t>(context.skip_tokens) * width;
      if (!InjectRows(rows, context.skip_tokens, inject)) {
        Reset();
        return false;
      }
    }
    // A prime that injected at least the window's anchor row rebuilds a
    // trustworthy cache; a fully skipped chunk has no anchor to draft from.
    injected_any_ = context.skip_tokens < num_tokens;
    primed_ = true;
    return true;
  } catch (const std::exception&) {
    Reset();
    return false;
  }
}

bool InkDsparkGpuDraftBackend::AppendTargetContext(
    const speculative::DraftTargetContext& context, std::uint32_t position) {
  const bool skip_all = context.skip_tokens == context.prompt_tokens.size();
  if (proposal_active_ || context.skip_tokens > context.prompt_tokens.size() ||
      (!skip_all && (context.hidden_size != FeatureWidth() ||
                     context.prompt_hidden_states.size() !=
                         context.prompt_tokens.size() * context.hidden_size))) {
    Reset();
    return false;
  }
  // A cold session (snapshot restore / cancel Reset) re-primes here:
  // FlushPending skips it to this frontier before these rows inject. A skip
  // the caller did not declare through skip_tokens is a hole: the zeroed span
  // [next_inject_, position) may sit inside the drafter's attention window, so
  // the session stays incoherent until a later full prime. A declared
  // skip_tokens span (below the caller's final window) is safe by contract.
  const std::size_t width = FeatureWidth();
  const std::size_t pending_rows =
      width == 0 ? 0U : pending_target_features_.size() / width;
  const bool undeclared_gap =
      width != 0 && static_cast<std::uint64_t>(next_inject_) + pending_rows <
                        static_cast<std::uint64_t>(position);
  if (!FlushPending(position)) {
    Reset();
    return false;
  }
  if (context.skip_tokens > 0 && !AdvanceTo(position + context.skip_tokens)) {
    Reset();
    return false;
  }
  const std::size_t inject = context.prompt_tokens.size() - context.skip_tokens;
  if (inject > 0) {
    const float* rows =
        context.prompt_hidden_states.data() +
        static_cast<std::size_t>(context.skip_tokens) * context.hidden_size;
    if (!InjectRows(rows, position + context.skip_tokens, inject)) {
      Reset();
      return false;
    }
  }
  // The fresh injected run starts at position + skip_tokens: everything below
  // it (the flushed gap plus the declared below-window skip) was zeroed, so its
  // tail is the lowest row a draft can trust. A gap the caller did not declare
  // (cold restore / cancel resume) leaves drafting off until a full window of
  // this run sits under the frontier (checked in Propose). A declared skip that
  // lands the run inside the final window is exactly why the long-prompt
  // checkpoint restore keeps drafting while the defects stay closed.
  const std::uint32_t run_start = position + context.skip_tokens;
  if (undeclared_gap && run_start > injected_floor_) {
    injected_floor_ = run_start;
  }
  if (inject > 0) {
    injected_any_ = true;
  }
  primed_ = true;
  return true;
}

void InkDsparkGpuDraftBackend::UpdateTargetHidden(
    std::span<const float> hidden) {
  if (hidden.size() != FeatureWidth()) {
    throw std::invalid_argument(
        "Ink DSpark committed target feature width is invalid");
  }
  // Held host-side until the next Propose / Append, i.e. after the verify
  // pass decided this row (Q5). The verifier only calls this for committed
  // input rows, so a rejected row never reaches the drafter.
  pending_target_features_.insert(pending_target_features_.end(),
                                  hidden.begin(), hidden.end());
}

speculative::DraftProposal InkDsparkGpuDraftBackend::Propose(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens) {
  speculative::DraftProposal proposal;
  proposal.start_pos = current_pos;
  if (!primed_ || !injected_any_ || disabled_ || prompt_tokens.empty() ||
      current_pos == 0 || max_tokens == 0) {
    return proposal;
  }
  if (proposal_active_) {
    throw std::logic_error("Ink DSpark GPU proposal feedback is pending");
  }
  // Coherence: every target position since the last prime must be either
  // injected or held in the pending feature buffer that FlushPending feeds.
  // A gap means a target-only step skipped upkeep (sample / forced token) and
  // the cache has a zeroed span. Never SkipTo over it and never draft from it:
  // drop the stale pending rows and remember where injection will resume, so
  // no draft reads the zeros until they fall outside the attention window.
  const std::size_t width = FeatureWidth();
  if (width == 0 || pending_target_features_.size() % width != 0) {
    throw std::logic_error(
        "Ink DSpark committed target feature history is incomplete");
  }
  const std::size_t pending_rows = pending_target_features_.size() / width;
  if (static_cast<std::uint64_t>(next_inject_) + pending_rows !=
      static_cast<std::uint64_t>(current_pos)) {
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    pending_target_features_.clear();
    return proposal;
  }
  if (!FlushPending(current_pos)) {
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    pending_target_features_.clear();
    return proposal;
  }
  if (disabled_ || current_pos != next_inject_) {
    return proposal;
  }
  // Never draft while a zeroed span from an undeclared skip is inside the rows
  // the draft would read: the frontier has to sit a full attention window past
  // where injection resumed over that span.
  const std::uint32_t window = TargetHistoryCapacity();
  if (injected_floor_ != 0 &&
      (window == 0 ||
       static_cast<std::uint64_t>(current_pos) <
           static_cast<std::uint64_t>(injected_floor_) + window)) {
    return proposal;
  }
  // Governor: committed positions are already injected above, so a pause
  // is a plain empty proposal (the verifier runs a target-only step).
  const GovernConfig& govern = GetGovernConfig();
  if (govern.enabled && govern_pause_left_ > 0) {
    --govern_pause_left_;
    ++govern_paused_total_;
    if (govern_pause_left_ == 0) {
      // A probe: draft again so the EMA can recover on real acceptance.
      govern_ema_ = static_cast<double>(govern.min) + 1.0;
    }
    std::fprintf(
        stderr, "[ink dspark govern] paused left=%lu total=%llu ema=%.4f\n",
        govern_pause_left_,
        static_cast<unsigned long long>(govern_paused_total_), govern_ema_);
    return proposal;
  }
  const std::uint32_t context_budget =
      current_pos < config_.max_context ? config_.max_context - current_pos - 1U
                                        : 0U;
  const std::uint32_t count =
      std::min({max_tokens, config_.max_draft_tokens, context_budget});
  if (count == 0) {
    return proposal;
  }
  std::array<std::uint32_t, 7> ids{};
  std::array<float, 7> pmax{};
  float* pmax_out = nullptr;
  const PminGate& gate = GetPminGate();
  // The pmax buffer is only filled when the env is set; otherwise the call
  // below is today's code path exactly.
  if (gate.enabled) {
    pmax_out = pmax.data();
  }
  std::string error;
  // The verifier's sequence ends with the current (anchor) token, the token
  // at current_pos that has not been fed to the target yet -- DraftBlock's
  // id_last, with the context features of current_pos - 1 already injected.
  if (!session_->DraftBlock(current_pos, prompt_tokens.back(), count,
                            ids.data(), nullptr, nullptr, nullptr, &error,
                            pmax_out)) {
    LogDraftFailureOnce(error);
    return proposal;
  }
  std::uint32_t keep = count;
  if (gate.enabled) {
    keep = models::InkDsparkPminKeepCount(pmax.data(), count, gate.value);
  }
  proposed_tokens_.assign(ids.begin(), ids.begin() + keep);
  proposal.tokens = proposed_tokens_;
  proposal_active_ = !proposal.tokens.empty();
  return proposal;
}

void InkDsparkGpuDraftBackend::AcceptFeedback(
    std::span<const tokenization::TokenId> accepted,
    tokenization::TokenId correction_token) {
  (void)correction_token;
  if (!proposal_active_ || accepted.size() > proposed_tokens_.size()) {
    throw std::logic_error("Ink DSpark GPU proposal feedback is invalid");
  }
  proposal_active_ = false;
  proposed_tokens_.clear();
  const GovernConfig& govern = GetGovernConfig();
  if (govern.enabled) {
    govern_ema_ =
        0.75 * govern_ema_ + 0.25 * static_cast<double>(accepted.size());
    if (govern_ema_ < static_cast<double>(govern.min)) {
      govern_pause_left_ = govern.pause;
    }
  }
}

std::size_t InkDsparkGpuDraftBackend::SnapshotPayloadBytes() const {
  return 0;
}

std::optional<std::size_t> InkDsparkGpuDraftBackend::SnapshotPayloadBytesAt(
    std::uint32_t position) const {
  (void)position;
  return std::optional<std::size_t>(0U);
}

std::unique_ptr<speculative::IDraftBackendSnapshot>
InkDsparkGpuDraftBackend::Snapshot() const {
  return std::make_unique<InkDsparkEmptySnapshot>();
}

void InkDsparkGpuDraftBackend::RestoreSnapshot(
    const speculative::IDraftBackendSnapshot& snapshot) {
  if (dynamic_cast<const InkDsparkEmptySnapshot*>(&snapshot) == nullptr) {
    throw std::invalid_argument(
        "Ink DSpark draft snapshot is incompatible with the backend");
  }
  Reset();
}

void InkDsparkGpuDraftBackend::RestorePersistentSnapshot(
    std::span<const std::uint8_t> payload) {
  if (!payload.empty()) {
    throw std::invalid_argument(
        "Ink DSpark persistent payload must be empty in v1");
  }
  Reset();
}

void InkDsparkGpuDraftBackend::Reset() noexcept {
  if (session_ != nullptr) {
    session_->Reset();
  }
  pending_target_features_.clear();
  proposed_tokens_.clear();
  next_inject_ = 0;
  primed_ = false;
  injected_any_ = false;
  injected_floor_ = 0;
  proposal_active_ = false;
  disabled_ = false;
  govern_ema_ = 2.0;
  govern_pause_left_ = 0;
}

void InkDsparkGpuDraftBackend::BeginRequest() noexcept {
  // Retained-prefix reuse keeps the drafter state of the retained target
  // prefix; a restored (cold) session re-primes through Append / Propose.
  govern_ema_ = 2.0;
  govern_pause_left_ = 0;
}

void InkDsparkGpuDraftBackend::DiscardPendingTargetContext(
    std::uint32_t position) {
  (void)position;
  Reset();
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
