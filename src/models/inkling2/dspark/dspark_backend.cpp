#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling2/dspark/dspark_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/mtp/mtp_sampled_row.hpp"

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

// SUPERROC_INK_DSPARK_SAMPLED (read once). Unset keeps the greedy-only
// path. When "1" ProposeSampled draws on the device (one select kernel per
// link, single copy back); when "host" it draws one link at a time with the
// shared top-K sampler for comparison.
int SampledMode() {
  static const int mode = [] {
    const char* e = std::getenv("SUPERROC_INK_DSPARK_SAMPLED");
    if (e == nullptr || e[0] == '\0') {
      return 0;
    }
    if (e[0] == '1' && e[1] == '\0') {
      return 1;
    }
    if (std::strcmp(e, "host") == 0) {
      return 2;
    }
    return 0;
  }();
  return mode;
}

bool SampledProposalsEnabled() {
  return SampledMode() != 0;
}

// SUPERROC_INK_DSPARK_SAMPLED_TOPK (read once): width of each reported
// proposal row. Default 16, clamped to 1..64.
std::size_t SampledTopK() {
  static const std::size_t top_k = [] {
    const char* e = std::getenv("SUPERROC_INK_DSPARK_SAMPLED_TOPK");
    if (e == nullptr || e[0] == '\0') {
      return static_cast<std::size_t>(16);
    }
    return static_cast<std::size_t>(std::clamp(std::atoi(e), 1, 64));
  }();
  return top_k;
}

// Host view of one link row for the shared top-K sampler.
struct SampledLinkRow {
  const float* data = nullptr;
  std::size_t count = 0;
  float operator[](std::size_t index) const { return data[index]; }
  std::size_t size() const { return count; }
};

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

void LogSampledLengthOnce(std::uint32_t count) {
  static std::atomic<bool> reported{false};
  if (!reported.exchange(true)) {
    std::fprintf(stderr, "ink dspark: sampled proposal length %u\n", count);
  }
}

bool TraceEnabled() {
  static const bool trace = [] {
    const char* e = std::getenv("SUPERROC_INK_DSPARK_TRACE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return trace;
}

// SUPERROC_INK_DSPARK_RESUME (read once). Unset (or not exactly "1") keeps
// the cold snapshot-restore behavior: a restored prefix always counts as an
// undeclared gap. When "1" a restore that re-feeds the same prefix the
// device rows were built from rewinds to it instead of raising the floor.
bool ResumeEnabled() {
  static const bool resume = [] {
    const char* e = std::getenv("SUPERROC_INK_DSPARK_RESUME");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return resume;
}

}  // namespace

void InkDsparkGpuDraftBackend::ReportTraces() const {
  if (!TraceEnabled()) {
    return;
  }
  const std::uint64_t total = trace_blocks_ + trace_switch_off_ +
                              trace_not_ready_ + trace_gap_ + trace_flush_ +
                              trace_pos_ + trace_floor_ + trace_govern_ +
                              trace_zero_ + trace_link_fail_;
  if (total > 0) {
    const double mean_ms = trace_blocks_ > 0
                               ? trace_ms_ / static_cast<double>(trace_blocks_)
                               : 0.0;
    std::fprintf(stderr,
                 "ink dspark sampled trace blocks=%llu switch_off=%llu "
                 "not_ready=%llu gap=%llu flush=%llu pos=%llu floor=%llu "
                 "govern=%llu zero=%llu link_fail=%llu ms_mean=%.3f\n",
                 static_cast<unsigned long long>(trace_blocks_),
                 static_cast<unsigned long long>(trace_switch_off_),
                 static_cast<unsigned long long>(trace_not_ready_),
                 static_cast<unsigned long long>(trace_gap_),
                 static_cast<unsigned long long>(trace_flush_),
                 static_cast<unsigned long long>(trace_pos_),
                 static_cast<unsigned long long>(trace_floor_),
                 static_cast<unsigned long long>(trace_govern_),
                 static_cast<unsigned long long>(trace_zero_),
                 static_cast<unsigned long long>(trace_link_fail_), mean_ms);
  }
  const std::uint64_t gtotal =
      trace_g_blocks_ + trace_g_floor_ + trace_g_govern_ + trace_g_other_;
  if (gtotal > 0) {
    std::fprintf(stderr,
                 "ink dspark greedy trace blocks=%llu floor=%llu govern=%llu "
                 "other=%llu\n",
                 static_cast<unsigned long long>(trace_g_blocks_),
                 static_cast<unsigned long long>(trace_g_floor_),
                 static_cast<unsigned long long>(trace_g_govern_),
                 static_cast<unsigned long long>(trace_g_other_));
  }
}

void InkDsparkGpuDraftBackend::ResetTraces() noexcept {
  trace_blocks_ = 0;
  trace_switch_off_ = 0;
  trace_not_ready_ = 0;
  trace_gap_ = 0;
  trace_flush_ = 0;
  trace_pos_ = 0;
  trace_floor_ = 0;
  trace_govern_ = 0;
  trace_zero_ = 0;
  trace_link_fail_ = 0;
  trace_ms_ = 0.0;
  trace_g_blocks_ = 0;
  trace_g_floor_ = 0;
  trace_g_govern_ = 0;
  trace_g_other_ = 0;
}

bool InkDsparkGpuDraftBackend::ResumeOverlapMatches(
    std::span<const tokenization::TokenId> tokens,
    std::uint32_t position) const noexcept {
  if (tokens.empty()) {
    return true;
  }
  const std::uint64_t hist_size = token_hist_.size();
  if (static_cast<std::uint64_t>(position) >= hist_size) {
    return true;
  }
  // A follow-up re-feeds the previous reply through the chat template, so
  // the re-fed rows can open with a few channel framing tokens that the
  // recorded generated rows do not carry (or carry in another channel).
  // Skip that short leading framing on both sides before comparing. Only
  // the head of the re-fed span is compared: re-encoding a long reply
  // through text can drift tokenization deeper in (whitespace, channel
  // markers), while a real history edit diverges at its first changed
  // token. A missed resume only costs a floor, never a wrong rewind: the
  // re-injected rows overwrite the whole span either way.
  // Recorded assistant turns may also open with a thinking segment while
  // the template re-feed carries only the answer channel, so a direct head
  // comparison can mismatch on same-history prefixes (the thinking head
  // against the answer head). Besides the direct alignment, also try the
  // offset just past each leading channel-marker run (bounded): the first
  // content run that matches the re-fed head wins. A real history edit
  // matches at no offset and still floors.
  // Framing ids live at the top of the vocabulary; content that rare would
  // only cost a missed resume (a floor), never a wrong rewind.
  static constexpr std::uint32_t kFramingFloor = 200000U;
  static constexpr std::size_t kMaxFraming = 8U;
  static constexpr std::size_t kHeadTokens = 16U;
  static constexpr std::size_t kMaxThinkSkip = 4096U;
  std::size_t new_skip = 0;
  while (new_skip < tokens.size() && new_skip < kMaxFraming &&
         tokens[new_skip] >= kFramingFloor &&
         tokens[new_skip] != tokenization::kInvalidTokenId) {
    ++new_skip;
  }
  std::size_t hist_skip = 0;
  while (hist_skip < kMaxFraming &&
         static_cast<std::uint64_t>(position) + hist_skip < hist_size &&
         token_hist_[static_cast<std::size_t>(position) + hist_skip] >=
             kFramingFloor &&
         token_hist_[static_cast<std::size_t>(position) + hist_skip] !=
             tokenization::kInvalidTokenId) {
    ++hist_skip;
  }
  const std::size_t pos = static_cast<std::size_t>(position);
  const std::size_t hsize = static_cast<std::size_t>(hist_size);
  const std::size_t tok_avail = tokens.size() - new_skip;
  auto head_matches_at = [&](std::size_t hskip) -> bool {
    if (pos + hskip >= hsize) {
      return false;
    }
    std::size_t avail = hsize - pos - hskip;
    if (avail > tok_avail) {
      avail = tok_avail;
    }
    if (avail > kHeadTokens) {
      avail = kHeadTokens;
    }
    for (std::size_t i = 0; i < avail; ++i) {
      if (token_hist_[pos + hskip + i] != tokens[new_skip + i]) {
        return false;
      }
    }
    return true;
  };
  // Direct alignment first (legacy behavior, including its vacuous match
  // when neither side has head tokens left).
  {
    const std::uint64_t hist_avail = hist_size - position - hist_skip;
    std::size_t known = hist_avail < tok_avail
                            ? static_cast<std::size_t>(hist_avail)
                            : tok_avail;
    if (known > kHeadTokens) {
      known = kHeadTokens;
    }
    bool direct = true;
    for (std::size_t i = 0; i < known; ++i) {
      if (token_hist_[pos + hist_skip + i] != tokens[new_skip + i]) {
        direct = false;
        break;
      }
    }
    if (direct) {
      return true;
    }
  }
  // Otherwise seek past leading channel segments (a thinking segment opens
  // with framing, holds content, and closes with framing before the answer
  // channel opens). Each offset just past a framing run is a candidate;
  // the seek only widens where a resume may start, never what counts as a
  // match (still the full re-fed head, still at least one token).
  std::size_t scan = hist_skip;
  std::size_t examined = 0;
  while (examined < kMaxThinkSkip && pos + scan < hsize) {
    while (examined < kMaxThinkSkip && pos + scan < hsize &&
           token_hist_[pos + scan] < kFramingFloor &&
           token_hist_[pos + scan] != tokenization::kInvalidTokenId) {
      ++scan;
      ++examined;
    }
    if (!(pos + scan < hsize) || examined >= kMaxThinkSkip) {
      break;
    }
    if (token_hist_[pos + scan] == tokenization::kInvalidTokenId) {
      break;
    }
    std::size_t run = 0;
    while (run < kMaxFraming && pos + scan < hsize &&
           token_hist_[pos + scan] >= kFramingFloor &&
           token_hist_[pos + scan] != tokenization::kInvalidTokenId) {
      ++scan;
      ++run;
      ++examined;
    }
    if (run == 0) {
      break;
    }
    if (head_matches_at(scan)) {
      return true;
    }
  }
  return false;
}

void InkDsparkGpuDraftBackend::NoteCommittedTokens(
    std::span<const tokenization::TokenId> tokens, std::uint32_t position) {
  if (!ResumeEnabled() || tokens.empty()) {
    return;
  }
  const std::size_t need = static_cast<std::size_t>(position) + tokens.size();
  if (token_hist_.size() < need) {
    token_hist_.resize(need, tokenization::kInvalidTokenId);
  }
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    token_hist_[static_cast<std::size_t>(position) + i] = tokens[i];
  }
}

bool InkDsparkGpuDraftBackend::TryResumeRewind(std::uint32_t position,
                                               std::string* error_msg) {
  if (session_ == nullptr || position >= next_inject_ ||
      position < valid_base_ || position > token_hist_.size() ||
      session_->injected() < next_inject_ ||
      session_->injected() - position > session_->max_positions()) {
    return false;
  }
  std::string error;
  if (!session_->RewindTo(position, &error)) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return false;
  }
  next_inject_ = position;
  return true;
}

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

InkDsparkGpuDraftBackend::~InkDsparkGpuDraftBackend() {
  ReportTraces();
}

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
  ReportTraces();
  ResetTraces();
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
    if (ResumeEnabled()) {
      token_hist_.assign(context.prompt_tokens.begin(),
                         context.prompt_tokens.end());
      valid_base_ = context.skip_tokens;
      restored_ = false;
    }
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
  // With resume on, a restore that re-feeds the prefix the device rows were
  // built from rewinds to it instead: same tokens, rows still valid.
  if (ResumeEnabled() && restored_) {
    restored_ = false;
    if (position < next_inject_) {
      const bool coherent =
          pending_target_features_.empty() &&
          ResumeOverlapMatches(context.prompt_tokens, position);
      if (TraceEnabled()) {
        std::size_t mismatch_at = context.prompt_tokens.size();
        const std::uint64_t hist_size =
            static_cast<std::uint64_t>(token_hist_.size());
        std::size_t new_skip = 0;
        while (new_skip < context.prompt_tokens.size() && new_skip < 8U &&
               context.prompt_tokens[new_skip] >= 200000U &&
               context.prompt_tokens[new_skip] !=
                   tokenization::kInvalidTokenId) {
          ++new_skip;
        }
        std::size_t hist_skip = 0;
        while (hist_skip < 8U &&
               static_cast<std::uint64_t>(position) + hist_skip < hist_size &&
               token_hist_[static_cast<std::size_t>(position) + hist_skip] >=
                   200000U &&
               token_hist_[static_cast<std::size_t>(position) + hist_skip] !=
                   tokenization::kInvalidTokenId) {
          ++hist_skip;
        }
        if (static_cast<std::uint64_t>(position) + hist_skip < hist_size &&
            new_skip < context.prompt_tokens.size()) {
          const std::uint64_t avail = hist_size - position - hist_skip;
          const std::size_t tok_avail = context.prompt_tokens.size() - new_skip;
          const std::size_t known =
              avail < tok_avail ? static_cast<std::size_t>(avail) : tok_avail;
          mismatch_at = known + new_skip;
          for (std::size_t i = 0; i < known; ++i) {
            if (token_hist_[static_cast<std::size_t>(position) + hist_skip +
                            i] != context.prompt_tokens[new_skip + i]) {
              mismatch_at = i + new_skip;
              break;
            }
          }
        } else {
          mismatch_at = new_skip;
        }
        std::uint32_t new_tok = 0;
        std::uint32_t hist_tok = 0;
        if (mismatch_at < context.prompt_tokens.size()) {
          new_tok = context.prompt_tokens[mismatch_at];
          if (static_cast<std::uint64_t>(position) + hist_skip +
                  (mismatch_at - new_skip) <
              hist_size) {
            hist_tok = token_hist_[static_cast<std::size_t>(position) +
                                   hist_skip + (mismatch_at - new_skip)];
          }
        }
        std::fprintf(stderr,
                     "ink dspark resume position=%u suffix=%zu hist=%llu "
                     "next=%u coherent=%d mismatch_at=%zu new=%u hist=%u\n",
                     position, context.prompt_tokens.size(),
                     static_cast<unsigned long long>(hist_size), next_inject_,
                     coherent ? 1 : 0, mismatch_at, new_tok, hist_tok);
      }
      std::string rewind_error;
      if (!coherent || !TryResumeRewind(position, &rewind_error)) {
        Reset();
      }
    }
  }
  const std::size_t width = FeatureWidth();
  const std::size_t pending_rows =
      width == 0 ? 0U : pending_target_features_.size() / width;
  const std::uint64_t pre_next =
      static_cast<std::uint64_t>(next_inject_) + pending_rows;
  const bool undeclared_gap =
      width != 0 && pre_next < static_cast<std::uint64_t>(position);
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
  if (undeclared_gap) {
    if (ResumeEnabled()) {
      // Rows below the fresh run are not the recorded tokens; the suffix
      // below re-records its own.
      for (std::uint64_t p = pre_next;
           p < static_cast<std::uint64_t>(run_start); ++p) {
        if (p < token_hist_.size()) {
          token_hist_[static_cast<std::size_t>(p)] =
              tokenization::kInvalidTokenId;
        }
      }
      if (run_start > valid_base_) {
        valid_base_ = run_start;
      }
    }
    if (run_start > injected_floor_) {
      injected_floor_ = run_start;
    }
    if (TraceEnabled()) {
      std::fprintf(stderr,
                   "ink dspark floor position=%u skip=%u run_start=%u\n",
                   position, context.skip_tokens, run_start);
    }
  }
  if (inject > 0) {
    injected_any_ = true;
  }
  if (ResumeEnabled()) {
    NoteCommittedTokens(context.prompt_tokens, position);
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
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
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
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    pending_target_features_.clear();
    return proposal;
  }
  if (!FlushPending(current_pos)) {
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    pending_target_features_.clear();
    return proposal;
  }
  if (disabled_ || current_pos != next_inject_) {
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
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
    if (TraceEnabled()) {
      ++trace_g_floor_;
    }
    return proposal;
  }
  // Governor: committed positions are already injected above, so a pause
  // is a plain empty proposal (the verifier runs a target-only step).
  const GovernConfig& govern = GetGovernConfig();
  if (govern.enabled && govern_pause_left_ > 0) {
    if (TraceEnabled()) {
      ++trace_g_govern_;
    }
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
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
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
  if (TraceEnabled() && proposal_active_) {
    ++trace_g_blocks_;
  }
  return proposal;
}

bool InkDsparkGpuDraftBackend::SupportsSampledProposals() const noexcept {
  return SampledProposalsEnabled();
}

speculative::DraftProposal InkDsparkGpuDraftBackend::ProposeSampled(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens, float temperature,
    std::uint64_t* rng_state) {
  speculative::DraftProposal proposal;
  proposal.start_pos = current_pos;
  // Without the switch this path stays off: degrade to a target-only step,
  // exactly what the verifier did before the switch existed.
  if (!SampledProposalsEnabled()) {
    if (TraceEnabled()) {
      ++trace_switch_off_;
    }
    return proposal;
  }
  if (!std::isfinite(temperature) || temperature <= 0.0F ||
      rng_state == nullptr) {
    throw std::invalid_argument(
        "Ink DSpark sampled proposal needs a temperature and RNG state");
  }
  if (!primed_ || !injected_any_ || disabled_ || prompt_tokens.empty() ||
      current_pos == 0 || max_tokens == 0) {
    if (TraceEnabled()) {
      ++trace_not_ready_;
    }
    return proposal;
  }
  if (proposal_active_) {
    throw std::logic_error("Ink DSpark GPU proposal feedback is pending");
  }
  // Same coherence rules as the greedy path: a gap means a target-only step
  // skipped upkeep, so draft nothing until the window covers it again.
  const std::size_t width = FeatureWidth();
  if (width == 0 || pending_target_features_.size() % width != 0) {
    throw std::logic_error(
        "Ink DSpark committed target feature history is incomplete");
  }
  const std::size_t pending_rows = pending_target_features_.size() / width;
  if (static_cast<std::uint64_t>(next_inject_) + pending_rows !=
      static_cast<std::uint64_t>(current_pos)) {
    if (TraceEnabled()) {
      ++trace_gap_;
    }
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    pending_target_features_.clear();
    return proposal;
  }
  if (!FlushPending(current_pos)) {
    if (TraceEnabled()) {
      ++trace_flush_;
    }
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    pending_target_features_.clear();
    return proposal;
  }
  if (disabled_ || current_pos != next_inject_) {
    if (TraceEnabled()) {
      ++trace_pos_;
    }
    return proposal;
  }
  const std::uint32_t window = TargetHistoryCapacity();
  if (injected_floor_ != 0 &&
      (window == 0 ||
       static_cast<std::uint64_t>(current_pos) <
           static_cast<std::uint64_t>(injected_floor_) + window)) {
    if (TraceEnabled()) {
      ++trace_floor_;
    }
    return proposal;
  }
  // Governor: decided before the first draw, like the greedy path. The
  // confidence gate never cuts this path: a sampled token is never dropped
  // for its own probability.
  const GovernConfig& govern = GetGovernConfig();
  if (govern.enabled && govern_pause_left_ > 0) {
    if (TraceEnabled()) {
      ++trace_govern_;
    }
    --govern_pause_left_;
    ++govern_paused_total_;
    if (govern_pause_left_ == 0) {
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
  // One block holds block_size rows; the per-link path supports the same
  // link count the chained path drafts, so the error path stays unreachable.
  const std::uint32_t block_links =
      model_->GetWeights().config.block_size >= 1U
          ? model_->GetWeights().config.block_size - 1U
          : 0U;
  const std::uint32_t count = std::min(
      {max_tokens, config_.max_draft_tokens, context_budget, block_links});
  if (count == 0) {
    if (TraceEnabled()) {
      ++trace_zero_;
    }
    return proposal;
  }
  LogSampledLengthOnce(count);
  const std::size_t top_k = SampledTopK();
  const std::uint32_t vocab = model_->GetWeights().config.vocab_unpadded;
  const auto link_start = std::chrono::steady_clock::now();
  std::string error;
  if (SampledMode() == 1) {
    float uniforms[7] = {};
    for (std::uint32_t i = 0; i < count; ++i) {
      uniforms[i] =
          static_cast<float>(::superroc::sampling::Uniform(rng_state));
    }
    std::vector<std::uint32_t> tokens(static_cast<std::size_t>(count));
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(count) * top_k);
    std::vector<float> probs(static_cast<std::size_t>(count) * top_k);
    if (!session_->DraftSampledDevice(
            current_pos, prompt_tokens.back(), count, temperature, uniforms,
            static_cast<std::uint32_t>(top_k), tokens.data(), ids.data(),
            probs.data(), &error)) {
      if (TraceEnabled()) {
        ++trace_link_fail_;
      }
      LogDraftFailureOnce(error);
      return proposal;
    }
    proposal.candidates_per_token = top_k;
    proposed_tokens_.assign(tokens.begin(), tokens.end());
    proposal.candidate_ids.assign(ids.begin(), ids.end());
    proposal.candidate_probabilities.assign(probs.begin(), probs.end());
    proposal.tokens = proposed_tokens_;
    proposal_active_ = !proposal.tokens.empty();
    if (TraceEnabled()) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - link_start)
                            .count();
      trace_ms_ += ms;
      if (proposal_active_) {
        ++trace_blocks_;
      }
    }
    return proposal;
  }
  std::vector<float> row(static_cast<std::size_t>(vocab));
  proposal.candidates_per_token = top_k;
  proposal.candidate_ids.reserve(static_cast<std::size_t>(count) * top_k);
  proposal.candidate_probabilities.reserve(static_cast<std::size_t>(count) *
                                           top_k);
  proposed_tokens_.clear();
  proposed_tokens_.reserve(count);
  // The verifier's sequence ends with the current (anchor) token; link 0
  // conditions on it, later links on the drawn token before them.
  std::uint32_t id_prev = prompt_tokens.back();
  for (std::uint32_t link = 0; link < count; ++link) {
    if (!session_->DraftLink(current_pos, id_prev, link, row.data(), &error)) {
      if (TraceEnabled()) {
        ++trace_link_fail_;
      }
      LogDraftFailureOnce(error);
      break;
    }
    // The row reports the distribution actually sampled; rejection sampling
    // downstream corrects any proposal row, so the output stays the target's.
    const tokenization::TokenId drawn = DrawSampledRow(
        SampledLinkRow{row.data(), row.size()}, temperature, top_k, rng_state,
        proposal.candidate_ids, proposal.candidate_probabilities);
    proposed_tokens_.push_back(drawn);
    id_prev = drawn;
  }
  proposal.tokens = proposed_tokens_;
  proposal_active_ = !proposal.tokens.empty();
  if (TraceEnabled()) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - link_start)
                          .count();
    trace_ms_ += ms;
    if (proposal_active_) {
      ++trace_blocks_;
    }
  }
  return proposal;
}

void InkDsparkGpuDraftBackend::AcceptFeedback(
    std::span<const tokenization::TokenId> accepted,
    tokenization::TokenId correction_token) {
  if (!proposal_active_ || accepted.size() > proposed_tokens_.size()) {
    throw std::logic_error("Ink DSpark GPU proposal feedback is invalid");
  }
  if (ResumeEnabled()) {
    // The verifier decided these rows; record them at the history tail so a
    // later restore can check its prefix against them.
    NoteCommittedTokens(accepted,
                        static_cast<std::uint32_t>(token_hist_.size()));
    NoteCommittedTokens(std::span(&correction_token, 1),
                        static_cast<std::uint32_t>(token_hist_.size()));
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
  if (ResumeEnabled() && !proposal_active_ &&
      token_hist_.size() >= next_inject_) {
    // The device still holds the rows the recorded history describes; the
    // next append either continues exactly, rewinds over a matching prefix,
    // or takes the cold path when the prefix differs. Held-back tail rows
    // belong to the abandoned tail and never inject.
    pending_target_features_.clear();
    restored_ = true;
    if (TraceEnabled()) {
      std::fprintf(stderr, "ink dspark restore kept hist=%zu next=%u\n",
                   token_hist_.size(), next_inject_);
    }
    return;
  }
  if (TraceEnabled() && ResumeEnabled()) {
    std::fprintf(stderr, "ink dspark restore cold hist=%zu next=%u active=%d\n",
                 token_hist_.size(), next_inject_, proposal_active_ ? 1 : 0);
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
  token_hist_.clear();
  valid_base_ = 0;
  restored_ = false;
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
  ReportTraces();
  ResetTraces();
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
