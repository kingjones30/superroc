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
#include "src/models/inkling2/dspark/dspark_tap_fence.hpp"
#include "src/models/inkling2/dspark/dspark_value.hpp"
#include "src/models/inkling2/inkling2_state.hpp"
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

// Snapshots v1 (Q3): the persistent payload is empty and a persistent
// restore is a cold Reset. With resume on, the in-memory snapshot keeps the
// committed token history at snapshot time, so a restore can tell whether
// the rows the device still holds below the restored position describe the
// same tokens (same conversation) whatever suffix follows.
class InkDsparkEmptySnapshot final : public speculative::IDraftBackendSnapshot {
public:
  InkDsparkEmptySnapshot() = default;
  explicit InkDsparkEmptySnapshot(std::vector<tokenization::TokenId> tokens)
      : tokens_(std::move(tokens)) {}
  [[nodiscard]] const std::vector<tokenization::TokenId>& tokens()
      const noexcept {
    return tokens_;
  }
  // The token list is host bookkeeping, not a drafter payload: the cache
  // reserves SnapshotPayloadBytesAt() (0) before the snapshot is taken and
  // skips a snapshot whose size differs, so the size stays 0.
  [[nodiscard]] std::size_t PayloadBytes() const noexcept override { return 0; }
  [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
    return 0;
  }
  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t>) const override {
    return 0;
  }

private:
  std::vector<tokenization::TokenId> tokens_;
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

// SUPERROC_DSPARK_WIDTH (read once): unset keeps the P_MIN + GOVERN path
// exactly. "auto" chooses the draft width by expected tokens per millisecond
// (device drafter round width rule).
bool WidthAutoEnv() {
  static const bool enabled = [] {
    const char* e = std::getenv("SUPERROC_DSPARK_WIDTH");
    return e != nullptr && std::strcmp(e, "auto") == 0;
  }();
  return enabled;
}

bool WidthValueEnv() {
  static const bool enabled = [] {
    const char* e = std::getenv("SUPERROC_DSPARK_WIDTH");
    return e != nullptr && std::strcmp(e, "value") == 0;
  }();
  return enabled;
}

constexpr double kWidthEma = 0.05;

inline void WidthEma(double& avg, double sample) {
  avg += kWidthEma * (sample - avg);
}

inline std::uint64_t WidthNowNs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// Expected emitted tokens for verifying w drafts with per-row accept
// probabilities probs[0..w): 1 + p0 + p0*p1 + ...
inline double WidthExpectedTokens(const double* probs, std::uint32_t w) {
  double expected = 1.0;
  double run = 1.0;
  for (std::uint32_t k = 0; k < w; ++k) {
    run *= probs[k];
    expected += run;
  }
  return expected;
}

inline unsigned WidthProbBin(float p) {
  if (!(p > 0.0F)) {
    return 0;
  }
  const unsigned b = static_cast<unsigned>(p * 10.0F);
  return b > 9U ? 9U : b;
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
  trace_round_ = 0;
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
  // The ring cache holds only the last max_positions() - 8 positions (one
  // 8-row draft block of slack): rows the abandoned tail wrapped over are
  // gone, so the lowest row a draft may read after the rewind is the oldest
  // row still held.
  const std::uint32_t injected_before = session_->injected();
  const std::uint32_t held =
      session_->max_positions() > 8U ? session_->max_positions() - 8U : 0U;
  const std::uint32_t lowest_held =
      injected_before > held ? injected_before - held : 0U;
  std::string error;
  if (!session_->RewindTo(position, &error)) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return false;
  }
  next_inject_ = position;
  // A floor at or above the rewind point belongs to the abandoned tail (its
  // rows are re-injected from here). Below the point, the floor must stay
  // past valid_base_ and past every zeroed span that starts below it (a
  // declared skip zeros rows without moving valid_base_); spans that start
  // at or above the point are the abandoned tail.
  std::uint32_t keep = std::max(valid_base_, std::min(lowest_held, position));
  for (const auto& [begin, end] : zero_spans_) {
    if (begin < position) {
      keep = std::max(keep, std::min(end, position));
    }
  }
  if (injected_floor_ >= position || injected_floor_ < keep) {
    injected_floor_ = keep;
  }
  // Rows from the point up are re-injected: drop or clip those spans.
  std::erase_if(zero_spans_, [position](const auto& span) {
    return span.first >= position;
  });
  for (auto& span : zero_spans_) {
    span.second = std::min(span.second, position);
  }
  return true;
}

bool InkDsparkGpuDraftBackend::ResumePrefixMatchesSnapshot(
    std::uint32_t position) const noexcept {
  const std::size_t pos = static_cast<std::size_t>(position);
  if (pos == 0 || restored_tokens_.size() < pos || token_hist_.size() < pos ||
      valid_base_ >= position) {
    return false;
  }
  // The whole prefix must be the same conversation, not only the rows from
  // valid_base_ up.
  for (std::size_t i = 0; i < pos; ++i) {
    if (token_hist_[i] == tokenization::kInvalidTokenId ||
        token_hist_[i] != restored_tokens_[i]) {
      return false;
    }
  }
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
                                                *weights, &error);
  if (!head.has_value()) {
    if (error_msg != nullptr) {
      *error_msg = error;
    }
    return nullptr;
  }
  // The target has both vocabulary matrices ready for the GPU: read them there
  // instead of a second copy of about 1 GB.
  const auto& target = target_model->GetWeights();
  const auto same = [](const models::QwenTensorRef& on_gpu,
                       const models::QwenTensorRef& in_file) {
    return on_gpu.data != nullptr && on_gpu.type == in_file.type &&
           on_gpu.num_elements == in_file.num_elements;
  };
  if (same(target.token_embd, head->token_embd))
    head->gpu_token_embd = target.token_embd.data;
  if (same(target.output, head->output))
    head->gpu_output = target.output.data;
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
      taps_(model_->GetWeights().config.taps),
      width_auto_(WidthAutoEnv()),
      width_value_(WidthValueEnv()) {
  if (width_value_)
    ValueResetRequest();
}

void InkDsparkGpuDraftBackend::ValueMarkPlain(std::uint32_t pos) noexcept {
  if (!width_value_) {
    return;
  }
  value_last_empty_ns_ = WidthNowNs();
  value_last_empty_depth_ = pos;
  value_have_empty_ = true;
  value_paused_ = true;
  ++value_probe_.since;
}

void InkDsparkGpuDraftBackend::ValueResetRequest() noexcept {
  value_gain_ = 0.5;
  value_probe_ = {};
  for (int k = 0; k < 7; ++k) {
    for (int b = 0; b < 12; ++b) {
      value_acc_[k][b] = kValueProb[k][b] * kValuePrior;
      value_tot_[k][b] = kValuePrior;
    }
  }
  value_last_propose_ns_ = 0;
  value_have_empty_ = false;
  value_first_ = true;
  value_paused_ = false;
}

void InkDsparkGpuDraftBackend::ValueTrainFeedback(std::size_t accepted_count,
                                                  double verify_ms) {
  const unsigned bucket = ValueBucketForDepth(value_last_depth_);
  const bool skip_cost = value_first_ || value_paused_;
  if (!skip_cost && verify_ms > 0.0) {
    std::uint32_t rows = value_last_keep_ + 1;
    if (rows < 1) {
      rows = 1;
    }
    if (rows > 8) {
      rows = 8;
    }
    value_costs_[bucket].Observe(rows, verify_ms, value_round_);
  }
  const std::size_t rounds =
      std::min(accepted_count + 1, static_cast<std::size_t>(value_last_keep_));
  for (std::size_t i = 0; i < rounds; ++i) {
    const unsigned b = ValueBin12(value_last_pmax_[i]);
    value_tot_[i][b] += 1.0;
    if (i < accepted_count) {
      value_acc_[i][b] += 1.0;
    }
  }
  value_last_propose_ns_ = 0;
  value_first_ = false;
  value_paused_ = false;
}

double InkDsparkGpuDraftBackend::WidthGlobalMean() const noexcept {
  double acc = 0.0;
  double tot = 0.0;
  for (unsigned b = 0; b < 10; ++b) {
    acc += width_bin_acc_[b];
    tot += width_bin_tot_[b];
  }
  return tot > 0.0 ? acc / tot : 0.5;
}

double InkDsparkGpuDraftBackend::WidthBinProb(unsigned bin) const noexcept {
  if (bin < 10 && width_bin_tot_[bin] > 0.0) {
    return width_bin_acc_[bin] / width_bin_tot_[bin];
  }
  return WidthGlobalMean();
}

std::uint32_t InkDsparkGpuDraftBackend::WidthChoosePost(
    std::uint32_t count) const noexcept {
  // Truncation from the rows' own probabilities: the draft cost is sunk
  // (measured this call), the verify rows are what shrinking saves.
  double probs[7] = {};
  for (std::uint32_t i = 0; i < count && i < 7; ++i) {
    probs[i] = WidthBinProb(WidthProbBin(width_last_pmax_[i]));
  }
  double best_rate = 1.0 / (width_last_draft_ms_ + width_verify_ms_[1]);
  std::uint32_t best = 0;
  for (std::uint32_t w = 1; w <= count; ++w) {
    const std::uint32_t rows = w + 1 <= 8 ? w + 1 : 8;
    const double rate = WidthExpectedTokens(probs, w) /
                        (width_last_draft_ms_ + width_verify_ms_[rows]);
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    }
  }
  return best;
}

void InkDsparkGpuDraftBackend::WidthTrainFeedback(std::size_t accepted_count) {
  double verify_ms = 0.0;
  if (width_last_propose_ns_ != 0) {
    const std::uint64_t now_ns = WidthNowNs();
    verify_ms = static_cast<double>(now_ns - width_last_propose_ns_) / 1.0e6;
    std::uint32_t rows = width_last_count_ + 1 <= 8 ? width_last_count_ + 1 : 8;
    if (rows < 1) {
      rows = 1;
    }
    WidthEma(width_verify_ms_[rows], verify_ms);
    if (width_last_count_ > 0) {
      const double c = static_cast<double>(width_last_count_);
      WidthEma(width_draft_base_ms_,
               std::max(0.0, width_last_draft_ms_ - width_draft_per_ms_ * c));
      WidthEma(
          width_draft_per_ms_,
          std::max(0.0, (width_last_draft_ms_ - width_draft_base_ms_) / c));
    }
  }
  width_last_propose_ns_ = 0;
  // Only verified rows train the bins: the accepted prefix plus the first
  // rejection; rows past it were never examined.
  const std::size_t rounds =
      std::min(accepted_count + 1, static_cast<std::size_t>(width_last_count_));
  for (std::size_t i = 0; i < rounds; ++i) {
    const unsigned b = WidthProbBin(width_last_pmax_[i]);
    width_bin_tot_[b] += 1.0;
    if (i < accepted_count) {
      width_bin_acc_[b] += 1.0;
    }
    if (width_bin_tot_[b] > 1000.0) {
      width_bin_acc_[b] *= 0.5;
      width_bin_tot_[b] *= 0.5;
    }
  }
  // Pause rule: eight drafted rounds in a row below the plain-step rate
  // pause drafting, doubling the pause to 64; a good window resets it to 8.
  width_window_tok_ += static_cast<double>(accepted_count) + 1.0;
  width_window_ms_ += width_last_draft_ms_ + verify_ms;
  ++width_window_n_;
  if (width_window_n_ >= 8) {
    const double rate = width_window_tok_ / width_window_ms_;
    const double plain_rate = 1.0 / width_verify_ms_[1];
    if (width_window_ms_ > 0.0 && rate < plain_rate) {
      width_pause_left_ = width_pause_len_;
      width_pause_len_ = std::min(64UL, width_pause_len_ * 2);
    } else {
      width_pause_len_ = 8;
    }
    width_window_tok_ = 0.0;
    width_window_ms_ = 0.0;
    width_window_n_ = 0;
  }
}

InkDsparkGpuDraftBackend::~InkDsparkGpuDraftBackend() {
  ReportTraces();
  if (dev_pending_ != nullptr) {
    (void)::hipFree(dev_pending_);
    dev_pending_ = nullptr;
  }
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
  // The device rows [next_inject_, position) are zeros now; a later resume
  // rewind keeps the floor past any such span still inside the window.
  zero_spans_.emplace_back(next_inject_, position);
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
  const std::size_t width = FeatureWidth();
  const std::size_t host_rows =
      width == 0 ? 0 : pending_target_features_.size() / width;
  const std::size_t dev_rows = dev_pending_count_;
  if (host_rows == 0 && dev_rows == 0) {
    // Nothing held back: a cold (restored / cancelled) session skips to the
    // caller's frontier, a warm one is already there.
    return AdvanceTo(position);
  }
  if (width == 0 || pending_target_features_.size() != host_rows * width) {
    return false;
  }
  // Position order: staged device rows are newer than staged host rows.
  if (dev_rows != 0) {
    const std::uint32_t dev_first_want =
        next_inject_ + static_cast<std::uint32_t>(host_rows);
    if (dev_pending_first_ != dev_first_want) {
      return false;
    }
  }
  if (static_cast<std::uint64_t>(next_inject_) + host_rows + dev_rows !=
      static_cast<std::uint64_t>(position)) {
    return false;
  }
  if (host_rows != 0) {
    std::vector<float> held = std::move(pending_target_features_);
    pending_target_features_.clear();
    if (!InjectRows(held.data(), next_inject_, host_rows)) {
      return false;
    }
  }
  if (dev_rows != 0) {
    const std::uint32_t first = next_inject_;
    const float* staged = dev_pending_;
    const std::size_t count = dev_rows;
    ClearDevicePending();
    if (!InjectDeviceRows(staged, first, count)) {
      return false;
    }
  }
  return true;
}

void InkDsparkGpuDraftBackend::ClearDevicePending() noexcept {
  dev_pending_count_ = 0;
  dev_pending_first_ = 0;
}

void InkDsparkGpuDraftBackend::DropPendingRows() noexcept {
  pending_target_features_.clear();
  ClearDevicePending();
}

bool InkDsparkGpuDraftBackend::StageDeviceRow(const float* device_row) {
  const std::size_t width = FeatureWidth();
  if (device_row == nullptr || width == 0 || session_ == nullptr) {
    return false;
  }
  if (dev_pending_ == nullptr) {
    if (::hipMalloc(&dev_pending_, 64 * width * sizeof(float)) !=
        ::hipSuccess) {
      dev_pending_ = nullptr;
      return false;
    }
  }
  if (dev_pending_count_ >= 64) {
    return false;
  }
  if (dev_pending_count_ == 0) {
    const std::size_t host_rows = pending_target_features_.size() / width;
    dev_pending_first_ = next_inject_ + static_cast<std::uint32_t>(host_rows);
  }
  float* dst = dev_pending_ + dev_pending_count_ * width;
  if (::hipMemcpyAsync(dst, device_row, width * sizeof(float),
                       ::hipMemcpyDeviceToDevice,
                       session_->DraftStream()) != ::hipSuccess) {
    return false;
  }
  // The staged copy reads the rows pass's tap buffer; fence the next pass's
  // overwrite of that buffer behind this copy (no host wait).
  if (!DsparkTapFenceRecord(session_->DraftStream())) {
    return false;
  }
  ++dev_pending_count_;
  return true;
}

void InkDsparkGpuDraftBackend::UpdateTargetHiddenDevice(const float* device_row,
                                                        std::size_t width) {
  if (width != FeatureWidth() || device_row == nullptr) {
    throw std::invalid_argument(
        "Ink DSpark device target feature width is invalid");
  }
  // Staged host-side only in position order; the D2D queues on the draft
  // stream, whose earlier verify-stream work already synced at readback.
  if (!StageDeviceRow(device_row)) {
    throw std::runtime_error("Ink DSpark device target stage failed");
  }
}

bool InkDsparkGpuDraftBackend::SupportsDeviceTargetHidden() const noexcept {
  return (models::inkling2::Inkling2Rows2Mask() & 8u) != 0u;
}

bool InkDsparkGpuDraftBackend::InjectDeviceRows(const float* dev_rows,
                                                std::uint32_t first,
                                                std::size_t count) {
  if (count == 0) {
    return true;
  }
  if (dev_rows == nullptr || count > 64) {
    return false;
  }
  if (disabled_ ||
      (!RingCacheEnabled() &&
       static_cast<std::uint64_t>(first) + count >
           static_cast<std::uint64_t>(session_->max_positions()))) {
    return false;
  }
  std::string error;
  if (!session_->InjectDeviceRows(first, static_cast<std::uint32_t>(count),
                                  dev_rows, &error)) {
    return false;
  }
  // The inject's staging copy reads the rows pass's tap buffer on the direct
  // path; fence the next pass's overwrite behind it (no host wait). On the
  // staged path the copy reads our own staging buffer and the fence is a
  // harmless extra order.
  if (!DsparkTapFenceRecord(session_->DraftStream())) {
    return false;
  }
  next_inject_ += static_cast<std::uint32_t>(count);
  return true;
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
  // Device drafter round: device rows arrive in hidden_device with an empty
  // host span (sliced to this forward's chunk by the verifier); the token span
  // then counts the rows. Today's host path keeps its span check.
  const bool dev_append = context.hidden_device != nullptr;
  const bool skip_all = context.skip_tokens == context.prompt_tokens.size();
  if (dev_append &&
      (!context.prompt_hidden_states.empty() ||
       context.hidden_size != FeatureWidth() || context.skip_tokens != 0 ||
       context.prompt_tokens.size() > 64)) {
    Reset();
    return false;
  }
  if (proposal_active_ || context.skip_tokens > context.prompt_tokens.size() ||
      (!skip_all && (context.hidden_size != FeatureWidth() ||
                     (!dev_append && context.prompt_hidden_states.size() !=
                                         context.prompt_tokens.size() *
                                             context.hidden_size)))) {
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
          pending_target_features_.empty() && DevicePendingEmpty() &&
          (ResumeOverlapMatches(context.prompt_tokens, position) ||
           ResumePrefixMatchesSnapshot(position));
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
  // Device drafter round: staged device rows count toward the frontier like
  // staged host rows (they are newer: staging appends host rows first, device
  // after).
  const std::size_t pending_rows =
      width == 0 ? dev_pending_count_
                 : pending_target_features_.size() / width + dev_pending_count_;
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
    if (dev_append) {
      // Directly from the verifier's tap buffer: this forward's rows, still
      // current (the next verify pass queues after this call returns).
      if (!InjectDeviceRows(
              context.hidden_device,
              position + static_cast<std::uint32_t>(context.skip_tokens),
              inject)) {
        Reset();
        return false;
      }
    } else {
      const float* rows =
          context.prompt_hidden_states.data() +
          static_cast<std::size_t>(context.skip_tokens) * context.hidden_size;
      if (!InjectRows(rows, position + context.skip_tokens, inject)) {
        Reset();
        return false;
      }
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
  // Device drafter round: staged device rows count here too (see
  // AppendTargetContext).
  const std::size_t width = FeatureWidth();
  if (width == 0 || pending_target_features_.size() % width != 0) {
    throw std::logic_error(
        "Ink DSpark committed target feature history is incomplete");
  }
  const std::size_t pending_rows =
      pending_target_features_.size() / width + dev_pending_count_;
  if (static_cast<std::uint64_t>(next_inject_) + pending_rows !=
      static_cast<std::uint64_t>(current_pos)) {
    if (TraceEnabled()) {
      ++trace_g_other_;
      std::fprintf(stderr,
                   "ink dspark gap next=%u pending=%zu pos=%u floor=%u\n",
                   next_inject_, pending_rows, current_pos, injected_floor_);
    }
    // A restore whose append has not run yet is not a gap: the resume
    // check in AppendTargetContext rewinds or takes the cold path.
    if (!(ResumeEnabled() && restored_) && current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    DropPendingRows();
    ValueMarkPlain(current_pos);
    return proposal;
  }
  if (!FlushPending(current_pos)) {
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    DropPendingRows();
    ValueMarkPlain(current_pos);
    return proposal;
  }
  if (disabled_ || current_pos != next_inject_) {
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
    ValueMarkPlain(current_pos);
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
    ValueMarkPlain(current_pos);
    return proposal;
  }
  // Governor: committed positions are already injected above, so a pause
  // is a plain empty proposal (the verifier runs a target-only step).
  // Width-auto replaces the governor pause with its own windowed pause.
  if (width_value_) {
    ++value_round_;
    const std::uint64_t now_entry = WidthNowNs();
    if (value_have_empty_ && !value_first_) {
      const double plain_sample =
          static_cast<double>(now_entry - value_last_empty_ns_) / 1.0e6;
      if (plain_sample > 0.0 && plain_sample < 1000.0) {
        const unsigned pb = ValueBucketForDepth(value_last_empty_depth_);
        value_costs_[pb].Observe(1, plain_sample, value_round_);
      }
    }
  }
  const GovernConfig& govern = GetGovernConfig();
  if (width_auto_) {
    if (width_pause_left_ > 0) {
      if (TraceEnabled()) {
        ++trace_g_govern_;
      }
      --width_pause_left_;
      return proposal;
    }
  } else if (width_value_) {
    // No governor pause in this mode; the gain rule below owns skipping.
  } else if (govern.enabled && govern_pause_left_ > 0) {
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
  const std::uint32_t cap =
      std::min({max_tokens, config_.max_draft_tokens, context_budget});
  if (cap == 0) {
    if (TraceEnabled()) {
      ++trace_g_other_;
    }
    ValueMarkPlain(current_pos);
    return proposal;
  }
  // Width-auto drafts the full count like today; the post-call choice
  // below truncates to the w that maximises expected tokens per
  // millisecond, and the pause rule owns sustained-bad regimes.
  const std::uint32_t count = cap;
  std::array<std::uint32_t, 7> ids{};
  std::array<float, 7> pmax{};
  float* pmax_out = nullptr;
  const PminGate& gate = GetPminGate();
  // The pmax buffer is only filled when the floor env is set (today's code
  // path exactly) or width-auto trains its bins on it.
  if (gate.enabled || width_auto_ || width_value_) {
    pmax_out = pmax.data();
  }
  // Device early-stop of the recurrent links: only with a positive floor and
  // never under width-auto (its bins need every link) or the sampled path
  // (a separate device function). With no floor the device path is exact.
  const float stop_floor =
      (gate.enabled && gate.value > 0.0F && !width_auto_) ? gate.value : 0.0F;
  // The value rule with the early stop probes after every plain step and
  // follows the recent rounds faster (both chosen on a separate prompt set).
  const int value_probe = stop_floor > 0.0F ? 1 : kValueProbe;
  const double value_alpha = stop_floor > 0.0F ? 0.5 : kValueAlpha;
  // The value rule decides before the draft call whether drafting is worth
  // it at all: draft while the recent gain is high or when a probe is due. The
  // width is chosen after the call, from the fresh probabilities.
  if (width_value_ &&
      !(value_gain_ > kValueThr || value_probe_.Due(value_probe))) {
    if (TraceEnabled()) {
      ++trace_g_govern_;
    }
    ValueMarkPlain(current_pos);
    return proposal;
  }
  std::string error;
  // The verifier's sequence ends with the current (anchor) token, the token
  // at current_pos that has not been fed to the target yet -- DraftBlock's
  // id_last, with the context features of current_pos - 1 already injected.
  const std::uint64_t draft_ns0 =
      (width_auto_ || width_value_) ? WidthNowNs() : 0;
  if (!session_->DraftBlock(current_pos, prompt_tokens.back(), count,
                            ids.data(), nullptr, nullptr, nullptr, &error,
                            pmax_out, stop_floor)) {
    LogDraftFailureOnce(error);
    return proposal;
  }
  if (width_auto_) {
    width_last_draft_ms_ =
        static_cast<double>(WidthNowNs() - draft_ns0) / 1.0e6;
    width_last_count_ = count;
    width_last_pmax_ = pmax;
  }
  if (width_value_) {
    value_last_draft_ms_ =
        static_cast<double>(WidthNowNs() - draft_ns0) / 1.0e6;
    // With the early stop only the links up to the first one below the floor
    // hold this call's values.
    value_last_cnt_ = count;
    if (stop_floor > 0.0F) {
      for (std::uint32_t i = 0; i < count; ++i) {
        if (pmax[i] < stop_floor) {
          value_last_cnt_ = i + 1;
          break;
        }
      }
    }
    value_last_pmax_ = pmax;
    value_last_depth_ = current_pos;
  }
  // Width-auto post-choice from the rows' own probabilities replaces the
  // confidence floor in this mode only; the floor below is today's path.
  std::uint32_t keep = count;
  if (width_auto_) {
    keep = std::min(count, WidthChoosePost(count));
    // Train on what the verify pass actually examines: the kept drafts.
    width_last_count_ = keep;
  } else if (width_value_) {
    const unsigned bucket = ValueBucketForDepth(current_pos);
    const std::array<double, 9> costs =
        ValuePrices(value_costs_, bucket, value_round_);
    const double plain = costs[1];
    const double lam = 1.0 / plain;
    double prob[7][12];
    for (int k = 0; k < 7; ++k) {
      for (int b = 0; b < 12; ++b) {
        prob[k][b] = value_acc_[k][b] / value_tot_[k][b];
      }
    }
    const ValueBest best = ValueBestWidth(pmax.data(), value_last_cnt_, lam,
                                          plain, costs.data(), prob);
    const double g =
        best.value - lam * value_last_draft_ms_ - (1.0 - lam * plain);
    value_gain_ = (1.0 - value_alpha) * value_gain_ + value_alpha * g;
    value_probe_.Drafted(g);
    keep = best.w;
    value_last_keep_ = keep;
    if (keep == 0) {
      // No width pays for its verify rows: a plain step follows.
      if (TraceEnabled()) {
        ++trace_g_govern_;
        ++trace_round_;
      }
      value_have_empty_ = true;
      value_last_empty_ns_ = WidthNowNs();
      value_last_empty_depth_ = current_pos;
      value_paused_ = true;
      proposed_tokens_.clear();
      proposal.tokens = proposed_tokens_;
      proposal_active_ = false;
      return proposal;
    }
  } else if (gate.enabled) {
    keep = models::InkDsparkPminKeepCount(pmax.data(), count, gate.value);
  }
  proposed_tokens_.assign(ids.begin(), ids.begin() + keep);
  proposal.tokens = proposed_tokens_;
  proposal_active_ = !proposal.tokens.empty();
  if (TraceEnabled()) {
    if (proposal_active_) {
      ++trace_g_blocks_;
    }
    // The first rounds' drafted tokens, for a same-state check against
    // another engine on the same target and drafter files.
    if (trace_round_ < 5) {
      std::fprintf(
          stderr,
          "[ink dspark propose] round=%llu pos=%u drafted=%u kept=%u ids=",
          static_cast<unsigned long long>(trace_round_), current_pos, count,
          keep);
      for (std::uint32_t i = 0; i < count; ++i) {
        std::fprintf(stderr, "%s%u", i != 0 ? "," : "", ids[i]);
      }
      std::fprintf(stderr, "\n");
    }
    ++trace_round_;
  }
  // The verify pass runs next; AcceptFeedback stamps its end, so the gap
  // between the two is this round's verify time for the width rule.
  width_last_propose_ns_ = width_auto_ && proposal_active_ ? WidthNowNs() : 0;
  if (width_value_) {
    if (proposal_active_) {
      value_last_propose_ns_ = WidthNowNs();
      value_have_empty_ = false;
    } else {
      // keep == 0 handled above; any other empty here is unexpected.
      value_last_empty_ns_ = WidthNowNs();
      value_last_empty_depth_ = current_pos;
      value_have_empty_ = true;
      value_last_propose_ns_ = 0;
    }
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
  // Device drafter round: staged device rows count here too (see
  // AppendTargetContext).
  const std::size_t width = FeatureWidth();
  if (width == 0 || pending_target_features_.size() % width != 0) {
    throw std::logic_error(
        "Ink DSpark committed target feature history is incomplete");
  }
  const std::size_t pending_rows =
      pending_target_features_.size() / width + dev_pending_count_;
  if (static_cast<std::uint64_t>(next_inject_) + pending_rows !=
      static_cast<std::uint64_t>(current_pos)) {
    if (TraceEnabled()) {
      ++trace_gap_;
    }
    if (!(ResumeEnabled() && restored_) && current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    DropPendingRows();
    return proposal;
  }
  if (!FlushPending(current_pos)) {
    if (TraceEnabled()) {
      ++trace_flush_;
    }
    if (current_pos > injected_floor_) {
      injected_floor_ = current_pos;
    }
    DropPendingRows();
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
  // Shortlist: rows are shortlist-width; the draw yields short indexes that
  // map back to real token ids for the proposal and the next link.
  const std::uint32_t row_width = session_->logit_row_width();
  const std::uint32_t* short_map = session_->shortlist_host();
  std::vector<float> row(static_cast<std::size_t>(row_width));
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
    const std::size_t cand_base = proposal.candidate_ids.size();
    const tokenization::TokenId drawn = DrawSampledRow(
        SampledLinkRow{row.data(), row.size()}, temperature, top_k, rng_state,
        proposal.candidate_ids, proposal.candidate_probabilities);
    if (short_map != nullptr) {
      for (std::size_t i = cand_base; i < proposal.candidate_ids.size(); ++i) {
        proposal.candidate_ids[i] = short_map[proposal.candidate_ids[i]];
      }
      proposed_tokens_.push_back(short_map[drawn]);
      id_prev = short_map[drawn];
    } else {
      proposed_tokens_.push_back(drawn);
      id_prev = drawn;
    }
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
  if (width_value_) {
    double verify_ms = 0.0;
    if (value_last_propose_ns_ != 0) {
      verify_ms =
          static_cast<double>(WidthNowNs() - value_last_propose_ns_) / 1.0e6;
    }
    ValueTrainFeedback(accepted.size(), verify_ms);
  } else if (width_auto_) {
    WidthTrainFeedback(accepted.size());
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
  if (ResumeEnabled()) {
    return std::make_unique<InkDsparkEmptySnapshot>(token_hist_);
  }
  return std::make_unique<InkDsparkEmptySnapshot>();
}

void InkDsparkGpuDraftBackend::RestoreSnapshot(
    const speculative::IDraftBackendSnapshot& snapshot) {
  const auto* ink = dynamic_cast<const InkDsparkEmptySnapshot*>(&snapshot);
  if (ink == nullptr) {
    throw std::invalid_argument(
        "Ink DSpark draft snapshot is incompatible with the backend");
  }
  restored_tokens_ = ink->tokens();
  if (ResumeEnabled() && !proposal_active_ &&
      token_hist_.size() >= next_inject_) {
    // The device still holds the rows the recorded history describes; the
    // next append either continues exactly, rewinds over a matching prefix,
    // or takes the cold path when the prefix differs. Held-back tail rows
    // belong to the abandoned tail and never inject.
    DropPendingRows();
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
  DropPendingRows();
  proposed_tokens_.clear();
  token_hist_.clear();
  restored_tokens_.clear();
  zero_spans_.clear();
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
  if (width_value_) {
    ValueResetRequest();
  }
}

void InkDsparkGpuDraftBackend::BeginRequest() noexcept {
  ReportTraces();
  ResetTraces();
  govern_ema_ = 2.0;
  govern_pause_left_ = 0;
  if (width_value_) {
    ValueResetRequest();
  }
}

void InkDsparkGpuDraftBackend::DiscardPendingTargetContext(
    std::uint32_t position) {
  (void)position;
  Reset();
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
