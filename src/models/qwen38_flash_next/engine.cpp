#include "src/models/qwen38_flash_next/engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <type_traits>

#include "src/core/canonical.hpp"
#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/continuation_hooks.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_defaults.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace superroc::models::qwen38_flash_next {
namespace {

// gfx1151, 2048-wide profile, prompt GEMMs in token-group launch order
// (GridTile), prompt tokens/s of 16,384-row against 4096-row chunks: 3432
// against 3216 at 16,384 tokens, 3285 against 3153 at 24,800 and 3218
// against 3106 at 32,768 (8192-row chunks: 3271 at 24,800). Scratch grows
// by about 0.3 MB per row. Each chunk's n-gram gather grows with it;
// next-chunk prefetch overlaps that read.
// Prefill logits do not depend on the chunk size while every chunk is a
// multiple of 128 rows (pre-budget queries always take the dense attention
// tiles; the last layer's row skip leaves the same tail rows).
std::uint32_t PrefillChunkTokens() {
  static const std::uint32_t value = [] {
    const char* env = std::getenv("LFN_PREFILL_CHUNK");
    const long parsed = env != nullptr ? std::strtol(env, nullptr, 10) : 0;
    const std::uint32_t chunk = parsed >= 1024 && parsed <= 65536
                                    ? static_cast<std::uint32_t>(parsed)
                                    : std::uint32_t{16384};
    // Canonical cache: a pass may only end on a multiple of 64 rows.
    return ::superroc::core::CanonicalCacheOn() ? chunk / 64 * 64 : chunk;
  }();
  return value;
}
// A prompt ending this close past a chunk finishes in that chunk: a separate
// tail pass costs about as much as this many more chunk rows. Measured at
// 24,000 tokens of context: a 128-row pass takes 190 ms and a 256-row pass
// 250 ms (the routed-expert kernels sweep nearly every expert whatever the
// row count), against about 0.5 ms per row inside a full pass.
constexpr std::uint32_t kPrefillTailTokens = 512;

/// SUPERROC_FN_COPY_VERIFY_ADAPT keeps a request's copy-verify width at one of
/// two states: NARROW (this many rows, today's unset path) or WIDE
/// (SUPERROC_FN_COPY_VERIFY_ROWS). A request starts NARROW. Eight rows is
/// today's unset path (kMaxMtpDraftTokens + 1).
constexpr std::uint32_t kCopyVerifyAdaptStartRows = 8;

/// SUPERROC_FN_COPY_VERIFY_ADAPT: a copy run that has accepted at least this
/// many tokens (the current round included) may take the WIDE width; a run
/// that ends on a rejected token with fewer goes back to NARROW. Widths
/// between NARROW and WIDE are the bad operating points (a 16-row round pays
/// the wide expert route for at most a handful of tokens).
constexpr std::uint64_t kCopyVerifyAdaptWideRun = 17;

/// LFN_MTP_P_MIN: a set value in [0, 1] skips a draft whose top-10 softmax is
/// below it, matching the fork's `--spec-draft-p-min` check; a non-number
/// (such as "off") turns the gate off. Unset picks the profile's default from
/// mtp_defaults.hpp: the 2048-wide profile gates at 0.5, the others run
/// without a gate.
float LfnMtpPMin(std::uint32_t hidden_size) {
  static const float value = [hidden_size] {
    const char* env = std::getenv("LFN_MTP_P_MIN");
    const bool default_pick = env == nullptr || env[0] == '\0';
    const float gate = MtpProposalGate(env, hidden_size);
    if (gate >= 0.f) {
      std::fprintf(stderr, "LFN_MTP_P_MIN %.4f (fork top-10 softmax%s)\n", gate,
                   default_pick ? " (default for this model)" : "");
    }
    return gate;
  }();
  return value;
}

/// LFN_MTP_P_CHAIN in (0, 1], read with LFN_MTP_P_MIN set: a draft chain also
/// ends when the product of its drafts' top probabilities falls below this
/// value. A draft is kept only when every draft before it was accepted, so
/// the product, not the last factor, is what a further draft is worth. The
/// trunk verifies every token either way. Negative when unset.
float LfnMtpPChain() {
  static const float value = [] {
    const char* env = std::getenv("LFN_MTP_P_CHAIN");
    if (env == nullptr || env[0] == '\0') {
      return -1.f;
    }
    char* end = nullptr;
    const float parsed = std::strtof(env, &end);
    if (end == env || *end != '\0' || !std::isfinite(parsed) ||
        !(parsed > 0.f) || parsed > 1.f) {
      std::fprintf(stderr,
                   "LFN_MTP_P_CHAIN=%s ignored: expected a number in (0, 1]\n",
                   env);
      return -1.f;
    }
    return parsed;
  }();
  return value;
}

/// LFN_MTP_TRACE=1: one stderr line per decode cycle, for tuning the draft
/// policy.
void LfnMtpTrace(std::uint32_t position, std::uint32_t drafts,
                 std::uint32_t accepted, std::uint32_t lookup) {
  static const bool on = std::getenv("LFN_MTP_TRACE") != nullptr;
  if (!on)
    return;
  static auto last = std::chrono::steady_clock::now();
  const auto now = std::chrono::steady_clock::now();
  std::fprintf(stderr,
               "MTPTRACE pos=%u drafts=%u accepted=%u lookup=%u ms=%.2f\n",
               position, drafts, accepted, lookup,
               std::chrono::duration<double, std::milli>(now - last).count());
  last = now;
}

bool LfnPromptDump() {
  static const bool on = [] {
    const char* env = std::getenv("LFN_PROMPT_DUMP");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return on;
}

bool LfnDraftTrace() {
  static const bool on = [] {
    const char* env = std::getenv("LFN_MTP_DRAFT_TRACE");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return on;
}

bool LfnMtpDump() {
  static const bool on = [] {
    const char* env = std::getenv("LFN_MTP_DUMP");
    const bool set = env != nullptr && env[0] == '1' && env[1] == '\0';
    if (set) {
      std::fprintf(
          stderr,
          "LFN_MTP_DUMP 1 (draft token and top-5 every propose step)\n");
    }
    return set;
  }();
  return on;
}

void LfnDumpDraft(std::uint32_t mtp_pos, std::int32_t token,
                  const MtpCandidateLogits& candidates, float top_p,
                  bool skip) {
  if (!LfnMtpDump()) {
    return;
  }
  static int shown = 0;
  ++shown;
  const std::size_t k = std::min<std::size_t>(10, candidates.size);
  std::fprintf(stderr, "LFN_MTP_DUMP step=%d mtp_pos=%u token=%d p10=%.4f %s",
               shown, mtp_pos, token, top_p, skip ? "skip" : "keep");
  if (k > 0) {
    const float max_l = candidates.logits[0];
    double sum = 0.0;
    float share[10];
    for (std::size_t i = 0; i < k; ++i) {
      share[i] = expf(candidates.logits[i] - max_l);
      sum += share[i];
    }
    const std::size_t show = std::min<std::size_t>(5, k);
    for (std::size_t i = 0; i < show; ++i) {
      std::fprintf(stderr, " id=%u logit=%.4f p=%.4f",
                   static_cast<unsigned>(candidates.ids[i]),
                   candidates.logits[i],
                   sum > 0.0 ? static_cast<float>(share[i] / sum) : 0.f);
    }
  }
  std::fprintf(stderr, "\n");
}

void LfnTraceDraft(std::int32_t token, const MtpCandidateLogits& candidates,
                   float top_p, bool skip) {
  if (!LfnDraftTrace()) {
    return;
  }
  static int shown = 0;
  if (shown >= 32) {
    return;
  }
  ++shown;
  const std::size_t k = std::min<std::size_t>(10, candidates.size);
  std::fprintf(stderr, "LFN_DRAFT step=%d token=%d p10=%.4f %s", shown, token,
               top_p, skip ? "skip" : "keep");
  if (k > 0) {
    const float max_l = candidates.logits[0];
    double sum = 0.0;
    float share[10];
    for (std::size_t i = 0; i < k; ++i) {
      share[i] = expf(candidates.logits[i] - max_l);
      sum += share[i];
    }
    const std::size_t show = std::min<std::size_t>(5, k);
    for (std::size_t i = 0; i < show; ++i) {
      std::fprintf(stderr, " id=%u p=%.4f",
                   static_cast<unsigned>(candidates.ids[i]),
                   sum > 0.0 ? static_cast<float>(share[i] / sum) : 0.f);
    }
  }
  std::fprintf(stderr, "\n");
}

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  std::uint32_t reserved{0};
  PromptLookup::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

}  // namespace

Model::~Model() = default;

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  std::shared_ptr<Model> m(new Model());
  if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  if (!options.mtp_model_path.empty() &&
      options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg,
                "Flash-Next MTP supports at most seven draft tokens");
    return nullptr;
  }
  m->options_ = options;
  m->reader_ = core::GgufReader::OpenFile(model_path, error_msg);
  if (!m->reader_) {
    return nullptr;
  }
  auto weights = ModelWeights::Bind(*m->reader_, error_msg);
  if (!weights) {
    return nullptr;
  }
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  const Config& c = m->weights_->config;
  if (options.max_context == 0 || options.max_context > c.context_length) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.context_length) + " tokens");
    return nullptr;
  }
  try {
    m->vision_ = qwen::vision::Encoder::Open(
        model_path, options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ =
      tokenization::QwenTokenizer::CreateFromGguf(*m->reader_, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  if (c.ple_layer >= 0) {
    const auto& t = m->weights_->ple_table;
    m->ngram_ = NgramTable::Open(
        m->reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty()) {
    m->mtp_reader_ = core::GgufReader::OpenFile(
        options.mtp_model_path, error_msg,
        core::GgufReader::SidecarRole(options.mtp_model_path, model_path));
    if (!m->mtp_reader_) {
      return nullptr;
    }
    auto mtp = MtpWeights::Bind(*m->mtp_reader_, c, error_msg);
    if (!mtp) {
      return nullptr;
    }
    m->mtp_weights_ = std::make_unique<MtpWeights>(std::move(*mtp));
  }
  m->device_ = rocm::DeviceModel::Upload(*m->weights_, *m->reader_,
                                         m->mtp_weights_.get(),
                                         m->mtp_reader_.get(), error_msg);
  if (!m->device_) {
    return nullptr;
  }
  if (m->mtp_weights_ && m->device_->output().rows > kMtpDraftVocab) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = kMtpDraftVocab; id < m->device_->output().rows;
         ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < kMtpDraftExtraRows) {
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      if (!m->device_->SetDraftVocab(kMtpDraftVocab, std::move(specials),
                                     error_msg))
        return nullptr;
      m->draft_subset_ = true;
    }
  }
  rocm::Executor::Options exec;
  exec.max_batch = m->PrefillThroughCapacity();
  // SUPERROC_FN_COPY_VERIFY_ROWS=16|32|64|96|128 widens the speculative verify
  // so a prompt-lookup copy may propose up to that many source tokens; neural
  // (MTP) rounds stay at the length controller's k. Unset keeps today's
  // 8-row path (copy drafts stop at kMaxMtpDraftTokens).
  const char* copy_verify =
      ::superroc::core::GetEnv("SUPERROC_FN_COPY_VERIFY_ROWS");
  std::uint32_t copy_verify_rows = 0;
  if (copy_verify != nullptr && copy_verify[0] != '\0') {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(copy_verify, &end, 10);
    if (end != copy_verify && *end == '\0' &&
        (parsed == 16 || parsed == 32 || parsed == 64 || parsed == 96 ||
         parsed == 128)) {
      copy_verify_rows = static_cast<std::uint32_t>(parsed);
      std::fprintf(stderr, "FN_COPY_VERIFY_ROWS %lu\n", parsed);
    } else {
      std::fprintf(stderr,
                   "FN_COPY_VERIFY_ROWS invalid "
                   "SUPERROC_FN_COPY_VERIFY_ROWS='%s' (want 16/32/64/96/128); "
                   "using 8\n",
                   copy_verify);
    }
  }
  // SUPERROC_FN_COPY_VERIFY_ADAPT=1 with SUPERROC_FN_COPY_VERIFY_ROWS=N: each
  // request starts its copy-verify width at NARROW (8 rows) and uses only two
  // states, NARROW or WIDE (N). After a fully accepted copy round whose run
  // has accumulated at least kCopyVerifyAdaptWideRun accepted tokens it goes
  // WIDE; a run that ends on a rejected token stays WIDE only if it already
  // reached that many, otherwise it goes back to NARROW. The width limits
  // only a continuing match's room. Unset keeps the fixed width.
  const char* copy_adapt =
      ::superroc::core::GetEnv("SUPERROC_FN_COPY_VERIFY_ADAPT");
  if (copy_adapt != nullptr && copy_adapt[0] != '\0') {
    if (std::strcmp(copy_adapt, "1") == 0) {
      m->copy_verify_adapt_ = true;
      std::fprintf(
          stderr, "FN_COPY_VERIFY_ADAPT 1 (start 8, max %u rows)\n",
          copy_verify_rows != 0 ? copy_verify_rows : kCopyVerifyAdaptStartRows);
    } else {
      std::fprintf(stderr,
                   "FN_COPY_VERIFY_ADAPT invalid "
                   "SUPERROC_FN_COPY_VERIFY_ADAPT='%s' (want 1); leaving "
                   "the fixed width\n",
                   copy_adapt);
    }
  }
  m->copy_verify_rows_ = copy_verify_rows;
  // SUPERROC_FN_COPY_TRACE=1: one stderr summary line per request at its end
  // (copy rounds, proposed/accepted copies, runs, final width, width history).
  const char* copy_trace = ::superroc::core::GetEnv("SUPERROC_FN_COPY_TRACE");
  if (copy_trace != nullptr && copy_trace[0] != '\0') {
    if (std::strcmp(copy_trace, "1") == 0) {
      m->copy_trace_ = true;
      std::fprintf(stderr, "FN_COPY_TRACE 1\n");
    } else {
      std::fprintf(stderr,
                   "FN_COPY_TRACE invalid SUPERROC_FN_COPY_TRACE='%s' "
                   "(want 1); leaving it off\n",
                   copy_trace);
    }
  }
  // Neural drafts stop at max_draft_tokens, the length controller's limit. A
  // copy from the prompt may fill every row the verify serves;
  // SUPERROC_FN_COPY_WIDE=0 keeps copies at the same limit. The wide-verify
  // switch, if set, overrides both with its row count.
  const char* copy_wide = ::superroc::core::GetEnv("SUPERROC_FN_COPY_WIDE");
  const std::uint32_t verify_drafts =
      copy_verify_rows != 0 ? copy_verify_rows - 1
      : copy_wide != nullptr && copy_wide[0] == '0'
          ? options.max_draft_tokens
          : std::max(options.max_draft_tokens, kMaxMtpDraftTokens);
  exec.max_logit_rows =
      m->mtp_weights_ ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                            exec.max_batch, std::uint64_t{verify_drafts} + 1))
                      : 1;
  exec.max_speculative = exec.max_logit_rows;
  // Wider logit rows for Session::PrefillLogits (tools); speculation keeps
  // its own limit above.
  if (options.max_logit_rows > exec.max_logit_rows) {
    exec.max_logit_rows = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(exec.max_batch, options.max_logit_rows));
  }
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  if (m->ngram_ && !m->PlaceNgramTable(error_msg)) {
    return nullptr;
  }
  return m;
}

bool Model::PlaceNgramTable(std::string* error_msg) {
  // SUPERROC_FN_PLE_RESIDENT: 1 keeps the n-gram table in host memory, 0
  // reads its rows from the file per prompt, unset or "auto" decides from
  // the memory left once the model is loaded and one session of the full
  // context is planned: resident when MemAvailable - planned session bytes
  // - table bytes stays at or above the floor
  // (SUPERROC_FN_PLE_RESIDENT_FLOOR_GB, default 24). Rows decode from the
  // same bytes either way: replies are unchanged.
  const char* e = std::getenv("SUPERROC_FN_PLE_RESIDENT");
  const std::string mode = e != nullptr ? e : "auto";
  bool on = mode == "1";
  if (mode != "0" && mode != "1") {
    const char* f = std::getenv("SUPERROC_FN_PLE_RESIDENT_FLOOR_GB");
    const long floor_gb = f != nullptr ? std::strtol(f, nullptr, 10) : 24;
    const std::uint64_t avail = NgramMemAvailableBytes();
    const std::uint64_t table = ngram_->TableBytes();
    const std::uint64_t planned =
        SessionBytes(core::SessionMode::kSpeculative, options_.max_context);
    const std::uint64_t floor =
        static_cast<std::uint64_t>(floor_gb < 0 ? 0 : floor_gb) << 30;
    on = avail >= table + planned + floor;
    std::fprintf(stderr,
                 "SUPERROC_FN_PLE_RESIDENT auto: MemAvailable %.1f GiB - "
                 "session plan %.1f GiB (context %u) - table %.1f GiB %s floor "
                 "%ld GiB -> %s\n",
                 avail / 1073741824.0, planned / 1073741824.0,
                 options_.max_context, table / 1073741824.0, on ? ">=" : "<",
                 floor_gb,
                 on ? "resident" : "rows read from the file per prompt");
  }
  if (!on || ngram_->MakeResident(error_msg)) {
    return true;
  }
  if (mode == "1") {
    return false;
  }
  // Automatic placement never costs the load: a table that could not be
  // held in memory is read from the file per prompt, as before.
  std::fprintf(stderr,
               "SUPERROC_FN_PLE_RESIDENT auto: table not held in memory "
               "(%s); rows are read from the file per prompt\n",
               error_msg != nullptr ? error_msg->c_str() : "unknown error");
  if (error_msg != nullptr) {
    error_msg->clear();
  }
  return true;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  auto native = executor_->CreateSession(mode, max_context, error_msg);
  if (!native) {
    return nullptr;
  }
  return std::unique_ptr<Session>(
      new Session(shared_from_this(), std::move(native)));
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(PrefillChunkTokens(), options_.max_context);
}

std::uint32_t Model::PrefillThroughCapacity() const noexcept {
  return std::min(PrefillChunkTokens() + kPrefillTailTokens,
                  options_.max_context);
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 && (static_cast<std::uint32_t>(token) < kMtpDraftVocab ||
                        tokenizer_->IsSpecialToken(
                            static_cast<tokenization::TokenId>(token)));
}

std::string Model::ModelName() const {
  return std::string(reader_->GetMetadataString("general.name")
                         .value_or("Qwen3.8-Flash-Next"));
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ ? vision_->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  const std::size_t vision =
      vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0) +
         vision;
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

NgramTotals Session::NgramRowTotals() const noexcept {
  return session_->NgramRowTotals();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      draft_length_(model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency()),
      copy_verify_rows_(kCopyVerifyAdaptStartRows),
      copy_verify_max_(model_->copy_verify_rows_ != 0
                           ? model_->copy_verify_rows_
                           : kCopyVerifyAdaptStartRows),
      copy_verify_adapt_(model_->copy_verify_adapt_),
      copy_trace_(model_->copy_trace_),
      draft_vocab_(kMtpDraftExtraRows - model_->draft_specials_) {
  logits_.resize(model_->VocabSize());
}

bool Session::SyncDraftVocab(std::string* error_msg) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  if (draft_vocab_stale_ || draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_, [&](std::int32_t token) { return model_->InDraftSubset(token); },
      &draft_added_);
  return exec.AppendDraftRows(*session_, first + tabled, draft_added_,
                              error_msg);
}

Session::~Session() {
  // The device may still be copying a frontier row into logits_.
  (void)WaitLogits();
  // Report the last request if it ended without an in-step end signal and no
  // later request has started since.
  EmitCopyTrace(/*force=*/false);
}

float* PinnedFloatAllocator::allocate(std::size_t n) {
  void* p = nullptr;
  if (hipHostMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(float),
                    hipHostMallocDefault) != hipSuccess)
    throw std::bad_alloc();
  return static_cast<float*>(p);
}

void PinnedFloatAllocator::deallocate(float* p, std::size_t) noexcept {
  (void)hipHostFree(p);
}

bool Session::WaitLogits() const noexcept {
  if (!logits_pending_)
    return true;
  // A failed wait leaves the row (and any queued rollback) unsettled: keep
  // the flag so no later reader takes the row as valid.
  if (hipStreamSynchronize(model_->executor_->stream()) != hipSuccess)
    return false;
  logits_pending_ = false;
  return true;
}

std::span<const float> Session::Logits() const noexcept {
  if (!valid_ || !WaitLogits())
    return {};
  return std::span<const float>(logits_);
}

std::uint32_t Session::CurrentCopyWidth() const noexcept {
  return copy_verify_adapt_ ? copy_verify_rows_ : copy_verify_max_;
}

void Session::ResetCopyTrace() {
  copy_trace_rounds_ = 0;
  copy_trace_proposed_ = 0;
  copy_trace_accepted_ = 0;
  copy_trace_runs_ = 0;
  copy_trace_switch_up_ = 0;
  copy_trace_switch_down_ = 0;
  copy_trace_hist_.clear();
}

void Session::RecordCopyWidth(std::uint32_t width) {
  for (auto& entry : copy_trace_hist_) {
    if (entry.first == width) {
      ++entry.second;
      return;
    }
  }
  copy_trace_hist_.emplace_back(width, 1);
}

void Session::EmitCopyTrace(bool force) {
  if (!copy_trace_)
    return;
  if (force) {
    // The in-step end signal: report the open request once.
    if (!copy_trace_open_ || copy_trace_emitted_)
      return;
  } else {
    // Flush at the next request's start. Only an open request that did decode
    // work and has not reported yet needs a line; the extra BeginCopyRequest
    // of a prefill that diverges and resets is still the same request.
    if (!copy_trace_open_ || copy_trace_emitted_ || !copy_trace_stepped_)
      return;
  }
  auto hist = copy_trace_hist_;
  std::sort(hist.begin(), hist.end());
  std::string widths;
  for (std::size_t i = 0; i < hist.size(); ++i) {
    if (i != 0) {
      widths += ',';
    }
    widths += std::to_string(hist[i].first);
    widths += ':';
    widths += std::to_string(hist[i].second);
  }
  std::fprintf(stderr,
               "FN_COPY_TRACE rounds=%llu proposed=%llu accepted=%llu "
               "runs=%llu width_final=%u width_hist=%s switch_up=%llu "
               "switch_down=%llu\n",
               static_cast<unsigned long long>(copy_trace_rounds_),
               static_cast<unsigned long long>(copy_trace_proposed_),
               static_cast<unsigned long long>(copy_trace_accepted_),
               static_cast<unsigned long long>(copy_trace_runs_),
               CurrentCopyWidth(), widths.c_str(),
               static_cast<unsigned long long>(copy_trace_switch_up_),
               static_cast<unsigned long long>(copy_trace_switch_down_));
  copy_trace_emitted_ = true;
  ResetCopyTrace();
}

void Session::BeginCopyRequest() {
  // Report a previous request that ended without an in-step end signal (a
  // stop that landed on the plain one-token path, say) before starting over.
  EmitCopyTrace(/*force=*/false);
  copy_verify_rows_ = kCopyVerifyAdaptStartRows;
  copy_run_accepted_ = 0;
  ResetCopyTrace();
  copy_trace_open_ = true;
  copy_trace_emitted_ = false;
  copy_trace_stepped_ = false;
}

void Session::ResetDraftPolicy() {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  draft_length_.Reset();
  // A fully reused prompt can start decoding without SyncImpl. It still
  // starts a new request: do not inherit a copy cursor or widen its first step.
  lookup_.BeginRequest();
  // A new request starts its adaptive copy width, run and trace over at 8,
  // and samples its own first anchor.
  BeginCopyRequest();
  frontier_token_ = -1;
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

void Session::Reset() {
  ResetImpl(false);
}

void Session::ResetImpl(bool reuse_mtp) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeReset();
  valid_ = false;
  // A greedy step may still be copying its frontier row and restoring the
  // recurrent state from the rollback rows that the reset frees. The reset
  // discards the row either way.
  if (!WaitLogits())
    (void)hipDeviceSynchronize();
  logits_pending_ = false;
  session_->Reset(reuse_mtp);
  tokens_.clear();
  frontier_token_ = -1;
  ForgetDraftVocab();
  lookup_.Clear();
  hidden_base_ = 0;
  draft_length_.Reset();
  // Flush any pending trace and restart the per-request copy policy at 8.
  BeginCopyRequest();
  model_->executor_->MtpRewind(*session_, 0);
  if (continuation_hooks_)
    continuation_hooks_->AfterReset();
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::uint64_t Session::PrefillCheckpointBytes(std::uint32_t position) const {
  if (!session_->VisionLayout().images.empty())
    return 0;
  return SessionSnapshotHostBytes(position, model_->VocabSize(), 0) +
         model_->executor_->PrefillCheckpointBytes(*session_, position);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, SnapshotMode mode) const {
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!session_->CheckCancellation(error_msg))
    return nullptr;
  if (!WaitLogits()) {
    AssignError(error_msg, "frontier logits download failed");
    return nullptr;
  }
  return SaveSnapshotImpl(*session_, tokens_, logits_, KeptHiddenRows(),
                          error_msg, mode);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotImpl(
    const rocm::Session& state, std::span<const std::int32_t> tokens,
    std::span<const float> logits, std::uint32_t hidden_rows,
    std::string* error_msg, SnapshotMode mode) const {
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto identity = ImageIdentity(token_count);
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(state, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  std::uint8_t* out = snapshot->data_.get();
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
      .lookup = lookup_.Save(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  std::memcpy(out, logits.data(), logits.size_bytes());
  out += logits.size_bytes();
  if (!model_->executor_->SaveSnapshot(
          state, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg,
          mode == SnapshotMode::kBorrowed ? &snapshot->deferred_ : nullptr,
          snapshot->data_)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl({snapshot.data_.get(), snapshot.size_},
                             snapshot.deferred_.get(), error_msg);
}

bool Session::OwnsSnapshot(const SessionSnapshot& snapshot) const noexcept {
  return snapshot.deferred_ && session_->OwnsSnapshot(*snapshot.deferred_);
}

std::uint64_t SessionSnapshot::DeviceBytes() const {
  return deferred_ ? deferred_->DeviceBytes() : 0;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl(payload, nullptr, error_msg);
}

bool Session::RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                                  const rocm::SnapshotState* deferred,
                                  std::string* error_msg) {
  // Queued rollback work of the last greedy step writes the state and reads
  // the rollback rows the restore overwrites or frees.
  if (!WaitLogits()) {
    AssignError(error_msg, "frontier logits download failed");
    return false;
  }
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      payload.size() != SessionSnapshotHostBytes(header.token_count,
                                                 header.vocab_size,
                                                 header.image_identity_bytes) +
                            header.executor_bytes) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  if (!PromptLookup::Valid(header.lookup, header.token_count)) {
    AssignError(error_msg, "session snapshot prompt-lookup state is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  const auto next_drafts =
      MtpEnabled() ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                            header.token_count)
                   : 0;
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, deferred)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  frontier_token_ = -1;
  ForgetDraftVocab();
  lookup_.Restore(header.lookup);
  logits_.assign(logits.begin(), logits.end());
  hidden_base_ = info.position - info.hidden_rows;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  stats_ = {};
  valid_ = true;
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size)
    : data_(new std::uint8_t[size]), size_(size) {
  // Leave append-only sections untouched: a warm checkpoint borrows those
  // rows from the live session, so faulting their pages here is wasted work.
}

SessionSnapshot::~SessionSnapshot() = default;

std::span<const std::uint8_t> SessionSnapshot::bytes() const {
  if (deferred_)
    deferred_->Materialize();
  return {data_.get(), size_};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_)
    return false;
  try {
    const auto payload = bytes();
    std::memcpy(destination.data(), payload.data(), payload.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg, "draft block fell behind the kept hidden rows");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool draft_subset) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token =
               propose && (candidates == nullptr ||
                           LfnMtpPMin(model_->config().hidden_size) >= 0.f ||
                           LfnMtpDump())
                   ? &draft_token_
                   : nullptr,
           .candidates = candidates,
           .draft_subset = draft_subset},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.empty())
    return true;
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(), replays[i], hidden_row});
  }
  return items.empty() || exec.MtpForwardBatch(items, error_msg);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::uint32_t boundary,
                   std::unique_ptr<SessionSnapshot>* checkpoint,
                   double* capture_ms, std::span<const std::int32_t> after,
                   const PrefillCapture& consume, std::uint32_t boundary2,
                   const PrefillCapturePair& capture_pair,
                   std::unique_ptr<SessionSnapshot>* checkpoint2) {
  rocm::Executor& exec = *model_->executor_;
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    const auto capacity = remaining <= exec.max_batch()
                              ? exec.max_batch()
                              : model_->PrefillCapacity();
    const std::size_t n = std::min<std::size_t>(capacity, remaining);
    const auto chunk = tokens.subspan(off, n);
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    std::unique_ptr<rocm::PrefillCheckpoint> capture;
    std::unique_ptr<rocm::PrefillCheckpoint> capture2;
    // The pair path with only P (no S anywhere): the executor freezes a
    // view beside every earlier one, so its pass also makes a scratch view
    // at its end that is dropped before it is ever published.
    const bool boundary_view = boundary2 > 0 && boundary == 0;
    if ((capture_pair || checkpoint2) && boundary2 > tokens_.size() &&
        boundary2 <= tokens_.size() + n) {
      // Dual in-pass capture: both boundaries share the
      // chunk the runner hands the pair; P freezes into the widened-tail
      // arena, S keeps today's view.
      if (boundary_view) {
        // Without S the scratch view ends this chunk beside P, which must
        // precede it: a pass end is not an in-pass view.
        if (boundary2 == tokens_.size() + n) {
          AssignError(error_msg, "in-pass boundary must precede its pass end");
          return false;
        }
        capture = exec.MakePrefillCheckpoint(
            *session_, chunk, static_cast<std::uint32_t>(n), error_msg);
        if (!capture)
          return false;
      } else if (!(boundary > tokens_.size() &&
                   boundary <= tokens_.size() + n)) {
        AssignError(error_msg, "dual prefill checkpoints must share a chunk");
        return false;
      }
      capture2 = exec.MakePrefillCheckpoint(
          *session_, chunk,
          static_cast<std::uint32_t>(boundary2 - tokens_.size()), error_msg,
          rocm::kPairTailRows);
      if (!capture2)
        return false;
    }
    if ((checkpoint || consume || capture_pair) && boundary > tokens_.size() &&
        boundary <= tokens_.size() + n) {
      capture = exec.MakePrefillCheckpoint(
          *session_, chunk,
          static_cast<std::uint32_t>(boundary - tokens_.size()), error_msg);
      if (!capture)
        return false;
    }
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.max_batch() ? exec.max_batch()
                                        : model_->PrefillCapacity(),
        rest.size()));
    const std::function<void()> logits_ready = [this] {
      struct Restore {
        bool& valid;
        ~Restore() { valid = false; }
      } restore{valid_};
      valid_ = true;
      (*logits_hook_)();
    };
    const bool hooked = prefill && logits_hook_ != nullptr && *logits_hook_ &&
                        off + n == tokens.size();
    if (!exec.Forward(*session_, chunk, 1, logits_.data(), mode, error_msg,
                      capture.get(), capture2.get(), next,
                      hooked ? &logits_ready : nullptr)) {
      return false;
    }
    // The pass waited for the stream, so an earlier row copy has landed; the
    // pass wrote the row now in logits_.
    logits_pending_ = false;
    const auto kept = capture && capture->tokens < n ? n - capture->tokens : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk.begin(), chunk.end());
    if (capture) {
      const auto started = std::chrono::steady_clock::now();
      if (boundary_view) {
        // Only P is published; the scratch view beside it is never
        // consumed and is dropped with its unique_ptr.
        if (capture_pair) {
          capture_pair(*capture2, boundary2);
        } else {
          *checkpoint2 = SaveSnapshotImpl(
              *capture2->state,
              std::span<const std::int32_t>(tokens_).first(boundary2),
              capture2->logits, capture2->hidden_rows, error_msg,
              SnapshotMode::kBorrowed);
          if (capture_ms)
            *capture_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started)
                               .count();
          if (!*checkpoint2)
            return false;
        }
      } else if (capture_pair) {
        // Ascending order: the earlier P view first, then S.
        if (capture2)
          capture_pair(*capture2, boundary2);
        capture_pair(*capture, boundary);
      } else if (consume) {
        consume(*capture);
      } else {
        *checkpoint = SaveSnapshotImpl(
            *capture->state,
            std::span<const std::int32_t>(tokens_).first(boundary),
            capture->logits, capture->hidden_rows, error_msg,
            SnapshotMode::kBorrowed);
        if (checkpoint2 && capture2 && *checkpoint) {
          *checkpoint2 = SaveSnapshotImpl(
              *capture2->state,
              std::span<const std::int32_t>(tokens_).first(boundary2),
              capture2->logits, capture2->hidden_rows, error_msg,
              SnapshotMode::kBorrowed);
        }
        if (capture_ms)
          *capture_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
        if (!*checkpoint || (checkpoint2 && !*checkpoint2))
          return false;
      }
    }
    off += n;
  }
  return true;
}

bool Session::PrefillLogits(std::span<const std::int32_t> tokens,
                            std::uint32_t n_logits, std::span<float> logits,
                            std::string* error_msg) {
  rocm::Executor& exec = *model_->executor_;
  const std::size_t vocab = model_->VocabSize();
  if (MtpEnabled() || tokens.empty() || tokens.size() > exec.max_batch() ||
      n_logits == 0 || n_logits > tokens.size() ||
      logits.size() < static_cast<std::size_t>(n_logits) * vocab ||
      tokens_.size() + tokens.size() > ContextSize()) {
    AssignError(error_msg, "prefill logits request is outside its limits");
    return false;
  }
  if (!valid_)
    Reset();
  valid_ = false;
  if (!exec.Forward(*session_, tokens, n_logits, logits.data(),
                    rocm::Executor::ForwardMode::kPrefill, error_msg)) {
    return false;
  }
  const std::size_t n = tokens.size();
  hidden_base_ = static_cast<std::uint32_t>(
      tokens_.size() + n - std::min<std::size_t>(n, exec.max_speculative()));
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  std::copy_n(logits.data() + (static_cast<std::size_t>(n_logits) - 1) * vocab,
              vocab, logits_.data());
  valid_ = true;
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  return SyncImpl(prompt, error_msg, 0, nullptr, nullptr, next);
}

bool Session::SyncThrough(std::span<const std::int32_t> prompt,
                          std::uint32_t boundary,
                          std::unique_ptr<SessionSnapshot>* checkpoint,
                          std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint || boundary == 0 || boundary > prompt.size() ||
      prompt.size() - boundary > 8 || boundary <= tokens_.size()) {
    AssignError(error_msg,
                "checkpoint must extend the frontier in the text tail");
    return false;
  }
  checkpoint->reset();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundary, checkpoint, capture_ms);
}

bool Session::SyncThroughComponents(std::span<const std::int32_t> prompt,
                                    std::uint32_t boundary,
                                    const PrefillCapture& capture,
                                    std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!capture || boundary == 0 || boundary > prompt.size() ||
      prompt.size() - boundary > 8 || boundary <= tokens_.size()) {
    AssignError(
        error_msg,
        "component checkpoint must extend the frontier in the text tail");
    return false;
  }
  return SyncImpl(prompt, error_msg, boundary, nullptr, nullptr, {}, capture);
}

bool Session::SyncThroughPair(
    std::span<const std::int32_t> prompt, std::uint32_t boundary_first,
    std::uint32_t boundary, std::unique_ptr<SessionSnapshot>* checkpoint_first,
    std::unique_ptr<SessionSnapshot>* checkpoint, std::string* error_msg,
    double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint_first || !checkpoint || prompt.empty() ||
      boundary_first == 0 || boundary_first >= boundary ||
      boundary > prompt.size() || prompt.size() - boundary > 8 ||
      boundary <= tokens_.size() || boundary_first <= tokens_.size()) {
    AssignError(error_msg,
                "dual prefill checkpoints must extend the frontier in "
                "ascending order in the text tail");
    return false;
  }
  checkpoint_first->reset();
  checkpoint->reset();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundary, checkpoint, capture_ms, {}, {},
                  boundary_first, {}, checkpoint_first);
}

bool Session::SyncThroughBoundary(std::span<const std::int32_t> prompt,
                                  std::uint32_t boundary,
                                  std::unique_ptr<SessionSnapshot>* checkpoint,
                                  std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint || boundary == 0 || boundary >= prompt.size() ||
      prompt.size() - boundary > rocm::kPairTailRows ||
      boundary <= tokens_.size()) {
    AssignError(error_msg,
                "in-pass boundary must extend the frontier within the pass "
                "tail");
    return false;
  }
  checkpoint->reset();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, 0, nullptr, capture_ms, {}, {}, boundary,
                  {}, checkpoint);
}

bool Session::SyncThroughComponentsBoundary(
    std::span<const std::int32_t> prompt, std::uint32_t boundary,
    const PrefillCapturePair& capture, std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!capture || boundary == 0 || boundary >= prompt.size() ||
      prompt.size() - boundary > rocm::kPairTailRows ||
      boundary <= tokens_.size()) {
    AssignError(error_msg,
                "in-pass boundary must extend the frontier within the pass "
                "tail");
    return false;
  }
  return SyncImpl(prompt, error_msg, 0, nullptr, nullptr, {}, {}, boundary,
                  capture, nullptr);
}

bool Session::SyncThroughComponentsPair(std::span<const std::int32_t> prompt,
                                        std::uint32_t boundary_first,
                                        std::uint32_t boundary,
                                        const PrefillCapturePair& capture,
                                        std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!capture || prompt.empty() || boundary_first == 0 ||
      boundary_first >= boundary || boundary > prompt.size() ||
      prompt.size() - boundary > 8 || boundary <= tokens_.size() ||
      boundary_first <= tokens_.size()) {
    AssignError(error_msg,
                "dual component checkpoint must extend the frontier in "
                "ascending order in the text tail");
    return false;
  }
  // The text-tail-8 rule governs S only; P may trail the pass end by up to
  // kPairTailRows.
  return SyncImpl(prompt, error_msg, boundary, nullptr, nullptr, {}, {},
                  boundary_first, capture, nullptr);
}

bool Session::SyncImpl(std::span<const std::int32_t> prompt,
                       std::string* error_msg, std::uint32_t boundary,
                       std::unique_ptr<SessionSnapshot>* checkpoint,
                       double* capture_ms, std::span<const std::int32_t> next,
                       const PrefillCapture& capture, std::uint32_t boundary2,
                       const PrefillCapturePair& capture_pair,
                       std::unique_ptr<SessionSnapshot>* checkpoint2) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  lookup_.BeginRequest();
  // A new prompt is a new request: restart the adaptive copy width, run and
  // trace (flushing a previous request's pending trace line). Its sampler may
  // differ from the one that chose the cached frontier anchor (an aborted
  // request leaves one behind), even when the tokens are unchanged.
  BeginCopyRequest();
  frontier_token_ = -1;
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok =
      Feed(prompt.subspan(common), error_msg, true, boundary, checkpoint,
           capture_ms, next, capture, boundary2, capture_pair, checkpoint2);
  valid_ = ok;
  if (ok && LfnPromptDump()) {
    std::fprintf(stderr, "LFN_PROMPT n=%zu", prompt.size());
    for (const std::int32_t id : prompt) {
      std::fprintf(stderr, " %d", id);
    }
    std::fprintf(stderr, "\n");
  }
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  if (copy_trace_)
    copy_trace_stepped_ = true;
  valid_ = false;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  valid_ = ok;
  return ok;
}

struct Session::PendingDecode {
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  /// Target-model logprobs for the anchor (chain[0]), captured at Sample
  /// time. Set only when the request armed logprobs.
  std::optional<sampling::CapturedTokenLogprobs> anchor_logprobs;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  std::size_t width{0};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  /// Committed index the copied tokens were taken from.
  std::size_t lookup_start{0};
  /// Whether this copy round continues the last accepted copy (a run).
  bool lookup_continues{false};
  /// Batched (deferred-head) round: the adaptive width keeps today's cap.
  bool deferred{false};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  std::uint32_t policy_concurrency{0};
};

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

bool Session::AppendLookup(PendingDecode& pending, bool stop_at_eos,
                           std::size_t minimum) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  const auto match =
      lookup_.Find(tokens_, pending.chain,
                   pending.sampled ? PromptLookup::kSampledMinMatch
                                   : PromptLookup::kMinMatch);
  if (match.length == 0) {
    return false;
  }
  std::size_t room = cap - pending.chain.size();
  // SUPERROC_FN_COPY_VERIFY_ADAPT limits only a continuing match's room
  // (room = min(room, width - 1)); a fresh match keeps today's short copy.
  const bool continues = lookup_.Continues(match.start);
  pending.lookup_continues = continues;
  if (!continues) {
    room = std::min(room, PromptLookup::kFreshCopyTokens);
  } else if (copy_verify_adapt_ && !pending.deferred) {
    room = std::min(room, static_cast<std::size_t>(copy_verify_rows_ - 1));
  }
  const std::size_t available =
      std::min(room, lookup_.IndexedTokens() - match.start);
  if (available < minimum)
    return false;
  std::size_t count = 0;
  for (; count < available; ++count) {
    const std::int32_t token = tokens_[match.start + count];
    pending.chain.push_back(token);
    if (pending.sampled) {
      // A point-mass proposal: accepted with the target's p(token), and a
      // rejection resamples from the target with the token removed.
      MtpProposal proposal;
      proposal.ids[0] = static_cast<sampling::TokenId>(token);
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = proposal.ids[0];
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
    }
    if (stop_at_eos && model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.width = pending.chain.size();
  return count != 0;
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts,
                            std::uint32_t occupancy) {
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  pending->deferred = defer_head;
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && model_->IsStopToken(token);
  };
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  // Head eligibility is MtpDraftSubsetAllowed. Sampled cohorts are never
  // jointly planned (DecodeBatchImpl), so a sampled request decides the same
  // way alone and in any batch. Every request keeps the established length
  // controller and AR backoff.
  // A greedy request counts the requests decoding with it now (`occupancy`),
  // not the configured session count: a request decoding alone on a server
  // with several sessions drafts through the small head like on a
  // one-session server. Greedy text does not depend on the head.
  // Greedy requests with penalties draft through the small head too: the
  // target verifies every draft with the same penalties
  // (GreedyMtpPredictions), so only proposals change, never text.
  // LFN_MTP_SUBSET_PENALTIES=0 restores the full head for them.
  static const bool subset_penalties = [] {
    const char* v = std::getenv("LFN_MTP_SUBSET_PENALTIES");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  const bool unmodified =
      !sampler.config().uses_random_sampling() &&
      (subset_penalties || !sampler.config().penalties_enabled()) &&
      !sampler.config().constraint;
  const bool allow_subset =
      MtpDraftSubsetAllowed(sampler.config().uses_random_sampling(), unmodified,
                            occupancy, batch_drafts.has_value());
  // Unplanned greedy cycles are priced at the requests decoding now. Sampled
  // ones keep the configured concurrency so a seeded request replays the same
  // widths, and a planned batch keeps the row its plan used.
  pending->policy_concurrency =
      sampler.config().uses_random_sampling() || batch_drafts.has_value()
          ? 0
          : occupancy;
  const std::size_t width =
      MtpEnabled() && cap > 1
          ? 1 + (batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
                              : draft_length_.Choose(
                                    static_cast<std::uint32_t>(cap - 1),
                                    static_cast<std::uint32_t>(tokens_.size()),
                                    pending->policy_concurrency))
          : cap;
  if (width == 0) {
    result->stop = true;
    return true;
  }
  // A deferred residual draw belongs to the previous step's target
  // distribution, so the next step must not recompute it from these logits.
  const auto deferred = sampler.pending_sample();
  std::int32_t anchor_token = 0;
  {
    // A greedy step leaves the device argmax of its frontier row; it is the
    // anchor while the session is unchanged and the sampler would take that
    // (penalized) argmax. Otherwise sample the downloaded row.
    const std::int32_t device = std::exchange(frontier_token_, -1);
    if (device >= 0 && frontier_epoch_ == session_->MutationEpoch() &&
        frontier_size_ == tokens_.size() && !sampler.logprobs_enabled() &&
        !sampler.config().constraint &&
        sampler.CanSelectArgmax(static_cast<sampling::TokenId>(device),
                                /*penalties_applied=*/true)) {
      anchor_token = device;
    } else {
      if (!WaitLogits()) {
        AssignError(error_msg, "frontier logits download failed");
        return false;
      }
      anchor_token = static_cast<std::int32_t>(sampler.Sample(logits_));
    }
  }
  const auto anchor = anchor_token;
  if (sampler.logprobs_enabled()) {
    if (deferred && deferred->logprobs &&
        deferred->token == static_cast<sampling::TokenId>(anchor)) {
      pending->anchor_logprobs = deferred->logprobs;
    } else {
      pending->anchor_logprobs = sampler.CaptureLogprobs(
          std::span<const float>(logits_),
          static_cast<sampling::TokenId>(anchor), sampler.logprobs_top_n());
    }
  }
  if (is_stop(anchor)) {
    result->stop = true;
    return true;
  }
  if (!MtpEnabled() || width < 2) {
    if (MtpEnabled() && !defer_head &&
        !DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    pending->chain = {anchor};
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    return true;
  }

  const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
  const bool sampled = sampler.config().uses_random_sampling();
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification = gpu_greedy;
  const float pmin = LfnMtpPMin(model_->config().hidden_size);
  const bool gate = pmin >= 0.f && !defer_head;
  const bool dump = LfnMtpDump() && !defer_head;
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  if (!defer_head) {
    exec.WarmVerifyRow(*session_, pending->chain);
  }
  pending->draft = draft_token_;
  pending->width = width;
  pending->base = base;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  if (!gpu_verification &&
      verify_logits_.size() < exec.max_speculative() * model_->VocabSize()) {
    verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
  }
  // Both execution paths use the same request-local copy rule. Scheduling
  // a peer must not change a sampled request's proposals or RNG sequence.
  // A request's first speculative step copies nothing (see PromptLookup).
  // the wide copy verify is an isolated single-session route.
  // ForwardBatch caps a speculative chain at kVecBatch rows, so a batched
  // cohort keeps today's width even when SUPERROC_FN_COPY_VERIFY_ROWS widens
  // max_speculative; only DecodeStep (defer_head false) uses the switch.
  // SUPERROC_FN_COPY_VERIFY_ADAPT narrows only a continuing copy's room in
  // AppendLookup (room = min(room, width - 1)), so the prepared budget is
  // today's full copy cap; fresh copies and neural widths are unchanged.
  pending->lookup_cap =
      lookup_.Step(base)
          ? (defer_head ? std::min<std::size_t>(cap, rocm::kVecBatch) : cap)
          : 0;
  if (pending->lookup_cap != 0) {
    lookup_.Extend(tokens_, sampled);
  }
  // Greedy copies can supply the whole chain without the neural head.
  // Sampled requests first extend with a neural proposal: a repeated prefix
  // alone does not predict the continuation well enough at temperature.
  // Replacing that proposal regressed an identical Pi code write by 9%.
  // They still append copies below, after a neural proposal extends the match.
  if (!sampled && AppendLookup(*pending, stop_at_eos, 3)) {
    return defer_head || DraftCatchUp(anchor, false, error_msg);
  }
  if (allow_subset && !SyncDraftVocab(error_msg))
    return false;
  pending->draft_subset = allow_subset && model_->draft_subset_ &&
                          draft_vocab_.Fits(anchor, [&](std::int32_t token) {
                            return model_->InDraftSubset(token);
                          });
  if (!defer_head &&
      !DraftCatchUp(anchor, true, error_msg,
                    sampled || gate || dump ? &pending->candidates : nullptr,
                    pending->draft_subset)) {
    return false;
  }
  pending->draft = draft_token_;
  if (!defer_head) {
    const float pchain = LfnMtpPChain();
    float chain_p = 1.f;
    while (pending->chain.size() < width) {
      if (gate || dump) {
        const float p = ForkDraftTopProbability(pending->candidates, 10);
        chain_p *= p;
        const bool skip = gate && (p < pmin || chain_p < pchain);
        LfnTraceDraft(pending->draft, pending->candidates, p, skip);
        if (dump) {
          const std::uint32_t mtp_at = exec.MtpPosition(*session_);
          LfnDumpDraft(mtp_at == 0 ? 0 : mtp_at - 1, pending->draft,
                       pending->candidates, p, skip);
        }
        if (skip) {
          break;
        }
      }
      AppendDraft(*pending);
      if (stop_at_eos && model_->IsStopToken(pending->chain.back())) {
        pending->width = pending->chain.size();
        break;
      }
      if (AppendLookup(*pending, stop_at_eos)) {
        break;
      }
      if (pending->chain.size() < width) {
        exec.WarmVerifyRow(*session_, pending->chain);
      }
      if (pending->chain.size() < width &&
          !exec.MtpForward(
              *session_, std::span<const std::int32_t>(&pending->draft, 1), -1,
              {.token = sampled ? nullptr : &pending->draft,
               .candidates =
                   (sampled || gate || dump) ? &pending->candidates : nullptr,
               .draft_subset = pending->draft_subset},
              error_msg)) {
        return false;
      }
    }
    // A step that proposed nothing is an ordinary decode. The catch-up above
    // already advanced the draft block through the anchor, which is what the
    // non-speculative path does.
    if (pending->chain.size() < 2) {
      pending->speculative = false;
    }
  }
  return true;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const auto base = pending.base;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const bool armed = sampler.logprobs_enabled();
  // Parallel to the emitted tokens below; moved to result->logprobs only
  // when armed, so an unarmed step allocates nothing here.
  std::vector<sampling::CapturedTokenLogprobs> row_logprobs;
  if (armed) {
    row_logprobs.reserve(k);
    // Armed implies PrepareDecode captured the anchor (or carried the
    // deferred residual's report); a missing entry fails loudly below.
    if (!pending.anchor_logprobs) {
      AssignError(error_msg, "logprobs-armed decode has no anchor report");
      return false;
    }
    row_logprobs.push_back(*pending.anchor_logprobs);
  }
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  if (!pending.speculative) {
    draft_length_.ObserveArToken();
    LfnMtpTrace(base, 0, 0, 0);
    hidden_base_ = base;
    tokens_.push_back(anchor);
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    result->tokens.push_back(anchor);
    if (armed) {
      result->logprobs.push_back(std::move(row_logprobs.front()));
    }
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  // A wide copy verify serves up to kMaxCopyVerifyRows rows (k-1 proposals).
  std::array<rocm::ArgmaxCandidate, rocm::kMaxCopyVerifyRows> greedy{};
  // A single greedy request also takes the frontier row's argmax (with the
  // same penalties) on the device and lets the row download finish alone.
  const bool device_frontier = gpu_greedy && !armed && !pending.deferred &&
                               k <= rocm::kMaxCopyVerifyRows;
  if (gpu_greedy && !exec.GreedyMtpPredictions(
                        std::span(greedy).first(device_frontier ? k : k - 1),
                        sampler, std::span(chain).subspan(1), error_msg)) {
    return false;
  }
  std::uint32_t keep = 1;
  std::optional<std::int32_t> correction;
  std::optional<sampling::CapturedTokenLogprobs> correction_logprobs;
  bool cpu_rows = false;
  // The device greedy path never downloads target rows; logprobs need them,
  // so an armed request verifies on the host from a single upfront download.
  // The decisions match the device path token for token (both are exact
  // target argmaxes with the same penalties), only the row source changes.
  // All k rows: rows 0..k-2 judge the drafts, and row k-1 is the frontier
  // the next step samples from when every draft is accepted.
  if (armed && gpu_greedy && k >= 2) {
    verify_logits_.resize(exec.max_speculative() * vocab);
    auto rows = std::span(verify_logits_).subspan(0, k * vocab);
    if (!exec.ReadVerificationRows(0, rows, error_msg)) {
      return false;
    }
    cpu_rows = true;
  }
  while (keep < k) {
    if (gpu_greedy && !cpu_rows) {
      const auto& prediction = greedy[keep - 1];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return false;
      }
      if (!sampler.CanSelectArgmax(prediction.index,
                                   /*penalties_applied=*/true)) {
        // Most native tool tokens already obey the grammar. On the first
        // forbidden argmax, download the remaining rows once and use exact
        // masked selection. Avoid one synchronization per rejected candidate.
        // SelectBatchLogits has already installed this session's row offset.
        verify_logits_.resize(exec.max_speculative() * vocab);
        auto rows = std::span(verify_logits_)
                        .subspan((keep - 1) * vocab, (k - keep + 1) * vocab);
        if (!exec.ReadVerificationRows(keep - 1, rows, error_msg))
          return false;
        cpu_rows = true;
        continue;
      }
      if (is_stop(prediction.index)) {
        result->stop = true;
        break;
      }
      if (prediction.index != chain[keep]) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(prediction.index));
      ++keep;
      continue;
    }
    if (sampled) {
      sampling::CapturedTokenLogprobs verified_logprobs;
      const auto verified = VerifyMtpProposal(
          std::span<const float>(verify_logits_)
              .subspan((keep - 1) * vocab, vocab),
          proposals[keep - 1], sampler, armed ? &verified_logprobs : nullptr);
      const auto token = static_cast<std::int32_t>(verified.token);
      const bool accepted = verified.accepted;
      if (is_stop(token)) {
        result->stop = true;
        break;
      }
      if (!accepted) {
        correction = token;
        correction_logprobs = std::move(verified_logprobs);
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(token));
      if (armed) {
        row_logprobs.push_back(std::move(verified_logprobs));
      }
      ++keep;
      continue;
    }
    sampling::CapturedTokenLogprobs draft_logprobs;
    const auto decision = VerifyDraft(std::span<const float>(verify_logits_)
                                          .subspan((keep - 1) * vocab, vocab),
                                      chain[keep], sampler, is_stop,
                                      armed ? &draft_logprobs : nullptr);
    if (decision != DraftDecision::kAccept) {
      result->stop = decision == DraftDecision::kStop;
      break;
    }
    if (armed) {
      row_logprobs.push_back(std::move(draft_logprobs));
    }
    ++keep;
  }
  // Set before the call: a failure inside Rollback can leave the row copy
  // and the restore queued, and every later reader must still wait.
  if (device_frontier && !cpu_rows)
    logits_pending_ = true;
  if (!exec.Rollback(*session_, keep, error_msg,
                     gpu_verification && !cpu_rows ? logits_.data() : nullptr,
                     device_frontier && !cpu_rows)) {
    return false;
  }
  if (!gpu_verification || cpu_rows) {
    std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
                logits_.begin());
  }
  hidden_base_ = base;
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
  result->tokens.assign(chain.begin(), chain.begin() + keep);
  if (armed) {
    // One entry per emitted token: the anchor plus one per accepted row.
    // A stop or rejected correction breaks before pushing, so sizes match.
    if (row_logprobs.size() != static_cast<std::size_t>(keep)) {
      AssignError(error_msg, "logprobs report does not match emitted tokens");
      return false;
    }
    result->logprobs.assign(std::make_move_iterator(row_logprobs.begin()),
                            std::make_move_iterator(row_logprobs.end()));
  }
  stats_.cycles += 1;
  stats_.drafted += k - 1;
  stats_.accepted += keep - 1;
  stats_.small_head_cycles += pending.draft_subset;
  // Copied proposals trail the MTP drafts. After a fully accepted MTP part,
  // the length controller also counts the accepted copied tokens as accepted
  // drafts: a copy that ended drafting early would otherwise make a perfect
  // chain look short, and the controller would probe shallower afterwards. A
  // rejected copy says nothing about the MTP head, so it is not a failure.
  const std::uint32_t mtp_drafts = k - 1 - pending.lookup;
  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  const std::uint32_t copied_accepted = keep - 1 - mtp_accepted;
  stats_.lookup += pending.lookup;
  stats_.lookup_accepted += copied_accepted;
  if (pending.lookup != 0) {
    lookup_.Observe(pending.lookup_start, pending.lookup, copied_accepted);
    // SUPERROC_FN_COPY_VERIFY_ADAPT: the copied proposals occupy
    // the chain tail [k - lookup, k). A run starts at a fresh (non-continuing)
    // match and accumulates its accepted copy tokens. The width has only two
    // states per request, NARROW (kCopyVerifyAdaptStartRows, today's path) and
    // WIDE (the switch's N). A round whose every proposed copy token was
    // accepted goes WIDE once the run has accepted at least
    // kCopyVerifyAdaptWideRun tokens (this round included). A round that ends
    // the run on a rejected copy token stays WIDE only if the run already
    // reached that many (a long run ended at a natural edit point) and goes
    // back to NARROW otherwise. Copies left unverified by an MTP failure
    // before the copy region say nothing about the copy width.
    const std::uint32_t width_used = CurrentCopyWidth();
    const std::uint32_t copy_begin =
        static_cast<std::uint32_t>(chain.size()) - pending.lookup;
    const bool rejected_copy = keep < chain.size() && keep >= copy_begin;
    if (copy_verify_adapt_) {
      if (!pending.lookup_continues) {
        copy_run_accepted_ = 0;
      }
      copy_run_accepted_ += copied_accepted;
      if (copied_accepted == pending.lookup &&
          copy_run_accepted_ >= kCopyVerifyAdaptWideRun) {
        if (copy_verify_rows_ != copy_verify_max_) {
          ++copy_trace_switch_up_;
        }
        copy_verify_rows_ = copy_verify_max_;
      } else if (rejected_copy &&
                 copy_run_accepted_ < kCopyVerifyAdaptWideRun) {
        if (copy_verify_rows_ != kCopyVerifyAdaptStartRows) {
          ++copy_trace_switch_down_;
        }
        copy_verify_rows_ = kCopyVerifyAdaptStartRows;
      }
    }
    if (copy_trace_) {
      ++copy_trace_rounds_;
      copy_trace_proposed_ += pending.lookup;
      copy_trace_accepted_ += copied_accepted;
      if (!pending.lookup_continues) {
        ++copy_trace_runs_;
      }
      RecordCopyWidth(width_used);
      copy_trace_stepped_ = true;
    }
  }
  // A copy-only cycle made no neural draft and observes nothing.
  if (const auto observation =
          ObserveDraftCycle(mtp_drafts, keep - 1, result->stop)) {
    draft_length_.Observe(observation->accepted, observation->drafted, base,
                          pending.policy_concurrency);
  }
  LfnMtpTrace(base, mtp_drafts, mtp_accepted, pending.lookup);

  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  exec.MtpRewind(*session_, base);
  if (device_frontier && !cpu_rows && std::isfinite(greedy[keep - 1].value) &&
      greedy[keep - 1].index >= 0) {
    frontier_token_ = greedy[keep - 1].index;
    frontier_epoch_ = session_->MutationEpoch();
    frontier_size_ = tokens_.size();
  }
  if (correction) {
    // Evaluate the residual as the next cycle's anchor, avoiding a separate
    // target pass. Preserve the actual draw: resampling p would be biased.
    // Its logprobs ride along so the next step reports the distribution
    // that drew it, not the next position's target.
    if (armed && correction_logprobs) {
      sampler.DeferSample(static_cast<sampling::TokenId>(*correction),
                          std::move(*correction_logprobs));
    } else {
      sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
    }
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos,
                         std::uint32_t occupancy) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (copy_trace_)
    copy_trace_stepped_ = true;
  valid_ = false;
  const DecodeRequest request{this, max_tokens, &sampler, result, stop_at_eos};
  PendingDecode pending;
  if (!PrepareDecode(request, &pending, error_msg, false, std::nullopt,
                     occupancy)) {
    return false;
  }
  if (pending.chain.empty()) {
    // A stop sampled at the anchor (or an exhausted row cap) ends the
    // request here. The anchor may have come from the device, with the last
    // step's row copy and restore still queued: settle them.
    if (!WaitLogits()) {
      AssignError(error_msg, "frontier logits download failed");
      return false;
    }
    frontier_token_ = -1;
    valid_ = true;
    // Report the request's copy trace.
    if (copy_trace_ && (result->stop || result->tokens.size() >= max_tokens)) {
      EmitCopyTrace(/*force=*/true);
    }
    return true;
  }
  if (pending.lookup != 0)
    model_->batch_policy_.SkipCycle();
  float* logits = !pending.speculative       ? logits_.data()
                  : pending.gpu_verification ? nullptr
                                             : verify_logits_.data();
  if (!model_->executor_->Forward(
          *session_, pending.chain, pending.chain.size(), logits,
          pending.speculative ? rocm::Executor::ForwardMode::kVerify
                              : rocm::Executor::ForwardMode::kDecode,
          error_msg)) {
    return false;
  }
  // The pass waited for the stream: the last step's row copy has landed.
  logits_pending_ = false;
  const bool ok = FinishDecode(request, pending, error_msg);
  valid_ = ok;
  // A finished request leaves settled logits for whatever reads them next,
  // and no cached anchor: the next request may sample differently.
  if (ok && (result->stop || result->tokens.size() >= max_tokens)) {
    frontier_token_ = -1;
    if (!WaitLogits()) {
      AssignError(error_msg, "frontier logits download failed");
      valid_ = false;
      return false;
    }
  }
  // The request ends on a stop or once this step fills the remaining budget;
  // emit its one SUPERROC_FN_COPY_TRACE line then.
  if (ok && copy_trace_ &&
      (result->stop || result->tokens.size() >= max_tokens)) {
    EmitCopyTrace(/*force=*/true);
  }
  return ok;
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  if (requests.empty() || requests.size() > 8) {
    AssignError(error_msg, "batch must contain 1..8 sessions");
    return false;
  }
  std::array<BatchOutcome, 8> outcomes{};
  std::array<std::uint64_t, 8> epochs{};
  std::array<sampling::SamplerState::DrawState, 8> draws{};
  std::array<PromptLookup::State, 8> lookup_states{};
  std::vector<Request> active;
  active.reserve(requests.size());
  Model* model = nullptr;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    if (valid && model && r.session->model_.get() != model)
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    try {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    model = r.session->model_.get();
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
      lookup_states[i] = r.session->lookup_.Save();
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  std::string shared_error;
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (!outcome.completed && outcome.error.empty()) {
      auto& session = *r.session;
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        // A preparation/batch-allocation failure did not touch this peer.
        // Retry it independently, without changing its cached frontier.
        session.valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
          session.lookup_.Restore(lookup_states[i]);
        }
        try {
          if constexpr (std::is_same_v<Request, DecodeRequest>)
            outcome.completed =
                session.DecodeStep(r.max_tokens, *r.sampler, r.result,
                                   &outcome.error, r.stop_at_eos);
          else
            outcome.completed = session.Evaluate(r.token, &outcome.error);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (r.session && r.session->session_->MutationEpoch() != epochs[i])
        r.session->valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      r.session->valid_ = true;
    }
    if (r.outcome)
      *r.outcome = std::move(outcome);
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->DecodeStep(
        r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  auto& policy = requests.front().session->model_->batch_policy_;
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<MtpBatchController::Row, 8> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      const std::size_t neural_rows =
          std::size_t{r.session->model_->options_.max_draft_tokens} + 1;
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(std::min<std::size_t>(
                     {cap, exec.max_speculative(), neural_rows})) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    batch_drafts =
        policy.Choose(std::span(rows).first(requests.size()), batch_context);
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(
              r, &pending[i], &r.outcome->error, true, batch_drafts,
              static_cast<std::uint32_t>(requests.size())))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty())
      catchup.push_back({requests[i].session, pending[i].chain.front()});
  }
  if (!DraftCatchUpBatch(catchup, error_msg))
    return false;
  // The proposal gate of DecodeStep (LFN_MTP_P_MIN, LFN_MTP_P_CHAIN): a
  // draft whose top probability, or the chain's product, falls below the
  // bound ends the request's chain; a request left with no draft decodes
  // one token, as it would alone.
  const float pmin =
      LfnMtpPMin(requests.front().session->model_->config().hidden_size);
  const bool gate = pmin >= 0.f;
  const float pchain = gate ? LfnMtpPChain() : 0.f;
  std::vector<float> chain_p(requests.size(), 1.f);
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back(
            {requests[i].session->session_.get(),
             {.token = p.sampled ? nullptr : &p.draft,
              .candidates = p.sampled || gate ? &p.candidates : nullptr,
              .draft_subset = p.draft_subset}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      if (gate) {
        const float top = ForkDraftTopProbability(p.candidates, 10);
        chain_p[i] *= top;
        if (top < pmin || chain_p[i] < pchain) {
          p.width = p.chain.size();
          continue;
        }
      }
      AppendDraft(p);
      auto& session = *requests[i].session;
      if (requests[i].stop_at_eos &&
          session.model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (session.AppendLookup(p, requests[i].stop_at_eos))
        continue;
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.MtpForwardBatch(bodies, error_msg))
      return false;
  }
  for (auto& p : pending) {
    if (gate && p.speculative && p.chain.size() == 1)
      p.speculative = false;
  }
  // In an all-greedy cohort, full copies can widen verification far beyond
  // the neural planner's chosen shape and delay peers producing new text.
  // Keep full width when every active row copies. In a mixed cohort, bound
  // copies to half the verifier, or the already planned width if larger.
  // Only copied suffixes are trimmed; sampled proposal/RNG streams are fixed.
  const bool mixed_lookup =
      batch_drafts && std::ranges::any_of(pending, [](const auto& p) {
        return !p.chain.empty() && p.lookup == 0;
      });
  if (mixed_lookup) {
    for (auto& p : pending) {
      if (p.lookup == 0)
        continue;
      const auto cap =
          std::max<std::size_t>(1 + *batch_drafts, (p.lookup_cap + 1) / 2);
      if (p.chain.size() > cap) {
        p.lookup -= static_cast<std::uint32_t>(p.chain.size() - cap);
        p.chain.resize(cap);
        p.width = cap;
      }
    }
  }
  std::vector<rocm::Executor::BatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({r.session->session_.get(), pending[i].chain,
                       pending[i].speculative});
    }
  }
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  // The batch waited for the shared stream: earlier row copies have landed.
  if (!items.empty())
    for (const auto& r : requests)
      r.session->logits_pending_ = false;
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& p = pending[i];
    const auto& r = requests[i];
    auto& session = *r.session;
    const bool included =
        std::any_of(items.begin(), items.end(), [&](const auto& item) {
          return item.session == session.session_.get();
        });
    const auto row_offset = offset;
    if (included)
      offset += p.chain.size();
    if (!r.outcome->error.empty())
      continue;
    if (session.session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (p.chain.empty()) {
      r.outcome->completed = true;
      continue;
    }
    float* logits = !p.speculative       ? session.logits_.data()
                    : p.gpu_verification ? nullptr
                                         : session.verify_logits_.data();
    try {
      r.outcome->completed =
          exec.SelectBatchLogits(row_offset, p.chain.size(), logits,
                                 &r.outcome->error) &&
          session.FinishDecode(r, p, &r.outcome->error);
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
    }
  }
  const bool used_lookup =
      std::ranges::any_of(pending, [](const auto& p) { return p.lookup != 0; });
  if (used_lookup)
    policy.SkipCycle();
  if (!used_lookup && batch_drafts && items.size() == requests.size() &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  // The batch waited for the shared stream: earlier row copies have landed.
  for (const auto& r : requests)
    r.session->logits_pending_ = false;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

}  // namespace superroc::models::qwen38_flash_next
