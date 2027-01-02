#include "src/models/qwen38_flash_next/engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <thread>
#include <type_traits>

#include "dflash_bridge.hpp"
#include "src/core/canonical.hpp"
#include "src/core/env.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/spec_request_tag.hpp"
#include "src/models/qwen38_flash_next/batch_switches.hpp"
#include "src/models/qwen38_flash_next/continuation_hooks.hpp"
#include "src/models/qwen38_flash_next/copy_width.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/exact72.hpp"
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

// Opt-in DFlash2+MTP hybrid (SUPERROC_FN_DFLASH_MODEL).
//
// How to run: load Flash Next/Qwen4 with speculative MTP enabled exactly as
// today (for example --speculative mtp --mtp-model <sidecar>), then add the
// DFlash2 sidecar in the environment:
//   SUPERROC_FN_DFLASH_MODEL=/path/to/dflash2.gguf <usual serve/bench run>
// Unset (or empty) leaves ordinary runs byte-for-byte on the old MTP path.
// When set, Load fails loudly on an unreadable sidecar or executor taps; a run
// without MTP (--speculative off) leaves it unused and says so. Each
// speculative Session owns a DFlashBridge. By default only greedy DecodeStep
// cycles propose with DFlash. SUPERROC_FN_DFLASH_MULTI opts into eligible
// greedy batches with private state and shared weights. Both paths require a
// fresh short prefix. Long contexts, restores and any bridge/tap error fall
// back to MTP. After the first kDFlashTrialRounds DFlash rounds, under 2.5
// emitted tokens per round latches the session to MTP. Stderr proves the
// routing: FN_DFLASH_MODEL at load, FN_DFLASH route switches as they happen,
// FN_DFLASH_SESSION counts at session end/reset.
//
// SUPERROC_FN_DFLASH_TIMED=1 replaces that emitted-per-round trial with a
// timed one (timed_router.hpp): each eligible fresh request first runs real
// interleaved MTP and DFlash DecodeStep cycles (8 valid per side, timed with
// steady_clock over PrepareDecode, verify Forward and FinishDecode), then
// keeps the side with the lower aggregate time per accepted draft. MTP may
// win one-way for the request; DFlash turns keep MTP warm with KV-only
// catch-up. Unset leaves the policy above unchanged. FN_TIMED_SAMPLE logs
// each measured cycle and FN_TIMED the aggregates, choice and reason.
constexpr std::uint32_t kDFlashShortPrompt = 8192;
constexpr std::uint64_t kDFlashTrialRounds = 8;
/// FNV-1a offset basis; Session hashes its appended token prefix with it.
constexpr std::uint64_t kDFlashHashBasis = 14695981039346656037ULL;

std::uint64_t DFlashHashExtend(std::uint64_t hash,
                               std::span<const std::int32_t> ids) noexcept {
  for (const std::int32_t id : ids) {
    hash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(id)) +
            0x9E3779B97F4A7C15ULL;
    hash *= 1099511628211ULL;
  }
  return hash;
}

/// SUPERROC_FN_COPY_VERIFY_ADAPT keeps a request's copy-verify width at one of
/// two states: NARROW (this many rows, today's unset path) or WIDE
/// (SUPERROC_FN_COPY_VERIFY_ROWS). A request starts NARROW. Eight rows is
/// today's unset path (kMaxMtpDraftTokens + 1).
constexpr std::uint32_t kCopyVerifyAdaptStartRows = 8;
/// Rows SUPERROC_FN_COPY_VERIFY_ADAPT=cost may use when
/// SUPERROC_FN_COPY_VERIFY_ROWS says nothing.
constexpr std::uint32_t kCopyVerifyPricedRows = 128;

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

/// SUPERROC_GRAMMAR_ALONE: this many tokens that the grammar fixes are verified
/// without asking the draft head first, and fewer when the head would draft
/// fewer (GrammarAloneNeeds). Four: measured per committed token, a round of
/// four fixed tokens costs less than a round of seven drafts that all hold,
/// and a round of three costs more. 0: the head always goes first.
std::size_t GrammarAlone() {
  static const std::size_t value = [] {
    const char* env = core::GetEnv("SUPERROC_GRAMMAR_ALONE");
    return env != nullptr && env[0] >= '0' && env[0] <= '7' && env[1] == '\0'
               ? static_cast<std::size_t>(env[0] - '0')
               : std::size_t{4};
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

/// SUPERROC_SPEC_TRACE: "1" prints one SPECROUND line per decode cycle after
/// its FN_STAGE line (needs SUPERROC_FN_PHASES=1): the confidences of the
/// drafts this cycle computed, in order, and whether the gate cut the chain.
/// "2" also drafts every cycle to the full --draft-tokens depth (run it with
/// LFN_MTP_P_MIN=0 and SUPERROC_MTP_POLICY unset so no gate stops the chain).
/// Measurement only: "2" changes how many rows a cycle verifies.
unsigned SpecTraceMode() {
  static const unsigned mode = [] {
    const char* env = std::getenv("SUPERROC_SPEC_TRACE");
    const unsigned m = env && env[0] == '1' && env[1] == '\0'   ? 1U
                       : env && env[0] == '2' && env[1] == '\0' ? 2U
                                                                : 0U;
    if (m)
      std::fprintf(stderr, "SUPERROC_SPEC_TRACE %u\n", m);
    return m;
  }();
  return mode;
}

/// SUPERROC_SPEC_CTRL=1 turns the controller on for MTP rounds of a request
/// that decodes alone, greedy or drawn without a seed.
/// SUPERROC_SPEC_PRIOR="v1,per_row,c0,per_draft" seeds its cost model (verify
/// ms of one row, ms per further row, catch-up ms with the first draft, ms per
/// further draft); unset = the 7-expert seat numbers of 2026-12-17.
bool SpecCtrlOn() {
  static const bool on = MtpFlagEnabled(std::getenv("SUPERROC_SPEC_CTRL"));
  return on;
}

/// SUPERROC_SPEC_PRIOR="v1,per_row,c0,per_draft" sets the controller's cost
/// prior (verify ms of one row, ms per further row, catch-up ms with the first
/// draft, ms per further draft). Unset, the prior comes from the routed expert
/// count (gfx1151, 2026-12-17): 7 -> 22.6,3.0,1.3,1.46; 10 -> 24.4,4.2,2.4,1.2;
/// 6 -> 23.4,2.6,2.2,2.0 (measured with the full Q8 draft head); 8 ->
/// 18.4,2.15,1.6,1.33 on the 2048-wide model (2026-12-22), 23.2,3.4,1.7,1.4
/// on the 2560-wide one (between its seven and ten, 2026-12-26). Draft costs
/// are learned per run, so another head moves them within [0.5, 2] x prior.
/// Another count without SUPERROC_SPEC_PRIOR leaves the controller off, so
/// the model keeps today's draft policy. Returns false in that case.
bool SpecCtrlConfig(std::uint32_t experts, std::uint32_t hidden,
                    ::superroc::speculative::SpecConfig* out) {
  ::superroc::speculative::SpecCostPrior prior{0.F, 0.F, 0.F, 0.F, 0.F};
  bool known = false;
  if (const char* env = std::getenv("SUPERROC_SPEC_PRIOR")) {
    float v[4];
    if (std::sscanf(env, "%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3]) == 4 &&
        v[0] > 0.F && v[1] >= 0.F && v[2] >= 0.F && v[3] >= 0.F) {
      prior = {v[0], v[1], v[2], v[3], 0.F};
      known = true;
    }
  }
  if (!known && experts == 7) {
    prior = {22.6F, 3.0F, 1.3F, 1.46F, 0.F};
    known = true;
  }
  if (!known && experts == 10) {
    prior = {24.4F, 4.2F, 2.4F, 1.2F, 0.F};
    known = true;
  }
  if (!known && experts == 6) {
    prior = {23.4F, 2.6F, 2.2F, 2.0F, 0.F};
    known = true;
  }
  if (!known && experts == 8 && hidden != 2048) {
    prior = {23.2F, 3.4F, 1.7F, 1.4F, 0.F};
    known = true;
  }
  if (!known && experts == 8) {
    prior = {18.4F, 2.15F, 1.6F, 1.33F, 0.F};
    known = true;
  }
  if (!known) {
    std::fprintf(stderr,
                 "SUPERROC_SPEC_CTRL off: no cost prior for %u routed experts "
                 "(set SUPERROC_SPEC_PRIOR)\n",
                 experts);
    return false;
  }
  std::fprintf(stderr,
               "SUPERROC_SPEC_CTRL 1 (experts=%u prior v1=%.2f row=%.2f "
               "c0=%.2f draft=%.2f lam_seed=0.080)\n",
               experts, prior.v1, prior.per_row, prior.c0, prior.per_draft);
  *out = {kMaxMtpDraftTokens, prior, 0.080, false,
          ::superroc::speculative::SpecAcceptPrior(
              std::getenv("SUPERROC_SPEC_ACCEPT"),
              ::superroc::speculative::kSpecMtpPrior)};
  return true;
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
  if (shown >= 100000) {
    return;
  }
  ++shown;
  const std::size_t k = std::min<std::size_t>(10, candidates.size);
  std::fprintf(stderr, "LFN_DRAFT step=%d token=%d p10=%.6f %s", shown, token,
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
  // SUPERROC_FN_DFLASH_MODEL opts into the DFlash2+MTP hybrid. It layers on
  // normal speculative MTP.
  if (const char* dflash =
          ::superroc::core::GetEnv("SUPERROC_FN_DFLASH_MODEL")) {
    m->dflash_model_path_ = dflash;
  }
  // The block drafter follows one conversation unless told otherwise. A model
  // for several sessions drafts each of them with MTP, and the settings that
  // only steer the block drafter do not apply. The same goes for a run
  // without a draft head: --speculative off must work with a recipe that
  // names the block drafter for its other runs.
  const bool no_drafts = options.mtp_model_path.empty();
  const bool block_unused =
      !m->dflash_model_path_.empty() &&
      (no_drafts ||
       (options.decode_concurrency != 1 &&
        !MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_MULTI"))));
  if (block_unused) {
    m->dflash_model_path_.clear();
    if (no_drafts) {
      std::fprintf(stderr,
                   "FN_DFLASH unused: this run has no MTP draft head, so it "
                   "does not draft\n");
    } else {
      std::fprintf(stderr,
                   "FN_DFLASH unused: %u sessions draft with MTP (one session "
                   "uses both drafters)\n",
                   unsigned(options.decode_concurrency));
    }
  }
  if (!m->dflash_model_path_.empty()) {
    const char* depth = core::GetEnv("SUPERROC_FN_DFLASH_DEPTH");
    if (depth && (depth[0] < '1' || depth[0] > '7' || depth[1] != '\0')) {
      AssignError(error_msg, "DFlash depth must be in [1,7]");
      return nullptr;
    }
  }
  if (!m->dflash_model_path_.empty() && options.decode_concurrency != 1) {
    if (MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_TIMED"))) {
      AssignError(error_msg, "Concurrent DFlash requires timed routing off");
      return nullptr;
    }
    m->dflash_protect_ =
        MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_PROTECT"));
    m->dflash_peers_ = 8;
    if (const auto* value = core::GetEnv("SUPERROC_FN_DFLASH_PEERS")) {
      if (*value < '1' || *value > '8' || value[1]) {
        AssignError(error_msg, "DFlash active peer limit must be 1..8");
        return nullptr;
      }
      m->dflash_peers_ = *value - '0';
    }
    m->dflash_inject_ =
        MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_INJECT"));
    m->dflash_coalesce_ =
        MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_COALESCE"));
    std::fprintf(stderr, "FN_DFLASH_MULTI sessions=%u peers=%u coalesce=%d\n",
                 unsigned(options.decode_concurrency), m->dflash_peers_,
                 int(m->dflash_coalesce_));
  }
  const auto parse_price = [](const char* key, unsigned ceiling,
                              unsigned& value) {
    const char* p = core::GetEnv(key);
    if (!p || !*p)
      return true;
    const auto* end = p + std::string_view(p).size();
    auto parsed = std::from_chars(p, end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end && value <= ceiling;
  };
  if (!block_unused &&
      (!parse_price("SUPERROC_FN_PREFIX_PRICE", 500, m->prefix_price_) ||
       !parse_price("SUPERROC_FN_MTP_REFERENCE", 10000, m->mtp_reference_) ||
       ((m->prefix_price_ || m->mtp_reference_) &&
        m->dflash_model_path_.empty()) ||
       (m->mtp_reference_ &&
        MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_TIMED"))))) {
    AssignError(error_msg,
                "Invalid prefix price or MTP reference for this route");
    return nullptr;
  }
  if (m->prefix_price_ || m->mtp_reference_)
    std::fprintf(stderr, "FN_PRICING prefix=%u mtp_reference=%u\n",
                 m->prefix_price_, m->mtp_reference_);
  // Timed routing only chooses between the two hybrid drafters, so opting
  // in without the hybrid is a setup error, like the checks above.
  if (!block_unused &&
      MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_TIMED"))) {
    if (m->dflash_model_path_.empty()) {
      AssignError(error_msg,
                  "SUPERROC_FN_DFLASH_TIMED requires SUPERROC_FN_DFLASH_MODEL "
                  "with speculative MTP; unset it for an ordinary run");
      return nullptr;
    }
    m->dflash_timed_ = true;
    std::fprintf(stderr,
                 "FN_TIMED enabled=1 trials=%u metric=ns_per_accepted\n",
                 TimedRouter{}.config().trial_cycles);
  }
  auto reader = core::GgufReader::OpenFile(model_path, error_msg);
  if (!reader) {
    return nullptr;
  }
  // Weights in types the kernels do not take are converted once, in memory,
  // before the bind: the plan is empty (and this is a no-op without a line)
  // for every file that binds as it is.
  if (auto plan = PlanConversions(*reader); !plan.empty()) {
    reader =
        core::GgufReader::ConvertTensors(std::move(reader), plan, error_msg);
    if (!reader) {
      return nullptr;
    }
  }
  m->reader_ = std::move(reader);
  auto weights = ModelWeights::Bind(*m->reader_, error_msg);
  if (!weights) {
    return nullptr;
  }
  // The conversion line prints only after the bind succeeds: a file whose
  // bind then fails shows only the bind's error, never this line before it.
  m->reader_->LogConversionLine();
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  if (!block_unused &&
      MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_SWITCH"))) {
    if (m->dflash_model_path_.empty() || m->dflash_timed_ ||
        m->mtp_reference_) {
      AssignError(error_msg,
                  "SUPERROC_FN_DFLASH_SWITCH needs both drafters and no timed "
                  "or MTP-reference route");
      return nullptr;
    }
    m->dflash_switch_ = true;
    std::fprintf(stderr, "FN_DFLASH_SWITCH 1 (drafter chosen per round)\n");
  }
  const Config& c = m->weights_->config;
  if (!block_unused &&
      (!parse_price("SUPERROC_Q4_DFA70", 3, m->q4_dfa70_) ||
       (m->q4_dfa70_ && (c.hidden_size != 2048 || c.vocab_size != 248320 ||
                         m->dflash_model_path_.empty() || m->dflash_timed_ ||
                         m->prefix_price_ || m->mtp_reference_ ||
                         core::GetEnv("SUPERROC_FN_DFLASH_DEPTH"))))) {
    AssignError(error_msg,
                "Q4_DFA70 requires Qwen4 DFlash2+MTP without timed, "
                "depth, prefix-price or MTP-reference overrides");
    return nullptr;
  }
  if (!block_unused && (!parse_price("SUPERROC_Q4_PRICE75", 7, m->price75_) ||
                        (m->price75_ && m->q4_dfa70_ != 2))) {
    AssignError(error_msg, "Q4_PRICE75 requires Q4_DFA70 mode 2");
    return nullptr;
  }
  if (!block_unused && (!parse_price("SUPERROC_Q4_SPEED99", 3, m->speed99_) ||
                        (m->speed99_ && m->price75_ != 6))) {
    AssignError(error_msg, "Q4_SPEED99 requires Q4_PRICE75=6 and Q4_DFA70=2");
    return nullptr;
  }
  if (!block_unused && (!parse_price("SUPERROC_Q4_BIAS84", 4, m->bias84_) ||
                        (m->bias84_ && !m->price75_))) {
    AssignError(error_msg, "Q4_BIAS84 requires Q4_PRICE75");
    return nullptr;
  }
  if (m->price75_) {
    std::fprintf(stderr, "Q4_PRICE75 mode=%u\n", m->price75_);
  } else if (m->q4_dfa70_)
    std::fprintf(stderr, "Q4_DFA70 mode=%u price=%u early=%u\n", m->q4_dfa70_,
                 m->q4_dfa70_ == 3 ? 0U : 95U, m->q4_dfa70_ > 1 ? 1U : 0U);
  if (options.max_context == 0 || options.max_context > c.context_length) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.context_length) + " tokens");
    return nullptr;
  }
  try {
    if (options.vision_model_path != "off") {
      m->vision_ = qwen::vision::Encoder::Open(
          model_path, options.vision_model_path, c.hidden_size);
    }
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
    auto mtp_reader = core::GgufReader::OpenFile(
        options.mtp_model_path, error_msg,
        core::GgufReader::SidecarRole(options.mtp_model_path, model_path));
    if (!mtp_reader) {
      return nullptr;
    }
    if (auto plan = PlanMtpConversions(*mtp_reader, c); !plan.empty()) {
      mtp_reader = core::GgufReader::ConvertTensors(std::move(mtp_reader), plan,
                                                    error_msg);
      if (!mtp_reader) {
        return nullptr;
      }
    }
    m->mtp_reader_ = std::move(mtp_reader);
    auto mtp = MtpWeights::Bind(*m->mtp_reader_, c, error_msg);
    if (!mtp) {
      return nullptr;
    }
    m->mtp_reader_->LogConversionLine();
    m->mtp_weights_ = std::make_unique<MtpWeights>(std::move(*mtp));
  }
  // SUPERROC_LOAD_CACHE: 1 leaves the model file in the page cache, so that the
  // next start reads it from memory, 0 does not. Unset decides by the memory:
  // the file twice (the tensors on the device, and the pages), 16 GiB for
  // their second forms, a drafter, one session and the scratch, and 12 GiB to
  // spare must fit, inside a container's limit too, so that the load itself
  // does not wait for the kernel to take pages back. While the model runs, the
  // pages give way (GuestFilePages).
  std::uint64_t file_bytes = 0;
  for (const auto& region : m->reader_->GetMappedRegions())
    file_bytes += region.size;
  const char* keep = core::GetEnv("SUPERROC_LOAD_CACHE");
  const std::uint64_t room = core::HostAvailableBytes();
  m->keep_file_cached_ =
      keep != nullptr && (keep[0] == '0' || keep[0] == '1')
          ? keep[0] == '1'
          : room >= 2 * file_bytes + (std::uint64_t{28} << 30);
  std::fprintf(stderr,
               "SUPERROC_LOAD_CACHE %d (model file %.1f GiB, MemAvailable %.1f "
               "GiB)\n",
               m->keep_file_cached_ ? 1 : 0, file_bytes / 1073741824.0,
               room / 1073741824.0);
  // The projector's fingerprint takes most of a second; the server asks for it
  // once the model is there. A failure shows then.
  std::jthread fingerprint;
  if (m->vision_) {
    fingerprint = std::jthread([vision = m->vision_] {
      try {
        (void)vision->identity();
      } catch (const std::exception&) {
      }
    });
  }
  m->device_ = rocm::DeviceModel::Upload(
      *m->weights_, *m->reader_, m->mtp_weights_.get(), m->mtp_reader_.get(),
      error_msg, m->keep_file_cached_);
  if (!m->device_) {
    return nullptr;
  }
  // The upload staged every byte the device needs (WeightUpload::Finish
  // joined the staging before Upload returned), and no host reader touches
  // converted tensor bytes past this point: the tokenizer reads metadata,
  // the n-gram table is pread from its own file offset, the executor runs
  // on device pointers, and the CPU reference model is not instantiated by
  // this family's load path. Drop the converted shmem pages, so the process
  // keeps the mappings but not the memory. No-op for files that converted
  // nothing.
  m->reader_->ReleaseConvertedPages();
  if (m->mtp_reader_ != nullptr) {
    m->mtp_reader_->ReleaseConvertedPages();
  }
  if (m->keep_file_cached_) {
    std::vector<core::GuestFilePages::File> files;
    for (const auto& region : m->reader_->GetMappedRegions())
      // The converted region is one of them: its pages are gone (see the
      // release above), and keeping them cached would fault zeros back.
      if (!m->reader_->IsConvertedRegion(region))
        files.push_back({region.file_descriptor, region.size});
    m->file_pages_ = std::make_unique<core::GuestFilePages>(std::move(files));
  }
  // A smaller draft-only head can reduce the cost of short verification
  // rounds. The adaptive table still includes specials and recent tokens.
  // The target projects the full vocabulary on every verification.
  const auto prefix = MtpPrefixRows(
      c.hidden_size, c.vocab_size, std::getenv("SUPERROC_FN_DRAFT_ROWS"),
      std::getenv("SUPERROC_FLASH_NEXT_DRAFT_ROWS"));
  if (m->mtp_weights_ && m->device_->output().rows > kMtpDraftVocab) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = prefix; id < m->device_->output().rows; ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < kMtpDraftExtraRows) {
      m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
      if (!m->device_->SetDraftVocab(prefix, std::move(specials), error_msg))
        return nullptr;
      if (prefix != kMtpDraftVocab)
        std::fprintf(stderr, "%s %u\n",
                     c.hidden_size == 2560 ? "SUPERROC_FLASH_NEXT_DRAFT_ROWS"
                                           : "SUPERROC_FN_DRAFT_ROWS",
                     prefix);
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
    } else if (std::strcmp(copy_adapt, "cost") == 0) {
      m->copy_cost_ = true;
      std::fprintf(
          stderr, "FN_COPY_VERIFY_ADAPT cost (max %u rows)\n",
          copy_verify_rows != 0 ? copy_verify_rows : kCopyVerifyAdaptStartRows);
    } else {
      std::fprintf(
          stderr,
          "FN_COPY_VERIFY_ADAPT invalid "
          "SUPERROC_FN_COPY_VERIFY_ADAPT='%s' (want 1 or cost); leaving "
          "the fixed width\n",
          copy_adapt);
    }
  }
  // The price rule finds the width by itself: give it the room.
  const char* wide = ::superroc::core::GetEnv("SUPERROC_FN_COPY_WIDE");
  if (m->copy_cost_ && copy_verify == nullptr &&
      (wide == nullptr || wide[0] != '0'))
    copy_verify_rows = kCopyVerifyPricedRows;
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
  // Without a drafter the only drafts are the text a schema or a tool grammar
  // fixes, and they need no wider rows than neural drafts.
  const std::uint32_t verify_rows = m->mtp_weights_ ? verify_drafts + 1
                                    : sampling::GrammarDraftEnabled()
                                        ? kMaxMtpDraftTokens + 1
                                        : 1;
  exec.max_logit_rows = std::min(exec.max_batch, verify_rows);
  exec.max_speculative = exec.max_logit_rows;
  exec.max_context = options.max_context;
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
  if (!m->dflash_model_path_.empty()) {
    // Probe the sidecar once, before any Forward: a bad path, a target
    // mismatch or refused taps fail the load. Sessions open their own
    // bridges later and must report these same layers.
    if (!m->device_->has_mtp()) {
      AssignError(error_msg,
                  "SUPERROC_FN_DFLASH_MODEL requires speculative MTP, but "
                  "the loaded model has no MTP head");
      return nullptr;
    }
    std::string bridge_error;
    const auto probe =
        DFlashBridge::Open(m->dflash_model_path_.c_str(), m->reader_,
                           options.max_context, &bridge_error);
    if (!probe) {
      AssignError(error_msg,
                  "SUPERROC_FN_DFLASH_MODEL: " +
                      (bridge_error.empty()
                           ? std::string("DFlash bridge failed to open")
                           : bridge_error));
      return nullptr;
    }
    if (options.decode_concurrency > 1)
      m->dflash_weights_ = probe->SharedWeights();
    const auto layers = probe->Layers();
    m->dflash_layers_.assign(layers.begin(), layers.end());
    if (m->dflash_layers_.empty()) {
      AssignError(error_msg,
                  "SUPERROC_FN_DFLASH_MODEL: DFlash bridge reports no tap "
                  "layers");
      return nullptr;
    }
    if (!m->executor_->SetDFlashLayers(m->dflash_layers_, &bridge_error)) {
      AssignError(error_msg,
                  "SUPERROC_FN_DFLASH_MODEL: " +
                      (bridge_error.empty()
                           ? std::string("executor refused DFlash taps")
                           : bridge_error));
      return nullptr;
    }
    std::fprintf(stderr,
                 "FN_DFLASH_MODEL %s layers=", m->dflash_model_path_.c_str());
    for (std::size_t i = 0; i < m->dflash_layers_.size(); ++i) {
      std::fprintf(stderr, "%s%u", i == 0 ? "" : ",", m->dflash_layers_[i]);
    }
    std::fprintf(stderr, " (short prompts under %u, MTP otherwise)\n",
                 kDFlashShortPrompt);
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
    const std::uint64_t avail = core::HostAvailableBytes();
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
  if (!on || ngram_->MakeResident(error_msg, keep_file_cached_)) {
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
  if (mode == core::SessionMode::kSpeculative) {
    // The rows that the longest draft of the loaded drafters can take back: no
    // request has to ask for them when the memory is full. Longer copies from
    // the prompt ask for theirs. A round ends at the rows there are.
    executor_->ReserveRollback(*native, LongestDraft());
  }
  auto session = std::unique_ptr<Session>(
      new Session(shared_from_this(), std::move(native)));
  if (!session->InitDFlash(error_msg)) {
    return nullptr;
  }
  return session;
}

std::uint32_t Model::LongestDraft() const noexcept {
  // The block drafter fills a round whatever --draft-tokens says.
  const auto drafts =
      HasDFlash() ? std::max(options_.max_draft_tokens, kMaxMtpDraftTokens)
                  : options_.max_draft_tokens;
  return std::min(drafts, executor_->max_speculative() - 1);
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

bool Model::HasDFlash() const noexcept {
  return !dflash_model_path_.empty();
}

std::optional<std::uint64_t> Model::SplitHeadPasses() const noexcept {
  return executor_->SplitHeadPasses();
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 &&
         (static_cast<std::uint32_t>(token) < device_->draft_output().rows ||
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
  return device_->resident_bytes() + executor_->SplitHeadBytes() +
         (vision_ ? vision_->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  const std::size_t vision =
      vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative ||
                                         sampling::GrammarDraftEnabled()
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

bool Session::InitDFlash(std::string* error_msg) {
  if (!model_->HasDFlash()) {
    return true;
  }
  if (!MtpEnabled()) {
    // Qualification/plain sessions never speculate; they keep the old path
    // even when the model opted into the hybrid.
    std::fprintf(stderr,
                 "FN_DFLASH session without MTP: DFlash off, plain decode\n");
    return true;
  }
  std::string bridge_error;
  auto bridge =
      model_->dflash_weights_
          ? DFlashBridge::OpenShared(model_->dflash_weights_, ContextSize(),
                                     &bridge_error)
          : DFlashBridge::Open(model_->dflash_model_path_.c_str(),
                               model_->reader_, ContextSize(), &bridge_error);
  if (!bridge) {
    AssignError(
        error_msg,
        "SUPERROC_FN_DFLASH_MODEL: " +
            (bridge_error.empty() ? std::string("DFlash bridge failed to open")
                                  : bridge_error));
    return false;
  }
  const auto layers = bridge->Layers();
  if (layers.size() != model_->dflash_layers_.size() ||
      !std::ranges::equal(layers, model_->dflash_layers_)) {
    AssignError(error_msg,
                "SUPERROC_FN_DFLASH_MODEL: session bridge tap layers "
                "differ from the executor taps");
    return false;
  }
  if (core::GetEnv("SUPERROC_DFLASH_DRAFT_VOCAB")) {
    std::vector<std::uint32_t> specials;
    for (const auto& entry : model_->tokenizer_->SpecialTokens())
      specials.push_back(static_cast<std::uint32_t>(entry.second));
    bridge->ConfigureDraftVocab(specials);
  }
  dflash_ = std::move(bridge);
  DFlashResetState();
  std::fprintf(stderr, "FN_DFLASH session ready context=%u\n", ContextSize());
  if (TimedEnabled()) {
    std::fprintf(stderr, "FN_TIMED session ready trials=%u\n",
                 timed_router_.config().trial_cycles);
  }
  return true;
}

bool Session::TimedEnabled() const noexcept {
  return model_->dflash_timed_ && dflash_ != nullptr;
}

void Session::TimedResetState() noexcept {
  draft_window_ = {};
  q4_price_ = {};
  q4_price_.speed99.mode = model_->speed99_;
  timed_router_.Reset();
  timed_final_logged_ = false;
  timed_append_ns_ = 0;
}

void Session::TimedLogFinal(const char* when) {
  if (!TimedEnabled() || timed_final_logged_ || !timed_router_.AnySamples()) {
    return;
  }
  timed_final_logged_ = true;
  const auto& mtp = timed_router_.Aggregate(TimedRoute::kMtp);
  const auto& dfl = timed_router_.Aggregate(TimedRoute::kDFlash);
  const auto choice = timed_router_.Choice();
  const char* reason = timed_router_.Decided() ? timed_router_.DecisionReason()
                       : timed_router_.Aborted() ? timed_router_.AbortReason()
                                                 : "request_end";
  std::fprintf(
      stderr,
      "FN_TIMED when=%s choice=%s reason=%s band=%.4f mtp_cycles=%u "
      "mtp_invalid=%u mtp_ns=%lld mtp_committed=%llu mtp_accepted=%llu "
      "mtp_ns_per_tok=%.1f dflash_cycles=%u dflash_invalid=%u "
      "dflash_ns=%lld dflash_committed=%llu dflash_accepted=%llu "
      "dflash_ns_per_tok=%.1f mtp_ns_per_accepted=%.1f "
      "dflash_ns_per_accepted=%.1f\n",
      when, choice ? TimedRouteName(*choice) : "none", reason,
      timed_router_.Band(), mtp.cycles, mtp.invalid,
      static_cast<long long>(mtp.total_ns),
      static_cast<unsigned long long>(mtp.committed),
      static_cast<unsigned long long>(mtp.accepted),
      mtp.NsPerToken().value_or(-1.0), dfl.cycles, dfl.invalid,
      static_cast<long long>(dfl.total_ns),
      static_cast<unsigned long long>(dfl.committed),
      static_cast<unsigned long long>(dfl.accepted),
      dfl.NsPerToken().value_or(-1.0), mtp.NsPerAccepted().value_or(-1.0),
      dfl.NsPerAccepted().value_or(-1.0));
}

void Session::SetPreferMtp(bool worker, std::size_t budget) {
  // MTP-only serving normally ignores the lease hint. Remember it for
  // the deep eight-way trial, clearing the previous lease on reuse.
  static const bool deep = MtpFlagEnabled(core::GetEnv("SUPERROC_MTP_DEEP129"));
  if (deep && !dflash_ && !model_->dflash_protect_)
    prefer_mtp_ = worker || (budget && budget < 64);
  if (!dflash_ || !model_->dflash_protect_)
    return;
  // Avoid tap collection and neural verification for small output budgets.
  // Never reactivate midway through an unobserved prefix.
  const bool previous = prefer_mtp_;
  prefer_mtp_ = worker || (budget && budget < 64);
  if (prefer_mtp_)
    DFlashDesync(worker ? "worker" : "short-budget");
  else if (previous && tokens_.empty())
    DFlashResetState();
}

void Session::DFlashResetState() {
  tool_route_.Reset();
  // A context reset/restore ends any timed trial with the request it was in.
  TimedLogFinal("reset");
  TimedResetState();
  if (dflash_) {
    dflash_->Reset();
  }
  dflash_pos_ = 0;
  dflash_sync_ = dflash_ != nullptr && !prefer_mtp_;
  if (dflash_ && !model_->dflash_weights_)
    model_->executor_->CaptureDFlash(dflash_sync_);
  dflash_hash_ = kDFlashHashBasis;
  dflash_prompt_ = std::numeric_limits<std::uint32_t>::max();
  dflash_trial_done_ = false;
  dflash_slow_ = false;
  dflash_rounds_ = 0;
  dflash_emitted_ = 0;
  dflash_mtp_rounds_ = 0;
  draft_switch_.Reset();
}

void Session::DFlashDesync(const char* reason) {
  if (!dflash_ || !dflash_sync_) {
    return;
  }
  dflash_sync_ = false;
  if (!model_->dflash_weights_)
    model_->executor_->CaptureDFlash(false);
  std::fprintf(stderr,
               "FN_DFLASH route=mtp reason=%s bridge_pos=%u tokens=%zu\n",
               reason, dflash_pos_, tokens_.size());
}

void Session::DFlashLogCounts(const char* when) const {
  if (!dflash_) {
    return;
  }
  std::fprintf(stderr,
               "FN_DFLASH_SESSION when=%s dflash_rounds=%llu "
               "dflash_emitted=%llu mtp_rounds=%llu sync=%d slow=%d\n",
               when, static_cast<unsigned long long>(dflash_rounds_),
               static_cast<unsigned long long>(dflash_emitted_),
               static_cast<unsigned long long>(dflash_mtp_rounds_),
               dflash_sync_ ? 1 : 0, dflash_slow_ ? 1 : 0);
  if (model_->dflash_switch_) {
    std::fprintf(stderr,
                 "FN_DFLASH_SWITCH trials=%u switches=%u block_ms=%.2f "
                 "chain_ms=%.2f (recent, per token)\n",
                 draft_switch_.Trials(), draft_switch_.Switches(),
                 draft_switch_.Cost(DraftArm::kBlock),
                 draft_switch_.Cost(DraftArm::kChain));
  }
}

bool Session::DFlashPrefixIntact(std::uint32_t upto) const {
  if (upto > tokens_.size()) {
    return false;
  }
  return DFlashHashExtend(kDFlashHashBasis,
                          std::span<const std::int32_t>(tokens_).first(upto)) ==
         dflash_hash_;
}

void Session::DFlashAppendCommitted(std::uint32_t position,
                                    std::span<const std::int32_t> ids,
                                    std::span<const float>* staged) {
  if (!dflash_ || !dflash_sync_ || dflash_slow_ || ids.empty()) {
    return;
  }
  if (position >= kDFlashShortPrompt) {
    // Long contexts route to MTP; stop paying for taps nobody will read.
    DFlashDesync("long");
    return;
  }
  if (dflash_pos_ != position) {
    DFlashDesync("position");
    return;
  }
  // Bounded by the short-prompt gate above, so rehashing stays cheap. It
  // catches contexts rewritten in place (continuation restore) that never
  // pass through Feed or FinishDecode.
  if (!DFlashPrefixIntact(position)) {
    DFlashDesync("prefix");
    return;
  }
  const auto rows = static_cast<std::uint32_t>(ids.size());
  std::string error;
  std::span<const float> dflash_features_;
  if (!model_->executor_->ReadDFlashRows(rows, &dflash_features_, &error)) {
    std::fprintf(stderr, "FN_DFLASH tap read failed: %s\n",
                 error.empty() ? "unknown error" : error.c_str());
    DFlashDesync("read");
    return;
  }
  if (staged != nullptr) {
    *staged = dflash_features_;
    return;
  }
  if (!dflash_->Append(dflash_features_, position, rows, &error)) {
    std::fprintf(stderr, "FN_DFLASH append failed: %s\n",
                 error.empty() ? "unknown error" : error.c_str());
    DFlashDesync("append");
    return;
  }
  dflash_hash_ = DFlashHashExtend(dflash_hash_, ids);
  dflash_pos_ = position + rows;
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
  if (speculative::CopiesNumberedFiles()) {
    const auto* const model = model_.get();
    lookup_.UseNumberedSource(std::make_unique<speculative::NumberedSource>(
        [model](std::span<const std::int32_t> tokens) {
          return model->Decode(tokens);
        },
        [model](std::string_view text) {
          // A control token spelled in a file is plain text there.
          const auto ids =
              model->tokenizer().Encode(text, {.parse_special_tokens = false});
          return std::vector<std::int32_t>(ids.begin(), ids.end());
        }));
  }
}

bool Session::SyncDraftVocab(std::string* error_msg, unsigned mode64) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  // Switching back to sampled, long, constrained or batched requests
  // must also restore the ordinary table and its original miss history.
  if (draft_vocab_mode64_ != mode64 || draft_vocab_stale_ ||
      draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_vocab_mode64_ = mode64;
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_,
      [&](std::int32_t token) {
        return Q4Mtp64Common(token, model_->InDraftSubset(token), mode64);
      },
      &draft_added_);
  return exec.AppendDraftRows(*session_, first + tabled, draft_added_,
                              error_msg);
}

Session::~Session() {
  TimedLogFinal("end");
  DFlashLogCounts("end");
  // The device may still be copying a frontier row into logits_. Nobody reads
  // a partial one any more.
  logits_partial_ = false;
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
  return SettleFrontier(
      logits_pending_, logits_partial_, logits_partial_size_ == tokens_.size(),
      [this] {
        return hipStreamSynchronize(model_->executor_->stream()) == hipSuccess;
      },
      [this] {
        std::string error;
        return model_->executor_->RecomputeSplitHead(
            *session_, logits_partial_row_, const_cast<float*>(logits_.data()),
            &error);
      });
}

bool Session::WaitLogitsForCopy(std::string* error_msg) const {
  if (logits_partial_ && logits_partial_size_ == tokens_.size() &&
      logits_partial_thread_ != std::this_thread::get_id()) {
    AssignError(error_msg,
                "the frontier row was not completed before another thread's "
                "copy of the session");
    return false;
  }
  if (!WaitLogits()) {
    AssignError(error_msg, "frontier logits download failed");
    return false;
  }
  return true;
}

void Session::KeepSplitRow(std::uint32_t row, std::size_t size) {
  model_->executor_->ReadSplitHead(row, &frontier_row_);
  logits_partial_ = true;
  logits_partial_thread_ = std::this_thread::get_id();
  logits_partial_row_ = row;
  logits_partial_size_ = size;
}

bool Session::SampleFrontier(sampling::SamplerState& sampler,
                             std::int32_t* token) {
  if (logits_partial_ && logits_partial_size_ == tokens_.size() &&
      frontier_row_.complete) {
    if (const auto drawn = sampler.Sample(frontier_row_.View())) {
      *token = static_cast<std::int32_t>(*drawn);
      return true;
    }
    model_->executor_->CountSplitHeadMiss();
  }
  if (!WaitLogits())
    return false;
  *token = static_cast<std::int32_t>(sampler.Sample(logits_));
  return true;
}

std::span<const float> Session::Logits() const noexcept {
  if (!valid_ || !WaitLogits())
    return {};
  return std::span<const float>(logits_);
}

std::uint32_t Session::CurrentCopyWidth() const noexcept {
  return (copy_verify_adapt_ || model_->copy_cost_) ? copy_verify_rows_
                                                    : copy_verify_max_;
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
  tool_route_.Reset();
  // Every fresh request re-measures both drafters; flush the old trial first.
  TimedLogFinal("boundary");
  TimedResetState();
  if (dflash_ && (dflash_rounds_ || dflash_mtp_rounds_)) {
    DFlashLogCounts("boundary");
    dflash_rounds_ = dflash_emitted_ = dflash_mtp_rounds_ = 0;
    dflash_trial_done_ = dflash_slow_ = false;
    draft_switch_.Reset();
    if (tokens_.empty())
      DFlashResetState();
    else if (tokens_.size() != dflash_pos_)
      DFlashDesync("boundary");
    else if (dflash_sync_ && !model_->dflash_weights_)
      model_->executor_->CaptureDFlash(true);
  }
  speed_policy_ = {};
  adaptive_policy_ = {};
  chain66_policy_ = {};
  local_price_ = {};
  // Report a previous request that ended without an in-step end signal (a
  // stop that landed on the plain one-token path, say) before starting over.
  EmitCopyTrace(/*force=*/false);
  copy_verify_rows_ = kCopyVerifyAdaptStartRows;
  copy_hits_ = copy_misses_ = 0;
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
  logits_partial_ = false;
  if (!WaitLogits())
    (void)hipDeviceSynchronize();
  logits_pending_ = false;
  session_->Reset(reuse_mtp);
  tokens_.clear();
  frontier_token_ = -1;
  ForgetDraftVocab();
  lookup_.Clear();
  if (dflash_ && (dflash_rounds_ != 0 || dflash_mtp_rounds_ != 0)) {
    DFlashLogCounts("reset");
  }
  DFlashResetState();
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
  if (!WaitLogitsForCopy(error_msg))
    return nullptr;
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
  // Snapshots carry no DFlash state. With per-round switching the bridge
  // starts again here and learns from the new rows only (the next message
  // and the reply); otherwise the context stays on MTP until a Reset refeeds
  // it from scratch.
  if (dflash_ && (dflash_rounds_ != 0 || dflash_mtp_rounds_ != 0)) {
    DFlashLogCounts("restore");
  }
  DFlashResetState();
  const auto restored = static_cast<std::uint32_t>(tokens_.size());
  if (dflash_ && dflash_sync_ && model_->dflash_switch_ &&
      restored < kDFlashShortPrompt) {
    dflash_->StartAt(restored);
    dflash_pos_ = restored;
    dflash_hash_ = DFlashHashExtend(kDFlashHashBasis,
                                    std::span<const std::int32_t>(tokens_));
    std::fprintf(stderr, "FN_DFLASH restart=restore bridge_pos=%u\n", restored);
  } else if (dflash_) {
    dflash_sync_ = false;
    if (!model_->dflash_weights_)
      model_->executor_->CaptureDFlash(false);
    std::fprintf(stderr,
                 "FN_DFLASH route=mtp reason=restore bridge_pos=0 "
                 "tokens=%zu\n",
                 tokens_.size());
  }
  if (model_->copy_cost_)
    BeginCopyRequest();
  lookup_.Restore(header.lookup);
  logits_partial_ = false;
  logits_.assign(logits.begin(), logits.end());
  hidden_base_ = info.position - info.hidden_rows;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  speed_policy_ = {};
  adaptive_policy_ = {};
  chain66_policy_ = {};
  local_price_ = {};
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
                           MtpCandidateLogits* candidates, bool draft_subset,
                           bool gate_only, bool kv_only, unsigned mode64,
                           bool best) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(*session_, replay, hidden_row,
                       {.token = propose && best ? &draft_token_ : nullptr,
                        .candidates = candidates,
                        .kv_only = kv_only,
                        .draft_subset = draft_subset,
                        .gate_only = gate_only,
                        .mode64 = mode64},
                       error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg, bool cache_only) {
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
  return items.empty() || exec.MtpForwardBatch(items, error_msg, cache_only);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::uint32_t boundary,
                   std::unique_ptr<SessionSnapshot>* checkpoint,
                   double* capture_ms, std::span<const std::int32_t> after,
                   const PrefillCapture& consume, std::uint32_t boundary2,
                   const PrefillCapturePair& capture_pair,
                   std::unique_ptr<SessionSnapshot>* checkpoint2,
                   std::span<const std::uint32_t> grid) {
  rocm::Executor& exec = *model_->executor_;
  // A feed landing at long length routes to MTP outright; skipping its tap
  // reads also bounds every append below to short-context row counts.
  // Large prefills favor MTP. Decide before launch so those rows never
  // pay for tap capture or drafter cache injection.
  if (dflash_ && MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_SHORT")) &&
      tokens_.size() + tokens.size() >= 1024 &&
      !(MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_TOOL_AUTO")) &&
        model_->config().hidden_size == 2048 &&
        model_->config().vocab_size == 248320 &&
        tokens_.size() + tokens.size() < 2048)) {
    DFlashDesync("prefill");
  }
  if (tokens_.size() + tokens.size() >= kDFlashShortPrompt) {
    DFlashDesync("long");
  }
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
    std::array<std::unique_ptr<rocm::PrefillCheckpoint>, rocm::kMaxGridViews>
        grid_storage;
    std::array<rocm::PrefillCheckpoint*, rocm::kMaxGridViews> grid_views{};
    std::uint32_t grid_count = 0;
    for (const auto row : grid) {
      if (row <= tokens_.size() || row >= tokens_.size() + n)
        continue;
      if (grid_count == grid_views.size()) {
        AssignError(error_msg, "too many grid checkpoints in one pass");
        return false;
      }
      auto& view = grid_storage[grid_count];
      view = exec.MakeGridCheckpoint(
          *session_, chunk, static_cast<std::uint32_t>(row - tokens_.size()),
          grid_count, error_msg);
      if (!view)
        return false;
      grid_views[grid_count++] = view.get();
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
    if (model_->dflash_weights_)
      exec.CaptureDFlash(dflash_sync_ && !dflash_slow_);
    logits_partial_ = false;
    const bool split_head = !prefill && evaluate_slack_ &&
                            exec.RequestSplitHead(*session_, *evaluate_slack_);
    if (!exec.Forward(*session_, chunk, 1,
                      split_head ? nullptr : logits_.data(), mode, error_msg,
                      capture.get(), capture2.get(), next,
                      hooked ? &logits_ready : nullptr,
                      std::span<rocm::PrefillCheckpoint* const>(grid_views)
                          .first(grid_count))) {
      return false;
    }
    // The pass waited for the stream, so an earlier row copy has landed; the
    // pass wrote the row now in logits_.
    logits_pending_ = false;
    // Sole prefill append point: this chunk's rows are committed target rows
    // and its taps still describe the Forward above. The next chunk starts
    // with an MTP catch-up, so read them now or not at all.
    DFlashAppendCommitted(static_cast<std::uint32_t>(tokens_.size()), chunk);
    const auto kept = capture && capture->tokens < n ? n - capture->tokens : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    const auto chunk_base = static_cast<std::uint32_t>(tokens_.size());
    tokens_.insert(tokens_.end(), chunk.begin(), chunk.end());
    if (split_head)
      KeepSplitRow(0, tokens_.size());
    // Ascending order: the grid views precede the pair's P and S.
    for (std::uint32_t i = 0; i < grid_count; ++i)
      capture_pair(*grid_views[i], chunk_base + grid_views[i]->tokens);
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
  // This tool path forwards outside Feed/FinishDecode, the only append
  // points; never let a bridge believe it saw these rows.
  DFlashDesync("prefill-logits");
  valid_ = false;
  if (!exec.Forward(*session_, tokens, n_logits, logits.data(),
                    rocm::Executor::ForwardMode::kPrefill, error_msg)) {
    return false;
  }
  const std::size_t n = tokens.size();
  hidden_base_ = static_cast<std::uint32_t>(
      tokens_.size() + n - std::min<std::size_t>(n, exec.max_speculative()));
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  logits_partial_ = false;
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

bool Session::SyncBatch(std::span<const PrefillRequest> requests,
                        std::string* error_msg) {
  if (error_msg)
    error_msg->clear();
  const bool tri =
      requests.size() == 3 && MtpFlagEnabled(core::GetEnv("SUPERROC_TRI129"));
  if (requests.size() != 2 && !tri)
    return false;
  std::array<rocm::Executor::PromptItem, 3> rows{};
  Model* model = nullptr;
  std::size_t total = 0;
  // Refuse before touching a sampler, draft history or cache slot. The
  // scheduler retains the same FIFO order if an ordinary prefill is needed.
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto* s = requests[i].session;
    const auto tokens = requests[i].prompt;
    if (!s || !s->valid_ || !s->tokens_.empty() || s->Position() ||
        s->logits_pending_ || s->logits_hook_ || s->session_->Cancelled() ||
        s->dflash_ || s->model_->dflash_weights_ || !s->MtpEnabled() ||
        (model && model != s->model_.get()) || tokens.size() < 32 ||
        tokens.size() > 63 || tokens.size() > s->ContextSize())
      return false;
    total += tokens.size();
    if (total >= (tri ? 128U : 96U))
      return false;
    model = s->model_.get();
    for (std::size_t j = 0; j < i; ++j)
      if (s == requests[j].session)
        return false;
    for (const auto id : tokens)
      if (id < 0 || static_cast<std::uint32_t>(id) >= model->VocabSize())
        return false;
    rows[i] = {s->session_.get(), tokens, s->logits_.data()};
    if (const auto* hook = requests[i].logits_ready; hook && *hook) {
      rows[i].logits_ready = [s, hook] {
        // Match the scalar hook. Only this session's logits are readable.
        struct Reset {
          bool& valid;
          ~Reset() { valid = false; }
        } reset{s->valid_};
        s->valid_ = true;
        (*hook)();
      };
    }
  }
  auto& exec = *model->executor_;
  const auto items = std::span(rows).first(requests.size());
  if (!exec.CanForwardPromptBatch(items))
    return false;
  // All allocations and ownership checks precede the first device write.
  for (const auto& r : requests) {
    auto& s = *r.session;
    if (s.continuation_hooks_)
      s.continuation_hooks_->BeforeExecution();
    s.tokens_.reserve(r.prompt.size());
  }
  for (const auto& r : requests) {
    auto& s = *r.session;
    s.lookup_.BeginRequest();
    s.BeginCopyRequest();
    s.frontier_token_ = -1;
    s.valid_ = false;
  }
  if (!exec.ForwardPromptBatch(items, error_msg)) {
    if (error_msg && error_msg->empty())
      AssignError(error_msg, "shared prompt execution failed");
    return false;
  }
  // Validate every surviving cursor before publishing any of the rows.
  for (const auto& r : requests) {
    auto& s = *r.session;
    if (s.session_->Cancelled())
      continue;
    if (s.Position() != r.prompt.size() ||
        exec.MtpPosition(*s.session_) + 1 != r.prompt.size()) {
      AssignError(error_msg, "shared prompt cursor mismatch");
      return false;
    }
  }
  for (const auto& r : requests) {
    auto& s = *r.session;
    if (s.session_->Cancelled())
      continue;
    const auto n = static_cast<std::uint32_t>(r.prompt.size());
    s.tokens_.assign(r.prompt.begin(), r.prompt.end());
    s.hidden_base_ = n - std::min<std::uint32_t>(n, exec.max_speculative());
    s.dflash_prompt_ = n;
    s.valid_ = true;
  }
  return true;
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

static_assert(Session::kMaxGridViews == rocm::kMaxGridViews &&
              Session::kGridViewRows == rocm::kGridViewRows &&
              Session::kMinGridPassRows == rocm::kMinGridPassRows);

bool Session::SyncThroughComponentsGrid(std::span<const std::int32_t> prompt,
                                        std::span<const std::uint32_t> grid,
                                        std::uint32_t boundary_first,
                                        std::uint32_t boundary,
                                        const PrefillCapturePair& capture,
                                        std::span<const std::int32_t> next,
                                        std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  bool valid = capture && !grid.empty() && grid.size() <= rocm::kMaxGridViews &&
               !prompt.empty() && (boundary_first == 0 || boundary != 0);
  std::size_t previous = tokens_.size();
  for (const auto row : grid) {
    valid = valid && row > previous && row < prompt.size();
    previous = row;
  }
  // The pair keeps the rules of SyncThroughComponentsPair.
  if (boundary_first != 0) {
    valid = valid && boundary_first > previous && boundary_first < boundary &&
            prompt.size() - boundary_first <= rocm::kPairTailRows;
    previous = boundary_first;
  }
  if (boundary != 0) {
    valid = valid && boundary > previous && boundary <= prompt.size() &&
            prompt.size() - boundary <= 8;
  }
  if (!valid) {
    AssignError(error_msg,
                "grid checkpoints must extend the frontier in ascending order "
                "inside the pass");
    return false;
  }
  return SyncImpl(prompt, error_msg, boundary, nullptr, nullptr, next, {},
                  boundary_first, capture, nullptr, grid);
}

bool Session::SyncImpl(std::span<const std::int32_t> prompt,
                       std::string* error_msg, std::uint32_t boundary,
                       std::unique_ptr<SessionSnapshot>* checkpoint,
                       double* capture_ms, std::span<const std::int32_t> next,
                       const PrefillCapture& capture, std::uint32_t boundary2,
                       const PrefillCapturePair& capture_pair,
                       std::unique_ptr<SessionSnapshot>* checkpoint2,
                       std::span<const std::uint32_t> grid) {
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
    dflash_prompt_ = static_cast<std::uint32_t>(prompt.size());
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok = Feed(prompt.subspan(common), error_msg, true, boundary,
                       checkpoint, capture_ms, next, capture, boundary2,
                       capture_pair, checkpoint2, grid);
  valid_ = ok;
  if (ok) {
    dflash_prompt_ = static_cast<std::uint32_t>(prompt.size());
  }
  if (ok && LfnPromptDump()) {
    std::fprintf(stderr, "LFN_PROMPT n=%zu", prompt.size());
    for (const std::int32_t id : prompt) {
      std::fprintf(stderr, " %d", id);
    }
    std::fprintf(stderr, "\n");
  }
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg,
                       std::optional<float> slack) {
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
  evaluate_slack_ = slack;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  evaluate_slack_.reset();
  valid_ = ok;
  return ok;
}

bool Session::EvaluateThroughGrammar(std::int32_t token, std::size_t max_tokens,
                                     sampling::SamplerState& sampler,
                                     DecodeResult* result,
                                     std::string* error_msg,
                                     std::optional<float> slack) {
  if (result == nullptr) {
    AssignError(error_msg, "decode needs an output");
    return false;
  }
  *result = {};
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room =
      tokens_.size() < ContextSize() ? ContextSize() - tokens_.size() - 1 : 0;
  const auto limit = std::min<std::size_t>(
      {max_tokens, room,
       std::min(exec.max_speculative(), kMaxMtpDraftTokens + 1) - 1});
  std::vector<sampling::TokenId> ahead;
  if (!MtpEnabled() && valid_ && limit != 0) {
    ahead = sampler.GrammarDraft({}, limit).tokens;
    ahead.resize(exec.RowsWithRollback(*session_, ahead.size() + 1) - 1);
  }
  if (ahead.empty())
    return Evaluate(token, error_msg, slack);
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (copy_trace_)
    copy_trace_stepped_ = true;
  std::vector<std::int32_t> chain{token};
  chain.insert(chain.end(), ahead.begin(), ahead.end());
  const std::size_t vocab = model_->VocabSize();
  verify_logits_.resize(std::max(verify_logits_.size(), chain.size() * vocab));
  valid_ = false;
  if (!exec.Forward(*session_, chain, static_cast<std::uint32_t>(chain.size()),
                    verify_logits_.data(), rocm::Executor::ForwardMode::kVerify,
                    error_msg))
    return false;
  // The frontier of the step before is behind; this pass has complete rows.
  logits_pending_ = false;
  logits_partial_ = false;
  std::uint32_t keep = 1;
  for (; keep < chain.size(); ++keep) {
    const auto row = std::span<const float>(verify_logits_)
                         .subspan((keep - 1) * vocab, vocab);
    const auto drawn = sampler.Sample(row);
    if (drawn != ahead[keep - 1]) {
      // The next selection takes this draw, and its report from the same row.
      sampler.DeferSample(drawn);
      break;
    }
    if (sampler.logprobs_enabled())
      result->logprobs.push_back(
          sampler.CaptureLogprobs(row, drawn, sampler.logprobs_top_n()));
    sampler.Accept(drawn);
    result->tokens.push_back(chain[keep]);
  }
  if (!exec.Rollback(*session_, keep, error_msg))
    return false;
  std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
              logits_.begin());
  hidden_base_ = static_cast<std::uint32_t>(tokens_.size());
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
  stats_.cycles += 1;
  stats_.drafted += ahead.size();
  stats_.accepted += keep - 1;
  stats_.grammar += ahead.size();
  stats_.grammar_accepted += keep - 1;
  valid_ = true;
  return true;
}

struct Session::PendingDecode {
  std::chrono::steady_clock::time_point speed_start{};
  std::size_t speed_attempts = 0;
  bool adaptive = false;
  bool rescued = false;
  unsigned local_price = 0;
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  /// Target-model logprobs for the anchor (chain[0]), captured at Sample
  /// time. Set only when the request armed logprobs.
  std::optional<sampling::CapturedTokenLogprobs> anchor_logprobs;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  /// A sampled request may take a long copy behind its neural draft.
  bool sampled_copies{false};
  bool gpu_greedy{false};
  /// The pass ends in the two-stage head: its rows hold the tokens near the
  /// top only (Executor::ReadSplitHead).
  bool split_head{false};
  bool gpu_verification{false};
  std::size_t width{0};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  bool exact72{false};
  unsigned chain66{0};
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  /// Committed index the copied tokens were taken from.
  std::size_t lookup_start{0};
  /// Trailing chain tokens the request's grammar fixed (after the drafts).
  std::uint32_t grammar{0};
  /// A greedy draft was cut because the grammar refuses it.
  bool refused{false};
  /// Whether this copy round continues the last accepted copy (a run).
  bool lookup_continues{false};
  /// Batched (deferred-head) round: the adaptive width keeps today's cap.
  bool deferred{false};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  /// This cycle's drafts came from DFlash2 (lookup stays 0). FinishDecode
  /// keeps them out of every MTP/lookup policy update.
  bool dflash{false};
  std::uint32_t dflash_drafts{0};
  std::uint32_t bridge_limit{0};
  std::span<const float>* staged_features{nullptr};
  /// Timed routing: the route this cycle must take (trial or decided), and
  /// whether DecodeStep should record it as a trial sample.
  bool timed_route_set{false};
  TimedRoute timed_route{TimedRoute::kDFlash};
  bool timed_sample{false};
  std::uint32_t policy_concurrency{0};
  /// SUPERROC_SPEC_TRACE: this cycle's draft confidences in order, and
  /// whether the gate cut the chain.
  std::array<float, 8> trace_p{};
  std::uint32_t trace_n{0};
  bool trace_cut{false};
  /// SUPERROC_SPEC_CTRL: this cycle is priced by the controller; the
  /// confidences of the drafts it verifies, their survival, the last one.
  bool ctl{false};
  std::array<float, 8> ctl_p{};
  std::uint32_t ctl_n{0};
  double ctl_survival{1.0};
  float ctl_last_p{0.F};

  /// Drafts of the MTP head in the chain, which its policies learn from.
  [[nodiscard]] std::uint32_t Neural() const {
    return static_cast<std::uint32_t>(chain.size()) - 1 - lookup - grammar;
  }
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
  // Price rounds the copy decides: the anchor and its copy, or what a sampled
  // request copies behind its neural draft. The default row cap also covers a
  // fresh match appended to a long neural chain.
  const bool price =
      model_->copy_cost_ && !pending.deferred &&
      (pending.sampled ? pending.sampled_copies : pending.chain.size() == 1);
  const auto cap =
      model_->copy_cost_ && !price
          ? std::min<std::size_t>(pending.lookup_cap, rocm::kVecBatch)
          : pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  const auto match =
      lookup_.Find(tokens_, pending.chain,
                   pending.sampled ? PromptLookup::kSampledMinMatch
                                   : PromptLookup::kMinMatch,
                   /*deep=*/price);
  if (match.length == 0) {
    return false;
  }
  static const bool periodic =
      MtpFlagEnabled(std::getenv("SUPERROC_FN_PERIODIC_COPY"));
  const auto period = periodic && price && pending.gpu_greedy
                          ? PromptLookup::RepeatPeriod(
                                match, lookup_.IndexedTokens(), tokens_.size(),
                                pending.chain.size(), !pending.sampled)
                          : 0U;
  const auto source = period ? cap : lookup_.Available(match.start, cap);
  std::size_t room = cap - pending.chain.size();
  // SUPERROC_FN_COPY_VERIFY_ADAPT limits only a continuing match's room
  // (room = min(room, width - 1)); a fresh match keeps today's short copy.
  const bool continues = lookup_.Continues(match.start);
  pending.lookup_continues = continues;
  // What the narrow pass still holds beside the drafts in front.
  const std::size_t narrow =
      rocm::kVecBatch -
      std::min<std::size_t>(rocm::kVecBatch, pending.chain.size());
  if (!continues) {
    room = std::min(room, PromptLookup::kFreshCopyTokens);
    if (price)
      room = std::min(room, narrow);
  } else if (price) {
    static const bool ramp =
        MtpFlagEnabled(core::GetEnv("SUPERROC_FN_COPY_RAMP"));
    // Only widen an unbroken, target-verified run. Keep the price model
    // on fresh, periodic, weak or interrupted matches. Preserve all caps.
    if (ramp && pending.gpu_greedy && !period && copy_run_accepted_ >= 7 &&
        match.length >= 10) {
      room = std::min<std::size_t>(room, 127);
    } else {
      room = CopyProposalLimit(std::min(room, source), match.length,
                               copy_run_accepted_, copy_hits_, copy_misses_);
    }
    if (room < rocm::kVecBatch)
      room = std::min(room, narrow);
  } else if (copy_verify_adapt_ && !pending.deferred) {
    room = std::min(room, static_cast<std::size_t>(copy_verify_rows_ - 1));
  }
  std::size_t available = std::min(room, source);
  if (available < minimum)
    return false;
  // With the memory full, the rows there are can be fewer than the draft
  // before this copy already has.
  const std::size_t rows = model_->executor_->RowsWithRollback(
      *session_, pending.chain.size() + available);
  if (rows <= pending.chain.size())
    return false;
  available = rows - pending.chain.size();
  if (available < minimum)
    return false;
  std::size_t count = 0;
  for (; count < available; ++count) {
    const auto index = match.start + (period ? count % period : count);
    const auto token = index == tokens_.size() ? pending.chain.front()
                                               : lookup_.Token(tokens_, index);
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
  if (period && count > lookup_.IndexedTokens() - match.start) {
    static const bool logged = [] {
      std::fprintf(stderr,
                   "SUPERROC_FN_PERIODIC_COPY 1 (greedy span extended)\n");
      return true;
    }();
    (void)logged;
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.width = pending.chain.size();
  return count != 0;
}

void Session::AppendGrammar(PendingDecode& pending,
                            const sampling::SamplerState& sampler,
                            std::size_t cap) {
  auto& chain = pending.chain;
  if (!sampler.KnowsAhead() || pending.lookup != 0 || pending.dflash || cap < 2)
    return;
  const std::vector<sampling::TokenId> drafted(chain.begin(), chain.end());
  const auto proposal = sampler.GrammarDraft(drafted, cap - 1);
  if (proposal.legal == 0)
    return;
  if (proposal.legal < chain.size()) {
    if (pending.sampled) {
      // Certain to be rejected, and only this rejection gives the residual
      // draw its distribution. Nothing after it can be accepted.
      chain.resize(proposal.legal + 1);
      pending.proposals.resize(proposal.legal);
      pending.width = chain.size();
      return;
    }
    chain.resize(proposal.legal);
    pending.refused = true;
  }
  cap = std::min(cap, model_->executor_->RowsWithRollback(
                          *session_, chain.size() + proposal.tokens.size()));
  for (const auto token : proposal.tokens) {
    if (chain.size() >= cap)
      break;
    chain.push_back(static_cast<std::int32_t>(token));
    ++pending.grammar;
  }
  pending.width = chain.size();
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
  std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  if (MtpEnabled()) {
    // Rows that the GPU memory had no room for shorten the rounds: a longer
    // check would fail the request.
    const auto longest = std::min<std::size_t>(cap, model_->LongestDraft() + 1);
    const auto rows = exec.RowsWithRollback(*session_, longest);
    if (rows < longest)
      cap = rows;
  }
  // Head eligibility is MtpDraftSubsetAllowed. A batch with a seeded request
  // is never jointly planned (DecodeBatchImpl), so that request decides the
  // same way alone and in any batch. Without a joint plan every request keeps
  // the established length controller and AR backoff.
  // A greedy request counts the requests decoding with it now (`occupancy`),
  // not the configured session count: a request decoding alone on a server
  // with several sessions drafts through the small head like on a
  // one-session server. Greedy text does not depend on the head.
  // Greedy requests with penalties draft through the small head too: the
  // target verifies every draft with the same penalties
  // (GreedyMtpPredictions), so only proposals change, never text.
  // LFN_MTP_SUBSET_PENALTIES=0 restores the full head for them.
  static const bool subset_penalties =
      MtpSmallHeadWithPenalties(std::getenv("LFN_MTP_SUBSET_PENALTIES"));
  const bool unmodified =
      !sampler.config().uses_random_sampling() &&
      (subset_penalties || !sampler.config().penalties_enabled()) &&
      !sampler.config().shapes_rows();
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
  std::size_t width =
      MtpEnabled() && cap > 1
          ? 1 + (batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
                              : draft_length_.Choose(
                                    static_cast<std::uint32_t>(cap - 1),
                                    static_cast<std::uint32_t>(tokens_.size()),
                                    pending->policy_concurrency))
          : cap;
  if (SpecTraceMode() == 2 && MtpEnabled() && cap > 1 && !batch_drafts)
    width =
        1 + std::min<std::size_t>(cap - 1, model_->options_.max_draft_tokens);
  if (width == 0) {
    result->stop = true;
    return true;
  }
  // A deferred residual draw belongs to the previous step's target
  // distribution, so the next step must not recompute it from these logits.
  const auto deferred = sampler.pending_sample();
  static const bool exact72_enabled =
      MtpFlagEnabled(std::getenv("SUPERROC_Q4_EXACT72"));
  pending->exact72 =
      exact72_enabled && occupancy == 1 && !defer_head && !batch_drafts &&
      !deferred && !sampler.logprobs_enabled() &&
      !sampler.config().shapes_rows() && sampler.config().temperature == 0.F &&
      !sampler.config().uses_random_sampling() &&
      model_->config().hidden_size == 2048 &&
      model_->config().vocab_size == 248320;
  bool from_device = false;
  std::int32_t anchor_token = 0;
  {
    // A greedy step leaves the device argmax of its frontier row; it is the
    // anchor while the session is unchanged and the sampler would take that
    // (penalized) argmax. Otherwise sample the downloaded row.
    static const bool tool_frontier =
        MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_TOOL_FRONTIER"));
    const bool checked_frontier =
        tool_frontier && !defer_head && !batch_drafts && !deferred &&
        occupancy == 1 && model_->config().hidden_size == 2048 &&
        model_->config().vocab_size == 248320 &&
        sampler.config().temperature == 0.F &&
        !sampler.config().uses_random_sampling();
    const std::int32_t device = std::exchange(frontier_token_, -1);
    if (device >= 0 && frontier_epoch_ == session_->MutationEpoch() &&
        frontier_size_ == tokens_.size() && !sampler.logprobs_enabled() &&
        (!sampler.config().constraint || checked_frontier) &&
        sampler.CanSelectArgmax(static_cast<sampling::TokenId>(device),
                                /*penalties_applied=*/true)) {
      if (sampler.config().constraint) {
        static const bool once = [] {
          std::fprintf(stderr, "Q4_TOOL_FRONTIER accepted\n");
          return true;
        }();
        (void)once;
      }
      anchor_token = device;
      from_device = true;
    } else {
      if (!SampleFrontier(sampler, &anchor_token)) {
        AssignError(error_msg, "frontier logits download failed");
        return false;
      }
    }
  }
  const auto anchor = anchor_token;
  if (sampler.logprobs_enabled()) {
    if (deferred && deferred->logprobs &&
        deferred->token == static_cast<sampling::TokenId>(anchor)) {
      pending->anchor_logprobs = deferred->logprobs;
    } else if (!WaitLogits()) {
      AssignError(error_msg, "frontier logits download failed");
      return false;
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
  if (pending->exact72) {
    // The original greedy decision has already been made. Only wait for
    // the normal asynchronous raw frontier copy to inspect its values.
    if (!WaitLogits()) {
      AssignError(error_msg, "Q4_EXACT72 frontier wait failed");
      return false;
    }
    exact72::Log(std::span<const float>(logits_), sampler, tokens_.size(),
                 static_cast<std::uint32_t>(anchor),
                 from_device ? "frontier" : "host");
  }
  // A round that drafts nothing itself still has the text the grammar expects.
  // Beside a head, only enough text that the grammar fixes makes a round of its
  // own: the head may know better than a guess.
  const bool drafts_grammar =
      sampler.KnowsAhead() && !defer_head &&
      MtpDraftsGrammar(sampler.config().uses_random_sampling(),
                       sampler.config().seed, model_->DecodeConcurrency());
  sampling::GrammarProposal expected;
  if (drafts_grammar && MtpEnabled() && cap > 1 &&
      (width < 2 || GrammarAlone() != 0)) {
    const std::array<sampling::TokenId, 1> first{
        static_cast<sampling::TokenId>(anchor)};
    expected = sampler.GrammarDraft(first, cap - 1);
  }
  const bool grammar_only =
      width < 2 ? !expected.tokens.empty()
                : expected.fixed >=
                      sampling::GrammarAloneNeeds(width - 1, GrammarAlone());
  if (!MtpEnabled() || (width < 2 && !grammar_only)) {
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
  // Only greedy rounds take blocks. A sampled reply goes on without the block
  // drafter: keeping it in step would cost every round and win nothing.
  if (sampled)
    DFlashDesync("sampled");
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification = gpu_greedy;
  const float pmin = LfnMtpPMin(model_->config().hidden_size);
  const bool gate = pmin >= 0.f && !defer_head;
  const bool dump = LfnMtpDump() && !defer_head;
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng = sampled && !grammar_only
                           ? sampling::NextRandom(sampler.mutable_rng_state())
                           : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  if (!defer_head) {
    exec.WarmVerifyRow(*session_, pending->chain);
  }
  pending->draft = draft_token_;
  pending->width = width;
  pending->base = base;
  // Timed routing borrows the DFlash eligibility gate below exactly (single
  // greedy, short, in-sync, no deferred/batch work). Ineligible cycles keep
  // today's route and are never sampled; eligible ones take the router's
  // route so both real alternatives get measured before any choice.
  if (TimedEnabled() && cap > kMaxMtpDraftTokens && dflash_sync_ &&
      !dflash_slow_ && !defer_head && occupancy == 1 && gpu_greedy &&
      !sampled && !deferred && !sampler.logprobs_enabled() &&
      !sampler.config().shapes_rows() && dflash_prompt_ < kDFlashShortPrompt &&
      base < kDFlashShortPrompt && dflash_pos_ == base) {
    if (const auto want = timed_router_.NextRoute()) {
      pending->timed_route_set = true;
      pending->timed_route = *want;
      pending->timed_sample = timed_router_.InTrial();
    }
  }
  pending->speculative = true;
  pending->sampled = sampled;
  // A pass shared with other requests has no room for long copies, and rounds
  // of another length take other random draws: the rule of the grammar's text.
  pending->sampled_copies =
      sampled && MtpDraftsGrammar(sampled, sampler.config().seed,
                                  model_->DecodeConcurrency());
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
    if (defer_head)
      return true;
    // The chain is fully proposed. As with the DFlash route, the next
    // round replays verified target rows, never the draft FFN output.
    static const bool lean =
        MtpFlagEnabled(core::GetEnv("SUPERROC_FN_COPY_KV_ONLY"));
    return DraftCatchUp(anchor, false, error_msg, nullptr, false, false,
                        lean && pending->gpu_greedy && model_->copy_cost_);
  }
  if (grammar_only) {
    // As with a pure copy, the drafter only follows the committed tokens.
    expected.tokens.resize(model_->executor_->RowsWithRollback(
                               *session_, expected.tokens.size() + 1) -
                           1);
    for (const auto token : expected.tokens)
      pending->chain.push_back(static_cast<std::int32_t>(token));
    pending->grammar = static_cast<std::uint32_t>(expected.tokens.size());
    pending->width = pending->chain.size();
    return DraftCatchUp(anchor, false, error_msg);
  }
  // DFlash2 route: individual or opted-in batched greedy cycles on a short,
  // freshly synced, in-sync context draft with the bridge instead of the MTP
  // head. Everything else (sampled, ineligible batch, long, restored, slow
  // trial) falls through to the ordinary MTP drafting below untouched. Lookup
  // Step/Extend already ran exactly as on an MTP cycle, but a DFlash cycle
  // appends no copies and never observes one, so fallback cycles copy as they
  // always did. DFlash only proposes. FinishDecode still applies the live
  // target constraint per token and uses masked target rows on forbidden
  // argmax.
  static const bool tool_bridge =
      MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_TOOL_BRIDGE"));
  static const bool tool_auto =
      MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_TOOL_AUTO"));
  static const bool tool_probe =
      MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_TOOL_PROBE"));
  const bool tool_request =
      sampler.config().constraint && model_->config().hidden_size == 2048 &&
      model_->config().vocab_size == 248320 && dflash_prompt_ < 2048;
  // At prefill time the sampler is not yet available. Restore the normal
  // short-context policy for non-tool prompts once the sampler is known.
  if (tool_auto && dflash_sync_ && !tool_request && dflash_prompt_ >= 1024 &&
      MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_SHORT"))) {
    DFlashDesync("not_tool");
  }
  // Until a complete tool header is committed, draft with MTP. Keep
  // the bridge in sync through that short prefix. Never reconstruct it
  // from a cache restore. Existing target-side grammar checks stay intact.
  if (tool_auto && tool_request && dflash_ && dflash_sync_ && !dflash_slow_ &&
      occupancy == 1 && gpu_greedy && !sampled && !defer_head &&
      !batch_drafts && !deferred && !sampler.logprobs_enabled() &&
      base == dflash_pos_ && base >= dflash_prompt_ &&
      tool_route_.choice() == ToolRoute::Choice::Pending) {
    while (tool_route_.choice() == ToolRoute::Choice::Pending &&
           tool_route_.consumed() < base - dflash_prompt_) {
      tool_route_.Observe(
          model_->TokenText(tokens_[dflash_prompt_ + tool_route_.consumed()]));
    }
    if (tool_route_.choice() == ToolRoute::Choice::Mtp) {
      DFlashDesync("tool_mtp");
    } else if (tool_route_.choice() == ToolRoute::Choice::DFlash) {
      std::fprintf(stderr, "Q4_TOOL_AUTO write at=%zu\n",
                   tool_route_.consumed());
    }
  }
  // A tentative header may use DFlash immediately. Inspect the verified
  // anchor on a copy so a plain-text opening never pays for a proposal.
  // The persistent classifier still observes committed tokens only.
  bool probe = false;
  if (tool_probe && tool_auto && tool_request && dflash_sync_ &&
      tool_route_.choice() == ToolRoute::Choice::Pending && gpu_greedy &&
      !sampled && !deferred && !defer_head && !batch_drafts && occupancy == 1 &&
      !sampler.logprobs_enabled()) {
    auto trial = tool_route_;
    trial.Observe(model_->TokenText(anchor));
    probe = trial.choice() != ToolRoute::Choice::Mtp;
  }
  const bool allow_tool =
      tool_request &&
      (tool_auto ? (probe || tool_route_.choice() == ToolRoute::Choice::DFlash)
                 : tool_bridge);
  if (model_->dflash_protect_ && occupancy > model_->dflash_peers_)
    DFlashDesync("peer-limit");
  const bool multi_bridge = defer_head && batch_drafts && occupancy > 1 &&
                            occupancy <= model_->dflash_peers_ &&
                            !sampler.config().shapes_rows();
  if (dflash_ && dflash_sync_ && !dflash_slow_ &&
      ((!defer_head && occupancy == 1) || multi_bridge) && gpu_greedy &&
      !sampled && !deferred && !sampler.logprobs_enabled() &&
      (!sampler.config().shapes_rows() || (allow_tool && !batch_drafts)) &&
      dflash_prompt_ < kDFlashShortPrompt && base < kDFlashShortPrompt &&
      dflash_pos_ == base &&
      // A timed MTP trial (or an MTP decision) skips the bridge proposal and
      // drafts with the ordinary MTP head below. FinishDecode still appends
      // its committed rows, so the bridge stays aligned for DFlash turns.
      (!pending->timed_route_set ||
       pending->timed_route == TimedRoute::kDFlash) &&
      (!model_->dflash_switch_ || draft_switch_.Next() == DraftArm::kBlock)) {
    if (!DFlashPrefixIntact(base)) {
      DFlashDesync("prefix");
    } else {
      const auto limit = static_cast<std::uint32_t>(
          std::min<std::size_t>(cap - 1, kMaxMtpDraftTokens));
      std::vector<std::int32_t> drafts;
      std::string bridge_error;
      // Price a repeated candidate as the target will. This changes
      // proposals only. The target still verifies every emitted token.
      std::vector<std::uint32_t> seen84;
      float bias84 = 0.F;
      if (model_->bias84_ && pending->draft_sampler &&
          sampler.config().presence_penalty > 0.F) {
        for (const auto& x : pending->draft_sampler->penalties())
          if (x.generated_count)
            seen84.push_back(x.token);
        bias84 = sampler.config().presence_penalty * model_->bias84_ * .5F;
        static const bool logged84 = [&] {
          std::fprintf(stderr, "Q4_BIAS84 mode=%u penalty=%.3f\n",
                       model_->bias84_, bias84);
          return true;
        }();
        (void)logged84;
      }
      if (multi_bridge && model_->dflash_coalesce_ && !bias84 &&
          !model_->prefix_price_) {
        // Prepare ordinary MTP as a fallback if this row has no peers.
        pending->bridge_limit = limit;
      } else if (!dflash_->Propose(
                     anchor, base, limit, &drafts, model_->prefix_price_,
                     &bridge_error,
                     model_->q4_dfa70_ == 1 || model_->q4_dfa70_ == 2,
                     &q4_price_, model_->price75_, seen84, bias84)) {
        std::fprintf(
            stderr, "FN_DFLASH propose failed: %s\n",
            bridge_error.empty() ? "unknown error" : bridge_error.c_str());
        DFlashDesync("propose");
      } else {
        if (drafts.size() > limit) {
          drafts.resize(limit);
        }
        const auto vocab = model_->VocabSize();
        const bool usable =
            !drafts.empty() &&
            std::ranges::all_of(drafts, [vocab](std::int32_t token) {
              return token >= 0 && static_cast<std::uint32_t>(token) < vocab;
            });
        if (!usable && !drafts.empty()) {
          DFlashDesync("invalid-draft");
        }
        if (usable) {
          for (const std::int32_t token : drafts) {
            pending->chain.push_back(token);
            if (stop_at_eos && model_->IsStopToken(token)) {
              break;
            }
          }
          pending->dflash = true;
          pending->dflash_drafts =
              static_cast<std::uint32_t>(pending->chain.size() - 1);
          pending->lookup = 0;
          pending->lookup_continues = false;
          pending->draft_subset = false;
          pending->width = pending->chain.size();
          // Keep the MTP block caught up through the anchor without asking
          // it to propose, exactly like the lookup-only cycle above, so a
          // later MTP cycle replays from the same state as an ordinary run.
          // No recursive MTP step consumes this residual. The next cycle
          // starts with a verified anchor and at least one known target row.
          // Run the existing prefill KV update on those rows, retaining
          // pooled index keys while skipping query, FFN and output work.
          static const bool kv_only = [] {
            const bool on =
                MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_KV_ONLY"));
            if (on)
              std::fprintf(stderr, "FN_DFLASH catchup=kv_only\n");
            return on;
          }();
          // Timed runs always keep MTP warm this cheap way on DFlash turns,
          // so an MTP trial or one-way fallback replays from live state.
          if (defer_head)
            return true;  // one catch-up in DecodeBatchImpl
          return DraftCatchUp(anchor, false, error_msg, nullptr, false, false,
                              kv_only || model_->dflash_timed_);
        }
      }
    }
  }
  // Only after copy and DFlash have declined. An explicit greedy-only
  // profile, no sampled path or batched session may skip a proposal here.
  static const unsigned price_mode =
      MtpLocalPrice::Mode(std::getenv("SUPERROC_FN_LOCAL_PRICE"));
  if (price_mode && gate && !dump && !defer_head && !batch_drafts &&
      occupancy == 1 && !deferred && !dflash_ && gpu_greedy && !sampled &&
      !sampler.logprobs_enabled() && !sampler.config().shapes_rows() &&
      !sampler.config().penalties_enabled() &&
      model_->config().hidden_size == 2560 && base < 4096 &&
      MtpAdaptiveEnabled(std::getenv("SUPERROC_MTP_POLICY"))) {
    pending->local_price = price_mode;
    static const bool logged = [] {
      std::fprintf(stderr, "FN_LOCAL_PRICE mode=%u\n", price_mode);
      return true;
    }();
    (void)logged;
    if (local_price_.Pause()) {
      // Commit just the anchor and keep the drafter's KV cache current.
      // Never reuse a stale draft selection on the next cycle.
      pending->speculative = false;
      pending->width = 1;
      if (std::getenv("LFN_MTP_TRACE"))
        std::fprintf(stderr, "FN_PRICE_ZERO pos=%u\n", base);
      return DraftCatchUp(anchor, false, error_msg, nullptr, false, false,
                          true);
    }
  }
  // Only the greedy confidence calculation reads this list, and it uses
  // exactly ten logits. Never truncate a sampled proposal's distribution.
  static const bool narrow =
      MtpFlagEnabled(std::getenv("SUPERROC_MTP_SINGLE_GATE10"));
  // The rule that prices drafts by the clock reads each draft's probability
  // itself. It needs no gate, so every other request keeps the usual rule.
  // A drawn reply starts most rounds with the token that replaced a refused
  // draft; that anchor is as certain as any.
  bool priced = SpecCtrlOn() && !dump && !defer_head && !batch_drafts &&
                (sampled || !deferred) &&
                (!dflash_ || model_->dflash_switch_) &&
                MtpPricedByClock(sampled, sampler.config().seed, occupancy);
  if (priced && spec_ctrl_state_ == 0) {
    ::superroc::speculative::SpecConfig config{};
    if (SpecCtrlConfig(model_->config().num_experts_used,
                       model_->config().hidden_size, &config)) {
      spec_ctrl_ =
          std::make_unique<::superroc::speculative::SpecController>(config);
      spec_ctrl_state_ = 1;
    } else {
      spec_ctrl_state_ = -1;
    }
  }
  priced = priced && spec_ctrl_state_ > 0;
  const bool gate_only =
      (gate || priced) && !dump &&
      MtpSingleGreedy(narrow, gpu_greedy && !sampled, occupancy);
  static const unsigned q4_mode = Q4Mtp64Mode(std::getenv("SUPERROC_Q4_MTP64"));
  const auto& device = *model_->device_;
  const unsigned mode64 =
      q4_mode && gate_only && allow_subset && model_->draft_subset_ &&
              !batch_drafts && !deferred && !dflash_ &&
              !sampler.logprobs_enabled() && !sampler.config().shapes_rows() &&
              base < 4096 && model_->config().vocab_size == 248320 &&
              model_->config().hidden_size == 2048 &&
              device.draft_output().rows == kMtpDraftVocab &&
              device.drafts_read_sidecar() &&
              device.draft_head().type == core::GgmlType::kQ4_0_ROCMFP4_FAST &&
              device.draft_head().row_group == 1 &&
              device.draft_row_bytes() == 1088
          ? q4_mode
          : 0U;
  if (allow_subset && !SyncDraftVocab(error_msg, mode64))
    return false;
  pending->draft_subset =
      allow_subset && model_->draft_subset_ &&
      (mode64 ? draft_vocab_.Q4Mtp64Room()
              : draft_vocab_.Fits(anchor, [&](std::int32_t token) {
                  return model_->InDraftSubset(token);
                }));
  if (mode64 && pending->draft_subset) {
    static const bool logged = [mode64] {
      std::fprintf(stderr, "Q4_MTP64 mode=%u first=%u recursive=%u table=%u\n",
                   mode64, Q4Mtp64Rows(mode64, false),
                   Q4Mtp64Rows(mode64, true), kMtpDraftExtraRows);
      return true;
    }();
    (void)logged;
  }
  if (!defer_head &&
      !DraftCatchUp(
          anchor, true, error_msg,
          sampled || gate || dump || priced ? &pending->candidates : nullptr,
          pending->draft_subset, gate_only, false, mode64,
          /*best=*/!sampled || gate || dump)) {
    return false;
  }
  pending->draft = draft_token_;
  if (!defer_head) {
    const float pchain = LfnMtpPChain();
    static const bool boundary_enabled =
        MtpFlagEnabled(std::getenv("SUPERROC_MTP_VERIFY_BOUNDARY"));
    const bool verify_boundary =
        MtpSingleGreedy(boundary_enabled, gpu_greedy && !sampled, occupancy);
    static const bool first_enabled =
        MtpFlagEnabled(std::getenv("SUPERROC_MTP_FIRST_VERIFY"));
    const bool first_verify =
        gate && !dump && !verify_boundary &&
        MtpSingleGreedy(first_enabled, gpu_greedy && !sampled, occupancy);
    static const bool adapt_enabled = [] {
      const bool enabled =
          MtpFlagEnabled(std::getenv("SUPERROC_MTP_ADAPT_EXTEND"));
      if (enabled)
        std::fprintf(stderr, "SUPERROC_MTP_ADAPT_EXTEND 1 (single greedy)\n");
      return enabled;
    }();
    const bool adapt =
        gate &&
        MtpSingleGreedy(adapt_enabled, gpu_greedy && !sampled, occupancy);
    static const bool speed_enabled = [] {
      const bool enabled =
          MtpFlagEnabled(std::getenv("SUPERROC_MTP_ADAPT_SPEED"));
      if (enabled)
        std::fprintf(stderr, "SUPERROC_MTP_ADAPT_SPEED 1 (single greedy)\n");
      return enabled;
    }();
    // Price just recursive drafting and target verification. Exclude prefill,
    // variable catch-up from the previous step and any inter-step queue time.
    const bool speed =
        gate && !adapt && !verify_boundary &&
        MtpSingleGreedy(speed_enabled, gpu_greedy && !sampled, occupancy);
    static const float deep_minimum =
        MtpDeepMinimum(std::getenv("SUPERROC_MTP_DEEP_MIN"));
    const bool deep =
        gate && !adapt && !speed && !verify_boundary && !first_verify &&
        width > 6 &&
        MtpSingleGreedy(deep_minimum > 0.F, gpu_greedy && !sampled, occupancy);
    static const bool adaptive_enabled =
        MtpAdaptiveEnabled(std::getenv("SUPERROC_MTP_POLICY"));
    pending->adaptive =
        gate && !dump && !adapt && !speed && !verify_boundary &&
        !first_verify && deep_minimum == 0.F &&
        MtpSingleGreedy(adaptive_enabled, gpu_greedy && !sampled, occupancy);
    pending->ctl = priced;
    if (pending->ctl) {
      spec_ctrl_->BeginRound();
      pending->adaptive = false;
      pending->local_price = 0;
      width = cap;
      pending->width = width;
    }
    static const unsigned chain_mode =
        Q4Chain66::Mode(std::getenv("SUPERROC_Q4_CHAIN66"));
    const auto chain_limit =
        std::min<std::size_t>(cap - 1, model_->options_.max_draft_tokens);
    // Only a permanently desynchronized bridge may expose the MTP
    // recovery policy. Never change a synced bridge, even on slow fallback.
    static const bool restored_chain =
        MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_RESTORED_CHAIN"));
    // Count only the first long tool-path fallback per process.
    static const bool chain_tools =
        MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_CHAIN_TOOLS"));
    if (dflash_ && base >= 1024) {
      static const bool printed = [&] {
        std::fprintf(
            stderr,
            "Q4_FALLBACK sync=%d slow=%d deferred=%d defer_head=%d greedy=%d "
            "constraint=%d prompt=%u base=%u pos=%u adaptive=%d gate=%d "
            "batch=%d\n",
            int(dflash_sync_), int(dflash_slow_), int(bool(deferred)),
            int(defer_head), int(gpu_greedy),
            int(bool(sampler.config().constraint)), dflash_prompt_, base,
            dflash_pos_, int(pending->adaptive), int(gate_only),
            int(bool(batch_drafts)));
        return true;
      }();
      (void)printed;
    }
    if (chain_mode && pending->adaptive && gate_only && !batch_drafts &&
        !deferred && (!dflash_ || (restored_chain && !dflash_sync_)) &&
        !sampler.logprobs_enabled() &&
        (!sampler.config().shapes_rows() ||
         (chain_tools && restored_chain && dflash_ && !dflash_sync_)) &&
        base < 4096 && model_->config().hidden_size == 2048 &&
        model_->config().vocab_size == 248320 &&
        (model_->options_.max_draft_tokens == 5 ||
         model_->options_.max_draft_tokens == 7)) {
      if (dflash_) {
        static const bool once = [] {
          std::fprintf(stderr, "Q4_RESTORED_CHAIN active on MTP\n");
          return true;
        }();
        (void)once;
      }
      pending->chain66 = chain_mode;
      // With the deep option, retain the normal five-proposal plan until
      // there is actual evidence for a sixth. Never raise the user's cap.
      if (chain_mode & 2U) {
        width = 1U +
                draft_length_.Choose(static_cast<std::uint32_t>(
                                         std::min<std::size_t>(chain_limit, 5)),
                                     base, 1);
        pending->width = width;
      }
      static const bool logged = [chain_mode_value = chain_mode] {
        std::fprintf(stderr, "Q4_CHAIN66 mode=%u recovery=.75 tail=.65\n",
                     chain_mode_value);
        return true;
      }();
      (void)logged;
    }
    if (pending->adaptive) {
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_MTP_POLICY adaptive (single greedy)\n");
        return true;
      }();
      (void)logged;
    }
    if (deep) {
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_MTP_DEEP_MIN %.7g (drafts 6+)\n",
                     deep_minimum);
        return true;
      }();
      (void)logged;
    }
    const auto cut_deep = [&](float probability, bool proposed) {
      const auto rows = pending->chain.size();
      if (!MtpDeepCut(rows, probability, deep_minimum))
        return false;
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_MTP_DEEP_MIN shortened chain\n");
        return true;
      }();
      (void)logged;
      if (LfnDraftTrace())
        std::fprintf(stderr, "MTPDEEP pos=%u depth=%zu p=%.8g stage=%s\n", base,
                     rows, probability, proposed ? "proposal" : "prefix");
      return true;
    };
    if (speed)
      pending->speed_start = std::chrono::steady_clock::now();
    float expected = 1.f;  // The anchor is certain.
    float chain_p = 1.f;
    while (pending->chain.size() < width) {
      bool last = false;
      if (pending->ctl) {
        const float p = ForkDraftTopProbability(pending->candidates, 10);
        if (pending->trace_n < pending->trace_p.size())
          pending->trace_p[pending->trace_n++] = p;
        const std::size_t link = pending->chain.size() - 1;
        const bool take =
            link < kMaxMtpDraftTokens &&
            spec_ctrl_->VerifyDraft(link, pending->ctl_survival, p, base);
        LfnTraceDraft(pending->draft, pending->candidates, p, !take);
        if (!take) {
          pending->trace_cut = true;
          pending->width = pending->chain.size();
          break;
        }
        pending->ctl_p[pending->ctl_n++] = p;
        pending->ctl_survival *= spec_ctrl_->RateFor(link, p);
        pending->ctl_last_p = p;
      }
      if ((gate || dump) && !pending->ctl) {
        const float p = ForkDraftTopProbability(pending->candidates, 10);
        if (pending->trace_n < pending->trace_p.size())
          pending->trace_p[pending->trace_n++] = p;
        chain_p *= p;
        if (speed)
          ++pending->speed_attempts;
        const bool rescue = MtpFirstVerify(first_verify, pending->chain.size(),
                                           p, pmin, pchain);
        if (rescue) {
          static const bool logged = [] {
            std::fprintf(stderr,
                         "SUPERROC_MTP_FIRST_VERIFY 1 (first proposal)\n");
            return true;
          }();
          (void)logged;
        }
        if (pending->adaptive && pending->chain.size() == 1 &&
            (pending->local_price == 2
                 ? local_price_.VerifyPaid(p, pmin, pchain)
                 : adaptive_policy_.VerifyFirst(p, pmin, pchain, base))) {
          pending->rescued = true;
          static const bool logged = [] {
            std::fprintf(stderr, "SUPERROC_MTP_POLICY adaptive first verify\n");
            return true;
          }();
          (void)logged;
        }
        static const bool paid =
            MtpFlagEnabled(std::getenv("SUPERROC_FN_PAID_BOUNDARY"));
        const bool extra = paid && pending->adaptive && !pending->rescued &&
                           model_->config().hidden_size == 2560 &&
                           MtpPaidBoundary(pending->chain.size() - 1, chain_p,
                                           expected, p, pmin, pchain, base);
        if (extra) {
          if (pending->chain.size() == 1)
            pending->rescued = true;
          static const bool logged = [] {
            std::fprintf(stderr, "FN_PAID_BOUNDARY terminal=1\n");
            return true;
          }();
          (void)logged;
        }
        const auto action = MtpGateDecision(
            p, chain_p, pmin, pchain,
            verify_boundary || rescue || pending->rescued || extra);
        last = action == MtpGateAction::kVerifyLast;
        const bool skip =
            action == MtpGateAction::kSkip || (deep && cut_deep(chain_p, true));
        LfnTraceDraft(pending->draft, pending->candidates, p, skip);
        if (dump) {
          const std::uint32_t mtp_at = exec.MtpPosition(*session_);
          LfnDumpDraft(mtp_at == 0 ? 0 : mtp_at - 1, pending->draft,
                       pending->candidates, p, skip);
        }
        if (skip) {
          pending->trace_cut = true;
          if (deep && action != MtpGateAction::kSkip)
            pending->width = pending->chain.size();
          break;
        }
      }
      AppendDraft(*pending);
      // The boundary draft still goes through target verification. Never
      // extend it with lookup or another draft, even with room left.
      if (last || (stop_at_eos && model_->IsStopToken(pending->chain.back()))) {
        pending->width = pending->chain.size();
        break;
      }
      if (AppendLookup(*pending, stop_at_eos)) {
        break;
      }
      // Do not override pmin, EOS, an explicit boundary, copy priority or
      // the ordinary adaptive price check below. Only lift a stale width.
      if (pending->chain66 && pending->chain.size() == width &&
          chain66_policy_.Extend(pending->chain66, width - 1, chain_limit,
                                 chain_p)) {
        if (LfnDraftTrace())
          std::fprintf(stderr, "Q4_CHAIN66 pos=%u next=%zu survival=%.6f\n",
                       base, width, chain_p);
        ++width;
        pending->width = width;
      }
      if (pending->chain.size() < width) {
        // Price only another neural draft, after giving lookup its usual
        // opportunity. Stop before warming a row that will never be used.
        if (pending->ctl && !spec_ctrl_->DraftNext(pending->chain.size() - 2,
                                                   pending->ctl_survival,
                                                   pending->ctl_last_p, base)) {
          pending->width = pending->chain.size();
          break;
        }
        if (deep && cut_deep(chain_p, false)) {
          pending->width = pending->chain.size();
          break;
        }
        if (pending->adaptive) {
          expected += chain_p;
          const bool local =
              pending->local_price == 2 && pending->chain.size() == 2;
          if (local && std::getenv("LFN_MTP_TRACE"))
            std::fprintf(stderr, "FN_PRICE_SECOND pos=%u extend=%d\n", base,
                         int(local_price_.Second(chain_p)));
          if (!(local ? local_price_.Second(chain_p)
                      : adaptive_policy_.Extend(pending->chain.size() - 1,
                                                chain_p, expected, base))) {
            static const bool logged = [] {
              std::fprintf(stderr, "SUPERROC_MTP_POLICY adaptive backoff\n");
              return true;
            }();
            (void)logged;
            pending->width = pending->chain.size();
            break;
          }
        } else if (adapt || speed) {
          expected += chain_p;
          const auto drafts = pending->chain.size() - 1;
          const bool extend =
              speed ? speed_policy_.Extend(drafts, base, chain_p, expected)
                    : draft_length_.WorthExtending(drafts, base, chain_p,
                                                   expected);
          if (!extend) {
            pending->width = pending->chain.size();
            break;
          }
        }
        exec.WarmVerifyRow(*session_, pending->chain);
      }
      if (pending->chain.size() < width &&
          !exec.MtpForward(
              *session_, std::span<const std::int32_t>(&pending->draft, 1), -1,
              {.token = sampled ? nullptr : &pending->draft,
               .candidates = (sampled || gate || dump || priced)
                                 ? &pending->candidates
                                 : nullptr,
               .draft_subset = pending->draft_subset,
               .gate_only = gate_only,
               .mode64 = mode64},
              error_msg)) {
        return false;
      }
    }
    if (drafts_grammar)
      AppendGrammar(*pending, sampler, cap);
    // A step that proposed nothing is an ordinary decode. The catch-up above
    // already advanced the draft block through the anchor, which is what the
    // non-speculative path does. Where the grammar refused the first draft, the
    // block has gone on through further drafts and has to come back.
    if (pending->chain.size() < 2) {
      pending->speculative = false;
      if (pending->refused)
        exec.MtpRewind(*session_, base);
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
  // On a timed sample, price the bridge append apart: DecodeStep subtracts
  // it from MTP samples (an MTP win stops appending), while DFlash samples
  // keep paying it as part of their real cycle.
  const auto append_committed = [&](std::uint32_t position,
                                    std::span<const std::int32_t> ids) {
    if (!pending.timed_sample) {
      DFlashAppendCommitted(position, ids, pending.staged_features);
      return;
    }
    const auto start = std::chrono::steady_clock::now();
    DFlashAppendCommitted(position, ids);
    timed_append_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  };
  if (!pending.speculative) {
    if (pending.refused)
      draft_length_.Observe(0, 1, base, pending.policy_concurrency);
    else
      draft_length_.ObserveArToken();
    LfnMtpTrace(base, 0, 0, 0);
    hidden_base_ = base;
    tokens_.push_back(anchor);
    // The single decoded row is committed; keep the bridge in sync through
    // plain steps so a later short greedy cycle may still propose.
    append_committed(base, std::span<const std::int32_t>(&anchor, 1));
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    if (pending.split_head)
      KeepSplitRow(0, tokens_.size());
    result->tokens.push_back(anchor);
    if (armed) {
      result->logprobs.push_back(std::move(row_logprobs.front()));
    }
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  // A wide copy verify serves up to kMaxCopyVerifyRows rows (k-1 proposals).
  std::array<rocm::ArgmaxCandidate, rocm::kMaxCopyVerifyRows> greedy{};
  // Packed greedy verification also calculates each frontier. Copy its
  // full row directly into this session's pinned storage for future readers.
  // DecodeBatchImpl drains those copies and rollback work once per cohort.
  const bool grouped_frontier =
      BatchOn(BatchSwitch::kFrontier, model_->config().hidden_size);
  const bool reuse_frontier =
      grouped_frontier && !sampler.config().shapes_rows();
  const bool device_frontier = gpu_greedy && !armed && !pending.split_head &&
                               (!pending.deferred || reuse_frontier) &&
                               k <= rocm::kMaxCopyVerifyRows;
  if (gpu_greedy && !pending.split_head &&
      !exec.GreedyMtpPredictions(
          std::span(greedy).first(device_frontier ? k : k - 1), sampler,
          std::span(chain).subspan(1), error_msg)) {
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
  // The tokens a two-stage head pass kept decide nearly every row. For a row
  // they leave open, compute the pass's complete rows and go on with those.
  sampling::PartialLogitRow split_row;
  while (keep < k) {
    if (pending.split_head && !cpu_rows) {
      exec.ReadSplitHead(keep - 1, &split_row);
      if (split_row.complete && sampled) {
        if (const auto verified = VerifyMtpProposal(
                split_row.View(), proposals[keep - 1], sampler)) {
          const auto token = static_cast<std::int32_t>(verified->token);
          if (is_stop(token)) {
            result->stop = true;
            break;
          }
          if (!verified->accepted) {
            correction = token;
            break;
          }
          sampler.Accept(verified->token);
          ++keep;
          continue;
        }
      } else if (split_row.complete) {
        if (const auto decision =
                VerifyDraft(split_row.View(), chain[keep], sampler, is_stop)) {
          if (*decision != DraftDecision::kAccept) {
            result->stop = *decision == DraftDecision::kStop;
            break;
          }
          ++keep;
          continue;
        }
      }
      exec.CountSplitHeadMiss();
      verify_logits_.resize(exec.max_speculative() * vocab);
      auto rows = std::span(verify_logits_)
                      .subspan((keep - 1) * vocab, (k - keep + 1) * vocab);
      if (!exec.RecomputeSplitHead(*session_, keep - 1, nullptr, error_msg) ||
          !exec.ReadVerificationRows(keep - 1, rows, error_msg))
        return false;
      cpu_rows = true;
      continue;
    }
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
      if (pending.exact72) {
        // This row was already accepted by the ordinary GPU verifier.
        // Use private host storage. Never arm the CPU verification path.
        std::vector<float> diagnostic(vocab);
        if (!exec.ReadVerificationRows(keep - 1, diagnostic, error_msg))
          return false;
        exact72::Log(diagnostic, sampler, base + keep, prediction.index,
                     "verify");
      }
      sampler.Accept(static_cast<sampling::TokenId>(prediction.index));
      ++keep;
      continue;
    }
    if (sampled && keep >= k - pending.grammar) {
      // Drawing from the target and comparing accepts a certain proposal with
      // the target's probability of it, and otherwise leaves a draw from the
      // rest: what decoding this token alone does, with the same random draw.
      const auto row = std::span<const float>(verify_logits_)
                           .subspan((keep - 1) * vocab, vocab);
      const auto token = static_cast<std::int32_t>(sampler.Sample(row));
      if (is_stop(token)) {
        result->stop = true;
        break;
      }
      sampling::CapturedTokenLogprobs drawn_logprobs;
      if (armed)
        drawn_logprobs =
            sampler.CaptureLogprobs(row, static_cast<sampling::TokenId>(token),
                                    sampler.logprobs_top_n());
      if (token != chain[keep]) {
        correction = token;
        correction_logprobs = std::move(drawn_logprobs);
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(token));
      if (armed)
        row_logprobs.push_back(std::move(drawn_logprobs));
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
  // The step spent the request's budget with every row accepted. A reply
  // decoded one token at a time ends before its last token is stored; go back
  // by one row, so that the next turn finds the same prefix.
  const bool leave_last = request.ends_request && pending.speculative &&
                          !result->stop && keep == k &&
                          std::size_t{keep} == request.max_tokens;
  const std::uint32_t stored = leave_last ? keep - 1 : keep;
  // Set before the call: a failure inside Rollback can leave the row copy
  // and the restore queued, and every later reader must still wait.
  const bool split_frontier = pending.split_head && !cpu_rows;
  if ((device_frontier || split_frontier) && !cpu_rows)
    logits_pending_ = true;
  if (split_frontier)
    KeepSplitRow(stored - 1, tokens_.size() + stored);
  if (!exec.Rollback(*session_, stored, error_msg,
                     gpu_verification && !cpu_rows && !split_frontier
                         ? logits_.data()
                         : nullptr,
                     (device_frontier || split_frontier) && !cpu_rows)) {
    return false;
  }
  if (!split_frontier && (!gpu_verification || cpu_rows)) {
    std::copy_n(verify_logits_.data() + (stored - 1) * vocab, vocab,
                logits_.begin());
  }
  hidden_base_ = base;
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + stored);
  result->tokens.assign(chain.begin(), chain.begin() + keep);
  // Sole decode append point: exactly the kept rows (anchor plus accepted
  // drafts) of the verify Forward, never its rolled-back suffix. Rollback
  // ran no Forward, so the taps still hold that pass's first rows.
  append_committed(base, std::span<const std::int32_t>(chain).first(stored));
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
  // A DFlash cycle holds only bridge drafts (lookup 0 by construction), so
  // none of its acceptance may feed the MTP length controller, the copy
  // policies or the lookup resume point below.
  // Text fixed by the grammar comes after the drafts too, and says nothing
  // about them. A draft the grammar refused counts as a rejected one.
  const std::uint32_t mtp_drafts = pending.dflash ? 0 : pending.Neural();
  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  const std::uint32_t dflash_accepted = pending.dflash ? keep - 1 : 0;
  const std::uint32_t tail_accepted =
      pending.dflash ? 0 : keep - 1 - mtp_accepted;
  const std::uint32_t copied_accepted =
      pending.grammar == 0 ? tail_accepted : 0;
  stats_.grammar += pending.grammar;
  stats_.grammar_accepted += tail_accepted - copied_accepted;
  stats_.lookup += pending.lookup;
  stats_.lookup_accepted += copied_accepted;
  if (pending.dflash) {
    stats_.dflash_cycles += 1;
    stats_.dflash_drafted += pending.dflash_drafts;
    stats_.dflash_accepted += dflash_accepted;
    dflash_rounds_ += 1;
    dflash_emitted_ += keep;
    // Four already verified rounds can rule out expensive low-yield
    // blocks. The ordinary catch-up path has kept MTP current throughout.
    // A generated filename can make the first block a poor predictor of
    // file content. Keep the ordinary eight-round low-yield check.
    static const bool tool_eight =
        MtpFlagEnabled(core::GetEnv("SUPERROC_Q4_TOOL_EIGHT"));
    const bool writing =
        tool_eight && tool_route_.choice() == ToolRoute::Choice::DFlash;
    // Recheck the verified yield throughout a shared request. A good
    // opening block alone cannot pay for slow speculative tails. Once
    // fallen back, do not gather any more rows for this session.
    if (model_->dflash_protect_ && pending.deferred && dflash_rounds_ >= 2 &&
        dflash_emitted_ < 4 * dflash_rounds_) {
      DFlashDesync("low-yield");
    }
    if (!writing && !dflash_trial_done_ && !model_->dflash_switch_ &&
        Q4Dfa70Stop(model_->q4_dfa70_, dflash_rounds_, dflash_emitted_)) {
      dflash_trial_done_ = dflash_slow_ = true;
      if (!model_->dflash_weights_)
        model_->executor_->CaptureDFlash(false);
      std::fprintf(stderr, "Q4_DFA70 route=mtp rounds=4 emitted=%llu\n",
                   static_cast<unsigned long long>(dflash_emitted_));
    }
    // The timed router owns the route when opted in; the old emitted-rate
    // trial (and its half-block variant) must never override its choice.
    if (!model_->mtp_reference_ && !model_->dflash_switch_ &&
        (!model_->dflash_timed_ || timed_router_.Aborted()) &&
        !dflash_trial_done_ && dflash_rounds_ == kDFlashTrialRounds) {
      dflash_trial_done_ = true;
      std::fprintf(stderr, "FN_DFLASH trial base=%u rounds=8 emitted=%llu\n",
                   base, static_cast<unsigned long long>(dflash_emitted_));
      // Wide blocks need more accepted rows to repay verification. The
      // optional gate requires half of the eight-row block to survive.
      static const bool half =
          MtpFlagEnabled(core::GetEnv("SUPERROC_FN_DFLASH_HALF_BLOCK"));
      const auto minimum_twice = half ? 8U : 5U;
      if (dflash_emitted_ * 2 < minimum_twice * dflash_rounds_) {
        dflash_slow_ = true;
        if (!model_->dflash_weights_)
          model_->executor_->CaptureDFlash(false);
        std::fprintf(stderr,
                     "FN_DFLASH route=mtp reason=slow rounds=%llu "
                     "emitted=%llu (under %s per round)\n",
                     static_cast<unsigned long long>(dflash_rounds_),
                     static_cast<unsigned long long>(dflash_emitted_),
                     half ? "4" : "2.5");
      }
    }
  } else if (dflash_) {
    dflash_mtp_rounds_ += 1;
  }
  if (model_->copy_cost_ && pending.lookup == 0)
    copy_run_accepted_ = 0;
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
    const std::uint32_t width_used =
        model_->copy_cost_ ? k : CurrentCopyWidth();
    const std::uint32_t copy_begin =
        static_cast<std::uint32_t>(chain.size()) - pending.lookup;
    const bool rejected_copy = keep < chain.size() && keep >= copy_begin;
    if (model_->copy_cost_) {
      const bool pure =
          !pending.deferred && !pending.sampled && mtp_drafts == 0;
      static const bool tail_enabled =
          MtpFlagEnabled(std::getenv("SUPERROC_MTP_COPY_TAIL"));
      const bool credit = MtpCopyTailCredit(
          tail_enabled, pending.gpu_greedy && !pending.sampled,
          pending.deferred, pending.policy_concurrency, mtp_drafts,
          pending.lookup, copied_accepted);
      // A sampled request keeps its neural draft in front: a round whose copy
      // was reached at all says how good the copy is.
      const bool behind = pending.sampled_copies && !pending.deferred &&
                          pending.sampled && keep >= copy_begin;
      if (credit) {
        static const bool logged = [] {
          std::fprintf(stderr,
                       "SUPERROC_MTP_COPY_TAIL 1 (credited hybrid tail)\n");
          return true;
        }();
        (void)logged;
      }
      // Only future pure copies, and those of a sampled request, use these
      // statistics. Keep other hybrid rounds under the original row cap and
      // count no neural tokens as copy hits.
      const bool counts = pure || credit || behind;
      if (!pending.lookup_continues || !counts)
        copy_run_accepted_ = 0;
      if (counts) {
        copy_hits_ += copied_accepted;
        if (rejected_copy) {
          ++copy_misses_;
          copy_run_accepted_ = 0;
        } else {
          copy_run_accepted_ += copied_accepted;
        }
      }
      if (copy_trace_) {
        copy_trace_switch_up_ += width_used > copy_verify_rows_;
        copy_trace_switch_down_ += width_used < copy_verify_rows_;
        copy_verify_rows_ = width_used;
      }
    } else if (copy_verify_adapt_) {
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
  if (const auto observation = ObserveDraftCycle(
          mtp_drafts + (pending.refused ? 1 : 0),
          pending.grammar != 0 || pending.refused ? mtp_accepted : keep - 1,
          result->stop && keep - 1 < mtp_drafts)) {
    draft_length_.Observe(observation->accepted, observation->drafted, base,
                          pending.policy_concurrency);
  }
  LfnMtpTrace(base, mtp_drafts, mtp_accepted, pending.lookup);

  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  exec.MtpRewind(*session_, base);
  if (!leave_last && device_frontier && !cpu_rows &&
      std::isfinite(greedy[keep - 1].value) && greedy[keep - 1].index >= 0) {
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
                         std::uint32_t occupancy, bool ends_request) {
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
  const DecodeRequest request{this,        max_tokens, &sampler,    result,
                              stop_at_eos, nullptr,    ends_request};
  PendingDecode pending;
  // One timed window per actual single step: proposal (PrepareDecode,
  // including draft-cache catch-up), the verify Forward, and FinishDecode
  // (verification, rollback, bridge append). Prefill lives in Sync/Feed and
  // is never inside this window. Off unless timed routing opted in.
  static const bool meter = MtpFlagEnabled(std::getenv("SUPERROC_FN_PHASES"));
  using Clock = std::chrono::steady_clock;
  const auto start26 = meter ? Clock::now() : Clock::time_point{};
  const auto ctl_t0 = SpecCtrlOn() ? Clock::now() : Clock::time_point{};
  if (meter)
    std::fprintf(stderr, "FN_BEGIN pos=%zu\n", tokens_.size());
  timed_append_ns_ = 0;
  const auto timed_start = (TimedEnabled() || model_->mtp_reference_ ||
                            model_->price75_ || model_->dflash_switch_) &&
                                   dflash_sync_ && !dflash_slow_
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
  if (!PrepareDecode(request, &pending, error_msg, false, std::nullopt,
                     occupancy)) {
    if (pending.timed_sample) {
      timed_router_.Abort("error");
      TimedLogFinal("abort");
    }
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
  const auto prep26 = meter ? Clock::now() : Clock::time_point{};
  const auto ctl_t1 = SpecCtrlOn() ? Clock::now() : Clock::time_point{};
  if (pending.lookup != 0 || pending.dflash || pending.grammar != 0)
    model_->batch_policy_.SkipCycle();
  // The two-stage head serves a step whose sampler can work from the tokens
  // near the top of each row. Text fixed by a grammar is masked, which takes
  // complete rows, even where the step starts in open text.
  const auto slack = pending.deferred || pending.exact72 ||
                             pending.grammar != 0 ||
                             pending.chain.size() > rocm::kVecBatch
                         ? std::nullopt
                         : request.sampler->PartialLogitSlack();
  // The raised floor is asked for only when the top-k switch is on. Asking
  // for the top also reads the slack again, so leave that call out when the
  // switch is off.
  static const bool raise_top = [] {
    const char* env = std::getenv("SUPERROC_FN_SPLIT_HEAD_TOPK");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  const std::size_t top =
      slack && raise_top ? request.sampler->PartialLogitTop() : 0;
  pending.split_head =
      slack && model_->executor_->RequestSplitHead(*session_, *slack, top);
  float* logits = pending.split_head         ? nullptr
                  : !pending.speculative     ? logits_.data()
                  : pending.gpu_verification ? nullptr
                                             : verify_logits_.data();
  if (model_->dflash_weights_)
    model_->executor_->CaptureDFlash(dflash_sync_ && !dflash_slow_);
  if (!model_->executor_->Forward(
          *session_, pending.chain, pending.chain.size(), logits,
          pending.speculative ? rocm::Executor::ForwardMode::kVerify
                              : rocm::Executor::ForwardMode::kDecode,
          error_msg)) {
    if (pending.timed_sample) {
      timed_router_.Abort("error");
      TimedLogFinal("abort");
    }
    return false;
  }
  // The pass waited for the stream: the last step's row copy has landed, and
  // the frontier it left is behind.
  logits_pending_ = false;
  logits_partial_ = false;
  const auto target26 = meter ? Clock::now() : Clock::time_point{};
  const bool ok = FinishDecode(request, pending, error_msg);
  if (ok && pending.ctl && spec_ctrl_) {
    const auto ctl_t2 = Clock::now();
    const double draft_ms =
        std::chrono::duration<double, std::milli>(ctl_t1 - ctl_t0).count();
    const double verify_ms =
        std::chrono::duration<double, std::milli>(ctl_t2 - ctl_t1).count();
    const std::size_t emitted = result->tokens.size();
    if (pending.lookup == 0) {
      const std::size_t accepted =
          pending.speculative && emitted > 0
              ? std::min<std::size_t>(emitted - 1, pending.Neural())
              : 0;
      // The end of the text is not among the kept tokens, also where a draft
      // named it: such a draft counts as neither a hit nor a miss.
      const std::size_t judged =
          result->stop ? std::min<std::size_t>(pending.ctl_n, accepted)
                       : pending.ctl_n;
      spec_ctrl_->ObserveRound(
          std::span<const float>(pending.ctl_p.data(), judged), accepted,
          emitted, pending.chain.size(), pending.trace_n, draft_ms, verify_ms,
          pending.base);
      spec_ctrl_->ObserveChain(
          std::span<const float>(pending.trace_p.data(), pending.trace_n));
    } else {
      // Copy rounds count toward the long-run rate only.
      spec_ctrl_->ObserveRound({}, 0, emitted, 0, 0, draft_ms, verify_ms,
                               pending.base);
    }
  }
  if (pending.exact72 && ok)
    std::fprintf(stderr,
                 "Q4_PASS72 base=%u width=%zu emitted=%zu route=%s copy=%u\n",
                 pending.base, pending.chain.size(), result->tokens.size(),
                 !pending.speculative ? "ar"
                 : pending.dflash     ? "dflash"
                 : pending.lookup     ? "lookup"
                                      : "mtp",
                 pending.lookup);
  if (meter && ok) {
    const auto end26 = Clock::now();
    const auto ms = [](auto x, auto y) {
      return std::chrono::duration<double, std::milli>(y - x).count();
    };
    std::fprintf(stderr,
                 "FN_STAGE pos=%u proposed=%zu emitted=%zu copy=%u prep=%.6f "
                 "target=%.6f finish=%.6f\n",
                 pending.base, pending.chain.size() - 1, result->tokens.size(),
                 pending.lookup, ms(start26, prep26), ms(prep26, target26),
                 ms(target26, end26));
    if (SpecTraceMode()) {
      std::fprintf(
          stderr,
          "SPECROUND fam=mtp req=%s pos=%u n=%u cut=%d ctl=%d lam=%.5f p=",
          ::superroc::core::SpecRequestTag(), pending.base, pending.trace_n,
          int(pending.trace_cut), int(pending.ctl),
          spec_ctrl_ ? spec_ctrl_->Lambda() : 0.0);
      for (std::uint32_t i = 0; i < pending.trace_n; ++i)
        std::fprintf(stderr, i ? ",%.5f" : "%.5f", pending.trace_p[i]);
      std::fputc('\n', stderr);
    }
  }
  if (ok && model_->dflash_switch_ && dflash_sync_ && !dflash_slow_ &&
      pending.speculative && !pending.sampled && !pending.lookup &&
      !result->stop && result->tokens.size() < max_tokens &&
      timed_start != Clock::time_point{}) {
    draft_switch_.Observe(
        pending.dflash ? DraftArm::kBlock : DraftArm::kChain,
        std::chrono::duration<double, std::milli>(Clock::now() - timed_start)
            .count(),
        static_cast<std::uint32_t>(result->tokens.size()),
        static_cast<std::uint32_t>(pending.chain.size() - 1));
  }
  if (ok && model_->price75_ && pending.dflash && dflash_sync_ &&
      !result->stop && !pending.lookup && result->tokens.size() < max_tokens &&
      max_tokens > kMaxMtpDraftTokens && timed_start != Clock::time_point{}) {
    // A stop token can shorten the proposed suffix after pricing. Never
    // attribute that clock to a wider verification shape.
    if (model_->speed99_ && pending.dflash_drafts != q4_price_.count)
      q4_price_.count = 0;
    q4_price_.Observe(
        std::chrono::duration<double, std::milli>(Clock::now() - timed_start)
            .count(),
        result->tokens.size());
    if (model_->speed99_ && q4_price_.steps == 16) {
      const auto& fit = q4_price_.speed99;
      std::fprintf(
          stderr,
          "Q4_SPEED99 mode=%u observed=%u decisions=%u shorter=%u longer=%u\n",
          fit.mode, fit.observed, fit.decisions, fit.shorter, fit.longer);
    }
    if (q4_price_.steps == 16)
      std::fprintf(stderr, "Q4_PRICE75 after=16 ms_per_token=%.4f\n",
                   q4_price_.Unit());
  }
  if (ok && model_->mtp_reference_ && pending.dflash && dflash_sync_ &&
      !result->stop && !pending.lookup && result->tokens.size() < max_tokens &&
      max_tokens > kMaxMtpDraftTokens) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - timed_start)
                        .count();
    if (draft_window_.Add(ns, result->tokens.size(), model_->mtp_reference_)) {
      dflash_slow_ = true;
      if (!model_->dflash_weights_)
        model_->executor_->CaptureDFlash(false);
      std::fprintf(stderr, "FN_PRICING switched_to_mtp at=%zu\n",
                   tokens_.size());
    }
  }
  if (ok && pending.timed_route_set && !pending.timed_sample &&
      pending.dflash && dflash_sync_ && !pending.lookup && !result->stop &&
      result->tokens.size() < max_tokens) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - timed_start)
                        .count();
    if (timed_router_.NeedsTrial(ns, result->tokens.size())) {
      std::fprintf(stderr, "FN_TIMED_RECHECK reason=slower_window rows=%zu\n",
                   tokens_.size());
      TimedResetState();
    }
  }
  if (pending.timed_sample) {
    if (!ok) {
      timed_router_.Abort("error");
      TimedLogFinal("abort");
    } else if (!dflash_sync_) {
      // A guard fired mid-cycle (long, prefix, bridge or tap failure): the
      // bridge can no longer be measured, so keep today's MTP fallback.
      timed_router_.Abort("desync");
      TimedLogFinal("abort");
    } else if (pending.lookup == 0 &&
               (pending.dflash ? TimedRoute::kDFlash : TimedRoute::kMtp) !=
                   pending.timed_route) {
      // The wanted side produced no usable draft and the other side ran
      // instead; its elapsed time must not be charged to either trial.
      timed_router_.Abort("route_mismatch");
      TimedLogFinal("abort");
    } else {
      std::int64_t elapsed_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - timed_start)
              .count();
      // Do not charge the bridge feature append to MTP: it only ran to keep
      // DFlash aligned during the trial and stops if MTP wins.
      if (pending.timed_route == TimedRoute::kMtp) {
        elapsed_ns -= timed_append_ns_;
      }
      const auto committed = static_cast<std::uint32_t>(result->tokens.size());
      const std::uint32_t accepted = committed > 0 ? committed - 1 : 0;
      const std::uint32_t drafted =
          pending.chain.size() > 0
              ? static_cast<std::uint32_t>(pending.chain.size() - 1)
              : 0;
      // A paid MTP attempt that the confidence gate cuts to just the
      // anchor costs real time, even though no draft reached verification.
      const bool attempted =
          pending.speculative ||
          (pending.timed_route == TimedRoute::kMtp && committed == 1);
      const TimedSampleFlags flags{
          .ok = true,
          .speculative = attempted,
          .sampled = pending.sampled,
          .copy = pending.lookup != 0,
          .stopped = result->stop,
          .partial = result->tokens.size() >= max_tokens};
      const auto obs = timed_router_.Observe(pending.timed_route, elapsed_ns,
                                             committed, accepted, flags);
      std::fprintf(
          stderr,
          "FN_TIMED_SAMPLE route=%s ns=%lld committed=%u accepted=%u "
          "drafted=%u valid=%d invalid=%s mtp_cycles=%u dflash_cycles=%u\n",
          TimedRouteName(pending.timed_route),
          static_cast<long long>(elapsed_ns), committed, accepted, drafted,
          obs.counted ? 1 : 0, TimedInvalidName(obs.invalid),
          timed_router_.Aggregate(TimedRoute::kMtp).cycles,
          timed_router_.Aggregate(TimedRoute::kDFlash).cycles);
      if (obs.decided_now) {
        TimedLogFinal("decision");
        if (timed_router_.Choice() == TimedRoute::kMtp) {
          // One-way MTP fallback for this request: reuse the slow latch so
          // proposals, tap capture and bridge appends all stop together.
          dflash_slow_ = true;
          if (!model_->dflash_weights_)
            model_->executor_->CaptureDFlash(false);
        }
      } else if (obs.aborted_now) {
        TimedLogFinal("abort");
      }
    }
  }
  if (ok && pending.chain66 && !pending.lookup && !result->stop &&
      !result->tokens.empty())
    chain66_policy_.Observe(
        pending.Neural(),
        std::min<std::size_t>(result->tokens.size() - 1, pending.Neural()));
  else
    chain66_policy_ = {};
  if (ok && !pending.dflash && pending.adaptive && !pending.lookup &&
      !result->stop && !result->tokens.empty()) {
    const std::size_t accepted =
        std::min<std::size_t>(result->tokens.size() - 1, pending.Neural());
    const std::size_t drafted = pending.Neural() + (pending.refused ? 1 : 0);
    if (pending.local_price)
      local_price_.Observe(accepted, drafted);
    adaptive_policy_.Observe(accepted, drafted, pending.rescued);
  }
  if (ok && !pending.dflash && pending.speed_attempts && !pending.lookup &&
      !pending.grammar && !result->stop && !result->tokens.empty()) {
    const float ms = std::chrono::duration<float, std::milli>(
                         std::chrono::steady_clock::now() - pending.speed_start)
                         .count();
    speed_policy_.Observe(pending.speed_attempts, result->tokens.size() - 1,
                          ms);
  }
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
            outcome.completed = session.DecodeStep(
                r.max_tokens, *r.sampler, r.result, &outcome.error,
                r.stop_at_eos, 1, r.ends_request);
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
        r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos, 1,
        r.ends_request);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  bool partial_plan = false;
  std::uint32_t batch_context = 0;
  static const char* const plan_env = core::GetEnv("SUPERROC_FN_BATCH_ONE");
  static const char* const context_env =
      core::GetEnv("SUPERROC_FN_BATCH_CONTEXT");
  const auto plan = MtpSharedDraftPlan(plan_env, exec.BatchReadsExpertsOnce());
  const auto shared_context = MtpSharedDraftContext(context_env, plan);
  auto& policy = requests.front().session->model_->batch_policy_;
  static const char* const sampled_env =
      core::GetEnv("SUPERROC_FN_BATCH_SAMPLED");
  const bool plan_sampled = MtpPlansSampled(sampled_env, plan);
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpEnabled(); }) &&
      std::ranges::all_of(requests, [&](const auto& request) {
        const auto& config = request.sampler->config();
        return MtpJoinsSharedPlan(config.uses_random_sampling(), config.seed,
                                  plan_sampled);
      })) {
    std::array<MtpBatchController::Row, 8> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      const std::size_t neural_rows = exec.RowsWithRollback(
          *r.session->session_,
          std::size_t{r.session->model_->options_.max_draft_tokens} + 1);
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(std::min<std::size_t>(
                     {cap, exec.max_speculative(), neural_rows})) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    const auto cohort = std::span(rows).first(requests.size());
    const bool ragged =
        requests.size() >= 4 &&
        BatchOn(BatchSwitch::kRagged,
                requests.front().session->model_->config().hidden_size);
    batch_drafts = policy.Choose(cohort, batch_context, ragged);
    // The check pass costs a step per eight rows, so a busy batch drafts what
    // fits whole tiles instead of probing other lengths. A request at its last
    // token drafts nothing; only the plan of one each waits for it.
    const auto shared_drafts = MtpSharedDrafts(
        plan, requests.size(),
        requests.front().session->model_->options_.max_draft_tokens);
    const auto can_draft = [](const auto& row) { return row.budget > 0; };
    if (shared_drafts != 0 && batch_context < shared_context &&
        (plan == "2" ? std::ranges::any_of(cohort, can_draft)
                     : std::ranges::all_of(cohort, can_draft)))
      batch_drafts = shared_drafts;
    // A finishing peer need not force the whole cohort into an AR probe.
    // PrepareDecode clamps its own chain to the last available token.
    static const bool tail129 =
        MtpFlagEnabled(core::GetEnv("SUPERROC_MTP_TAIL129"));
    if (tail129 && plan == "1" && ragged && batch_context < 4096 &&
        requests.front().session->model_->config().hidden_size == 2048 &&
        requests.front().session->model_->config().num_layers == 40 &&
        std::ranges::any_of(
            cohort, [](const auto& row) { return row.budget > 0; }) &&
        std::ranges::any_of(
            cohort, [](const auto& row) { return row.budget == 0; }))
      batch_drafts = 1U;
    partial_plan = (ragged || plan == "2") &&
                   std::ranges::any_of(cohort, [&](const auto& row) {
                     return row.budget < *batch_drafts;
                   });
    if (partial_plan) {
      static const bool logged = [] {
        std::fprintf(stderr, "SUPERROC_FN_BATCH_RAGGED applied\n");
        return true;
      }();
      (void)logged;
    }
  }
  // Avoid mixing two predictor passes while a short job is decoding.
  // The MTP cache stays live across both directions of the transition.
  if (requests.front().session->model_->dflash_protect_ &&
      std::ranges::any_of(
          requests, [](const auto& r) { return r.session->prefer_mtp_; })) {
    for (const auto& r : requests)
      r.session->DFlashDesync("short-peer");
  }
  static const bool meter =
      MtpFlagEnabled(core::GetEnv("SUPERROC_FN_BATCH_METER"));
  using BatchClock = std::chrono::steady_clock;
  const auto cycle_start = BatchClock::now();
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
  if (requests.front().session->model_->dflash_coalesce_) {
    std::vector<DFlashBridge::BatchRow> proposals;
    std::array<std::vector<std::int32_t>, 8> drafts;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& session = *requests[i].session;
      auto& p = pending[i];
      if (!p.bridge_limit || p.chain.size() != 1 ||
          session.session_->Cancelled())
        continue;
      auto& model = *session.model_;
      proposals.push_back({session.dflash_.get(), p.chain.front(), p.base,
                           p.bridge_limit, &drafts[i], &session.q4_price_,
                           model.price75_,
                           model.q4_dfa70_ == 1 || model.q4_dfa70_ == 2});
    }
    if (proposals.size() > 1) {
      std::string error;
      if (!DFlashBridge::ProposeBatch(proposals, &error)) {
        AssignError(error_msg, "DFlash batch: " + error);
        return false;
      }
      for (std::size_t i = 0; i < requests.size(); ++i) {
        auto& p = pending[i];
        if (drafts[i].empty())
          continue;
        auto& session = *requests[i].session;
        if (drafts[i].size() > p.bridge_limit ||
            !std::ranges::all_of(drafts[i], [&](auto token) {
              return token >= 0 &&
                     std::uint32_t(token) < session.model_->VocabSize();
            })) {
          session.DFlashDesync("invalid-draft");
          continue;
        }
        for (auto token : drafts[i]) {
          p.chain.push_back(token);
          if (requests[i].stop_at_eos && session.model_->IsStopToken(token))
            break;
        }
        p.dflash = true;
        p.dflash_drafts = p.chain.size() - 1;
        p.width = p.chain.size();
        p.draft_subset = false;
      }
    }
  }
  std::vector<AdvanceRequest> catchup;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty())
      catchup.push_back({requests[i].session, pending[i].chain.front()});
  }
  // An all-bridge step needs MTP cache history but never consumes
  // the predicted residual. Mixed cohorts still require the full head.
  const bool cache_only =
      !catchup.empty() && requests.front().session->model_->dflash_protect_ &&
      std::ranges::all_of(pending, [](const auto& p) { return p.dflash; });
  if (!DraftCatchUpBatch(catchup, error_msg, cache_only))
    return false;
  // The proposal gate of DecodeStep (LFN_MTP_P_MIN, LFN_MTP_P_CHAIN): a
  // draft whose top probability, or the chain's product, falls below the
  // bound ends the request's chain; a request left with no draft decodes
  // one token, as it would alone.
  const auto& model_config = requests.front().session->model_->config();
  const bool offer128 = BatchOn(BatchSwitch::kOffer, model_config.hidden_size);
  const bool penalty128 =
      BatchOn(BatchSwitch::kPenalty, model_config.hidden_size);
  const float pmin = LfnMtpPMin(model_config.hidden_size);
  // A full batch of single proposals already pays for two eight-row
  // tiles. Only relax the default gate when no extra tile is needed.
  // Never change the target sampler or override an explicit gate.
  const bool full =
      (offer128 || penalty128) && batch_drafts == 1U && requests.size() == 8 &&
      model_config.hidden_size == 2048 && model_config.num_layers == 40 &&
      batch_context < shared_context &&
      std::ranges::all_of(
          pending,
          [](const auto& p) {
            return !p.dflash && !p.lookup && !p.sampled &&
                   p.chain.size() == 1 && p.width <= 2;
          }) &&
      std::ranges::all_of(
          requests,
          [](const auto& r) {
            const auto& cfg = r.sampler->config();
            return r.max_tokens >= 2 && cfg.temperature == 0.f &&
                   !cfg.shapes_rows() && cfg.repeat_penalty == 1.f &&
                   cfg.frequency_penalty == 0.f;
          });
  const float floor =
      full && offer128 && pmin == 0.5f && !core::GetEnv("LFN_MTP_P_MIN") ? 0.20f
                                                                         : pmin;
  const bool gate = pmin >= 0.f;
  const float pchain = gate ? LfnMtpPChain() : 0.f;
  // Widen only a complete Qwen4 greedy MTP plan. A short, cancelled,
  // constrained, hybrid or worker peer leaves the entire cohort alone.
  // Respect both explicit gates and every per-session draft/token cap.
  static const bool deep129 =
      MtpFlagEnabled(core::GetEnv("SUPERROC_MTP_DEEP129"));
  const bool deep =
      deep129 && full && offer128 && penalty128 && floor == 0.20f &&
      !core::GetEnv("LFN_MTP_P_MIN") && !core::GetEnv("LFN_MTP_P_CHAIN") &&
      model_config.vocab_size == 248320 && exec.max_batch() >= 24 &&
      exec.max_speculative() >= 3 &&
      std::ranges::all_of(pending,
                          [](const auto& p) {
                            return p.speculative && p.width == 2 &&
                                   p.draft_sampler && p.gpu_greedy &&
                                   p.gpu_verification;
                          }) &&
      std::ranges::all_of(requests, [](const auto& r) {
        const auto& s = *r.session;
        const auto& cfg = r.sampler->config();
        return !s.dflash_ && !s.prefer_mtp_ && !s.model_->dflash_protect_ &&
               !s.model_->VisionEncoder() && !s.session_->Cancelled() &&
               s.model_->options_.max_draft_tokens >= 2 && r.max_tokens >= 3 &&
               s.Position() <= s.ContextSize() &&
               s.ContextSize() - s.Position() >= 3 &&
               !r.sampler->logprobs_enabled() && !r.sampler->pending_sample() &&
               !cfg.reasoning_budget && !r.sampler->LoopGuardCanForce() &&
               cfg.presence_penalty >= 0.f;
      });
  if (deep) {
    for (auto& p : pending)
      p.width = 3;
    // Do not price these wider trials as ordinary one-draft observations.
    partial_plan = true;
    static const int once = std::fprintf(
        stderr,
        "SUPERROC_MTP_DEEP129 active first=0.20 second=0.35 joint=0.18\n");
    (void)once;
  }
  std::vector<float> chain_p(requests.size(), 1.f);
  static const bool balance129 =
      MtpFlagEnabled(core::GetEnv("SUPERROC_MTP_BALANCE129"));
  bool rebalanced = false;
  std::array<std::size_t, 8> donor{};
  donor.fill(8);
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
        if (full && p.draft_sampler && p.candidates.size) {
          static const int once = std::fprintf(
              stderr, "Q4_MTP128 full greedy floor=%.2f penalty=%d\n", floor,
              int(penalty128));
          (void)once;
          // This copy has accepted the anchor. Only rerank the draft
          // shortlist, preserving original order on equal scores.
          const float penalty = p.draft_sampler->config().presence_penalty;
          if (penalty128 && penalty > 0.f) {
            auto& c = p.candidates;
            const auto n = std::min<std::size_t>(10, c.size);
            const auto seen = p.draft_sampler->penalties();
            std::size_t best = 0;
            for (std::size_t j = 0; j < n; ++j) {
              if (std::ranges::any_of(seen, [&](const auto& x) {
                    return x.generated_count && x.token == c.ids[j];
                  }))
                c.logits[j] -= penalty;
              if (c.logits[j] > c.logits[best])
                best = j;
            }
            std::swap(c.logits[best], c.logits[0]);
            std::swap(c.ids[best], c.ids[0]);
            p.draft = static_cast<std::int32_t>(c.ids[0]);
          }
        }
        const float top = ForkDraftTopProbability(p.candidates, 10);
        chain_p[i] *= top;
        // A recursive proposal must justify spending a third tile.
        const bool second = deep && p.chain.size() == 2;
        if (top < (second ? 0.35f : floor) ||
            chain_p[i] < (second ? 0.18f : pchain)) {
          p.width = p.chain.size();
          continue;
        }
      }
      // A second proposal has to beat the first proposal it replaces.
      // Only shorten the other chain once this second proposal is viable.
      if (rebalanced && donor[i] < pending.size()) {
        auto& other = pending[donor[i]];
        if (chain_p[i] <= chain_p[donor[i]] + 0.05f) {
          p.width = p.chain.size();
          continue;
        }
        other.chain.resize(1);
        other.width = 1;
      }
      AppendDraft(p);
      auto& session = *requests[i].session;
      if (requests[i].stop_at_eos &&
          session.model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (rebalanced)
        continue;  // never widen a borrowed row by lookup
      // The second shortlist must see the first proposed token as well
      // as the anchor. The target sampler remains untouched until verify.
      if (deep && p.chain.size() < p.width)
        p.draft_sampler->Accept(static_cast<sampling::TokenId>(p.chain.back()));
      if (!deep && session.AppendLookup(p, requests[i].stop_at_eos))
        continue;
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    // Let a high-confidence stream with more work left try a second
    // draft instead of spending a verifier row on a low-confidence draft
    // from a stream already ahead. Each pair still has at most four rows.
    // Only the proposed widths change. Target verification stays private.
    if (!deep && balance129 && !rebalanced && full && gate && bodies.empty() &&
        exec.max_speculative() >= 3 &&
        requests.front().session->model_->options_.max_draft_tokens >= 2 &&
        !core::GetEnv("LFN_MTP_P_MIN") && !core::GetEnv("LFN_MTP_P_CHAIN") &&
        std::ranges::all_of(pending, [](const auto& p) {
          return !p.lookup && p.chain.size() <= 2 && p.draft_sampler;
        })) {
      std::array<bool, 8> used{};
      for (unsigned pair = 0; pair < 3; ++pair) {
        std::size_t weak = 8;
        for (std::size_t j = 0; j < 8; ++j) {
          if (!used[j] && pending[j].chain.size() == 2 && chain_p[j] < 0.50f &&
              (weak == 8 || chain_p[j] < chain_p[weak]))
            weak = j;
        }
        if (weak == 8)
          break;
        used[weak] = true;
        std::size_t strong = 8;
        for (std::size_t j = 0; j < 8; ++j) {
          const auto& r = requests[j];
          const auto& p = pending[j];
          if (used[j] || chain_p[j] < 0.86f || p.chain.size() != 2 ||
              r.max_tokens <= requests[weak].max_tokens ||
              r.session->ContextSize() - p.base < 3 ||
              r.session->session_->Cancelled() ||
              (r.stop_at_eos && r.session->model_->IsStopToken(p.draft)))
            continue;
          if (strong == 8 || r.max_tokens > requests[strong].max_tokens ||
              (r.max_tokens == requests[strong].max_tokens &&
               chain_p[j] > chain_p[strong]))
            strong = j;
        }
        if (strong == 8)
          continue;
        used[strong] = true;
        donor[strong] = weak;
        auto& p = pending[strong];
        p.width = 3;
        p.draft_sampler->Accept(static_cast<sampling::TokenId>(p.draft));
        bodies.push_back({requests[strong].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
        rebalanced = true;
      }
      if (rebalanced) {
        partial_plan = true;
        static const int once =
            std::fprintf(stderr, "SUPERROC_MTP_BALANCE129 active\n");
        (void)once;
      }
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
      items.push_back(
          {r.session->session_.get(), pending[i].chain, pending[i].speculative,
           r.session->dflash_sync_ && !r.session->dflash_slow_, r.sampler});
    }
  }
  const auto before = meter ? BatchClock::now() : BatchClock::time_point{};
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  // The batch waited for the shared stream: earlier row copies have landed.
  if (!items.empty())
    for (const auto& r : requests)
      r.session->logits_pending_ = false;
  const auto after = meter ? BatchClock::now() : BatchClock::time_point{};
  // ForwardBatch owns these spans until the next target pass. Only a
  // successful verifier can stage a chain's committed prefix.
  std::array<std::span<const float>, 8> staged{};
  const bool inject = requests.front().session->model_->dflash_inject_;
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (inject)
      pending[i].staged_features = &staged[i];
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
    session.logits_partial_ = false;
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
  // A future request can use a different sampler. Never hand off a
  // cached prediction, including when this step exhausted its budget.
  for (const auto& r : requests) {
    if (!r.outcome->completed || r.result->stop ||
        r.result->tokens.size() >= r.max_tokens)
      r.session->frontier_token_ = -1;
  }
  // Rollback work and the pinned downloads share exec.stream(). Never
  // publish a completed batch if that stream reports a deferred failure.
  if (std::ranges::any_of(
          requests, [](const auto& r) { return r.session->logits_pending_; })) {
    if (hipStreamSynchronize(exec.stream()) != hipSuccess) {
      for (const auto& r : requests) {
        r.outcome->completed = false;
        r.outcome->error = "batched frontier synchronization failed";
        r.session->DFlashDesync("frontier-sync");
        r.session->valid_ = false;
      }
      AssignError(error_msg, "batched frontier synchronization failed");
      return false;
    }
    for (const auto& r : requests)
      r.session->logits_pending_ = false;
    static const bool reported = [] {
      std::fprintf(stderr, "SUPERROC_FN_BATCH_FRONTIER shared drain\n");
      return true;
    }();
    (void)reported;
  }
  if (inject) {
    std::array<DFlashBridge::BatchAppendRow, 8> rows{};
    std::array<std::size_t, 8> indices{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (staged[i].empty())
        continue;
      const auto& r = requests[i];
      auto& session = *r.session;
      if (!r.outcome->completed || session.session_->Cancelled()) {
        session.DFlashDesync("interrupted-append");
        continue;
      }
      // The stored rows; a request's last token can be left out of them.
      const auto n =
          static_cast<std::uint32_t>(session.tokens_.size() - pending[i].base);
      indices[count] = i;
      rows[count++] = {session.dflash_.get(), staged[i], pending[i].base, n};
    }
    if (count) {
      std::string error;
      const bool ok =
          DFlashBridge::AppendBatch(std::span(rows).first(count), &error);
      if (!ok)
        std::fprintf(stderr, "FN_DFLASH_BATCH append error: %s\n",
                     error.c_str());
      for (std::size_t j = 0; j < count; ++j) {
        const auto& r = requests[indices[j]];
        auto& session = *r.session;
        if (!ok) {
          session.DFlashDesync("batch-append");
          continue;
        }
        session.dflash_hash_ =
            DFlashHashExtend(session.dflash_hash_,
                             std::span<const std::int32_t>(r.result->tokens)
                                 .first(rows[j].rows));
        session.dflash_pos_ += rows[j].rows;
      }
    }
  }
  const bool used_lookup =
      std::ranges::any_of(pending, [](const auto& p) { return p.lookup != 0; });
  // A partially filled round and the following catch-up are atypical.
  const auto bridges =
      std::ranges::count_if(pending, [](const auto& p) { return p.dflash; });
  if (bridges) {
    static const bool trace =
        MtpFlagEnabled(core::GetEnv("SUPERROC_FN_COPY_TRACE"));
    if (trace) {
      unsigned accepted = 0, proposed = 0;
      for (std::size_t i = 0; i < requests.size(); ++i) {
        if (!pending[i].dflash || !requests[i].outcome->completed)
          continue;
        proposed += pending[i].dflash_drafts;
        const auto n = requests[i].result->tokens.size();
        if (n)
          accepted += n - 1;
      }
      std::fprintf(
          stderr,
          "FN_DFLASH_BATCH width=%zu bridges=%zu proposed=%u accepted=%u\n",
          requests.size(), std::size_t(bridges), proposed, accepted);
    }
  }
  if (meter && items.size() == requests.size()) {
    const auto end = BatchClock::now();
    unsigned emitted = 0;
    for (const auto& r : requests)
      if (r.outcome->completed)
        emitted += r.result->tokens.size();
    const auto us = [](auto dt) {
      return std::chrono::duration<double, std::micro>(dt).count();
    };
    std::fprintf(stderr,
                 "FN_BATCH_TIME n=%zu rows=%u kept=%u prep=%.1f target=%.1f "
                 "finish=%.1f\n",
                 items.size(), unsigned(offset), emitted,
                 us(before - cycle_start), us(after - before), us(end - after));
  }
  if (used_lookup || partial_plan || bridges)
    policy.SkipCycle();
  if (!used_lookup && !partial_plan && !bridges && batch_drafts &&
      items.size() == requests.size() &&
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
    items.push_back({r.session->session_.get(),
                     {&r.token, 1},
                     false,
                     r.session->dflash_sync_ && !r.session->dflash_slow_});
  }
  if (!exec.ForwardBatch(items, error_msg))
    return false;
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
      session.logits_partial_ = false;
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      session.DFlashAppendCommitted(session.hidden_base_,
                                    {&requests[i].token, 1});
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

}  // namespace superroc::models::qwen38_flash_next
