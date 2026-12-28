#include "src/cli/serve/ling3_text_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/native_messages.hpp"
#include "src/core/canonical.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/image.hpp"
#include "src/core/text/content_spans.hpp"
#include "src/models/ling3/chat_template.hpp"
#include "src/models/ling3/mtp_gpu.hpp"
#include "src/models/ling3/vision_tower.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace superroc::server {
namespace {

namespace lgchat = superroc::models::ling3::chat;

/// Stability identity for a saved Ling continuation. The recurrent state and
/// the MLA latent cache are both layout-sensitive, so this covers the model
/// family, the tokenizer, the template and the payload version.
/// v2: an image's rows and columns are counted from its middle and the text
/// after it goes on one position later; an older state with an image in it
/// holds other rotations and must not be continued.
constexpr std::string_view kLing3StateAbi = "ling3-bailingmoe3-session-v2";
constexpr std::uint32_t kLing3PayloadVersion = 2;

bool IsLing3Sha256Hex(std::string_view value) noexcept {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

/// Restart-safe identity of a saved Ling session image: every input that
/// changes what the image means or where a restored sequence's next prompt
/// pass starts. Kernel routes are left out, as in the other identities.
std::vector<std::uint8_t> Ling3CompatibilityIdentity(
    const models::ling3::Model& model, std::string_view artifact_fingerprint,
    std::string_view vision_fingerprint, std::uint32_t max_context) {
  if (!IsLing3Sha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Ling-3 disk cache requires an artifact fingerprint");
  }
  if (!vision_fingerprint.empty() && !IsLing3Sha256Hex(vision_fingerprint)) {
    throw std::invalid_argument(
        "Ling-3 disk cache requires a vision sidecar fingerprint");
  }
  const bool batch =
      models::ling3::PrefillBatchEnabled() && model.PrefersBatchPrefill();
  const std::uint32_t chunk = batch ? models::ling3::PrefillBatchChunk()
                                    : models::ling3::Session::kPrefillChunk;
  std::ostringstream identity;
  identity << "schema=superroc-text-continuation-v2\n"
           << "model_kind=ling3-bailingmoe3\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=ling3-bailing-v3-compiled-v1\n"
           << "state_abi=" << kLing3StateAbi << '\n'
           << "payload_layout=ling3-session-image-l3ss-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "prefill_batch=" << (batch ? "on" : "off") << '\n'
           << "prefill_chunk_tokens=" << chunk << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  if (vision_fingerprint.empty()) {
    identity << "vision=none\n";
  } else {
    identity << "vision_artifact_id=" << core::kGgufIdentityScheme << ':'
             << vision_fingerprint << '\n';
  }
  if (models::ling3::mtp::SpeculativeEnabled()) {
    const char* nmax = std::getenv("LING3_MTP_NMAX");
    identity << "draft_backend=ling3-mtp-v1\n"
             << "draft_max_tokens="
             << (nmax != nullptr && nmax[0] != '\0' ? nmax : "default") << '\n'
             << "draft_sampled="
             << (models::ling3::mtp::MtpSampledEnabled() ? "on" : "off")
             << '\n';
  } else {
    identity << "draft_backend=none\n";
  }
  if (::superroc::core::CanonicalCacheOn())
    identity << "prompt_cache=canonical-v1\n";
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

struct LingImagePlan final : TextPromptContext {
  std::vector<std::vector<std::uint8_t>> rgb;
  std::vector<int> width;
  std::vector<int> height;
  std::vector<std::pair<int, int>> grids;
  models::ling3::vision::PreparedPrompt prepared;
};

}  // namespace

TextRunnerMeasuredResources Ling3RunnerState::MeasuredResources()
    const noexcept {
  TextRunnerMeasuredResources r;
  r.per_request_state_bytes = session_ ? session_->AllocatedBytes() : 0;
  return r;
}

void Ling3RunnerState::Invalidate() noexcept {
  vision_.reset();
  mtp_draft_latched_ = false;
  if (session_) {
    session_->Reset();
    position_ = 0;
  }
}

Ling3TextRunner::Ling3TextRunner(
    std::shared_ptr<models::ling3::Model> model, std::uint32_t max_context,
    std::string artifact_fingerprint,
    std::shared_ptr<models::ling3::vision::VisionTower> vision,
    std::string vision_fingerprint)
    : model_(std::move(model)),
      max_context_(max_context != 0 ? max_context : model_->MaxContext()),
      vision_(std::move(vision)) {
  if (artifact_fingerprint.empty()) {
    return;
  }
  // The disk tier stores the RAM snapshot's session image, which only the
  // ROCm backend produces.
  if (model_->backend() != models::ling3::BackendKind::kRocm) {
    throw std::invalid_argument("Ling-3 disk cache needs the ROCm backend");
  }
  if (vision_ != nullptr && vision_fingerprint.empty()) {
    throw std::invalid_argument(
        "Ling-3 disk cache with a vision sidecar needs its fingerprint");
  }
  persistence_ = TextRunnerPersistenceDescriptor{
      .compatibility_identity = Ling3CompatibilityIdentity(
          *model_, artifact_fingerprint,
          vision_ != nullptr ? vision_fingerprint : std::string{},
          max_context_),
      .payload_version = kLing3PayloadVersion,
  };
}

Ling3TextRunner::~Ling3TextRunner() = default;

TextRunnerDescriptor Ling3TextRunner::Descriptor() const {
  TextRunnerDescriptor d;
  d.model_id = model_->ModelName();
  d.state_abi = std::string(kLing3StateAbi);
  d.max_context = max_context_;
  d.capabilities.incremental_prefill = true;
  // The snapshot family is implemented below on the session's host-side
  // save / restore: the scheduler keeps an immutable snapshot at the end of
  // a prompt, and a repeated prompt (a strict prefix of the live sequence,
  // which the recurrent state cannot be cut back to) restores it.
  const bool can_snapshot =
      model_->backend() == models::ling3::BackendKind::kRocm;
  d.capabilities.snapshot = can_snapshot;
  d.capabilities.fork = can_snapshot;
  // Every copy is a host buffer of its own: dropping one frees its memory.
  d.capabilities.snapshot_device_copies = can_snapshot;
  // Prompt-prefix reuse was turned OFF while speculative decoding is on,
  // because a speculative step advances the runner position by 1..n per
  // scheduler step and the reuse path validates that position against
  // prompt+generated on the NEXT request. With SUPERROC_LING3_MTP_CACHE=1 it is
  // kept ON: Ling's reuse is a LIVE continuation of the same Session, so the
  // MTP head's latent cache, its window flags and pending_h_ travel with the
  // trunk at the same position and come back with the leased prefix -- nothing
  // is copied or restored. The position the runner records after a speculative
  // step is now exactly the committed history (Session::EvaluateSpeculative
  // appends every emitted token and the stop-token rewind keeps the trunk at
  // that same length), so the checkpoint validation holds. A prefix whose head
  // state did NOT travel with it is caught in PreparePrefixReuse, which latches
  // drafting off rather than drafting on stale rows. Without the switch, reuse
  // stays off while drafting is on, exactly as before.
  d.capabilities.prefix_reuse = !models::ling3::mtp::SpeculativeEnabled() ||
                                models::ling3::mtp::MtpCacheEnabled();
  // The scheduler only calls DecodeStep -- the hook the MTP
  // head implements -- when this capability is advertised. Left false by
  // default, so the default build decodes one token at a time exactly as
  // before. batched_multi_token_decode stays false: this runner does not
  // override DecodeBatch, and advertising it would let the scheduler take a
  // path that has no implementation here.
  d.capabilities.multi_token_decode = models::ling3::mtp::SpeculativeEnabled();
  // Ling's non-stream decode is the exact concatenation of the per-token
  // pieces this runner publishes: LingTokenizer::Decode is
  // `out += TokenText(t)` per token (src/models/ling3/tokenizer.cpp),
  // and every published piece below is model_->TokenText(...) -- the same
  // function. A multi-byte UTF-8 scalar can split across two pieces (byte-
  // level BPE), but both paths join the identical per-token bytes, so the
  // incremental stream is exact and stop sequences can match on it.
  d.capabilities.incremental_text_is_exact = true;
  // The disk tier (--cache-disk) rides the snapshot family above, so it is
  // offered only where that exists; ValidateRunner refuses persistence
  // without snapshot and fork.
  if (can_snapshot) {
    d.persistence = persistence_;
  }
  return d;
}

TextRunnerResourceClaim Ling3TextRunner::ResourceClaim() const {
  TextRunnerResourceClaim c;
  std::size_t resident = model_->ResidentBytes();
  std::size_t scratch = model_->DeferredScratchBytes();
  if (vision_) {
    resident += vision_->HostBytes();
    scratch += vision_->ScratchBytes();
  }
  c.resident_weights_bytes = resident;
  // 0 made ValidateRunner throw "request-state claim exceeds
  // state capacity" (capacity / per_request = 0 < 1 state). std::nullopt = "not
  // yet measurable": the pool skips the check and CreateState fails loudly if
  // memory is really short.
  c.state_capacity_bytes = std::nullopt;
  // SessionBytes is a constant placeholder (the device state is not counted
  // there), so the claim stays "not yet measurable" like the state capacity:
  // the pool reconciles snapshot restores against this claim, and the real
  // session bytes (MeasuredResources) are far above the placeholder.
  c.per_request_state_bytes = std::nullopt;
  c.temporary_scratch_bytes = scratch;
  // The copies are host buffers of their own, so free memory limits them. With
  // little of it, eight conversations of 3,200 tokens stay.
  ClaimHostSnapshots(c, 8 * model_->SessionSnapshotBytesAt(3200));
  c.requires_device_runtime_lock =
      model_->backend() == models::ling3::BackendKind::kRocm;
  return c;
}

std::vector<TextExecutionPlan> Ling3TextRunner::SupportedPlans() const {
  std::vector<TextExecutionPlan> plans;
  plans.push_back(TextExecutionPlan{TextExecutionPlanKind::kSerial, 1});
  return plans;
}

std::shared_ptr<const sampling::ConstraintVocabulary>
Ling3TextRunner::BuildConstraintVocabulary() const {
  return std::make_shared<const sampling::ConstraintVocabulary>(
      model_->tokenizer().Size(), [this](std::uint32_t id) {
        const auto token = static_cast<std::int32_t>(id);
        return sampling::ConstraintVocabulary::Piece{
            model_->TokenText(token), model_->IsStopToken(token)};
      });
}

std::uint32_t Ling3TextRunner::VocabularySize() const {
  return model_->tokenizer().Size();
}

std::vector<TextRunnerToken> Ling3TextRunner::Tokenize(
    std::string_view text) const {
  const auto ids = model_->tokenizer().Encode(text);
  return std::vector<TextRunnerToken>(ids.begin(), ids.end());
}

std::vector<TextRunnerToken> Ling3TextRunner::TokenizeText(
    std::string_view text) const {
  const auto ids = model_->tokenizer().Encode(text, /*add_bos=*/false,
                                              /*parse_special=*/false);
  return std::vector<TextRunnerToken>(ids.begin(), ids.end());
}

TextGenerationBackend::InitialOutputState Ling3TextRunner::InitialOutputState(
    const ChatRequest& request) const {
  // The thinking-on generation prompt ends in an open <think>, so the reply
  // starts in reasoning and the API surface routes that text to
  // reasoning_content until the block closes. Off keeps the base runner's
  // auto state.
  return !ThinkingTurnedOff(request)
             ? TextGenerationBackend::InitialOutputState::kReasoning
             : TextGenerationBackend::InitialOutputState::kAuto;
}

std::optional<std::vector<TextRunnerToken>> Ling3TextRunner::RenderAndTokenize(
    const ChatRequest& request) const {
  std::vector<lgchat::Message> messages;
  messages.reserve(request.messages.size());
  for (const auto& m : request.messages)
    messages.push_back(NativeMessage<lgchat::Message>(m));

  std::vector<lgchat::Tool> tools;
  tools.reserve(request.tools.size());
  for (const auto& t : request.tools) {
    lgchat::Tool tool;
    tool.name = t.name;
    tool.description = t.description;
    // definition_json preserves the client's field order; fall back to the
    // structured fields when the client did not supply it.
    tool.parameters_json = t.parameters_json.empty() ? "{}" : t.parameters_json;
    tools.push_back(std::move(tool));
  }

  std::string error;
  // SR-03: client text must never become a control token. The renderer
  // records the byte range of every piece of client text; a range that
  // overlaps a special spelling is encoded with special parsing off.
  // Ordinary prompts encode exactly as before (see content_spans.hpp).
  std::vector<core::TextSpan> spans;
  auto rendered =
      lgchat::RenderChat(messages, tools,
                         /*enable_thinking=*/
                         !ThinkingTurnedOff(request),
                         /*add_generation_prompt=*/true, &error, &spans);
  if (!rendered.has_value()) {
    return std::nullopt;
  }
  const models::ling3::LingTokenizer& tokenizer = model_->tokenizer();
  const auto ids = core::EncodeWithContentSpans<std::int32_t>(
      *rendered, spans, tokenizer.SpecialSpellings(),
      [&](std::size_t /*offset*/, std::string_view piece, bool parse_special) {
        return tokenizer.Encode(piece, /*add_bos=*/false, parse_special);
      });
  return std::vector<TextRunnerToken>(ids.begin(), ids.end());
}

std::string Ling3TextRunner::Decode(
    std::span<const TextRunnerToken> tokens) const {
  const std::vector<std::int32_t> ids(tokens.begin(), tokens.end());
  return model_->tokenizer().Decode(ids);
}

std::unique_ptr<TextRunnerState> Ling3TextRunner::CreateState() const {
  std::string error;
  auto session = model_->CreateSession(core::SessionMode::kAutoregressive,
                                       max_context_, &error);
  if (!session) {
    throw std::runtime_error("ling3: cannot create a session: " + error);
  }
  return std::make_unique<Ling3RunnerState>(std::move(session));
}

TextPrefillStep Ling3TextRunner::Prefill(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens) const {
  Ling3RunnerState& s = RequireLing3State(state);
  models::ling3::Session& session = s.session();

  if (offset == 0) {
    session.Reset();
    s.set_position(0);
    // A fresh sequence: nothing was reused, so a stale-state latch from an
    // earlier request must not keep drafting off for this one.
    s.set_mtp_draft_latched(false);
    // Reset drops the M-RoPE arm. A cache miss prefills from the start, so the
    // image rows and the position table have to be published again before the
    // first embedding lookup.
    if (const auto* vis = s.Vision()) {
      session.BindVision(*vis);
    }
  } else if (offset != session.Position()) {
    throw std::logic_error(
        "ling3: prefill offset does not match the session position");
  }

  // Prefill in ForwardBatch chunks (up to the batch chunk
  // cap) when the model supports it; LING3_PREFILL_BATCH=0 falls back to the
  // token-at-a-time path (the decode step, unchanged).
  const bool use_batch =
      models::ling3::PrefillBatchEnabled() && model_->PrefersBatchPrefill();
  const std::size_t cap =
      use_batch ? std::min<std::size_t>(max_input_tokens,
                                        models::ling3::PrefillBatchChunk())
                : std::min<std::size_t>(max_input_tokens,
                                        models::ling3::Session::kPrefillChunk);
  const std::size_t end = std::min(prompt.size(), offset + cap);
  if (use_batch) {
    for (std::size_t i = offset; i < end;) {
      const std::size_t take = std::min<std::size_t>(cap, end - i);
      std::vector<std::int32_t> chunk(
          prompt.begin() + static_cast<std::ptrdiff_t>(i),
          prompt.begin() + static_cast<std::ptrdiff_t>(i + take));
      std::string error;
      // Only the chunk that ends the prompt has its logits read (the
      // decode below); Session::EvaluateBatch skips the LM head for the
      // others.
      const bool last_chunk = end == prompt.size();
      if (!session.EvaluateBatch(chunk, &error, last_chunk)) {
        std::fprintf(stderr,
                     "LS4 Prefill: EvaluateBatch failed: %s (n=%zu pos=%u)\n",
                     error.c_str(), take, session.Position());
        throw std::runtime_error("ling3 prefill failed: " + error);
      }
      i += take;
    }
  } else {
    for (std::size_t i = offset; i < end; ++i) {
      std::string error;
      if (!session.Evaluate(static_cast<std::int32_t>(prompt[i]), &error)) {
        std::fprintf(stderr, "LS4 Prefill: Evaluate failed: %s\n",
                     error.c_str());
        throw std::runtime_error("ling3 prefill failed: " + error);
      }
    }
  }
  s.set_position(session.Position());

  TextPrefillStep step;
  step.consumed_tokens = end - offset;
  // Decode-ready only at the prompt frontier: the scheduler requires
  // decode_ready == (offset + consumed == prompt.size()). The old "any token
  // evaluated" rule made every prompt longer than kPrefillChunk
  // (16) fail with "text runner returned an inconsistent prefill boundary" --
  // i.e. every /v1/chat/completions request (the chat template alone is > 16
  // tokens).
  step.decode_ready =
      end == prompt.size() && end > offset && !session.Logits().empty();
  return step;
}

TextDecodeSelection Ling3TextRunner::SelectNext(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  Ling3RunnerState& s = RequireLing3State(state);
  const auto logits = s.session().Logits();
  if (logits.empty()) {
    std::fprintf(stderr, "LS4 SelectNext: no logits (pos=%u)\n",
                 RequireLing3State(state).session().Position());
    throw std::runtime_error("ling3: SelectNext with no logits");
  }
  // A deferred draw (a sampled block's residual correction or bonus) belongs
  // to the previous block's target row: Sample returns it here, and it must
  // not be recomputed from these logits. Its report rides along.
  const auto deferred = sampler.pending_sample();
  const auto token = static_cast<TextRunnerToken>(sampler.Sample(logits));
  if (s.stop_at_eos() &&
      model_->IsStopToken(static_cast<std::int32_t>(token))) {
    return TextDecodeSelection{true, 0, {}};
  }
  std::optional<sampling::CapturedTokenLogprobs> logprobs;
  if (sampler.logprobs_enabled()) {
    const auto top_n = sampler.logprobs_top_n();
    if (deferred && deferred->logprobs &&
        deferred->token == static_cast<sampling::TokenId>(token)) {
      logprobs = *deferred->logprobs;
    } else {
      logprobs = sampler.CaptureLogprobs(
          logits, static_cast<sampling::TokenId>(token), top_n);
    }
    logprobs->text = model_->TokenText(static_cast<std::int32_t>(token));
  }
  return TextDecodeSelection{
      false, token, model_->TokenText(static_cast<std::int32_t>(token)),
      std::move(logprobs)};
}

std::optional<TextDecodeSelection> Ling3TextRunner::PreviewFirstToken(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  // SelectNext only samples the logits the prompt's last forward left in the
  // session; it advances nothing, and `sampler` is the scheduler's copy.
  return SelectNext(state, sampler);
}

void Ling3TextRunner::Advance(TextRunnerState& state,
                              TextRunnerToken token) const {
  Ling3RunnerState& s = RequireLing3State(state);
  std::string error;
  if (!s.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
    throw std::runtime_error("ling3 advance failed: " + error);
  }
  s.set_position(s.session().Position());
}

TextDecodeStep Ling3TextRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  // The first token is always the model's own sample of the current logits,
  // exactly as SelectNext does it.
  const auto first = SelectNext(state, sampler);
  if (first.stop) {
    return TextDecodeStep{.selections = {},
                          .draft_tokens = 0,
                          .draft_accepted_tokens = 0,
                          .stop = true};
  }

  Ling3RunnerState& s = RequireLing3State(state);
  auto& session = s.session();

  // Only speculate when the whole block fits in what is left of the budget. The
  // extra tokens are already consumed by the time this returns, so returning
  // more than the budget would silently drop text -- the tail of a request must
  // decode one token at a time. The live draft length is what the engine will
  // really draft (LING3_MTP_NMAX); the Session's stored policy is the compile-
  // time default and can be shorter.
  const int n_max = session.SpecDraftLength();
  const bool have_room = max_tokens >= static_cast<std::size_t>(n_max) + 1;
  // Greedy requests draft against the target's argmax (byte-identical text).
  // An MTP head serves them directly; everything else that is not plain
  // temperature sampling -- penalties, a grammar, a reasoning budget, loop
  // guard or word ban, a forced token -- would emit tokens the sampler never
  // chose, so those take the one-token path and never draft.
  const bool greedy = sampler.config().can_use_unmodified_argmax() &&
                      !sampler.LoopGuardCanForce();
  // A sampled request (temperature > 0, nothing else) drafts and verifies by
  // lossless rejection sampling behind SUPERROC_LING3_MTP_SAMPLED=1: every
  // emitted token is drawn from the target's own distribution on its row,
  // so the text has exactly the plain-sampled distribution.
  const auto& config = sampler.config();
  const bool sampled = !greedy && models::ling3::mtp::MtpSampledEnabled() &&
                       config.uses_random_sampling() &&
                       !config.penalties_enabled() && !config.shapes_rows() &&
                       config.reasoning_budget == nullptr &&
                       config.reasoning_loop_guard == nullptr &&
                       config.reasoning_word_ban == nullptr &&
                       !sampler.ForcedToken().has_value();
  // A short answer does not probe an unproven depth. Position() here is
  // the prompt length; max_tokens is what is left of this step's budget.
  const bool depth_ok = models::ling3::mtp::DepthDraftOk(
      static_cast<int>(session.Position()), static_cast<int>(max_tokens));
  // mtp_draft_latched: a reused prefix arrived without coherent MTP head
  // state (PreparePrefixReuse), so this request decodes one token at a time
  // rather than drafting on rows that do not belong to its history. Text is
  // unchanged -- the plain path is the reference.
  if (!models::ling3::mtp::SpeculativeEnabled() || (!greedy && !sampled) ||
      !have_room || !depth_ok || s.mtp_draft_latched()) {
    Advance(state, first.token);
    return TextDecodeStep{.selections = {first}};
  }

  // The sampled verify works on a copy: it accepts drafts tentatively and
  // leaves the next selection's draw in it. Only the RNG and that draw go
  // back to the request's sampler; the scheduler accepts the published tokens
  // into that itself, once.
  std::optional<sampling::SamplerState> working;
  models::ling3::mtp::SampledVerify verify;
  if (sampled) {
    working.emplace(sampler);
    verify.sampler = &*working;
    verify.top_k = models::ling3::mtp::MtpSampledTopK();
  }

  const std::size_t before = session.SpecStats().drafted_total;
  std::vector<std::int32_t> consumed;
  std::string error;
  if (!session.EvaluateSpeculative(static_cast<std::int32_t>(first.token),
                                   &consumed, &error,
                                   sampled ? &verify : nullptr)) {
    std::fprintf(stderr,
                 "LS4 DecodeStep: EvaluateSpeculative failed: %s "
                 "(pos=%u tokens=%zu)\n",
                 error.c_str(), session.Position(), consumed.size());
    throw std::runtime_error("ling3 speculative advance failed: " + error);
  }
  s.set_position(session.Position());
  if (sampled && verify.verified) {
    sampler.CopyDrawStateFrom(*working);
  }

  const std::size_t drafted_now = session.SpecStats().drafted_total - before;

  TextDecodeStep step;
  step.selections.push_back(first);
  step.stop = false;
  if (sampled && sampler.logprobs_enabled() &&
      verify.row_logprobs.size() + 1 != consumed.size()) {
    throw std::runtime_error(
        "ling3 sampled verify: logprobs do not match the accepted drafts");
  }
  for (std::size_t i = 1; i < consumed.size(); ++i) {
    const auto t = static_cast<TextRunnerToken>(consumed[i]);
    if (s.stop_at_eos() && model_->IsStopToken(consumed[i])) {
      // A stop token inside an accepted block ends the request here. The
      // remaining accepted tokens were still consumed by the model -- that is
      // what the non-speculative path would have done too -- but they are not
      // emitted.
      step.stop = true;
      break;
    }
    std::optional<sampling::CapturedTokenLogprobs> extra_logprobs;
    if (sampler.logprobs_enabled()) {
      if (sampled) {
        // The target's report for the row that judged this draft.
        extra_logprobs = std::move(verify.row_logprobs[i - 1]);
      } else {
        // Greedy MTP tokens bypass the sampler, so there is no distribution
        // to quote: report a placeholder per token, only when armed, so
        // streaming and non-streaming stay parallel.
        extra_logprobs = sampling::CapturedTokenLogprobs{
            .token = static_cast<sampling::TokenId>(t),
            .logprob = std::numeric_limits<double>::quiet_NaN(),
            .text = model_->TokenText(consumed[i])};
      }
      extra_logprobs->text = model_->TokenText(consumed[i]);
    }
    step.selections.push_back(TextDecodeSelection{
        false, t, model_->TokenText(consumed[i]), std::move(extra_logprobs)});
  }
  // `drafted_now` counts what the head produced; the accepted ones are the
  // selections after the first that we actually emitted.
  step.draft_rounds = drafted_now > 0 ? 1 : 0;
  step.draft_tokens = drafted_now;
  step.draft_accepted_tokens = consumed.empty() ? 0 : consumed.size() - 1;
  return step;
}

std::size_t Ling3TextRunner::CheckpointPosition(
    const TextRunnerState& state) const {
  return RequireLing3State(state).session().Position();
}

namespace {
/// Immutable host-side continuation: the session image at `position`.
struct Ling3RunnerSnapshot final : public TextRunnerSnapshot {
  Ling3RunnerSnapshot(std::shared_ptr<models::ling3::Model> model,
                      std::vector<std::uint8_t> bytes, std::uint32_t position)
      : model(std::move(model)), bytes(std::move(bytes)), position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return bytes.size();
  }

  std::shared_ptr<models::ling3::Model> model;
  std::vector<std::uint8_t> bytes;
  std::uint32_t position{0};
};
}  // namespace

std::size_t Ling3TextRunner::SnapshotPayloadBytes(
    const TextRunnerState& state) const {
  return RequireLing3State(state).session().SnapshotBytes();
}

std::optional<std::size_t> Ling3TextRunner::SavedConversationBytes(
    std::size_t tokens, const TextRunnerState*) const {
  return model_->SessionSnapshotBytesAt(static_cast<std::uint32_t>(tokens));
}

std::unique_ptr<TextRunnerSnapshot> Ling3TextRunner::Snapshot(
    const TextRunnerState& state) const {
  const auto& session = RequireLing3State(state).session();
  std::vector<std::uint8_t> bytes;
  std::string error;
  if (!session.SaveSnapshot(bytes, &error)) {
    throw std::runtime_error("ling3 snapshot failed: " + error);
  }
  return std::make_unique<Ling3RunnerSnapshot>(model_, std::move(bytes),
                                               session.Position());
}

void Ling3TextRunner::RestoreOrFork(TextRunnerState& state,
                                    const TextRunnerSnapshot& snapshot) const {
  const auto* ling_snapshot =
      dynamic_cast<const Ling3RunnerSnapshot*>(&snapshot);
  if (ling_snapshot == nullptr || ling_snapshot->model.get() != model_.get() ||
      ling_snapshot->bytes.empty()) {
    throw std::invalid_argument("ling3 snapshot does not belong to this model");
  }
  Ling3RunnerState& s = RequireLing3State(state);
  models::ling3::Session& session = s.session();
  std::string error;
  if (!session.RestoreSnapshot(ling_snapshot->bytes, &error)) {
    throw std::runtime_error("ling3 snapshot restore failed: " + error);
  }
  // The image rows and the M-RoPE position table are per request: publish
  // them again, as a prefill from position 0 does.
  if (const auto* vis = s.Vision()) {
    session.BindVision(*vis);
  }
  s.set_position(session.Position());
  // The MTP head is not part of the image, so this sequence must not draft.
  s.set_mtp_draft_latched(models::ling3::mtp::SpeculativeEnabled());
}

std::size_t Ling3TextRunner::PersistentSnapshotPayloadBytes(
    const TextRunnerSnapshot& snapshot) const {
  const auto* ling_snapshot =
      dynamic_cast<const Ling3RunnerSnapshot*>(&snapshot);
  if (ling_snapshot == nullptr || ling_snapshot->model.get() != model_.get() ||
      ling_snapshot->bytes.empty()) {
    throw std::invalid_argument(
        "ling3 persistent snapshot does not belong to this model");
  }
  return ling_snapshot->bytes.size();
}

std::size_t Ling3TextRunner::SerializePersistentSnapshot(
    const TextRunnerSnapshot& snapshot,
    std::span<std::uint8_t> destination) const {
  const std::size_t bytes = PersistentSnapshotPayloadBytes(snapshot);
  if (destination.size() != bytes) {
    throw std::invalid_argument(
        "ling3 persistent snapshot serialization failed");
  }
  std::memcpy(destination.data(),
              static_cast<const Ling3RunnerSnapshot&>(snapshot).bytes.data(),
              bytes);
  return bytes;
}

void Ling3TextRunner::StreamPersistentSnapshot(
    const TextRunnerSnapshot& snapshot, const SnapshotSink& sink) const {
  (void)PersistentSnapshotPayloadBytes(snapshot);
  sink(static_cast<const Ling3RunnerSnapshot&>(snapshot).bytes);
}

void Ling3TextRunner::RestorePersistentSnapshot(
    TextRunnerState& state, std::span<const std::uint8_t> payload) const {
  Ling3RunnerState& s = RequireLing3State(state);
  models::ling3::Session& session = s.session();
  std::string error;
  if (payload.empty() || !session.RestoreSnapshot(payload, &error)) {
    s.Invalidate();
    throw std::runtime_error("ling3 persistent snapshot restore failed: " +
                             error);
  }
  const std::uint32_t position = session.Position();
  if (position == 0 || position > max_context_) {
    s.Invalidate();
    throw std::runtime_error(
        "ling3 persistent snapshot restored an invalid position");
  }
  // As RestoreOrFork: the image rows are per request, and the MTP head is
  // not in the image, so this sequence must not draft.
  if (const auto* vis = s.Vision()) {
    session.BindVision(*vis);
  }
  s.set_position(position);
  s.set_mtp_draft_latched(models::ling3::mtp::SpeculativeEnabled());
}

void Ling3TextRunner::PreparePrefixReuse(
    TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
  Ling3RunnerState& s = RequireLing3State(state);
  models::ling3::Session& session = s.session();
  // This hook only matters when reuse and drafting are both on. Without the
  // switch the scheduler never leases a prefix while drafting is on; with
  // drafting off nothing drafts regardless.
  if (!models::ling3::mtp::SpeculativeEnabled() ||
      !models::ling3::mtp::MtpCacheEnabled()) {
    s.set_mtp_draft_latched(false);
    return;
  }
  // Ling's prefix reuse is a LIVE continuation: the leased state IS this
  // Session, so the head's latent cache, its window flags and pending_h_ are
  // already at the prefix's position -- there is nothing to restore, only to
  // verify. Both halves must agree with the leased prefix: the trunk/recorded
  // position is the prefix length, and the head state is coherent at it.
  const bool coherent =
      session.Position() == prefix.size() && session.MtpStateCoherent();
  if (coherent) {
    if (s.mtp_draft_latched()) {
      std::fprintf(stderr,
                   "LING3_MTP_CACHE head=coherent pos=%u prefix=%zu draft=on\n",
                   session.Position(), prefix.size());
    }
    s.set_mtp_draft_latched(false);
    return;
  }
  if (!s.mtp_draft_latched()) {
    std::fprintf(stderr,
                 "LING3_MTP_CACHE head=stale pos=%u prefix=%zu draft=off "
                 "(reused prefix has no coherent MTP head state)\n",
                 session.Position(), prefix.size());
  }
  s.set_mtp_draft_latched(true);
}

Ling3RunnerState& RequireLing3State(TextRunnerState& state) {
  auto* s = dynamic_cast<Ling3RunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Ling-3.0-flash");
  }
  return *s;
}

const Ling3RunnerState& RequireLing3State(const TextRunnerState& state) {
  const auto* s = dynamic_cast<const Ling3RunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Ling-3.0-flash");
  }
  return *s;
}

namespace {

void HashImage(crypto::Sha256Hasher& hasher, int width, int height,
               std::span<const std::uint8_t> pixels) {
  const std::uint32_t w = static_cast<std::uint32_t>(width);
  const std::uint32_t h = static_cast<std::uint32_t>(height);
  const std::uint8_t wh[8] = {
      static_cast<std::uint8_t>(w),       static_cast<std::uint8_t>(w >> 8),
      static_cast<std::uint8_t>(w >> 16), static_cast<std::uint8_t>(w >> 24),
      static_cast<std::uint8_t>(h),       static_cast<std::uint8_t>(h >> 8),
      static_cast<std::uint8_t>(h >> 16), static_cast<std::uint8_t>(h >> 24)};
  hasher.Update(wh);
  hasher.Update(pixels);
}

}  // namespace

std::optional<TextPreparedPrompt> Ling3TextRunner::PreparePrompt(
    const ChatRequest& request) const {
  bool any_image = false;
  for (const auto& message : request.messages) {
    if (!message.images.empty())
      any_image = true;
  }
  if (!any_image)
    return TextModelRunner::PreparePrompt(request);
  if (!vision_) {
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  }

  // A few bytes of a file can hold a large picture: add up the sizes in the
  // headers before the first picture takes memory.
  std::size_t image_tokens = 0;
  for (const auto& message : request.messages) {
    for (const auto& image : message.images) {
      if (!image.bytes || image.bytes->empty())
        throw std::invalid_argument("image part is empty");
      const auto size = models::qwen::vision::ResizedImageSize(
          core::ReadImageSize(*image.bytes));
      image_tokens += std::size_t{size.width / 32} * (size.height / 32);
      if (image_tokens > max_context_)
        throw std::length_error(std::string(tokenization::kTooManyImageTokens));
    }
  }

  auto plan = std::make_shared<LingImagePlan>();
  std::vector<lgchat::Message> messages;
  messages.reserve(request.messages.size());
  for (const auto& message : request.messages) {
    if (!message.images.empty() &&
        message.role != tokenization::ChatRole::kUser) {
      throw std::invalid_argument("Ling-VL images belong on user messages");
    }
    std::vector<const tokenization::ChatMessage::ImagePart*> parts;
    parts.reserve(message.images.size());
    for (const auto& image : message.images)
      parts.push_back(&image);
    std::sort(parts.begin(), parts.end(), [](const auto* a, const auto* b) {
      return a->offset < b->offset;
    });
    std::string content = tokenization::TextWithInstructions(message);
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
      const auto& image = **it;
      if (!image.bytes || image.bytes->empty()) {
        throw std::invalid_argument("image part is empty");
      }
      if (image.offset > content.size()) {
        throw std::invalid_argument("image offset is outside the message");
      }
      core::Image decoded = core::DecodeImage(*image.bytes);
      core::Image resized = models::qwen::vision::ResizeImage(decoded);
      if (resized.width == 0 || resized.height == 0 ||
          resized.width % 32 != 0 || resized.height % 32 != 0 ||
          resized.width > 1024 || resized.height > 1024) {
        throw std::invalid_argument(
            "image exceeds the Ling vision tower limit (1024 pixels on a side, "
            "multiple of 32)");
      }
      plan->rgb.push_back(resized.pixels);
      plan->width.push_back(static_cast<int>(resized.width));
      plan->height.push_back(static_cast<int>(resized.height));
      plan->grids.push_back({static_cast<int>(resized.width / 32),
                             static_cast<int>(resized.height / 32)});
      content.insert(image.offset,
                     "<|vision_start|><|image_pad|><|vision_end|>");
    }
    // Recorded back-to-front; the prompt walks images in offset order.
    if (!parts.empty()) {
      const std::size_t n = parts.size();
      const std::size_t base = plan->grids.size() - n;
      std::reverse(plan->rgb.begin() + static_cast<std::ptrdiff_t>(base),
                   plan->rgb.end());
      std::reverse(plan->width.begin() + static_cast<std::ptrdiff_t>(base),
                   plan->width.end());
      std::reverse(plan->height.begin() + static_cast<std::ptrdiff_t>(base),
                   plan->height.end());
      std::reverse(plan->grids.begin() + static_cast<std::ptrdiff_t>(base),
                   plan->grids.end());
    }
    auto out = NativeMessage<lgchat::Message>(message);
    out.content = std::move(content);
    messages.push_back(std::move(out));
  }

  std::vector<lgchat::Tool> tools;
  for (const auto& tool : request.tools) {
    lgchat::Tool out;
    out.name = tool.name;
    out.description = tool.description;
    out.parameters_json =
        tool.parameters_json.empty() ? "{}" : tool.parameters_json;
    tools.push_back(std::move(out));
  }
  std::string error;
  auto rendered = lgchat::RenderChat(messages, tools,
                                     /*enable_thinking=*/
                                     !ThinkingTurnedOff(request),
                                     /*add_generation_prompt=*/true, &error);
  if (!rendered.has_value()) {
    throw std::invalid_argument(error.empty() ? "Ling chat render failed"
                                              : error);
  }
  const auto ids = model_->tokenizer().Encode(*rendered);
  std::int32_t pad = 0;
  std::string token_error;
  const auto pad_ids = model_->tokenizer().Encode("<|image_pad|>", false, true);
  if (pad_ids.size() != 1) {
    throw std::invalid_argument("Ling-VL tokenizer has no image placeholder");
  }
  pad = pad_ids[0];
  (void)token_error;
  std::vector<std::int32_t> expanded;
  expanded.reserve(ids.size() + 64);
  std::size_t seen = 0;
  for (const std::int32_t id : ids) {
    if (id != pad) {
      expanded.push_back(id);
      continue;
    }
    if (seen >= plan->grids.size()) {
      throw std::invalid_argument(
          "prompt has more image placeholders than images");
    }
    const int count = plan->grids[seen].first * plan->grids[seen].second;
    ++seen;
    for (int k = 0; k < count; ++k)
      expanded.push_back(pad);
  }
  if (seen != plan->grids.size()) {
    throw std::invalid_argument("prompt is missing an image placeholder");
  }
  models::ling3::vision::PreparedPrompt prepared;
  if (!models::ling3::vision::FillImageRope(expanded, pad, plan->grids,
                                            &prepared, &error)) {
    throw std::invalid_argument(error.empty() ? "image position plan failed"
                                              : error);
  }

  crypto::Sha256Hasher hasher;
  // The token ids, the sizes and the pixels decide the positions; the tag
  // stands for the rule that turns them into positions.
  const std::uint8_t tag[] = {'l', 'v', 'v', '3'};
  hasher.Update(tag);
  std::vector<std::uint8_t> running;
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < plan->grids.size(); ++i) {
    const std::size_t phys =
        static_cast<std::size_t>(prepared.image_phys.at(cursor));
    plan->cache_prefixes.push_back({phys, running});
    const int count = plan->grids[i].first * plan->grids[i].second;
    cursor += static_cast<std::size_t>(count);
    HashImage(hasher, plan->width[i], plan->height[i], plan->rgb[i]);
    const auto digest = hasher.Digest();
    running.assign(digest.begin(), digest.end());
  }
  plan->cache_identity = running;
  plan->prepared = std::move(prepared);

  TextPreparedPrompt out;
  out.tokens.assign(plan->prepared.tokens.begin(), plan->prepared.tokens.end());
  out.context = plan;
  return out;
}

void Ling3TextRunner::SetPromptContext(
    TextRunnerState& state,
    std::shared_ptr<const TextPromptContext> context) const {
  Ling3RunnerState& ling = RequireLing3State(state);
  if (!context) {
    ling.SetVision({});
    ling.session().UnbindVision();
    return;
  }
  const auto* plan = dynamic_cast<const LingImagePlan*>(context.get());
  if (plan == nullptr) {
    throw std::invalid_argument("invalid Ling prompt context");
  }
  if (!vision_) {
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  }
  auto prepared = plan->prepared;
  prepared.image_emb.clear();
  std::string error;
  for (std::size_t i = 0; i < plan->rgb.size(); ++i) {
    // Encode takes (height, width): the HWC buffer is plan->height rows of
    // plan->width pixels, and the tower's patch conv strides it that way.
    auto rows = vision_->Encode(plan->rgb[i].data(), plan->height[i],
                                plan->width[i], &error);
    const std::size_t need = static_cast<std::size_t>(plan->grids[i].first) *
                             static_cast<std::size_t>(plan->grids[i].second) *
                             2560u;
    if (rows.size() != need) {
      throw std::invalid_argument(
          error.empty() ? "vision tower returned an unexpected row count"
                        : error);
    }
    prepared.image_emb.insert(prepared.image_emb.end(), rows.begin(),
                              rows.end());
  }
  ling.session().BindVision(prepared);
  ling.SetVision(std::make_shared<const models::ling3::vision::PreparedPrompt>(
      std::move(prepared)));
}

}  // namespace superroc::server
