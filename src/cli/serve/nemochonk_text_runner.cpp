#include "src/cli/serve/nemochonk_text_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/nemochonk_shortlist.hpp"
#include "src/cli/serve/nemochonk_snapshot_size.hpp"
#include "src/core/canonical.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/core/json_constraint.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::server {

namespace {

bool CoupledSampling() {
  static const bool enabled = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_COUPLE");
    return flag && std::string_view(flag) == "1";
  }();
  return enabled;
}

/// Stability identity for a retained NemoChonk continuation. The session's
/// caches and layouts are fixed by the family's graph, the artifact and the
/// tokenizer, so the ABI covers all three and the state layout.
constexpr std::string_view kNemochonkStateAbi = "nemochonk-session-v1";
constexpr std::uint32_t kNemochonkPayloadVersion = 1;

/// Persistent snapshot payload: a 64-byte little-endian header (magic,
/// version, header bytes, position, session-image bytes, logits count, total
/// bytes, vocabulary, flags), then the frontier logits as f32, then the
/// engine's own session image. The logits ride with the state because a
/// restore that covers the whole prompt is decode-ready without a prefill
/// step and its first token samples them.
constexpr std::array<std::uint8_t, 8> kNemochonkPersistentSnapshotMagic = {
    'N', 'C', 'S', 'N', 'S', 'N', 'P', '1'};
constexpr std::uint32_t kNemochonkPersistentLogitsFlag = 1U << 0U;

void PutU32(std::span<std::uint8_t> out, std::size_t offset,
            std::uint32_t value) {
  for (std::size_t i = 0; i < 4; ++i) {
    out[offset + i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
  }
}

void PutU64(std::span<std::uint8_t> out, std::size_t offset,
            std::uint64_t value) {
  for (std::size_t i = 0; i < 8; ++i) {
    out[offset + i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
  }
}

template<typename T>
T GetU(std::span<const std::uint8_t> in, std::size_t offset) {
  T value = 0;
  for (std::size_t i = 0; i < sizeof(T); ++i) {
    value |= static_cast<T>(in[offset + i]) << (8 * i);
  }
  return value;
}

/// Saturates instead of wrapping: a corrupted count must fail the size
/// checks, not pass them.
std::size_t CheckedAdd(std::size_t left, std::size_t right) {
  return left > std::numeric_limits<std::size_t>::max() - right
             ? std::numeric_limits<std::size_t>::max()
             : left + right;
}

bool IsNemochonkSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

/// Restart-safe identity of a saved NemoChonk session image: every input that
/// changes what the image means or where a restored sequence's next prompt
/// pass starts. Kernel routes are left out, as in the other identities.
std::vector<std::uint8_t> NemochonkCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::uint32_t max_context) {
  if (!IsNemochonkSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "nemochonk disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=superroc-text-continuation-v2\n"
           << "model_kind=nemochonk\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "state_abi=" << kNemochonkStateAbi << '\n'
           << "payload_layout=nemochonk-session-image-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  // Approximate variants must never inherit a full-model continuation.
  for (const auto* name :
       {"SUPERROC_NEMO_PREFILL_MASS", "SUPERROC_NEMO_PREFILL_MASS_FROM",
        "SUPERROC_NEMO_VERIFY_KEEP", "SUPERROC_NEMO_SHORT_HEAD"}) {
    const char* value = core::GetEnv(name);
    if (value && *value)
      identity << name << '=' << std::strlen(value) << ':'
               << std::string_view(value).substr(0, 8) << '\n';
  }
  if (core::CanonicalCacheOn()) {
    identity << "prompt_cache=canonical-v1\n";
  }
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

/// Immutable host-side continuation: the serialized payload at `position`
/// (frontier logits and the engine session image). The pool retains these
/// and restores them into a leased state, which then prefills only the tokens
/// past the snapshot.
struct NemochonkRunnerSnapshot final : public TextRunnerSnapshot {
  NemochonkRunnerSnapshot(std::shared_ptr<models::nemochonk::Model> model,
                          std::vector<std::uint8_t> bytes,
                          std::uint32_t position)
      : model(std::move(model)), bytes(std::move(bytes)), position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return bytes.size() + shared.Bytes() + hidden.size() * sizeof(float);
  }

  std::shared_ptr<models::nemochonk::Model> model;
  std::vector<std::uint8_t> bytes;
  models::nemochonk::SharedRows shared;
  std::span<const std::uint8_t> Flat(std::vector<std::uint8_t>& scratch) const {
    if (!shared.Bytes())
      return bytes;
    scratch.resize(bytes.size() + shared.Bytes());
    shared.Expand(bytes, scratch);
    return scratch;
  }
  // RAM-only draft frontier. The persistent v1 wire format is unchanged.
  std::vector<float> hidden;
  std::uint32_t position{0};
};

struct NemochonkPayloadFields {
  std::uint32_t position{0};
  std::size_t image_bytes{0};
  std::size_t logits_count{0};
  std::size_t logits_bytes{0};
  std::size_t image_offset{0};
};

NemochonkPayloadFields ValidateNemochonkPayloadHeader(
    std::span<const std::uint8_t> payload, std::size_t vocab,
    std::uint32_t max_context, std::size_t shared = 0) {
  if (payload.size() < kNemochonkPersistentSnapshotHeaderBytes ||
      !std::equal(kNemochonkPersistentSnapshotMagic.begin(),
                  kNemochonkPersistentSnapshotMagic.end(), payload.begin()) ||
      GetU<std::uint32_t>(payload, 8) != kNemochonkPayloadVersion ||
      GetU<std::uint32_t>(payload, 12) !=
          kNemochonkPersistentSnapshotHeaderBytes) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot header is invalid");
  }
  const std::uint64_t position = GetU<std::uint64_t>(payload, 16);
  const std::uint64_t image_bytes = GetU<std::uint64_t>(payload, 24);
  const std::uint64_t logits_count = GetU<std::uint64_t>(payload, 32);
  const std::uint64_t total_bytes = GetU<std::uint64_t>(payload, 40);
  const std::uint32_t vocab_size = GetU<std::uint32_t>(payload, 48);
  const std::uint32_t flags = GetU<std::uint32_t>(payload, 52);
  if (position == 0 || position > max_context ||
      position > std::numeric_limits<std::uint32_t>::max() ||
      flags != kNemochonkPersistentLogitsFlag ||
      GetU<std::uint32_t>(payload, 56) != 0 ||
      GetU<std::uint32_t>(payload, 60) != 0 || vocab_size != vocab ||
      logits_count != vocab || image_bytes == 0) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot metadata is invalid");
  }
  const std::uint64_t logits_bytes = logits_count * sizeof(float);
  if (total_bytes != CheckedAdd(payload.size(), shared) ||
      CheckedAdd(CheckedAdd(kNemochonkPersistentSnapshotHeaderBytes,
                            static_cast<std::size_t>(logits_bytes)),
                 static_cast<std::size_t>(image_bytes)) != total_bytes) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot metadata is invalid");
  }
  return NemochonkPayloadFields{
      .position = static_cast<std::uint32_t>(position),
      .image_bytes = static_cast<std::size_t>(image_bytes),
      .logits_count = static_cast<std::size_t>(logits_count),
      .logits_bytes = static_cast<std::size_t>(logits_bytes),
      .image_offset = CheckedAdd(kNemochonkPersistentSnapshotHeaderBytes,
                                 static_cast<std::size_t>(logits_bytes)),
  };
}

/// Serializes the state's frontier logits and engine session image into the
/// versioned persistent payload. The caller must have verified the session
/// position is non-zero and the logits cover the vocabulary.
std::vector<std::uint8_t> BuildNemochonkPayload(
    const models::nemochonk::Model& model, const NemochonkRunnerState& s,
    models::nemochonk::SharedRows& shared) {
  const models::nemochonk::Session& session = s.session();
  const std::uint32_t position = session.Position();
  const auto& logits = s.full_logits();
  const std::size_t image_bytes = model.SessionBytes(session);
  const std::size_t logits_bytes = logits.size() * sizeof(float);
  const std::size_t total_bytes = CheckedAdd(
      CheckedAdd(kNemochonkPersistentSnapshotHeaderBytes, logits_bytes),
      image_bytes);
  std::vector<std::uint8_t> payload(total_bytes - image_bytes, std::uint8_t{0});
  std::copy(kNemochonkPersistentSnapshotMagic.begin(),
            kNemochonkPersistentSnapshotMagic.end(), payload.begin());
  PutU32(payload, 8, kNemochonkPayloadVersion);
  PutU32(payload, 12,
         static_cast<std::uint32_t>(kNemochonkPersistentSnapshotHeaderBytes));
  PutU64(payload, 16, static_cast<std::uint64_t>(position));
  PutU64(payload, 24, static_cast<std::uint64_t>(image_bytes));
  PutU64(payload, 32, static_cast<std::uint64_t>(logits.size()));
  PutU64(payload, 40, static_cast<std::uint64_t>(total_bytes));
  PutU32(payload, 48, static_cast<std::uint32_t>(logits.size()));
  PutU32(payload, 52, kNemochonkPersistentLogitsFlag);
  if (logits_bytes != 0) {
    std::memcpy(payload.data() + kNemochonkPersistentSnapshotHeaderBytes,
                logits.data(), logits_bytes);
  }
  model.AppendSession(session, payload, shared);
  return payload;
}

void RestoreNemochonkPayload(models::nemochonk::Model& model,
                             NemochonkRunnerState& s,
                             std::span<const std::uint8_t> payload,
                             std::size_t vocab, std::uint32_t max_context) {
  const NemochonkPayloadFields fields =
      ValidateNemochonkPayloadHeader(payload, vocab, max_context);
  std::vector<float> logits(fields.logits_count, 0.0F);
  if (fields.logits_bytes != 0) {
    std::memcpy(logits.data(),
                payload.data() + kNemochonkPersistentSnapshotHeaderBytes,
                fields.logits_bytes);
  }
  const auto image = payload.subspan(fields.image_offset, fields.image_bytes);
  model.RestoreSession(s.session(), image);
  if (s.session().Position() != fields.position) {
    throw std::runtime_error(
        "nemochonk snapshot restored a mismatched position");
  }
  s.hidden.clear();
  s.unread = {};
  if (s.copies)
    s.copies->Start({});
  s.policy.Reset();
  s.set_position(fields.position);
  s.set_logits(std::move(logits));
}

}  // namespace

TextRunnerMeasuredResources NemochonkRunnerState::MeasuredResources()
    const noexcept {
  TextRunnerMeasuredResources r;
  r.per_request_state_bytes = session_ ? session_->AllocatedBytes() : 0;
  return r;
}

void NemochonkRunnerState::Invalidate() noexcept {
  if (session_) {
    session_->Reset();
    position_ = 0;
    set_logits({});
    hidden.clear();
    unread = {};
    if (copies)
      copies->Start({});
    policy.Reset();
  }
  hip_check::ForgetHandledError();
}

NemochonkTextRunner::NemochonkTextRunner(
    std::shared_ptr<models::nemochonk::Model> model,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::uint32_t max_context, std::string artifact_fingerprint,
    std::uint32_t depth, std::uint32_t draft_limit, bool copies)
    : model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      max_context_(max_context),
      depth_(depth),
      draft_limit_(draft_limit),
      copies_(copies && depth != 0) {
  if (depth > 7)
    throw std::invalid_argument("nemochonk MTP depth exceeds 7");
  if (!model_ || !tokenizer_) {
    throw std::invalid_argument("nemochonk: model and tokenizer are required");
  }
  if (max_context_ == 0) {
    max_context_ = model_->MaxContext();
  }
  if (max_context_ == 0 || max_context_ > model_->MaxContext()) {
    throw std::invalid_argument(
        "nemochonk: context exceeds the loaded model's context");
  }
  if (artifact_fingerprint.empty()) {
    return;
  }
  persistence_ = TextRunnerPersistenceDescriptor{
      .compatibility_identity =
          NemochonkCompatibilityIdentity(artifact_fingerprint, max_context_),
      .payload_version = kNemochonkPayloadVersion,
  };
}

NemochonkTextRunner::~NemochonkTextRunner() = default;

TextRunnerDescriptor NemochonkTextRunner::Descriptor() const {
  TextRunnerDescriptor d;
  d.model_id = "nemochonk";
  d.state_abi = std::string(kNemochonkStateAbi);
  d.max_context = max_context_;
  d.capabilities.incremental_prefill = true;
  // The snapshot family rides the engine's host-side session image plus the
  // frontier logits.
  d.capabilities.snapshot = true;
  d.capabilities.fork = true;
  // Every copy is a host buffer of its own: dropping one frees its memory.
  d.capabilities.snapshot_device_copies = true;
  // A finished turn keeps its live session and the next turn prefills only
  // the tokens past the shared prefix (the RAM tier).
  d.capabilities.prefix_reuse = true;
  d.capabilities.multi_token_decode = depth_ != 0;
  // Decode() is the exact concatenation of the per-token pieces this runner
  // publishes, so the incremental stream is exact and stop sequences can
  // match on it.
  d.capabilities.incremental_text_is_exact = true;
  // The disk tier (--cache-disk) rides the snapshot family above; the
  // constructor configures it only when the loader passed a fingerprint, so
  // this stays empty (and the pool refuses a store) without one.
  d.persistence = persistence_;
  return d;
}

TextRunnerResourceClaim NemochonkTextRunner::ResourceClaim() const {
  TextRunnerResourceClaim c;
  c.resident_weights_bytes = model_->ResidentBytes();
  // The engine exposes no session-size estimate before allocation; reporting
  // "not yet measurable" makes the pool skip its capacity check, and
  // CreateState fails loudly when memory is really short.
  c.state_capacity_bytes = std::nullopt;
  c.per_request_state_bytes = std::nullopt;
  c.temporary_scratch_bytes = std::nullopt;
  ClaimHostSnapshots(c);
  c.requires_device_runtime_lock = true;
  return c;
}

std::vector<TextExecutionPlan> NemochonkTextRunner::SupportedPlans() const {
  std::vector<TextExecutionPlan> plans;
  plans.push_back(TextExecutionPlan{TextExecutionPlanKind::kSerial, 1});
  return plans;
}

std::shared_ptr<const sampling::ConstraintVocabulary>
NemochonkTextRunner::BuildConstraintVocabulary() const {
  return std::make_shared<const sampling::ConstraintVocabulary>(
      tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
        return sampling::ConstraintVocabulary::Piece{
            tokenizer_->DecodeTokenCopy(id), tokenizer_->IsStopToken(id)};
      });
}

std::uint32_t NemochonkTextRunner::VocabularySize() const {
  return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
}

std::vector<TextRunnerToken> NemochonkTextRunner::Tokenize(
    std::string_view text) const {
  // A raw prompt carries the template's marks as letters; the ids are put in
  // here, the way the chat path writes them itself.
  const auto ids = tokenization::NemoChonkTokenizeMarks(text, *tokenizer_);
  return std::vector<TextRunnerToken>(ids.begin(), ids.end());
}

std::vector<TextRunnerToken> NemochonkTextRunner::TokenizeText(
    std::string_view text) const {
  const auto ids = tokenizer_->Encode(text, {.parse_special_tokens = false});
  return std::vector<TextRunnerToken>(ids.begin(), ids.end());
}

std::vector<TextRunnerToken> NemochonkTextRunner::TokenizeControl(
    std::string_view text) const {
  if (const auto id = tokenization::NemoChonkControlTokenId(text)) {
    return {static_cast<TextRunnerToken>(*id)};
  }
  return Tokenize(text);
}

std::optional<TextRunnerToken> NemochonkTextRunner::RawPromptBos() const {
  return tokenizer_->RawPromptBos();
}

std::optional<std::vector<TextRunnerToken>>
NemochonkTextRunner::RenderAndTokenize(const ChatRequest& request) const {
  return Render(request, nullptr);
}

std::vector<TextRunnerToken> NemochonkTextRunner::Render(
    const ChatRequest& request,
    std::vector<tokenization::NemoChonkImageMarker>* images) const {
  // The pinned template renders the system prompt, the tool list, the
  // reasoning effort and the assistant framing, and writes every control
  // string as its vocabulary id (the tokenizer's pre-split rule does not
  // register them, so text would split them). The template is applied to
  // plain messages. The shared sampler enforces the format from token one,
  // which works behind a closed thought only.
  if (request.response_format && !FormatStartsReply(request))
    throw std::invalid_argument(
        "nemochonk: response_format works without a wish to think and without "
        "tools");
  const auto options =
      tokenization::ResolveNemoChonkChatOptions(request.reasoning, true);
  std::string error;
  auto ids = tokenization::NemoChonkRenderAndTokenize(
      *tokenizer_, request.messages, request.tools, options, &error, images);
  if (!ids.has_value()) {
    throw std::runtime_error("nemochonk: chat render failed: " + error);
  }
  std::vector<TextRunnerToken> tokens(ids->begin(), ids->end());
  // Behind an empty thought the reply starts as the answer. The two controls
  // are vocabulary ids, never their spelling.
  if (request.response_format || ThinkingTurnedOff(request)) {
    const auto prefill = tokenization::NemoChonkEmptyThinkPrefill();
    tokens.insert(tokens.end(), prefill.begin(), prefill.end());
  }
  return tokens;
}

TextGenerationBackend::InitialOutputState
NemochonkTextRunner::InitialOutputState(const ChatRequest& /*request*/) const {
  return TextGenerationBackend::InitialOutputState::kContent;
}

namespace {

/// The pictures of a prompt. The cache identity of a prefix covers the
/// projector and every picture that begins before the prefix ends: a changed
/// picture ends the reuse at its first cell, and the text before the first
/// picture is shared with text conversations.
struct NemochonkPromptContext final : TextPromptContext {
  /// Null for a request without pictures.
  std::shared_ptr<const models::nemochonk::vision::Prompt> prompt;
  /// The tools a reply may call.
  std::vector<std::string> tools;
  /// It has to call one of them.
  bool call_required{false};
};

constexpr std::string_view kCallOpen = "[TOOL_CALLS]";
constexpr std::string_view kArgsOpen = "[ARGS]";

// SUPERROC_NEMO_CALL_NAMES=0: the model writes what it likes behind
// [TOOL_CALLS].
std::vector<std::string> CallableTools(const ChatRequest& request) {
  static const bool on = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_CALL_NAMES");
    return !flag || std::string_view(flag) != "0";
  }();
  std::vector<std::string> names;
  if (on && request.tool_choice != ChatRequest::ToolChoice::kNone) {
    for (const auto& tool : request.tools)
      names.push_back(tool.name);
  }
  return names;
}

}  // namespace

bool NemochonkTextRunner::RenderImages(
    const ChatRequest& request, std::vector<TextRunnerToken>* tokens,
    std::vector<tokenization::NemoChonkImageMarker>* images) const {
  if (std::ranges::none_of(request.messages, [](const auto& message) {
        return !message.images.empty();
      })) {
    return false;
  }
  if (model_->vision() == nullptr) {
    throw std::invalid_argument("model does not support image input");
  }
  *tokens = Render(request, images);
  return true;
}

std::optional<std::size_t> NemochonkTextRunner::CountImagePromptTokens(
    const ChatRequest& request) const {
  std::vector<TextRunnerToken> rendered;
  std::vector<tokenization::NemoChonkImageMarker> markers;
  (void)RenderImages(request, &rendered, &markers);
  return models::nemochonk::vision::CountTokens(rendered, markers);
}

std::optional<TextPreparedPrompt> NemochonkTextRunner::PreparePrompt(
    const ChatRequest& request) const {
  std::vector<TextRunnerToken> rendered;
  std::vector<tokenization::NemoChonkImageMarker> markers;
  if (RenderImages(request, &rendered, &markers)) {
    const auto images =
        std::make_shared<const models::nemochonk::vision::Prompt>(
            models::nemochonk::vision::ExpandImages(
                rendered, markers, model_->vision()->identity(), max_context_));
    auto context = std::make_shared<NemochonkPromptContext>();
    for (std::size_t i = 0; i < images->images.size(); ++i) {
      ContinuationInputPrefix prefix;
      prefix.token_count = images->images[i].offset;
      if (i != 0) {
        const auto& before = images->identities[i - 1];
        prefix.identity.assign(before.begin(), before.end());
      }
      context->cache_prefixes.push_back(std::move(prefix));
    }
    context->cache_identity.assign(images->identities.back().begin(),
                                   images->identities.back().end());
    context->prompt = images;
    context->tools = CallableTools(request);
    context->call_required =
        request.tool_choice == ChatRequest::ToolChoice::kRequired;
    return TextPreparedPrompt{images->tokens, std::move(context), 0};
  }
  auto tokens = RenderAndTokenize(request);
  if (!tokens) {
    return std::nullopt;
  }
  // The engine session is the continuation: the complete prompt is the
  // frontier the RAM tier keeps, so no earlier stable boundary is published.
  std::shared_ptr<NemochonkPromptContext> context;
  if (auto tools = CallableTools(request); !tools.empty()) {
    context = std::make_shared<NemochonkPromptContext>();
    context->tools = std::move(tools);
    context->call_required =
        request.tool_choice == ChatRequest::ToolChoice::kRequired;
  }
  return TextPreparedPrompt{std::move(*tokens), std::move(context), 0};
}

std::string NemochonkTextRunner::Decode(
    std::span<const TextRunnerToken> tokens) const {
  return tokenizer_->Decode(tokens);
}

tokenization::NemoChonkOutput NemochonkTextRunner::ParseOutput(
    std::span<const TextRunnerToken> tokens) const {
  return tokenization::ParseNemoChonkOutput(tokens, *tokenizer_);
}

namespace {

// One model-owned prompt chunk per Prefill call. The engine's forward scratch
// grows with the tokens of one pass (BuildScratch in models/nemochonk), so a
// long prompt taken in one pass runs out of device memory (a 157,556-token
// prompt failed while allocating the scratch). The scheduler may grant the
// whole remaining prompt; the runner contract caps it here.
// SUPERROC_NEMO_PREFILL_CHUNK=<tokens> (at least 256) overrides the default.
std::size_t NemochonkPrefillChunk() {
  static const std::size_t chunk = [] {
    constexpr std::size_t kDefault = 16384;
    const char* value = core::GetEnv("SUPERROC_NEMO_PREFILL_CHUNK");
    if (value == nullptr || *value == '\0') {
      return kDefault;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 256) {
      return kDefault;
    }
    return static_cast<std::size_t>(parsed);
  }();
  return chunk;
}

void LogWorkMemory(const models::nemochonk::Session& session) {
  Logger::Info("nemochonk", "event=work_memory held_mib=" +
                                std::to_string(session.WorkBytes() >> 20) +
                                " detail=per session, kept until the model is "
                                "unloaded");
}

/// How much of a pass of `most` tokens the session has memory for; the prompt
/// goes on in shorter passes when it is less.
std::size_t FitPrefillPass(NemochonkRunnerState& s, std::size_t most) {
  if (most == 0)
    return 0;
  auto& session = s.session();
  const std::size_t held = session.WorkBytes();
  std::string error;
  const std::size_t rows =
      session.FitPass(static_cast<std::uint32_t>(most), &error);
  if (rows == 0)
    throw std::runtime_error("nemochonk prefill failed: " + error);
  if (rows < most && !s.narrow)
    Logger::Warn(
        "nemochonk",
        "event=work_memory action=short_passes rows=" + std::to_string(rows) +
            " detail=no memory for wider prompt passes: long prompts "
            "are read more slowly");
  if (rows < most || rows > models::nemochonk::kFirstWorkRows)
    s.narrow = rows < most;
  if (session.WorkBytes() > held)
    LogWorkMemory(session);
  return rows;
}

}  // namespace

namespace {

/// The prediction block reads the copied tokens it was not asked about.
void ReadCopied(NemochonkRunnerState& s) {
  if (s.unread.tokens.empty())
    return;
  std::string error;
  if (!s.session().PrimeMtp(s.unread.rows, s.unread.tokens, &error,
                            s.unread.position))
    throw std::runtime_error("nemochonk MTP prime failed: " + error);
  s.unread.tokens.clear();
  s.unread.rows.clear();
}

}  // namespace

std::unique_ptr<TextRunnerState> NemochonkTextRunner::CreateState() const {
  std::string error;
  auto session = model_->CreateSession(max_context_, &error);
  if (!session) {
    throw std::runtime_error("nemochonk: cannot create a session: " + error);
  }
  // Before the first prompt, and before the cache budget reads what is free.
  if (!session->ReservePass(static_cast<std::uint32_t>(std::min<std::size_t>(
                                NemochonkPrefillChunk(), max_context_)),
                            &error))
    Logger::Warn("nemochonk", "event=work_memory action=later reason=" + error);
  else
    LogWorkMemory(*session);
  auto state = std::make_unique<NemochonkRunnerState>(std::move(session));
  if (copies_)
    state->copies = std::make_unique<CopyDrafts>(
        speculative::MakeNumberedSource(*tokenizer_),
        models::nemochonk::Session::kVerifyRows,
        // 61 and about 140 ms.
        speculative::WideCheck{.cost = 2.3, .rows_cost = true});
  return state;
}

void NemochonkTextRunner::SetPromptContext(
    TextRunnerState& state,
    std::shared_ptr<const TextPromptContext> context) const {
  std::shared_ptr<const models::nemochonk::vision::Prompt> images;
  models::nemochonk::CallNames calls;
  if (context != nullptr) {
    const auto* image =
        dynamic_cast<const NemochonkPromptContext*>(context.get());
    if (image == nullptr) {
      throw std::invalid_argument("invalid nemochonk prompt context");
    }
    images = image->prompt;
    calls = {image->tools, *tokenization::NemoChonkControlTokenId(kCallOpen),
             *tokenization::NemoChonkControlTokenId(kArgsOpen)};
    if (image->call_required)
      calls.Require(*tokenization::NemoChonkControlTokenId("[THINK]"),
                    *tokenization::NemoChonkControlTokenId("[/THINK]"));
  }
  auto& s = RequireNemochonkState(state);
  s.session().SetImages(std::move(images));
  s.calls = std::move(calls);
  // Exact live cache hits can skip Prefill and snapshot restore altogether.
  s.policy.Reset();
}

bool NemochonkTextRunner::PreparePrefill(TextRunnerState& state,
                                         std::size_t offset) const {
  // Short enough that a stream beside it keeps moving; one block of the tower
  // on the largest picture takes longer than that by itself.
  constexpr std::chrono::milliseconds kSlice{100};
  return RequireNemochonkState(state).session().PrepareImages(
      static_cast<std::uint32_t>(offset), kSlice);
}

void NemochonkTextRunner::PreparePrefixReuse(
    TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
  if (auto& copies = RequireNemochonkState(state).copies)
    copies->Start(prefix);
}

TextPrefillStep NemochonkTextRunner::Prefill(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens) const {
  NemochonkRunnerState& s = RequireNemochonkState(state);
  models::nemochonk::Session& session = s.session();

  s.policy.Reset();
  if (offset == 0) {
    session.Reset();
    s.set_position(0);
    s.set_logits({});
    s.hidden.clear();
    s.unread = {};
  } else if (offset != session.Position()) {
    throw std::logic_error(
        "nemochonk: prefill offset does not match the session position");
  }

  const std::size_t remaining = prompt.size() - std::min(offset, prompt.size());
  const std::size_t take = session.ImagePassTokens(
      offset, FitPrefillPass(s, std::min({remaining, max_input_tokens,
                                          NemochonkPrefillChunk()})));
  const std::size_t end = offset + take;
  if (take != 0) {
    ReadCopied(s);
    models::nemochonk::ForwardOutput out;
    std::string error;
    static const bool device_prime = [] {
      const char* flag = core::GetEnv("SUPERROC_NEMO_DEVICE_PRIME");
      return flag && std::string_view(flag) == "1";
    }();
    const bool direct = device_prime && depth_ && take >= 256;
    auto publish = [&] {
      s.set_logits(std::move(out.logits));
      s.set_position(session.Position());
      if (depth_ && end == prompt.size() && s.prompt_logits_hook()) {
        (*s.prompt_logits_hook())();
      }
    };
    if (direct) {
      // Process the previous frontier before Forward reuses the scratch.
      if ((!s.hidden.empty() &&
           !session.PrimeMtp(s.hidden, prompt.subspan(offset, 1), &error,
                             static_cast<std::uint32_t>(offset))) ||
          !session.ForwardPrimed(prompt.subspan(offset, take), &out, publish,
                                 &error))
        throw std::runtime_error("nemochonk device prime failed: " + error);
    } else {
      if (!session.Forward(prompt.subspan(offset, take), &out, depth_ != 0,
                           &error))
        throw std::runtime_error("nemochonk prefill failed: " + error);
      publish();
    }
    if (depth_ && !direct) {
      // Pair the previous chunk's final hidden row with this chunk's
      // first token. The last row stays available for the next chunk.
      const auto h = out.hidden.size();
      if (!h || out.rows.size() != take * h)
        throw std::runtime_error("nemochonk missing prefill rows");
      if ((!s.hidden.empty() &&
           !session.PrimeMtp(s.hidden, prompt.subspan(offset, 1), &error,
                             static_cast<std::uint32_t>(offset))) ||
          !session.PrimeMtp(
              std::span<const float>(out.rows).first((take - 1) * h),
              prompt.subspan(offset + 1, take - 1), &error,
              static_cast<std::uint32_t>(offset + 1))) {
        throw std::runtime_error("nemochonk MTP prime failed: " + error);
      }
    }
    if (depth_)
      s.hidden = std::move(out.hidden);
  }
  s.set_position(session.Position());
  if (s.copies && take != 0 && end == prompt.size())
    s.copies->Start(prompt);

  TextPrefillStep step;
  step.consumed_tokens = take;
  // Decode-ready only at the prompt frontier: the scheduler requires
  // decode_ready == (offset + consumed == prompt.size()).
  step.decode_ready = end == prompt.size() && take != 0 && !s.logits().empty();
  return step;
}

TextDecodeSelection NemochonkTextRunner::SelectNext(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  NemochonkRunnerState& s = RequireNemochonkState(state);
  if (s.calls.Open() && !sampler.ForcedToken() &&
      !sampler.config().constraint) {
    const auto allowed = s.calls.Allowed(tokens_by_text());
    const auto& row = s.full_logits();
    std::vector<float> names(row.size(),
                             -std::numeric_limits<float>::infinity());
    for (const auto id : allowed) {
      if (id < row.size() && !tokenizer_->IsStopToken(id))
        names[id] = row[id];
    }
    if (std::ranges::any_of(names, [](float x) { return std::isfinite(x); })) {
      const auto token = static_cast<TextRunnerToken>(sampler.Sample(names));
      std::optional<sampling::CapturedTokenLogprobs> logprobs;
      if (sampler.logprobs_enabled()) {
        logprobs =
            sampler.CaptureLogprobs(row, token, sampler.logprobs_top_n());
        logprobs->text = tokenizer_->DecodeTokenCopy(token);
      }
      return TextDecodeSelection{false, token,
                                 tokenizer_->DecodeTokenCopy(token),
                                 std::move(logprobs)};
    }
  }
  if (s.retained && !sampler.config().shapes_rows() &&
      !sampler.logprobs_enabled() && !sampler.ForcedToken() &&
      sampler.CanSelectArgmax(*s.retained)) {
    const auto token = *s.retained;
    if (s.stop_at_eos() && tokenizer_->IsStopToken(token))
      return TextDecodeSelection{true, 0, {}};
    return TextDecodeSelection{false, token,
                               tokenizer_->DecodeTokenCopy(token)};
  }
  if (s.logits().empty()) {
    throw std::runtime_error("nemochonk: SelectNext with no logits");
  }
  // Where the reply may take a token the shortlist head has lowered, every
  // token gets its own score first.
  const auto& logits =
      ShortlistRowServes(s.logits(), sampler) ? s.logits() : s.full_logits();
  const auto token = static_cast<TextRunnerToken>(sampler.Sample(logits));
  if (s.stop_at_eos() &&
      tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token))) {
    return TextDecodeSelection{true, 0, {}};
  }
  std::optional<sampling::CapturedTokenLogprobs> logprobs;
  if (sampler.logprobs_enabled()) {
    logprobs = sampler.CaptureLogprobs(logits, token, sampler.logprobs_top_n());
    logprobs->text = tokenizer_->DecodeTokenCopy(token);
  }
  return TextDecodeSelection{false, token, tokenizer_->DecodeTokenCopy(token),
                             std::move(logprobs)};
}

std::optional<TextDecodeSelection> NemochonkTextRunner::PreviewFirstToken(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  // SelectNext only samples the logits the prompt's last forward left in the
  // state; it advances nothing, and `sampler` is the scheduler's copy.
  return SelectNext(state, sampler);
}

TextDecodeStep NemochonkTextRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  auto& s = RequireNemochonkState(state);
  auto& session = s.session();
  const auto& cfg = sampler.config();
  // With no history-dependent controls, tentative sampling uses the same
  // distribution as ordinary generation. A rejected proposal leaves its
  // actual target draw pending for the next step, without consuming a
  // second random value.
  const bool alike = !cfg.shapes_rows() && !cfg.penalties_enabled();
  const bool stochastic = cfg.uses_random_sampling() && alike;
  const bool plain = (cfg.temperature == 0.0F ? alike : stochastic) &&
                     !sampler.ForcedToken().has_value() &&
                     !sampler.logprobs_enabled();
  using Clock = std::chrono::steady_clock;
  // Draft only where it pays (draft_depth.hpp). 0 drafts --draft-tokens in
  // every round.
  static const bool adaptive = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_ADAPT");
    return !flag || std::string_view(flag) != "0";
  }();
  // A wall-clock-dependent depth changes the random draw sequence.
  const bool couple = stochastic && CoupledSampling();
  const bool adapt = adaptive && depth_ != 0 && !couple;
  const auto begin = adapt ? Clock::now() : Clock::time_point{};
  static const bool watched_pair = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_WATCHED_PAIR");
    const char* index = core::GetEnv("SUPERROC_NEMO_INDEX_EXACT");
    return flag && std::string_view(flag) == "1" && index &&
           std::string_view(index) == "1";
  }();
  const bool watch =
      watched_pair && !plain && !s.retained && CanCheckWatchedPair(sampler);
  const auto first = SelectNext(state, sampler);
  TextDecodeStep step;
  if (first.stop) {
    step.stop = true;
    return step;
  }
  step.selections.push_back(first);
  // While a thought is being watched, its tokens decide what may follow them.
  // A copy of the state reads each kept token: what it forces or refuses ends
  // the round, and the next step starts there with the real state.
  std::optional<sampling::SamplerState> follow;
  if (plain && sampler.FollowsReasoning()) {
    follow.emplace(sampler);
    follow->Accept(first.token);
  }
  const auto room = session.MaxContext() - session.Position();
  // A restored snapshot carries logits but no hidden frontier. A normal
  // step regenerates that row. Never draft from stale request state.
  // A tool's name, and the opener of a required call, is written token by
  // token (CallNames).
  const bool can_draft =
      (plain || watch) && !s.calls.Open() && !s.calls.Opens(first.token) &&
      !(follow && follow->ForcedToken()) && depth_ != 0 && !s.hidden.empty() &&
      (draft_limit_ == 0 || session.Position() < draft_limit_);
  // SUPERROC_NEMO_VERIFY_KEEP checks two and three rows with fewer experts
  // than a plain step or a longer pass.
  static const bool keep = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_VERIFY_KEEP");
    return flag && flag[0] >= '5' && flag[0] <= '9' && !flag[1];
  }();
  // Require every expert on a watched pair. Keep these measurements out
  // of the depth controller for ordinary answers.
  const bool pair = watch && can_draft && !keep;
  // Where the reply repeats the conversation, the drafts are a copy of it.
  std::vector<std::uint32_t> copy;
  if (can_draft && !watch && s.copies && max_tokens > 1 && room > 1) {
    constexpr std::uint32_t kMostCopied =
        models::nemochonk::Session::kVerifyRows - 1;
    const auto found = s.copies->Propose(
        first.token, session.Position(),
        static_cast<std::uint32_t>(std::min<std::uint64_t>(
            kMostCopied, std::min<std::uint64_t>(max_tokens, room) - 1)),
        stochastic);
    copy.assign(found.begin(), found.end());
    // Four rows cost half as much again as three there.
    if (keep && copy.size() == 3)
      copy.pop_back();
  }
  const bool copied = !copy.empty();
  std::uint32_t depth = copied ? static_cast<std::uint32_t>(copy.size())
                               : (can_draft ? depth_ : 0);
  if (watch)
    depth = pair ? 1u : 0u;
  const bool measured =
      can_draft && !watch && !copied && adapt && max_tokens > 1 && room > 1;
  if (measured) {
    // The clock must not decide between passes with all experts and with
    // fewer, or it would decide the text.
    const auto most = static_cast<unsigned>(
        std::min<std::uint64_t>(keep ? std::min(depth_, 2u) : depth_,
                                std::min<std::uint64_t>(max_tokens, room) - 1));
    depth = s.policy.Choose(most, keep ? 1 : 0);
  }
  const auto observe = [&](unsigned accepted) {
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    s.policy.Observe(depth, accepted, ms);
    return ms;
  };
  static const bool timing = [] {
    const char* value = core::GetEnv("SUPERROC_NEMO_VERIFY_TIMING");
    return value && std::string_view(value) == "1";
  }();
  const auto report = [&](unsigned committed, double ms) {
    if (timing) {
      std::fprintf(stderr, "ADAPT depth=%u committed=%u ms=%.6f\n", depth,
                   committed, ms);
    }
  };
  if (depth == 0 || max_tokens <= depth || room <= depth) {
    Advance(state, first.token);
    if (measured)
      report(1, observe(0));
    return step;
  }
  auto preview = pair ? BeginWatchedPair(sampler, first.token) : std::nullopt;
  if (pair && !preview) {
    Advance(state, first.token);
    return step;
  }
  const auto started = timing ? Clock::now() : Clock::time_point{};
  if (!copied || s.unread.tokens.size() >= 64)
    ReadCopied(s);
  const auto before = session.MtpRows();
  std::vector<std::uint32_t> chain;
  models::nemochonk::VerifyOutput pass;
  std::string error;
  const char* tree = core::GetEnv("SUPERROC_NEMO_TREE");
  const bool branch =
      !pair && !copied && tree &&
      (std::string_view(tree) == "1" || std::string_view(tree) == "selective");
  const char* device = core::GetEnv("SUPERROC_NEMO_RETAIN");
  // Rows that stay on the device give their argmax only. Where that is a token
  // this reply must not write, the pass ends in front of it and the next step
  // reads the kept row and picks among the others.
  const bool retain =
      !pair && !stochastic && device && std::string_view(device) == "1";
  const char* sample_prior_env = core::GetEnv("SUPERROC_NEMO_SAMPLE_PRIOR");
  static const bool multi_prior = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_MULTI_PRIOR");
    return flag && std::string_view(flag) == "1";
  }();
  // All linear rows have a complete logits_rows slot. A sampled pass keeps
  // the host logits too, including the rejection frontier.
  const bool sample_prior =
      stochastic && (depth == 1 || (multi_prior && !branch && depth <= 3)) &&
      sample_prior_env && std::string_view(sample_prior_env) == "1";
  const bool reuse_greedy = retain && s.retained.has_value();
  const bool reuse_sample =
      sample_prior && s.logits().size() == model_->config().vocab_size;
  const bool reuse = reuse_greedy || reuse_sample;
  // Sampled reuse still carries host logits so a stale device prior can
  // upload the unmodified frontier instead of failing the draft.
  const auto prior = reuse_greedy ? std::span<const float>{}
                                  : std::span<const float>(s.logits());
  models::nemochonk::Session::LeafProposal leaf;
  unsigned sibling = ~0u;
  if (copied) {
    chain = {static_cast<std::uint32_t>(first.token)};
    chain.insert(chain.end(), copy.begin(), copy.end());
  } else if (!session.DraftChainTokens(s.hidden, first.token, depth, &chain,
                                       &error, prior,
                                       branch ? &sibling : nullptr, reuse,
                                       couple && !branch ? &leaf : nullptr)) {
    throw std::runtime_error("draft failed: " + error);
  }
  std::array<float, 16> q{};
  unsigned pick = 0;
  if (leaf.valid) {
    // Fixed point CDF makes each q exactly representable as a float.
    // The draw and the residual must use precisely the same distribution.
    const float peak =
        *std::max_element(std::begin(leaf.scores), std::end(leaf.scores));
    double total = 0;
    double cdf[16];
    for (unsigned i = 0; i < 16; ++i) {
      total += std::exp((leaf.scores[i] - peak) / cfg.temperature);
      cdf[i] = total;
    }
    constexpr unsigned scale = 1u << 24;
    const double draw = sampler.Uniform() * scale;
    unsigned prev = 0;
    for (unsigned i = 0; i < 16; ++i) {
      const unsigned end = static_cast<unsigned>(cdf[i] / total * scale);
      q[i] = static_cast<float>(end - prev) / scale;
      if (draw >= prev && draw < end)
        pick = i;
      prev = end;
    }
    chain.back() = leaf.ids[pick];
  }
  const auto path = chain.size();
  const bool fork = sibling != ~0u;
  if (fork)
    chain.push_back(sibling);
  const auto drafted = timing ? Clock::now() : Clock::time_point{};
  // This is a heuristic screen. Keep it out of unfiltered sampling,
  // constraints, logprobs, trees, and every default configuration.
  static const float screen_margin = [] {
    const char* e = core::GetEnv("SUPERROC_NEMO_SHORT_HEAD");
    if (e && std::string_view(e) == "10")
      return 10.0F;
    if (e && std::string_view(e) == "14")
      return 14.0F;
    return 0.0F;
  }();
  const float margin =
      !fork && (retain || SamplesNearTheBest(cfg)) ? screen_margin : 0.0F;
  if (!session.Verify(chain, &pass, &error, !retain, fork, margin)) {
    throw std::runtime_error("nemochonk verify failed: " + error);
  }
  const auto vocab = model_->config().vocab_size;
  const auto verified = timing ? Clock::now() : Clock::time_point{};
  const auto h = s.hidden.size();
  if ((retain ? pass.argmax.size() != chain.size()
              : pass.logits.size() != chain.size() * vocab) ||
      pass.rows.size() != chain.size() * h) {
    throw std::runtime_error("nemochonk verify produced incomplete rows");
  }
  auto logits = std::span<const float>(pass.logits);
  std::uint32_t accepted = 0;
  bool alternate = false;
  while (accepted + 1 < path) {
    if (follow && follow->ForcedToken())
      break;
    TextRunnerToken target;
    if (retain) {
      target = pass.argmax[accepted];
      if (sampler.IsBanned(target))
        break;
    } else {
      const auto row =
          logits.subspan(static_cast<std::size_t>(accepted) * vocab, vocab);
      // As for a kept row: the next step picks among the others, from the
      // complete row.
      if (margin > 0.0F && BestIsBanned(row, sampler))
        break;
      if (pair) {
        if (path != 2 || fork || margin != 0.0F)
          throw std::runtime_error("nemochonk expected a full linear pair");
        const auto next = WatchedPairNext(*preview, row);
        if (!next)
          break;
        target = *next;
      } else if (leaf.valid && accepted + 2 == path) {
        // Maximal coupling. Accept mass min(p,q), then draw any correction
        // from (p-q)+. This uses the target's full filtered distribution.
        const auto p = sampler.Distribution(row);
        target = leaf.ids[pick];
        if (sampler.Uniform() * q[pick] >= p.probability(target))
          target = p.SampleResidual(leaf.ids, q, sampler.mutable_rng_state());
      } else {
        target = sampler.Sample(row);
      }
    }
    // Drawn again from the same row without the tokens that are refused there.
    if (follow && follow->IsBanned(target))
      break;
    alternate = fork && accepted + 2 == path && target == sibling;
    if (!alternate && target != chain[accepted + 1]) {
      if (stochastic)
        sampler.DeferSample(target);
      break;
    }
    if (s.stop_at_eos() && tokenizer_->IsStopToken(target)) {
      alternate = false;
      step.stop = true;
      break;
    }
    step.selections.push_back(
        {false, target, tokenizer_->DecodeTokenCopy(target)});
    if (follow)
      follow->Accept(target);
    ++accepted;
    if (s.calls.Opens(target))
      break;
  }
  if (!session.CommitVerify(accepted, &error, alternate,
                            retain || sample_prior)) {
    throw std::runtime_error("nemochonk commit failed: " + error);
  }
  if (copied) {
    // Every kept token goes with the checked row in front of it. The block
    // reads them in one go when the copy ends.
    auto& unread = s.unread;
    const auto start = session.Position() - accepted - 1;
    if (unread.position + unread.tokens.size() != start)
      ReadCopied(s);
    if (unread.tokens.empty())
      unread.position = start;
    unread.tokens.insert(unread.tokens.end(), chain.begin(),
                         chain.begin() + accepted + 1);
    unread.rows.insert(unread.rows.end(), s.hidden.begin(), s.hidden.end());
    unread.rows.insert(unread.rows.end(), pass.rows.begin(),
                       pass.rows.begin() + accepted * h);
  } else {
    // Roll back relative to the actual draft prefix, which can be shorter
    // than the target prefix after a cache hit or a plain step.
    session.RollbackMtp(before + accepted + 1);
  }
  const auto frontier = alternate ? path : accepted;
  if (retain) {
    s.set_logits({});
    s.retained = pass.argmax[frontier];
  } else {
    const auto row = logits.subspan(frontier * vocab, vocab);
    s.set_logits({row.begin(), row.end()});
  }
  s.set_shortlist(margin > 0.0F);
  s.hidden.assign(pass.rows.begin() + frontier * h,
                  pass.rows.begin() + (frontier + 1) * h);
  s.set_position(session.Position());
  for (const auto& selection : step.selections)
    s.calls.Accept(selection.token, selection.piece);
  if (s.copies) {
    std::vector<TextRunnerToken> kept;
    for (const auto& selection : step.selections)
      kept.push_back(selection.token);
    s.copies->Commit(first.token,
                     std::span<const TextRunnerToken>(kept).subspan(1),
                     kept.size() - 1);
  }
  const auto done = timing ? Clock::now() : Clock::time_point{};
  if (measured)
    report(accepted + 1, observe(accepted));
  if (timing) {
    auto ms = [](auto end, auto start) {
      return std::chrono::duration<double, std::milli>(end - start).count();
    };
    std::fprintf(stderr, "ROUND %d %zu %d %u %d %.6f %.6f %.6f\n",
                 int(stochastic), chain.size(), int(fork), accepted,
                 int(alternate), ms(drafted, started), ms(verified, drafted),
                 ms(done, verified));
  }
  step.draft_rounds = 1;
  step.draft_tokens = chain.size() - 1;
  step.draft_accepted_tokens = accepted;
  step.lookup_tokens = copied ? step.draft_tokens : 0;
  step.lookup_accepted_tokens = copied ? accepted : 0;
  return step;
}

void NemochonkTextRunner::Advance(TextRunnerState& state,
                                  TextRunnerToken token) const {
  NemochonkRunnerState& s = RequireNemochonkState(state);
  const std::uint32_t one[1] = {static_cast<std::uint32_t>(token)};
  models::nemochonk::ForwardOutput out;
  std::string error;
  if (!s.session().Forward(one, &out, false, &error)) {
    throw std::runtime_error("nemochonk advance failed: " + error);
  }
  if (depth_)
    s.hidden = std::move(out.hidden);
  s.set_logits(std::move(out.logits));
  s.set_position(s.session().Position());
  s.calls.Accept(token, tokenizer_->DecodeTokenCopy(token));
  if (s.copies)
    s.copies->Commit(token, std::span<const TextRunnerToken>{}, 0);
}

const models::nemochonk::TokensByText& NemochonkTextRunner::tokens_by_text()
    const {
  std::call_once(tokens_by_text_once_, [this] {
    const auto count =
        static_cast<tokenization::TokenId>(tokenizer_->GetVocabSize());
    tokens_by_text_.reserve(count);
    for (tokenization::TokenId id = 0; id < count; ++id)
      tokens_by_text_.emplace(tokenizer_->DecodeTokenCopy(id), id);
  });
  return tokens_by_text_;
}

std::size_t NemochonkTextRunner::CheckpointPosition(
    const TextRunnerState& state) const {
  return RequireNemochonkState(state).session().Position();
}

std::size_t NemochonkTextRunner::SnapshotPayloadBytes(
    const TextRunnerState& state) const {
  const auto& s = RequireNemochonkState(state);
  if (s.session().Position() == 0 ||
      s.full_logits().size() != model_->config().vocab_size) {
    throw std::runtime_error(
        "nemochonk snapshot requires frontier logits at a non-zero position");
  }
  // Must stay exactly the snapshot's PayloadBytes: the cache reserves this
  // prediction and skips the capture on any mismatch.
  const std::size_t image_bytes = model_->SessionBytes(s.session());
  const std::size_t logits_bytes = s.logits().size() * sizeof(float);
  const auto wire = CheckedAdd(
      CheckedAdd(kNemochonkPersistentSnapshotHeaderBytes, logits_bytes),
      image_bytes);
  return CoupledSampling() ? CheckedAdd(wire, s.hidden.size() * sizeof(float))
                           : wire;
}

std::optional<std::size_t> NemochonkTextRunner::SavedConversationBytes(
    std::size_t tokens, const TextRunnerState*) const {
  return NemochonkSnapshotEstimate(model_->config(), tokens,
                                   model_->config().vocab_size);
}

std::unique_ptr<TextRunnerSnapshot> NemochonkTextRunner::Snapshot(
    const TextRunnerState& state) const {
  const auto& s = RequireNemochonkState(state);
  if (s.session().Position() == 0 ||
      s.full_logits().size() != model_->config().vocab_size) {
    throw std::runtime_error(
        "nemochonk snapshot requires frontier logits at a non-zero position");
  }
  models::nemochonk::SharedRows shared;
  auto bytes = BuildNemochonkPayload(*model_, s, shared);
  auto result = std::make_unique<NemochonkRunnerSnapshot>(
      model_, std::move(bytes), s.session().Position());
  result->shared = std::move(shared);
  if (CoupledSampling())
    result->hidden = s.hidden;
  return result;
}

void NemochonkTextRunner::RestoreOrFork(
    TextRunnerState& state, const TextRunnerSnapshot& snapshot) const {
  const auto* nemochonk_snapshot =
      dynamic_cast<const NemochonkRunnerSnapshot*>(&snapshot);
  if (nemochonk_snapshot == nullptr ||
      nemochonk_snapshot->model.get() != model_.get() ||
      nemochonk_snapshot->bytes.empty()) {
    throw std::invalid_argument(
        "nemochonk snapshot does not belong to this model");
  }
  auto& restored = RequireNemochonkState(state);
  try {
    std::vector<std::uint8_t> scratch;
    RestoreNemochonkPayload(*model_, restored,
                            nemochonk_snapshot->Flat(scratch),
                            model_->config().vocab_size, max_context_);
    restored.hidden = nemochonk_snapshot->hidden;
  } catch (const std::exception& e) {
    restored.Invalidate();
    throw std::runtime_error(
        std::string("nemochonk snapshot restore failed: ") + e.what());
  }
  if (restored.session().Position() != nemochonk_snapshot->position) {
    restored.Invalidate();
    throw std::runtime_error(
        "nemochonk snapshot restore failed: position mismatch");
  }
}

std::size_t NemochonkTextRunner::PersistentSnapshotPayloadBytes(
    const TextRunnerSnapshot& snapshot) const {
  const auto* nemochonk_snapshot =
      dynamic_cast<const NemochonkRunnerSnapshot*>(&snapshot);
  if (nemochonk_snapshot == nullptr ||
      nemochonk_snapshot->model.get() != model_.get() ||
      nemochonk_snapshot->bytes.empty()) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot does not belong to this model");
  }
  const NemochonkPayloadFields fields = ValidateNemochonkPayloadHeader(
      nemochonk_snapshot->bytes, model_->config().vocab_size, max_context_,
      nemochonk_snapshot->shared.Bytes());
  if (fields.position != nemochonk_snapshot->position) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot position is invalid");
  }
  return nemochonk_snapshot->bytes.size() + nemochonk_snapshot->shared.Bytes();
}

std::size_t NemochonkTextRunner::SerializePersistentSnapshot(
    const TextRunnerSnapshot& snapshot,
    std::span<std::uint8_t> destination) const {
  const std::size_t bytes = PersistentSnapshotPayloadBytes(snapshot);
  if (destination.size() != bytes) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot serialization failed");
  }
  const auto& saved = static_cast<const NemochonkRunnerSnapshot&>(snapshot);
  saved.shared.Expand(saved.bytes, destination);
  return bytes;
}

void NemochonkTextRunner::StreamPersistentSnapshot(
    const TextRunnerSnapshot& snapshot, const SnapshotSink& sink) const {
  (void)PersistentSnapshotPayloadBytes(snapshot);
  std::vector<std::uint8_t> scratch;
  sink(static_cast<const NemochonkRunnerSnapshot&>(snapshot).Flat(scratch));
}

void NemochonkTextRunner::RestorePersistentSnapshot(
    TextRunnerState& state, std::span<const std::uint8_t> payload) const {
  auto& s = RequireNemochonkState(state);
  try {
    RestoreNemochonkPayload(*model_, s, payload, model_->config().vocab_size,
                            max_context_);
  } catch (const std::exception& e) {
    s.Invalidate();
    throw std::runtime_error(
        std::string("nemochonk persistent snapshot restore failed: ") +
        e.what());
  }
}

NemochonkRunnerState& RequireNemochonkState(TextRunnerState& state) {
  auto* s = dynamic_cast<NemochonkRunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not NemoChonk");
  }
  return *s;
}

const NemochonkRunnerState& RequireNemochonkState(
    const TextRunnerState& state) {
  const auto* s = dynamic_cast<const NemochonkRunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not NemoChonk");
  }
  return *s;
}

}  // namespace superroc::server
