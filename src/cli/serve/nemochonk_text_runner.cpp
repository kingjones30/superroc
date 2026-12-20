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
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/canonical.hpp"
#include "src/core/gguf_identity.hpp"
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
constexpr std::size_t kNemochonkPersistentSnapshotHeaderBytes = 64;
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
       {"SUPERROC_NEMO_PREFILL_MASS", "SUPERROC_NEMO_VERIFY_KEEP",
        "SUPERROC_NEMO_SHORT_HEAD"}) {
    const char* value = core::GetEnv(name);
    if (value && *value)
      identity << name << '=' << std::strlen(value) << ':'
               << std::string_view(value).substr(0, 2) << '\n';
  }
  if (core::CanonicalCacheOn()) {
    identity << "prompt_cache=canonical-v1\n";
  }
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

/// The engine image size at `position` for one non-drafting session (the
/// trailing prediction block's rows stay zero). Mirrors the engine's own
/// SessionBytes formula so the snapshot capacity claim matches what the
/// snapshots reserve.
std::size_t NemochonkSnapshotEstimate(
    const models::nemochonk::NemoChonkConfig& c, std::uint64_t position,
    std::uint64_t vocab) {
  std::uint64_t bytes = 2 * kNemochonkPersistentSnapshotHeaderBytes;
  bytes += vocab * sizeof(float);
  bytes += static_cast<std::uint64_t>(c.hyper_connection_count) *
           c.hidden_size * sizeof(float);
  for (std::uint32_t b = 0; b < c.block_count; ++b) {
    if (c.IsGdp(b)) {
      const std::uint64_t heads = c.ssm_group_count;
      const std::uint64_t key_dim = c.ssm_state_size;
      const std::uint64_t value_dim = heads == 0 ? 0 : c.ssm_inner_size / heads;
      const std::uint64_t q_width = heads * key_dim;
      const std::uint64_t channels = 4 * q_width + 3 * c.ssm_inner_size;
      bytes += (static_cast<std::uint64_t>(c.ssm_conv_kernel) - 1) * channels *
               sizeof(float);
      bytes += heads * value_dim * key_dim * sizeof(float);
    } else {
      bytes += position *
               (static_cast<std::uint64_t>(c.key_length) + c.value_length +
                c.indexer_key_length) *
               sizeof(std::uint16_t);
    }
  }
  return static_cast<std::size_t>(bytes);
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
    return bytes.size() + hidden.size() * sizeof(float);
  }

  std::shared_ptr<models::nemochonk::Model> model;
  std::vector<std::uint8_t> bytes;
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
    std::uint32_t max_context) {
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
  if (total_bytes != payload.size() ||
      CheckedAdd(CheckedAdd(kNemochonkPersistentSnapshotHeaderBytes,
                            static_cast<std::size_t>(logits_bytes)),
                 static_cast<std::size_t>(image_bytes)) != payload.size()) {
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
    const models::nemochonk::Model& model, const NemochonkRunnerState& s) {
  const models::nemochonk::Session& session = s.session();
  const std::uint32_t position = session.Position();
  const auto& logits = s.logits();
  const std::size_t image_bytes = model.SessionBytes(session);
  const std::size_t logits_bytes = logits.size() * sizeof(float);
  const std::size_t total_bytes = CheckedAdd(
      CheckedAdd(kNemochonkPersistentSnapshotHeaderBytes, logits_bytes),
      image_bytes);
  std::vector<std::uint8_t> payload(total_bytes, std::uint8_t{0});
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
  const std::size_t image_offset =
      kNemochonkPersistentSnapshotHeaderBytes + logits_bytes;
  model.SaveSession(session, std::span<std::uint8_t>(
                                 payload.data() + image_offset, image_bytes));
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
  s.policy.Reset();
  s.set_position(fields.position);
  s.set_logits(std::move(logits));
}

}  // namespace

void NemochonkRunnerState::DraftPolicy::Reset() noexcept {
  *this = DraftPolicy();
}

unsigned NemochonkRunnerState::DraftPolicy::Choose() const noexcept {
  const auto& h = history[last_hit];
  // Alternate four samples per arm, then recheck the other depth every
  // sixteen visits. Compare pooled committed tokens / elapsed time.
  if (h.rounds < 8)
    return 1 + (h.rounds & 1u);
  const auto& one = h.arm[0];
  const auto& two = h.arm[1];
  const bool deeper = two.tokens * one.ms > one.tokens * two.ms;
  const bool explore = (h.rounds & 15u) == 15u;
  return deeper != explore ? 2u : 1u;
}

void NemochonkRunnerState::DraftPolicy::Observe(unsigned depth,
                                                unsigned committed,
                                                double ms) noexcept {
  auto& h = history[last_hit];
  auto& a = h.arm[depth - 1];
  // Discount both sums equally. Charge the requested depth even if
  // confidence screening shortened the verified chain after drafting.
  a.tokens = a.tokens * 0.9375 + committed;
  a.ms = a.ms * 0.9375 + ms;
  ++h.rounds;
  last_hit = committed > 1;
}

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
    retained.reset();
    logits_.clear();
    hidden.clear();
    policy.Reset();
  }
}

NemochonkTextRunner::NemochonkTextRunner(
    std::shared_ptr<models::nemochonk::Model> model,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::uint32_t max_context, std::string artifact_fingerprint,
    std::uint32_t depth, std::uint32_t draft_limit)
    : model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      max_context_(max_context),
      depth_(depth),
      draft_limit_(draft_limit) {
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
  // Eight snapshots at the seat follow-up probe's prompt size: each is the
  // session image the engine reports at that position plus the frontier
  // logits the snapshot carries.
  const std::uint32_t estimate_position =
      std::min<std::uint32_t>(max_context_, 2600);
  const std::size_t snapshot_estimate = NemochonkSnapshotEstimate(
      model_->config(), estimate_position, model_->config().vocab_size);
  c.retained_snapshot_capacity_bytes = 8 * snapshot_estimate;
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
  const auto ids = tokenizer_->Encode(text);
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
  // The pinned template renders the system prompt, the tool list, the
  // reasoning effort and the assistant framing, and writes every control
  // string as its vocabulary id (the tokenizer's pre-split rule does not
  // register them, so text would split them). The template is applied to
  // plain messages; serving-side structured output has no schema to render.
  if (request.response_format) {
    throw std::invalid_argument("nemochonk: response_format is not supported");
  }
  const auto options =
      tokenization::ResolveNemoChonkChatOptions(request.reasoning, true);
  std::string error;
  auto ids = tokenization::NemoChonkRenderAndTokenize(
      *tokenizer_, request.messages, request.tools, options, &error);
  if (!ids.has_value()) {
    throw std::runtime_error("nemochonk: chat render failed: " + error);
  }
  std::vector<TextRunnerToken> tokens(ids->begin(), ids->end());
  // Thinking off: the template has no off level, so the prompt carries the
  // empty thought block as its first assistant tokens and the reply starts as
  // the answer. The two controls are vocabulary ids, never their spelling.
  if (tokenization::NemoChonkThinkingDisabled(request.reasoning)) {
    const auto prefill = tokenization::NemoChonkEmptyThinkPrefill();
    tokens.insert(tokens.end(), prefill.begin(), prefill.end());
  }
  return tokens;
}

TextGenerationBackend::InitialOutputState
NemochonkTextRunner::InitialOutputState(const ChatRequest& request) const {
  // The reply's own parse splits reasoning from content. The one phase the
  // serve path needs before that is the reasoning budget, which is armed only
  // for a reply that starts in reasoning: the request reports that phase when
  // it asked for thinking with a token budget, and the budget then forces
  // [/THINK] once the count is spent. A request that disables thinking has
  // the empty block pre-filled in the prompt, so it starts as content.
  if (!tokenization::NemoChonkThinkingDisabled(request.reasoning) &&
      request.reasoning.budget_tokens.has_value()) {
    return TextGenerationBackend::InitialOutputState::kReasoning;
  }
  return TextGenerationBackend::InitialOutputState::kContent;
}

std::optional<TextPreparedPrompt> NemochonkTextRunner::PreparePrompt(
    const ChatRequest& request) const {
  for (const auto& message : request.messages) {
    if (!message.images.empty()) {
      throw std::invalid_argument("model does not support image input");
    }
  }
  auto tokens = RenderAndTokenize(request);
  if (!tokens) {
    return std::nullopt;
  }
  // The engine session is the continuation: the complete prompt is the
  // frontier the RAM tier keeps, so no earlier stable boundary is published.
  return TextPreparedPrompt{std::move(*tokens), {}, 0};
}

std::string NemochonkTextRunner::Decode(
    std::span<const TextRunnerToken> tokens) const {
  return tokenizer_->Decode(tokens);
}

tokenization::NemoChonkOutput NemochonkTextRunner::ParseOutput(
    std::span<const TextRunnerToken> tokens) const {
  return tokenization::ParseNemoChonkOutput(tokens, *tokenizer_);
}

std::unique_ptr<TextRunnerState> NemochonkTextRunner::CreateState() const {
  std::string error;
  auto session = model_->CreateSession(max_context_, &error);
  if (!session) {
    throw std::runtime_error("nemochonk: cannot create a session: " + error);
  }
  return std::make_unique<NemochonkRunnerState>(std::move(session));
}

void NemochonkTextRunner::SetPromptContext(
    TextRunnerState& state,
    std::shared_ptr<const TextPromptContext> context) const {
  TextModelRunner::SetPromptContext(state, std::move(context));
  // Exact live cache hits can skip Prefill and snapshot restore altogether.
  RequireNemochonkState(state).policy.Reset();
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

}  // namespace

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
  } else if (offset != session.Position()) {
    throw std::logic_error(
        "nemochonk: prefill offset does not match the session position");
  }

  const std::size_t remaining = prompt.size() - std::min(offset, prompt.size());
  const std::size_t take =
      std::min({remaining, max_input_tokens, NemochonkPrefillChunk()});
  const std::size_t end = offset + take;
  if (take != 0) {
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
           !session.PrimeMtp(s.hidden, prompt.subspan(offset, 1), &error)) ||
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
           !session.PrimeMtp(s.hidden, prompt.subspan(offset, 1), &error)) ||
          !session.PrimeMtp(
              std::span<const float>(out.rows).first((take - 1) * h),
              prompt.subspan(offset + 1, take - 1), &error)) {
        throw std::runtime_error("nemochonk MTP prime failed: " + error);
      }
    }
    if (depth_)
      s.hidden = std::move(out.hidden);
  }
  s.set_position(session.Position());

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
  const auto& cfg = sampler.config();
  if (s.retained && cfg.can_use_unmodified_argmax() &&
      !cfg.reasoning_loop_guard && !cfg.reasoning_word_ban &&
      !sampler.logprobs_enabled() && sampler.CanSelectArgmax(*s.retained)) {
    const auto token = *s.retained;
    if (s.stop_at_eos() && tokenizer_->IsStopToken(token))
      return TextDecodeSelection{true, 0, {}};
    return TextDecodeSelection{false, token,
                               tokenizer_->DecodeTokenCopy(token)};
  }
  if (s.logits().empty()) {
    throw std::runtime_error("nemochonk: SelectNext with no logits");
  }
  const auto token = static_cast<TextRunnerToken>(sampler.Sample(s.logits()));
  if (s.stop_at_eos() &&
      tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token))) {
    return TextDecodeSelection{true, 0, {}};
  }
  std::optional<sampling::CapturedTokenLogprobs> logprobs;
  if (sampler.logprobs_enabled()) {
    logprobs =
        sampler.CaptureLogprobs(s.logits(), token, sampler.logprobs_top_n());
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
  const bool stochastic = cfg.uses_random_sampling() && !cfg.constraint &&
                          !cfg.reasoning_budget && !cfg.penalties_enabled();
  const bool plain = (cfg.can_use_unmodified_argmax() || stochastic) &&
                     !cfg.reasoning_loop_guard && !cfg.reasoning_word_ban &&
                     !sampler.ForcedToken().has_value() &&
                     !sampler.logprobs_enabled();
  using Clock = std::chrono::steady_clock;
  static const bool adaptive = [] {
    const char* flag = core::GetEnv("SUPERROC_NEMO_ADAPT");
    return flag && std::string_view(flag) == "1";
  }();
  // A wall-clock-dependent depth changes the random draw sequence.
  const bool couple = stochastic && CoupledSampling();
  const bool adapt = adaptive && depth_ >= 2 && !couple;
  const auto begin = adapt ? Clock::now() : Clock::time_point{};
  const auto first = SelectNext(state, sampler);
  TextDecodeStep step;
  if (first.stop) {
    step.stop = true;
    return step;
  }
  step.selections.push_back(first);
  const auto room = session.MaxContext() - session.Position();
  const bool can_compare = adapt && max_tokens >= 3 && room >= 3;
  const auto depth = adapt ? (can_compare ? s.policy.Choose() : 1u) : depth_;
  // A restored snapshot carries logits but no hidden frontier. A normal
  // step regenerates that row. Never draft from stale request state.
  if (!plain || depth == 0 || s.hidden.empty() || max_tokens <= depth ||
      room <= depth || (draft_limit_ && session.Position() >= draft_limit_)) {
    Advance(state, first.token);
    return step;
  }
  static const bool timing = [] {
    const char* value = core::GetEnv("SUPERROC_NEMO_VERIFY_TIMING");
    return value && std::string_view(value) == "1";
  }();
  const auto started = timing ? Clock::now() : Clock::time_point{};
  const auto before = session.MtpRows();
  std::vector<std::uint32_t> chain;
  models::nemochonk::VerifyOutput pass;
  std::string error;
  const char* tree = core::GetEnv("SUPERROC_NEMO_TREE");
  const bool branch = tree && (std::string_view(tree) == "1" ||
                               std::string_view(tree) == "selective");
  const char* device = core::GetEnv("SUPERROC_NEMO_RETAIN");
  const bool retain = !stochastic && device && std::string_view(device) == "1";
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
  if (!session.DraftChainTokens(s.hidden, first.token, depth, &chain, &error,
                                prior, branch ? &sibling : nullptr, reuse,
                                couple && !branch ? &leaf : nullptr))
    throw std::runtime_error("draft failed: " + error);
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
  const bool eligible =
      !fork && (retain || (stochastic && cfg.min_p >= 0.005F &&
                           cfg.temperature <= 1 && cfg.min_keep <= 1));
  if (!session.Verify(chain, &pass, &error, !retain, fork,
                      eligible ? screen_margin : 0.0F)) {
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
    TextRunnerToken target;
    if (retain) {
      target = pass.argmax[accepted];
    } else {
      const auto row =
          logits.subspan(static_cast<std::size_t>(accepted) * vocab, vocab);
      if (leaf.valid && accepted + 2 == path) {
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
    ++accepted;
  }
  if (!session.CommitVerify(accepted, &error, alternate,
                            retain || sample_prior)) {
    throw std::runtime_error("nemochonk commit failed: " + error);
  }
  // Roll back relative to the actual draft prefix, which can be shorter
  // than the target prefix after a cache hit or a plain step.
  session.RollbackMtp(before + accepted + 1);
  const auto frontier = alternate ? path : accepted;
  if (retain) {
    s.set_logits({});
    s.retained = pass.argmax[frontier];
  } else {
    const auto row = logits.subspan(frontier * vocab, vocab);
    s.set_logits({row.begin(), row.end()});
  }
  s.hidden.assign(pass.rows.begin() + frontier * h,
                  pass.rows.begin() + (frontier + 1) * h);
  s.set_position(session.Position());
  const auto done =
      (timing || can_compare) ? Clock::now() : Clock::time_point{};
  if (can_compare) {
    const double ms =
        std::chrono::duration<double, std::milli>(done - begin).count();
    s.policy.Observe(depth, accepted + 1, ms);
    if (timing) {
      std::fprintf(stderr, "ADAPT depth=%u committed=%u ms=%.6f\n", depth,
                   accepted + 1, ms);
    }
  }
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
}

std::size_t NemochonkTextRunner::CheckpointPosition(
    const TextRunnerState& state) const {
  return RequireNemochonkState(state).session().Position();
}

std::size_t NemochonkTextRunner::SnapshotPayloadBytes(
    const TextRunnerState& state) const {
  const auto& s = RequireNemochonkState(state);
  if (s.session().Position() == 0 ||
      s.logits().size() != model_->config().vocab_size) {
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

std::unique_ptr<TextRunnerSnapshot> NemochonkTextRunner::Snapshot(
    const TextRunnerState& state) const {
  const auto& s = RequireNemochonkState(state);
  if (s.session().Position() == 0 ||
      s.logits().size() != model_->config().vocab_size) {
    throw std::runtime_error(
        "nemochonk snapshot requires frontier logits at a non-zero position");
  }
  auto bytes = BuildNemochonkPayload(*model_, s);
  auto result = std::make_unique<NemochonkRunnerSnapshot>(
      model_, std::move(bytes), s.session().Position());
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
    RestoreNemochonkPayload(*model_, restored, nemochonk_snapshot->bytes,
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
      nemochonk_snapshot->bytes, model_->config().vocab_size, max_context_);
  if (fields.position != nemochonk_snapshot->position) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot position is invalid");
  }
  return nemochonk_snapshot->bytes.size();
}

std::size_t NemochonkTextRunner::SerializePersistentSnapshot(
    const TextRunnerSnapshot& snapshot,
    std::span<std::uint8_t> destination) const {
  const std::size_t bytes = PersistentSnapshotPayloadBytes(snapshot);
  if (destination.size() != bytes) {
    throw std::invalid_argument(
        "nemochonk persistent snapshot serialization failed");
  }
  std::memcpy(
      destination.data(),
      static_cast<const NemochonkRunnerSnapshot&>(snapshot).bytes.data(),
      bytes);
  return bytes;
}

void NemochonkTextRunner::StreamPersistentSnapshot(
    const TextRunnerSnapshot& snapshot, const SnapshotSink& sink) const {
  (void)PersistentSnapshotPayloadBytes(snapshot);
  sink(static_cast<const NemochonkRunnerSnapshot&>(snapshot).bytes);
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
