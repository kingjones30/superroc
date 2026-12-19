#include "src/cli/serve/raon1_text_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_identity.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/raon1/chat_template.hpp"

namespace superroc::server {
namespace {

namespace rchat = superroc::models::raon1::chat;

/// Stability identity for a retained raon1 continuation. The recurrent
/// (RDA) state and the MLA latent rows are both layout-sensitive, so this
/// covers the model family, the tokenizer, the template and the state layout.
constexpr std::string_view kRaon1StateAbi = "raon1-raon1mini-session-v1";
constexpr std::uint32_t kRaon1PayloadVersion = 1;

bool IsRaon1Sha256Hex(std::string_view value) noexcept {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

/// Restart-safe identity of a saved Raon engine image: every input that
/// changes what the image means or where a restored sequence's next prompt
/// pass starts. Kernel routes are left out, as in the other identities.
std::vector<std::uint8_t> Raon1CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::uint32_t max_context) {
  if (!IsRaon1Sha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Raon-1 disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=superroc-text-continuation-v2\n"
           << "model_kind=raon1-mini\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "state_abi=" << kRaon1StateAbi << '\n'
           << "payload_layout=raon1-engine-snapshot-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "prefill_batch="
           << (models::raon1::BatchedPrefillEnabled() ? "on" : "off") << '\n'
           << "prefill_chunk_tokens=" << models::raon1::PrefillChunkTokens()
           << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

/// Immutable host-side continuation: the engine snapshot bytes at `position`
/// (RDA state, MLA rows, tokens, last row's logits). The pool retains these
/// and restores them into a leased state, which then prefills only the tokens
/// past the snapshot.
struct Raon1RunnerSnapshot final : public TextRunnerSnapshot {
  Raon1RunnerSnapshot(std::shared_ptr<models::raon1::Model> model,
                      std::vector<std::uint8_t> bytes, std::uint32_t position)
      : model(std::move(model)), bytes(std::move(bytes)), position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return bytes.size();
  }

  std::shared_ptr<models::raon1::Model> model;
  std::vector<std::uint8_t> bytes;
  std::uint32_t position{0};
};

std::string ToRaonRoleName(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
    case tokenization::ChatRole::kDeveloper:
      return "system";
    case tokenization::ChatRole::kUser:
      return "user";
    case tokenization::ChatRole::kAssistant:
      return "assistant";
    case tokenization::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

}  // namespace

TextRunnerMeasuredResources Raon1RunnerState::MeasuredResources()
    const noexcept {
  TextRunnerMeasuredResources r;
  r.per_request_state_bytes = session_ ? session_->AllocatedBytes() : 0;
  return r;
}

void Raon1RunnerState::Invalidate() noexcept {
  if (session_) {
    session_->Reset();
    position_ = 0;
  }
}

Raon1TextRunner::Raon1TextRunner(
    std::shared_ptr<models::raon1::Model> model,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::uint32_t max_context, std::string artifact_fingerprint)
    : model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      max_context_(max_context != 0 ? max_context : model_->MaxContext()) {
  if (artifact_fingerprint.empty()) {
    return;
  }
  // The disk tier stores the RAM snapshot's engine image, which only the
  // ROCm backend produces.
  if (model_->backend() != models::raon1::BackendKind::kRocm) {
    throw std::invalid_argument("Raon-1 disk cache needs the ROCm backend");
  }
  persistence_ = TextRunnerPersistenceDescriptor{
      .compatibility_identity =
          Raon1CompatibilityIdentity(artifact_fingerprint, max_context_),
      .payload_version = kRaon1PayloadVersion,
  };
}

Raon1TextRunner::~Raon1TextRunner() = default;

TextRunnerDescriptor Raon1TextRunner::Descriptor() const {
  TextRunnerDescriptor d;
  d.model_id = model_->ModelName();
  d.state_abi = std::string(kRaon1StateAbi);
  d.max_context = max_context_;
  d.capabilities.incremental_prefill = true;
  // The snapshot family is implemented below on the engine's host-side
  // state save / restore: the scheduler keeps an immutable snapshot at the
  // end of the prompt (and at the stable PreparePrompt boundary) and a later
  // request restores it and prefills only the new tokens.
  d.capabilities.snapshot = true;
  d.capabilities.fork = true;
  // A finished turn keeps its live session (RDA state + MLA latent rows) and
  // the next turn prefills only the tokens past the shared prefix.
  d.capabilities.prefix_reuse = true;
  // DFlash is the next step; until it is wired the scheduler must take the
  // one-token decode path only.
  d.capabilities.multi_token_decode = false;
  // QwenTokenizer::Decode is the exact concatenation of the per-token pieces
  // this runner publishes (DecodeTokenCopy), the same pieces raon1_chat joins,
  // so the incremental stream is exact and stop sequences can match on it.
  d.capabilities.incremental_text_is_exact = true;
  // The disk tier (--cache-disk) rides the snapshot family above; the
  // constructor configures it only when the loader passed a fingerprint, so
  // this stays empty (and the pool refuses a store) without one.
  d.persistence = persistence_;
  return d;
}

TextRunnerResourceClaim Raon1TextRunner::ResourceClaim() const {
  TextRunnerResourceClaim c;
  c.resident_weights_bytes = model_->ResidentBytes();
  // The raon1 engine does not expose a SessionBytes() estimate, so the
  // per-request state and scratch claims stay "not yet measurable" (the
  // std::nullopt contract): the pool skips the capacity check and CreateState
  // fails loudly if memory is really short. Raon1RunnerState::MeasuredResources
  // still reports the real session bytes for accounting.
  c.state_capacity_bytes = std::nullopt;
  c.per_request_state_bytes = std::nullopt;
  c.temporary_scratch_bytes = std::nullopt;
  // Eight snapshots at a 2,600-token prompt (the seat follow-up probe): each
  // is the RDA state plus the MLA rows, tokens and logits the engine reports.
  c.retained_snapshot_capacity_bytes =
      8 * model_->SnapshotBytesAt(/*position=*/2600);
  c.requires_device_runtime_lock =
      model_->backend() == models::raon1::BackendKind::kRocm;
  return c;
}

std::vector<TextExecutionPlan> Raon1TextRunner::SupportedPlans() const {
  std::vector<TextExecutionPlan> plans;
  plans.push_back(TextExecutionPlan{TextExecutionPlanKind::kSerial, 1});
  return plans;
}

std::shared_ptr<const sampling::ConstraintVocabulary>
Raon1TextRunner::BuildConstraintVocabulary() const {
  return std::make_shared<const sampling::ConstraintVocabulary>(
      tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
        return sampling::ConstraintVocabulary::Piece{
            tokenizer_->DecodeTokenCopy(id), tokenizer_->IsStopToken(id)};
      });
}

std::uint32_t Raon1TextRunner::VocabularySize() const {
  return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
}

std::vector<TextRunnerToken> Raon1TextRunner::Tokenize(
    std::string_view text) const {
  return tokenizer_->Encode(text);
}

std::optional<TextRunnerToken> Raon1TextRunner::RawPromptBos() const {
  return tokenizer_->RawPromptBos();
}

std::optional<std::vector<TextRunnerToken>> Raon1TextRunner::RenderAndTokenize(
    const ChatRequest& request) const {
  // The compiled raon1 template renders the tools-list system turn, system /
  // user / assistant / tool content, preserved thinking, and assistant
  // tool_calls in the template's Qwen native framing. Tool calls are parsed
  // after generation (UnconstrainedNativeTools), so nothing here constrains
  // sampling; a request without tools renders exactly as before.
  std::vector<rchat::Message> messages;
  messages.reserve(request.messages.size());
  for (const auto& m : request.messages) {
    rchat::Message out;
    out.role = ToRaonRoleName(m.role);
    out.content = m.content;
    out.reasoning = m.thought;
    out.tool_calls.reserve(m.tool_calls.size());
    for (const auto& c : m.tool_calls) {
      rchat::ToolCall call;
      call.name = c.name;
      call.arguments.reserve(c.arguments.size());
      for (const auto& a : c.arguments) {
        call.arguments.push_back({a.name, a.value});
      }
      out.tool_calls.push_back(std::move(call));
    }
    messages.push_back(std::move(out));
  }

  std::vector<rchat::Tool> tools;
  tools.reserve(request.tools.size());
  for (const auto& t : request.tools) {
    rchat::Tool tool;
    tool.name = t.name;
    tool.description = t.description;
    tool.parameters_json = t.parameters_json.empty() ? "{}" : t.parameters_json;
    tool.definition_json = t.definition_json;
    tools.push_back(std::move(tool));
  }

  rchat::RenderOptions options;
  options.add_generation_prompt = true;
  // Thinking is on unless the request explicitly disables it: raon1_chat's
  // quality gates render the same generation prompt with thinking on, and the
  // byte-identical serve gate depends on it. The template itself carries no
  // reasoning-effort line (CONTRACT raon1 §6: effort steering is not
  // implemented, so it is not rendered here either).
  options.enable_thinking = request.reasoning.enabled.value_or(true);

  std::string error;
  auto rendered = rchat::RenderChat(messages, tools, options, &error);
  if (!rendered.has_value()) {
    return std::nullopt;
  }
  tokenization::TokenizerOptions tokenizer_options;
  tokenizer_options.parse_special_tokens = true;
  return tokenizer_->Encode(*rendered, tokenizer_options);
}

std::optional<TextPreparedPrompt> Raon1TextRunner::PreparePrompt(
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
  TextPreparedPrompt prepared{std::move(*tokens), {}, 0};
  // Stable frontier like the Qwen text path: the template appends messages
  // only, so a follow-up that rewrites the assistant framing (for example by
  // dropping the reasoning) diverges exactly where the continued render
  // does. The boundary is rounded down to a multiple of the engine's prefill
  // chunk so a restored state continues with a cold run's own chunk sequence.
  auto continuation = request;
  continuation.messages.emplace_back(tokenization::ChatRole::kUser, "");
  if (const auto continued = RenderAndTokenize(continuation)) {
    const std::size_t stable = static_cast<std::size_t>(
        std::mismatch(prepared.tokens.begin(), prepared.tokens.end(),
                      continued->begin(), continued->end())
            .first -
        prepared.tokens.begin());
    const std::uint32_t chunk = models::raon1::PrefillChunkTokens();
    prepared.cache_prefix_tokens = chunk == 0 ? 0 : stable / chunk * chunk;
  }
  return prepared;
}

std::string Raon1TextRunner::Decode(
    std::span<const TextRunnerToken> tokens) const {
  return tokenizer_->Decode(tokens);
}

TextGenerationBackend::InitialOutputState Raon1TextRunner::InitialOutputState(
    const ChatRequest& request) const {
  // The generation prompt opens ` thinking\n` when thinking is on, so the
  // model's first bytes already are reasoning content. When thinking is off
  // the prompt closes the block itself and the reply starts as content.
  return request.reasoning.enabled.value_or(true)
             ? TextGenerationBackend::InitialOutputState::kReasoning
             : TextGenerationBackend::InitialOutputState::kContent;
}

std::unique_ptr<TextRunnerState> Raon1TextRunner::CreateState() const {
  std::string error;
  auto session = model_->CreateSession(core::SessionMode::kAutoregressive,
                                       max_context_, &error);
  if (!session) {
    throw std::runtime_error("raon1: cannot create a session: " + error);
  }
  return std::make_unique<Raon1RunnerState>(std::move(session));
}

TextPrefillStep Raon1TextRunner::Prefill(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens) const {
  Raon1RunnerState& s = RequireRaon1State(state);
  models::raon1::Session& session = s.session();

  if (offset == 0) {
    session.Reset();
    s.set_position(0);
  } else if (offset != session.Position()) {
    throw std::logic_error(
        "raon1: prefill offset does not match the session position");
  }

  const std::size_t end = std::min(prompt.size(), offset + max_input_tokens);
  if (end > offset) {
    // Session::EvaluateBatch runs the batched prompt pass in chunks, or the
    // token-by-token decode step with SUPERROC_RAON_BATCHED_PREFILL=0, so both
    // configurations score the same window.
    std::vector<std::int32_t> chunk;
    chunk.reserve(end - offset);
    for (std::size_t i = offset; i < end; ++i) {
      chunk.push_back(static_cast<std::int32_t>(prompt[i]));
    }
    std::string error;
    if (!session.EvaluateBatch(chunk, &error)) {
      throw std::runtime_error("raon1 prefill failed: " + error);
    }
  }
  s.set_position(session.Position());

  TextPrefillStep step;
  step.consumed_tokens = end - offset;
  // Decode-ready only at the prompt frontier: the scheduler requires
  // decode_ready == (offset + consumed == prompt.size()).
  step.decode_ready =
      end == prompt.size() && end > offset && !session.Logits().empty();
  return step;
}

TextDecodeSelection Raon1TextRunner::SelectNext(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  Raon1RunnerState& s = RequireRaon1State(state);
  const auto logits = s.session().Logits();
  if (logits.empty()) {
    throw std::runtime_error("raon1: SelectNext with no logits");
  }
  const auto token = static_cast<TextRunnerToken>(sampler.Sample(logits));
  if (s.stop_at_eos() && tokenizer_->IsStopToken(token)) {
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

std::optional<TextDecodeSelection> Raon1TextRunner::PreviewFirstToken(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  // SelectNext only samples the logits the prompt's last forward left in the
  // session; it advances nothing, and `sampler` is the scheduler's copy.
  return SelectNext(state, sampler);
}

void Raon1TextRunner::Advance(TextRunnerState& state,
                              TextRunnerToken token) const {
  Raon1RunnerState& s = RequireRaon1State(state);
  std::string error;
  if (!s.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
    throw std::runtime_error("raon1 advance failed: " + error);
  }
  s.set_position(s.session().Position());
}

std::size_t Raon1TextRunner::CheckpointPosition(
    const TextRunnerState& state) const {
  return RequireRaon1State(state).session().Position();
}

std::size_t Raon1TextRunner::SnapshotPayloadBytes(
    const TextRunnerState& state) const {
  return RequireRaon1State(state).session().SnapshotBytes();
}

std::unique_ptr<TextRunnerSnapshot> Raon1TextRunner::Snapshot(
    const TextRunnerState& state) const {
  auto& session = RequireRaon1State(state).session();
  std::vector<std::uint8_t> bytes;
  std::string error;
  if (!session.SaveSnapshot(bytes, &error)) {
    throw std::runtime_error("raon1 snapshot failed: " + error);
  }
  return std::make_unique<Raon1RunnerSnapshot>(model_, std::move(bytes),
                                               session.Position());
}

void Raon1TextRunner::RestoreOrFork(TextRunnerState& state,
                                    const TextRunnerSnapshot& snapshot) const {
  const auto* raon_snapshot =
      dynamic_cast<const Raon1RunnerSnapshot*>(&snapshot);
  if (raon_snapshot == nullptr || raon_snapshot->model.get() != model_.get() ||
      raon_snapshot->bytes.empty()) {
    throw std::invalid_argument("raon1 snapshot does not belong to this model");
  }
  auto& restored = RequireRaon1State(state);
  std::string error;
  if (!restored.session().RestoreSnapshot(raon_snapshot->bytes, &error)) {
    throw std::runtime_error("raon1 snapshot restore failed: " + error);
  }
  restored.set_position(restored.session().Position());
}

std::size_t Raon1TextRunner::PersistentSnapshotPayloadBytes(
    const TextRunnerSnapshot& snapshot) const {
  const auto* raon_snapshot =
      dynamic_cast<const Raon1RunnerSnapshot*>(&snapshot);
  if (raon_snapshot == nullptr || raon_snapshot->model.get() != model_.get() ||
      raon_snapshot->bytes.empty()) {
    throw std::invalid_argument(
        "raon1 persistent snapshot does not belong to this model");
  }
  return raon_snapshot->bytes.size();
}

std::size_t Raon1TextRunner::SerializePersistentSnapshot(
    const TextRunnerSnapshot& snapshot,
    std::span<std::uint8_t> destination) const {
  const std::size_t bytes = PersistentSnapshotPayloadBytes(snapshot);
  if (destination.size() != bytes) {
    throw std::invalid_argument(
        "raon1 persistent snapshot serialization failed");
  }
  std::memcpy(destination.data(),
              static_cast<const Raon1RunnerSnapshot&>(snapshot).bytes.data(),
              bytes);
  return bytes;
}

void Raon1TextRunner::StreamPersistentSnapshot(
    const TextRunnerSnapshot& snapshot, const SnapshotSink& sink) const {
  (void)PersistentSnapshotPayloadBytes(snapshot);
  sink(static_cast<const Raon1RunnerSnapshot&>(snapshot).bytes);
}

void Raon1TextRunner::RestorePersistentSnapshot(
    TextRunnerState& state, std::span<const std::uint8_t> payload) const {
  Raon1RunnerState& s = RequireRaon1State(state);
  std::string error;
  if (payload.empty() || !s.session().RestoreSnapshot(payload, &error)) {
    s.Invalidate();
    throw std::runtime_error("raon1 persistent snapshot restore failed: " +
                             error);
  }
  const std::uint32_t position = s.session().Position();
  if (position == 0 || position > max_context_) {
    s.Invalidate();
    throw std::runtime_error(
        "raon1 persistent snapshot restored an invalid position");
  }
  s.set_position(position);
}

Raon1RunnerState& RequireRaon1State(TextRunnerState& state) {
  auto* s = dynamic_cast<Raon1RunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Raon-1 mini");
  }
  return *s;
}

const Raon1RunnerState& RequireRaon1State(const TextRunnerState& state) {
  const auto* s = dynamic_cast<const Raon1RunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Raon-1 mini");
  }
  return *s;
}

}  // namespace superroc::server
