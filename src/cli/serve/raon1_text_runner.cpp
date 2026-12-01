#include "src/cli/serve/raon1_text_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
    std::uint32_t max_context)
    : model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      max_context_(max_context != 0 ? max_context : model_->MaxContext()) {}

Raon1TextRunner::~Raon1TextRunner() = default;

TextRunnerDescriptor Raon1TextRunner::Descriptor() const {
  TextRunnerDescriptor d;
  d.model_id = model_->ModelName();
  d.state_abi = std::string(kRaon1StateAbi);
  d.max_context = max_context_;
  d.capabilities.incremental_prefill = true;
  // The snapshot family in TextModelRunner throws unless the runner implements
  // it, so this stays false rather than advertising a capability that would
  // then fault on use.
  d.capabilities.snapshot = false;
  d.capabilities.fork = false;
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
  // No persistence -- superroc's ValidateRunner refuses persistence without
  // snapshot+fork ("text runner persistence requires snapshot and fork
  // support"), which is exactly what this runner declares false above.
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
  c.retained_snapshot_capacity_bytes = std::size_t{0};
  c.requires_device_runtime_lock =
      model_->backend() == models::raon1::BackendKind::kRocm;
  return c;
}

std::vector<TextExecutionPlan> Raon1TextRunner::SupportedPlans() const {
  std::vector<TextExecutionPlan> plans;
  plans.push_back(TextExecutionPlan{TextExecutionPlanKind::kSerial, 1});
  return plans;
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
  // The compiled raon1 template renders system / user / assistant / tool
  // content and preserved thinking. It has no tool-definition section and no
  // assistant tool_calls block, so a request that needs either is refused
  // (nullopt) rather than silently dropping the definitions while the grammar
  // would constrain sampling.
  if (!request.tools.empty() &&
      request.tool_choice != ChatRequest::ToolChoice::kNone) {
    return std::nullopt;
  }
  std::vector<rchat::Message> messages;
  messages.reserve(request.messages.size());
  for (const auto& m : request.messages) {
    if (!m.tool_calls.empty()) {
      return std::nullopt;
    }
    rchat::Message out;
    out.role = ToRaonRoleName(m.role);
    out.content = m.content;
    out.reasoning = m.thought;
    messages.push_back(std::move(out));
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
  auto rendered = rchat::RenderChat(messages, options, &error);
  if (!rendered.has_value()) {
    return std::nullopt;
  }
  tokenization::TokenizerOptions tokenizer_options;
  tokenizer_options.parse_special_tokens = true;
  return tokenizer_->Encode(*rendered, tokenizer_options);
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
    // Session::EvaluateBatch runs the batched prompt pass in chunks when
    // SUPERROC_RAON_BATCHED_PREFILL=1 and the token-by-token decode step
    // otherwise, so both configurations score the same window.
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
