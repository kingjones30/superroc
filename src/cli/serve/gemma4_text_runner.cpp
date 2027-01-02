#include "src/cli/serve/gemma4_text_runner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/gemma4_messages.hpp"
#include "src/cli/serve/gemma4_snapshot_size.hpp"
#include "src/cli/serve/gemma_thought_form.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/shared_prefix.hpp"
#include "src/core/canonical.hpp"
#include "src/core/env.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/core/hip_launch_check.hpp"
#include "src/core/json.hpp"
#include "src/models/gemma4/chat_template.hpp"
#include "src/models/gemma4/constraint.hpp"
#include "src/models/gemma4/copy_check.hpp"
#include "src/models/gemma4/draft_draw.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/mtp/kat_mtp_pmin.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::server {
namespace {

namespace gchat = superroc::models::gemma4::chat;

/// The template's tool-RESULT opener. The model writes it after a call when
/// it expects the result next, so it ends generation and is never published.
constexpr std::string_view kGemma4ToolResponseMarker = "<|tool_response>";

/// The persistent payload's header: magic, payload version, header size,
/// the position, the engine snapshot byte count, the frontier-logit count,
/// the total size, the vocabulary (cross-check) and a flags word.
constexpr std::array<std::uint8_t, 8> kGemma4PersistentSnapshotMagic = {
    'G', '4', 'S', 'N', '0', '1', 'R', 'U'};
constexpr std::uint32_t kGemma4PersistentPayloadVersion = 1;
constexpr std::size_t kGemma4PersistentSnapshotHeaderBytes = 64;
/// Bit 0: the payload carries the frontier logits (always set today).
constexpr std::uint32_t kGemma4PersistentLogitsFlag = 1U << 0U;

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

/// After how many steps the chain of the MTP drafter looks at its proposal and
/// ends when it is under the gate: the ones behind it would not be verified.
/// SUPERROC_G4_DRAFT_LOOK: unset = after every step, 0 = never (every chain
/// runs to its full length), N = after the first N.
std::uint32_t DraftLooks() {
  static const std::uint32_t looks = [] {
    const char* env = core::GetEnv("SUPERROC_G4_DRAFT_LOOK");
    return env == nullptr
               ? std::numeric_limits<std::uint32_t>::max()
               : static_cast<std::uint32_t>(std::strtoul(env, nullptr, 10));
  }();
  return looks;
}

bool IsSha256Hex(std::string_view value) {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

/// The disk cache's compatibility identity for a gemma4 continuation. The
/// snapshot bytes are the engine's CONTRACT state written by this process's
/// prompt prefill routes, so the identity names the artifact (GGUF identity
/// hex), the tokenizer and template, the state ABI, the engine snapshot
/// layout, the active numerics routes (Engine::PromptRouteIdentity), the
/// context policy and, with a drafter, the draft artifact.
std::vector<std::uint8_t> Gemma4CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view draft_fingerprint,
    bool has_mtp, std::uint32_t max_context, std::uint32_t max_draft_tokens) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "gemma4 disk cache requires an artifact fingerprint");
  }
  if (has_mtp && !IsSha256Hex(draft_fingerprint)) {
    throw std::invalid_argument(
        "gemma4 MTP disk cache requires a draft artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=superroc-text-continuation-v2\n"
           << "model_kind=gemma4\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=gemma4-compiled-v1\n"
           << "state_abi=" << kGemma4StateAbi << '\n'
           << "payload_layout=gemma4-engine-contract-snapshot-v1\n"
           // The frontier logits ride every snapshot (Step 29), so a whole
           // prompt restores decode-ready.
           << "checkpoint_frontier=complete-prefix-v1\n"
           << "numerics=gemma4 prompt-route "
           << models::gemma4::gpu::Engine::PromptRouteIdentity() << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  if (has_mtp) {
    identity << "draft_backend=gemma4-mtp-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << draft_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n';
  }
  // A cache written with the canonical cache holds other checkpoints, and
  // prompt rows from other kernel routes, than one written without it.
  if (core::CanonicalCacheOn()) {
    identity << "prompt_cache=canonical-v1\n";
  }
  const std::string canonical = identity.str();
  std::vector<std::uint8_t> bytes{canonical.begin(), canonical.end()};
  AppendEngineBuildIdentity(bytes);
  return bytes;
}

/// With the canonical cache the stable snapshot boundary rounds down to a
/// multiple of this many tokens.
constexpr std::uint32_t kGemma4CacheGrid = 2048;

/// Where a prompt step from `offset` ends: after one pass of the engine at most
/// (models/gemma4/hip/gemma4_engine.hpp, Engine::PassRows).
std::size_t ChunkEnd(std::span<const TextRunnerToken> prompt,
                     std::size_t offset, std::size_t max_input_tokens,
                     std::size_t pass_rows) {
  return std::min(prompt.size(),
                  offset + std::min(max_input_tokens, pass_rows));
}

}  // namespace

TextRunnerMeasuredResources Gemma4RunnerState::MeasuredResources()
    const noexcept {
  TextRunnerMeasuredResources r;
  r.per_request_state_bytes = engine_ ? engine_->StateBytes() : 0;
  return r;
}

void Gemma4RunnerState::Invalidate() noexcept {
  if (engine_) {
    engine_->Reset();
    position_ = 0;
  }
  // The reset cleared the verify hidden rows the drafted chain reads.
  pending_ = PendingFrontier{};
  kept_ = {};
  set_logits_current(true);
  cycle_start_ = std::nullopt;
  hip_check::ForgetHandledError();
}

void Gemma4TextRunner::FeedDFlashTaps(TextRunnerState& state,
                                      std::uint32_t from,
                                      std::uint32_t to) const {
  if (dflash_ == nullptr || to <= from) {
    return;
  }
  Gemma4RunnerState& s = RequireGemma4State(state);
  const std::size_t width =
      s.engine().TapLayers().size() * s.engine().config().hidden_size;
  if (width == 0) {
    static std::atomic<bool> reported{false};
    if (!reported.exchange(true)) {
      std::fprintf(stderr, "gemma4 dflash: no tap layers armed; disarms\n");
    }
    dflash_armed_ = false;
    return;
  }
  // The verify pass settled when its logits were read; the tap copies ride
  // the same stream, so one sync makes them host-readable.
  if (hipStreamSynchronize(s.engine().Stream()) != hipSuccess) {
    dflash_armed_ = false;
    return;
  }
  std::vector<float> row(width);
  for (std::uint32_t r = from; r < to; ++r) {
    const float* device = s.engine().VerifyTapsRow(r);
    if (device == nullptr) {
      // The capture describes an older pass: this cycle runs undrafted.
      static std::atomic<bool> reported{false};
      if (!reported.exchange(true)) {
        std::fprintf(stderr,
                     "gemma4 dflash: verify row %u taps stale (rows armed "
                     "%u); disarms\n",
                     r, s.engine().PromptTapRows());
      }
      dflash_armed_ = false;
      return;
    }
    if (hipMemcpy(row.data(), device, width * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      dflash_armed_ = false;
      return;
    }
    dflash_->UpdateTargetHidden(row);
  }
}

Gemma4TextRunner::Gemma4TextRunner(
    std::shared_ptr<models::gemma4::gpu::Engine> engine,
    std::shared_ptr<models::gemma4::gpu::MtpGpu> drafter,
    std::uint32_t max_draft_tokens,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::string model_name, std::uint32_t max_context,
    std::string artifact_fingerprint, std::string draft_artifact_fingerprint,
    std::shared_ptr<hip::QwenDFlashGpuDraftBackend> dflash, float draft_p_min,
    bool copies)
    : engine_(std::move(engine)),
      drafter_(std::move(drafter)),
      max_draft_tokens_(std::min(max_draft_tokens,
                                 models::gemma4::gpu::Engine::kStepRows - 1)),
      draft_p_min_(draft_p_min),
      copies_(copies),
      tokenizer_(std::move(tokenizer)),
      model_name_(std::move(model_name)),
      max_context_(max_context != 0 &&
                           max_context <= engine_->config().context_length
                       ? max_context
                       : engine_->config().context_length),
      dflash_(std::move(dflash)) {
  if (dflash_ != nullptr) {
    dflash_context_.emplace(
        dflash_->TargetHistoryCapacity(),
        dflash_->TargetHiddenLayerIds().size() * engine_->config().hidden_size);
  }
  // The template's tool-RESULT opener is a control marker: generation ends
  // there, like an end-of-turn token (see IsStop).
  if (const auto special =
          tokenizer_->FindSpecialToken(kGemma4ToolResponseMarker)) {
    tool_response_token_ = static_cast<TextRunnerToken>(*special);
  } else if (const auto plain =
                 tokenizer_->FindVocabToken(kGemma4ToolResponseMarker)) {
    tool_response_token_ = static_cast<TextRunnerToken>(*plain);
  }
  // The thought opens with three tokens: the channel mark, the word and the
  // line break. Behind the word only the break may stand.
  if (const char* form_env = core::GetEnv("SUPERROC_GEMMA4_THOUGHT_FORM");
      form_env == nullptr || std::string_view(form_env) != "0") {
    tokenization::TokenizerOptions form_options;
    form_options.parse_special_tokens = true;
    const auto form_ids = tokenizer_->Encode(
        std::string("<|channel>thought") + "\n", form_options);
    if (form_ids.size() == 3) {
      thought_form_ =
          GemmaThoughtForm{static_cast<TextRunnerToken>(form_ids[0]),
                           static_cast<TextRunnerToken>(form_ids[1]),
                           static_cast<TextRunnerToken>(form_ids[2])};
    }
  }
  if (!artifact_fingerprint.empty()) {
    // The MTP drafter's window is request-scoped (ResetDraftMode at every
    // request start and restore), so a payload only names the draft artifact
    // to keep a file written with one configuration from restoring into a
    // server started with another.
    persistence_ = TextRunnerPersistenceDescriptor{
        .compatibility_identity = Gemma4CompatibilityIdentity(
            artifact_fingerprint, draft_artifact_fingerprint,
            drafter_ != nullptr, max_context_,
            static_cast<std::uint32_t>(max_draft_tokens_)),
        .payload_version = kGemma4PersistentPayloadVersion,
    };
  }
}

Gemma4TextRunner::~Gemma4TextRunner() {
  ::superroc::core::hip::StateMemory::Shared().Settle();
}

bool Gemma4TextRunner::RoutesExperts() const noexcept {
  return engine_->config().expert_count != 0;
}

TextRunnerDescriptor Gemma4TextRunner::Descriptor() const {
  TextRunnerDescriptor d;
  d.model_id = model_name_;
  d.state_abi = std::string(kGemma4StateAbi);
  d.max_context = max_context_;
  d.capabilities.incremental_prefill = true;
  // The snapshot family rides the engine's host-side state save/restore: the
  // scheduler keeps an immutable snapshot at the end of the prompt (and at
  // the stable PreparePrompt boundary) and a later request restores it and
  // prefills only the new tokens.
  d.capabilities.snapshot = true;
  d.capabilities.fork = true;
  // Every copy is a host buffer of its own: dropping one frees its memory.
  d.capabilities.snapshot_device_copies = true;
  // A finished turn keeps the live engine state (rings and planes) and the
  // next turn prefills only the tokens past the shared prefix.
  d.capabilities.prefix_reuse = true;
  // The stable boundary is saved behind the pass that runs over it, for the
  // disk too. The canonical cache promises a restored state the passes of a
  // cold run and keeps the boundary between two chunks.
  d.capabilities.in_pass_checkpoint = !core::CanonicalCacheOn();
  d.capabilities.in_pass_checkpoint_disk = !core::CanonicalCacheOn();
  // With drafts the runner's decode step publishes a whole drafted cycle
  // per call, so the scheduler must take the multi-token decode path. Plain
  // serving stays on the one-token path.
  d.capabilities.multi_token_decode = Drafts();
  // QwenTokenizer::Decode is the exact concatenation of the per-token pieces
  // this runner publishes (DecodeTokenCopy), the same pieces the template
  // joins, so the incremental stream is exact and stop sequences can match
  // on it.
  d.capabilities.incremental_text_is_exact = true;
  // Persistence is set from the artifact fingerprints (--cache-disk), unset
  // without them: the pool then builds no disk store and only the RAM
  // continuation cache is served, like the runners without persistence.
  d.persistence = persistence_;
  return d;
}

bool Gemma4TextRunner::IsStop(const Gemma4RunnerState& s,
                              TextRunnerToken token) const {
  if (s.stop_at_eos() &&
      tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token))) {
    return true;
  }
  // `<|tool_response>` ends the reply whatever the request says about eos: it
  // is framing for a tool result the server has not produced.
  if (tool_response_token_.has_value()) {
    return token == *tool_response_token_;
  }
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(
             token)) == kGemma4ToolResponseMarker;
}

TextRunnerResourceClaim Gemma4TextRunner::ResourceClaim() const {
  TextRunnerResourceClaim c;
  c.resident_weights_bytes =
      engine_->WeightBytes() +
      (drafter_ != nullptr ? drafter_->WeightBytes() : 0);
  // The engine does not expose a per-session capacity estimate beyond
  // StateBytes of the one built-in session, so the capacity and scratch
  // claims stay "not yet measurable" (the std::nullopt contract): the pool
  // skips the capacity check and CreateState fails loudly if memory is
  // really short. Gemma4RunnerState::MeasuredResources still reports the
  // real session bytes for accounting.
  c.state_capacity_bytes = std::nullopt;
  c.per_request_state_bytes = std::nullopt;
  c.temporary_scratch_bytes = std::nullopt;
  // The copies are host buffers of their own, so free memory limits them. With
  // little of it, eight conversations of 2,600 tokens stay.
  ClaimHostSnapshots(c,
                     8 * Gemma4SavedConversationBytes(engine_->config(), 2600));
  c.requires_device_runtime_lock = true;
  return c;
}

std::vector<TextExecutionPlan> Gemma4TextRunner::SupportedPlans() const {
  std::vector<TextExecutionPlan> plans;
  plans.push_back(TextExecutionPlan{TextExecutionPlanKind::kSerial, 1});
  return plans;
}

std::shared_ptr<const sampling::ConstraintVocabulary>
Gemma4TextRunner::BuildConstraintVocabulary() const {
  return std::make_shared<const sampling::ConstraintVocabulary>(
      tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
        return models::gemma4::ConstraintPiece(*tokenizer_, id);
      });
}

std::vector<TextRunnerToken> Gemma4TextRunner::Tokenize(
    std::string_view text) const {
  return tokenizer_->Encode(text);
}

std::vector<TextRunnerToken> Gemma4TextRunner::TokenizeText(
    std::string_view text) const {
  return tokenizer_->Encode(text, {.parse_special_tokens = false});
}

std::optional<TextRunnerToken> Gemma4TextRunner::RawPromptBos() const {
  return tokenizer_->RawPromptBos();
}

std::optional<std::vector<TextRunnerToken>> Gemma4TextRunner::RenderAndTokenize(
    const ChatRequest& request) const {
  // The compiled gemma4 template renders the system/developer preamble
  // (with the declared tools as <|tool>declaration:...<tool|> groups), user
  // and assistant ("model") turns, preserved reasoning (the thought channel),
  // assistant tool calls and tool turns. Anything the template cannot render
  // throws: the chat path must answer a malformed request with HTTP 400, not
  // with an empty 200 (the nullopt this function used to return for tools
  // read as "empty prompt" and the request was answered with no run at all).
  const std::vector<gchat::Message> messages =
      ToGemmaMessages(request.messages);

  gchat::RenderOptions options;
  options.add_generation_prompt = true;
  options.continue_final_message = request.continue_final_message;
  options.enable_thinking = !ThinkingTurnedOff(request);
  options.tools.reserve(request.tools.size());
  for (const auto& tool : request.tools) {
    if (!tool.definition_json.empty()) {
      superroc::json::Value definition;
      try {
        definition = superroc::json::parse(tool.definition_json);
      } catch (const std::exception& error) {
        throw std::invalid_argument("tool definition is not valid JSON: " +
                                    std::string(error.what()));
      }
      if (!definition.is_object() || definition.find("function") == nullptr) {
        throw std::invalid_argument("tool '" + tool.name +
                                    "': the definition has no function object");
      }
      options.tools.push_back(std::move(definition));
      continue;
    }
    // A tool without the normalized definition object (not the HTTP path's
    // shape): synthesize one from the flat fields so the declaration still
    // carries the name, description and schema.
    superroc::json::Value definition = superroc::json::Value::object();
    definition["type"] = superroc::json::Value("function");
    superroc::json::Value function = superroc::json::Value::object();
    function["name"] = superroc::json::Value(tool.name);
    function["description"] = superroc::json::Value(tool.description);
    if (!tool.parameters_json.empty()) {
      try {
        function["parameters"] = superroc::json::parse(tool.parameters_json);
      } catch (const std::exception& error) {
        throw std::invalid_argument("tool parameters are not valid JSON: " +
                                    std::string(error.what()));
      }
    }
    definition["function"] = std::move(function);
    options.tools.push_back(std::move(definition));
  }

  std::string error;
  auto rendered = gchat::RenderChat(messages, options, &error);
  if (!rendered.has_value()) {
    throw std::invalid_argument("gemma4: cannot render the request: " + error);
  }
  // The template's bos_token prefix is not part of the render (the artifact
  // sets tokenizer.ggml.add_bos_token = true): the tokenizer prepends it
  // here, exactly as gemma4_gpu_test's chat path does.
  tokenization::TokenizerOptions tokenizer_options;
  tokenizer_options.parse_special_tokens = true;
  tokenizer_options.add_bos = tokenizer_->AddBosToken();
  return tokenizer_->Encode(*rendered, tokenizer_options);
}

std::optional<TextPreparedPrompt> Gemma4TextRunner::PreparePrompt(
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
  // does. It is saved behind the pass that runs over it (PrefillThrough), so
  // the prompt runs in the chunks it always had. With the canonical cache a
  // restored state has to continue with a cold run's own chunks, so the
  // boundary rounds down to the end of one there. Below one chunk that would
  // be zero — no retained fallback, and a first turn whose only persisted
  // checkpoint is the complete prompt's assistant framing, which a continued
  // conversation can never exact-prefix-match — so that cache cuts the prompt
  // at the boundary itself; the disk tier's shared-prefix boundaries restore
  // at the same unrounded positions.
  if (const auto continued = RenderAndTokenize(
          WithNextTurn(request, tokenization::ChatRole::kUser))) {
    const std::size_t stable = static_cast<std::size_t>(
        std::mismatch(prepared.tokens.begin(), prepared.tokens.end(),
                      continued->begin(), continued->end())
            .first -
        prepared.tokens.begin());
    const std::size_t aligned = stable / kGemma4CacheGrid * kGemma4CacheGrid;
    prepared.cache_prefix_tokens =
        core::CanonicalCacheOn() && aligned != 0 ? aligned : stable;
  }
  return prepared;
}

std::string Gemma4TextRunner::Decode(
    std::span<const TextRunnerToken> tokens) const {
  return tokenizer_->Decode(tokens);
}

TextGenerationBackend::InitialOutputState Gemma4TextRunner::InitialOutputState(
    const ChatRequest& request) const {
  return Gemma4InitialOutputState(request);
}

std::unique_ptr<TextRunnerState> Gemma4TextRunner::CreateState() const {
  // One engine, one session: the rings and the V-hat planes are built into
  // the Engine, so a second state would silently share the first one's rows.
  if (states_created_ != 0) {
    throw std::runtime_error(
        "gemma4: the engine owns a single session; serving more than one "
        "concurrent request state is not supported");
  }
  ++states_created_;
  std::vector<float> logits(engine_->config().vocab_size);
  std::vector<float> verify_logits(
      Drafts()
          ? static_cast<std::size_t>(models::gemma4::gpu::Engine::kVerifyRows) *
                engine_->config().vocab_size
          : std::size_t{0});
  auto state = std::make_unique<Gemma4RunnerState>(
      engine_, std::move(logits), std::move(verify_logits),
      copies_ ? std::make_unique<CopyDrafts>(
                    speculative::MakeNumberedSource(*tokenizer_),
                    models::gemma4::CopyRows(),
                    models::gemma4::CopyCheckCost(
                        engine_->config().expert_count != 0,
                        models::gemma4::CopyRows()))
              : nullptr);
  state->engine().Reset();
  state->set_position(0);
  return state;
}

std::optional<std::size_t> Gemma4TextRunner::PrefillCheckpointBytes(
    const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens,
    std::size_t boundary) const {
  const std::size_t end =
      ChunkEnd(prompt, offset, max_input_tokens, engine_->PassRows());
  if (core::CanonicalCacheOn() || boundary >= end ||
      !RequireGemma4State(state).engine().PromptChunkHolds(
          static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(end),
          static_cast<std::uint32_t>(boundary))) {
    return std::nullopt;
  }
  return SavedConversationBytes(boundary, nullptr);
}

TextPrefillStep Gemma4TextRunner::PrefillThrough(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens, std::size_t boundary,
    std::unique_ptr<TextRunnerSnapshot>* checkpoint,
    const std::function<std::unique_ptr<TextRunnerSnapshot>()>&) const {
  auto step = Prefill(state, prompt, offset, max_input_tokens);
  if (checkpoint == nullptr) {
    return step;
  }
  const auto started = std::chrono::steady_clock::now();
  models::gemma4::gpu::StateCopy snap;
  std::vector<float> logits(engine_->config().vocab_size);
  std::string error;
  if (RequireGemma4State(state).engine().SaveSnapshotBehind(
          static_cast<std::uint32_t>(boundary), snap, logits, &error)) {
    *checkpoint = std::make_unique<Gemma4RunnerSnapshot>(
        engine_, std::move(snap), static_cast<std::uint32_t>(boundary),
        std::move(logits));
  } else {
    // The reply does not need the copy; the pool counts it as missing.
    Logger::Warn("cache", "event=gemma4_snapshot_behind_failed tokens=" +
                              std::to_string(boundary) + " what=" + error);
  }
  step.checkpoint_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();
  return step;
}

TextPrefillStep Gemma4TextRunner::Prefill(
    TextRunnerState& state, std::span<const TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens) const {
  Gemma4RunnerState& s = RequireGemma4State(state);
  models::gemma4::gpu::Engine& engine = s.engine();
  // A prompt pass (a new request, or a suffix after a restored/live prefix)
  // never starts from drafted decode state: the pending frontier and the
  // cycle marker belong to the previous request's decode steps.
  s.ClearPending();
  s.set_cycle_start(std::nullopt);
  s.kept() = {};
  s.set_reply_begins(true);

  if (offset == 0) {
    engine.Reset();
    s.set_position(0);
    // A new request restarts the AUTO switch on DFlash2 (per-request rule).
    s.draft_auto() = Gemma4DraftAutoSwitch{};
    // A new request restarts the drafter's list/full window (the engine
    // reset also cleared the verify hidden rows the chain drafts from).
    if (drafter_ != nullptr) {
      drafter_->ResetDraftMode();
      drafter_->BeginContext();
    }
    if (dflash_ != nullptr) {
      // A fresh prefill rebuilds the DFlash drafter's history from the
      // prompt's captured taps.
      dflash_armed_ = false;
      dflash_->Reset();
    }
  } else if (offset != s.position() || offset != engine.Position()) {
    throw std::logic_error(
        "gemma4: prefill offset does not match the session position");
  }
  if (dflash_ != nullptr) {
    // Before a restored prompt too: it may be this process's first. The
    // buffers stay armed across requests (a hipMalloc of ~200 MB per request
    // would dominate small prompts).
    std::string error;
    if (!engine.EnableTapCapture(dflash_->TargetHiddenLayerIds(), &error)) {
      throw std::runtime_error("gemma4 tap capture failed: " + error);
    }
  }

  // One engine chunk per step: the passes are the ones a longer step would
  // run, a request that arrives waits for one of them instead of the whole
  // prompt, and the engine keeps the tap rows of its last chunk only.
  const std::size_t end =
      ChunkEnd(prompt, offset, max_input_tokens, engine_->PassRows());
  // Decode-ready only at the prompt frontier: the scheduler requires
  // decode_ready == (offset + consumed == prompt.size()).
  const bool frontier = end == prompt.size() && end > offset;
  if (end > offset) {
    std::vector<std::int32_t> tokens;
    tokens.reserve(end - offset);
    for (std::size_t i = offset; i < end; ++i) {
      tokens.push_back(static_cast<std::int32_t>(prompt[i]));
    }
    std::string error;
    // Only the prompt frontier's logits are sampled; the interior chunks
    // pass no logits buffer out of the engine.
    if (!engine.Prefill(tokens.data(), tokens.size(),
                        frontier ? s.logits().data() : nullptr, &error)) {
      throw std::runtime_error("gemma4 prefill failed: " + error);
    }
    if (drafter_ != nullptr) {
      drafter_->NoteContext(tokens);
    }
    if (dflash_ != nullptr) {
      // A drafter that cannot follow costs this reply its drafts, nothing
      // else: every token is the target's own.
      dflash_armed_ =
          dflash_context_->Read(*dflash_, dflash_armed_, prompt, offset, end,
                                [&](std::size_t row, std::span<float> rows) {
                                  return engine.CopyPromptTaps(row, rows);
                                });
    }
    s.set_position(engine.Position());
    s.set_logits_current(frontier);
    if (frontier) {
      s.SetTail(std::span<const TextRunnerToken>(prompt).first(end));
    }
    if (frontier && s.copies() != nullptr) {
      s.copies()->Start(prompt);
    }
    if (frontier) {
      // The scheduler arms this hook for multi-token runners so the first
      // token publishes inside the step that ends the prompt (its draft
      // catch-up and snapshot do not change the token). Like the Qwen
      // sessions' target-logits hook.
      const auto* hook = state.prompt_logits_hook();
      if (hook != nullptr && *hook) {
        (*hook)();
      }
    }
  }

  TextPrefillStep step;
  step.consumed_tokens = end - offset;
  step.decode_ready = frontier;
  return step;
}

TextDecodeSelection Gemma4TextRunner::SelectNext(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  Gemma4RunnerState& s = RequireGemma4State(state);
  CurrentLogits(s);
  const auto logits = s.logits();
  if (logits.empty()) {
    throw std::runtime_error("gemma4: SelectNext with no logits");
  }
  std::optional<sampling::TokenId> decided;
  if (s.kept().complete) {
    if (!sampler.logprobs_enabled()) {
      decided = sampler.Sample(s.kept().View());
    }
    if (!decided) {
      std::string error;
      if (!s.engine().StepLogits(logits.data(), &error)) {
        throw std::runtime_error("gemma4 step logits failed: " + error);
      }
      s.kept() = {};
    }
  }
  auto token =
      static_cast<TextRunnerToken>(decided ? *decided : sampler.Sample(logits));
  if (!sampler.NeedsConstraintMask()) {
    token =
        KeepThoughtForm(thought_form_, s.tail_before(), s.tail_last(), token);
  }
  if (IsStop(s, token)) {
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

std::optional<TextDecodeSelection> Gemma4TextRunner::PreviewFirstToken(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  Gemma4RunnerState& s = RequireGemma4State(state);
  // A drafted cycle leaves its next token pending; the decode step publishes
  // it first, so the preview must report it instead of sampling fresh (a
  // fresh sample would disagree with decoding and abort the request).
  auto& pending = s.pending();
  if (pending.valid) {
    if (IsStop(s, pending.token)) {
      // The pending frontier is a stop token: it was sampled but never
      // published nor committed, so the request ends here.
      return TextDecodeSelection{true, 0, {}};
    }
    TextDecodeSelection selection{false, pending.token,
                                  tokenizer_->DecodeTokenCopy(pending.token),
                                  std::move(pending.logprobs)};
    return selection;
  }
  // SelectNext only samples the logits the prompt's last forward left in the
  // state; it advances nothing, and `sampler` is the scheduler's copy.
  return SelectNext(state, sampler);
}

TextDecodeStep Gemma4TextRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  if (max_tokens == 0) {
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  }
  if (!Drafts()) {
    auto selection = SelectNext(state, sampler);
    TextDecodeStep plain;
    plain.stop = selection.stop;
    if (!selection.stop) {
      Step(state, selection.token, sampler.PartialLogitSlack());
      plain.selections.push_back(std::move(selection));
    }
    return plain;
  }
  Gemma4RunnerState& s = RequireGemma4State(state);
  const std::size_t vocab = engine_->config().vocab_size;
  auto& pending = s.pending();
  if (s.reply_begins()) {
    s.set_reply_begins(false);
    // A sampled reply draws again for every draft. With a seed it is the same
    // every time, so what the drafter took from other conversations goes.
    s.set_repeatable(sampler.config().seed >= 0 &&
                     sampler.config().uses_random_sampling());
    if (drafter_ != nullptr && s.repeatable()) {
      drafter_->KeepThisContext();
    }
  }
  // The cycle runs on a sampler copy: each kept row is sampled and accepted
  // on it in the exact order plain serving would accept the same tokens, so
  // penalized and constrained requests draw the plain-path distributions.
  // The pool accepts the published tokens on the real sampler afterwards;
  // only the RNG state is copied back (the histories then agree token for
  // token).
  sampling::SamplerState working = sampler;
  auto copy_rng_back = [&] { sampler.SetRngState(working.rng_state()); };
  auto capture_for = [&](std::span<const float> row, TextRunnerToken token)
      -> std::optional<sampling::CapturedTokenLogprobs> {
    if (!working.logprobs_enabled()) {
      return std::nullopt;
    }
    auto logprobs =
        working.CaptureLogprobs(row, token, working.logprobs_top_n());
    logprobs.text = tokenizer_->DecodeTokenCopy(token);
    return logprobs;
  };
  auto make_selection =
      [&](std::span<const float> row, TextRunnerToken token,
          std::optional<sampling::CapturedTokenLogprobs> logprobs) {
        if (!logprobs) {
          logprobs = capture_for(row, token);
        }
        return TextDecodeSelection{false, token,
                                   tokenizer_->DecodeTokenCopy(token),
                                   std::move(logprobs)};
      };
  auto store_pending = [&](TextRunnerToken token, std::span<const float> row,
                           std::uint32_t chain_row) {
    pending.valid = true;
    pending.token = token;
    pending.logprobs = capture_for(row, token);
    pending.chain_row = chain_row;
    pending.chain_live = true;
  };

  TextDecodeStep step;
  models::gemma4::gpu::MtpTargetView view;
  const float* chain_hidden = nullptr;
  // 1) The frontier token: the pending one from the last cycle, or a fresh
  // sample of the logits the prompt's last forward (or the previous cycle's
  // row) left in the state. Either way it is committed as row 0 below.
  TextRunnerToken frontier = 0;
  std::optional<sampling::CapturedTokenLogprobs> frontier_logprobs;
  if (pending.valid) {
    frontier = pending.token;
    frontier_logprobs = std::move(pending.logprobs);
    if (pending.chain_live) {
      chain_hidden = s.engine().VerifyHidden(pending.chain_row);
    }
    s.ClearPending();
    if (IsStop(s, frontier)) {
      // The pending frontier is a stop token: it was sampled but never
      // published nor committed (the last cycle's rollback left the engine
      // at the published tokens), so the request ends here.
      copy_rng_back();
      step.stop = true;
      return step;
    }
    // The last cycle published nothing of it, so the pool's sampler does not
    // know this token yet: the rows after it must see it in the history and
    // in the thought's phase, as plain serving would.
    working.Accept(frontier);
  } else {
    CurrentLogits(s);
    const auto logits = s.logits();
    if (logits.empty()) {
      throw std::runtime_error("gemma4: DecodeStep with no logits");
    }
    frontier = static_cast<TextRunnerToken>(working.Sample(logits));
    if (!working.NeedsConstraintMask()) {
      frontier = KeepThoughtForm(thought_form_, s.tail_before(), s.tail_last(),
                                 frontier);
    }
    if (IsStop(s, frontier)) {
      // Plain-serving semantics: the stop token is published by no
      // selection and committed by no row.
      copy_rng_back();
      step.stop = true;
      return step;
    }
    frontier_logprobs = capture_for(logits, frontier);
    working.Accept(frontier);
    // Right behind a prompt the drafter goes on from the prompt's last row. A
    // prompt that came whole from the cache has none: a reply that must be the
    // same with and without the cache does not use it.
    static const bool from_prompt = [] {
      const char* env = core::GetEnv("SUPERROC_G4_DRAFT_FROM_PROMPT");
      return env == nullptr || std::string_view(env) != "0";
    }();
    if (from_prompt && !s.repeatable()) {
      chain_hidden = s.engine().PromptHidden();
    }
  }
  const TextRunnerToken tail_last_before = s.tail_last();
  s.Commit(frontier);

  // 2) Draft the proposals for the rows after the frontier. Where the reply
  // repeats the conversation they are copied from there, which costs nothing
  // and reaches further than a drafter; the drafter gets its turn otherwise.
  // Every drafter goes on from the rows the target verified, whoever proposed
  // them.
  // MTP drafts a chain from the pre-output-norm hidden row of the verify row
  // that produced the pending frontier, or of the prompt's last row; the first
  // cycle after a restore or a plain decode step has no such row and runs
  // undrafted.
  // DFlash2 proposes a whole block from the drafter's diffusion over the
  // target's captured taps (fed per committed row below); a restore
  // disarms it until the prompt step after it re-primes it.
  // AUTO (both drafters loaded): every request starts on DFlash2 and, once
  // the state's draft_auto rule fired, the rest of the request drafts with
  // MTP (an MTP cycle without a live chain row runs undrafted; DFlash2
  // stays off after the switch). One drafter loaded: today's behavior.
  const bool auto_both = drafter_ != nullptr && dflash_ != nullptr;
  const bool mtp_turn =
      drafter_ != nullptr && (!auto_both || s.draft_auto().DraftsWithMtp());
  bool mtp_cycle = false;
  std::int32_t drafts[models::gemma4::gpu::Engine::kVerifyRows - 1];
  std::uint32_t depth = 0;
  bool copied = false;
  bool draws = false;
  std::vector<models::gemma4::DraftRow> draw_rows;
  if (s.copies() != nullptr) {
    const auto copy =
        s.copies()->Propose(frontier, s.engine().Position(),
                            static_cast<std::uint32_t>(std::min<std::size_t>(
                                max_tokens - 1, std::size(drafts))),
                            working.config().uses_random_sampling());
    std::ranges::copy(copy, drafts);
    depth = static_cast<std::uint32_t>(copy.size());
    copied = depth != 0;
  }
  if (copied) {
    // The rows are verified below like any other proposal.
  } else if (mtp_turn && chain_hidden != nullptr && max_tokens >= 2 &&
             s.engine().DrafterView(&view)) {
    mtp_cycle = true;
    std::string error;
    depth = std::min<std::uint32_t>(max_draft_tokens_,
                                    static_cast<std::uint32_t>(max_tokens - 1));
    if (auto_both) {
      // AUTO: the MTP chain drafts at its own (seat) depth, not the DFlash
      // block budget the request was started with.
      depth = std::min<std::uint32_t>(depth,
                                      Gemma4DraftAutoSwitch::kMtpDraftTokens);
    }
    float probability[models::gemma4::gpu::Engine::kVerifyRows - 1];
    std::uint32_t drafted = 0;
    draws = !auto_both && models::gemma4::DrawsDrafts(working.config()) &&
            !working.NeedsConstraintMask() && !working.logprobs_enabled() &&
            !working.config().penalties_enabled();
    std::function<std::int32_t(std::span<const float>,
                               std::span<const std::uint32_t>)>
        draw_fn;
    const std::function<std::int32_t(
        std::span<const float>, std::span<const std::uint32_t>)>* draw_ptr =
        nullptr;
    if (draws) {
      draw_rows.clear();
      draw_rows.reserve(depth);
      const float temperature = working.config().temperature;
      draw_fn = [&](std::span<const float> scores,
                    std::span<const std::uint32_t> map) -> std::int32_t {
        draw_rows.push_back(models::gemma4::DrawDraft(
            scores, map, temperature, working.mutable_rng_state()));
        return draw_rows.back().token;
      };
      draw_ptr = &draw_fn;
    }
    if (!drafter_->Draft(view, static_cast<std::int32_t>(frontier),
                         chain_hidden, s.engine().Position(), depth, drafts,
                         s.engine().Stream(), &error,
                         draws || draft_p_min_ > 0.0F ? probability : nullptr,
                         draft_p_min_, &drafted, DraftLooks(), draw_ptr)) {
      // The chain misses one cycle and continues undrafted: the replies stay
      // exact, only the pace drops back to plain decode arithmetic.
      depth = 0;
      draws = false;
      draw_rows.clear();
    } else if (draws) {
      // A drawn token is never thrown away for its own probability.
      depth = drafted;
    } else if (draft_p_min_ > 0.0F) {
      // A drafted token costs a verification row, far more than its draft
      // step: the ones from the first unsure proposal on are not verified.
      depth = static_cast<std::uint32_t>(
          hip::MtpConfidentPrefix({probability, drafted}, draft_p_min_));
    }
  } else if (dflash_ != nullptr && !mtp_turn && dflash_armed_ &&
             max_tokens >= 2 &&
             dflash_context_->tokens().size() == s.engine().Position()) {
    const std::uint32_t budget = std::min<std::uint32_t>(
        max_draft_tokens_, static_cast<std::uint32_t>(max_tokens - 1));
    if (budget != 0) {
      // The anchor is the token at the current position (the frontier
      // itself): the verifier passes sequence.back() = the token at
      // cur_pos, and the drafter's block seeds its first slot with it
      // while its history covers [0, position). Greedy block diffusion —
      // the sampled verify below accepts rows row-by-row, so sampled
      // requests keep the plain-path distributions exactly like the MTP
      // chain's greedy drafts do.
      const auto committed = dflash_context_->tokens();
      const auto suffix =
          committed.last(std::min<std::size_t>(committed.size(), 63));
      std::vector<tokenization::TokenId> anchor_span(suffix.begin(),
                                                     suffix.end());
      anchor_span.push_back(static_cast<tokenization::TokenId>(frontier));
      try {
        const auto proposal =
            dflash_->Propose(anchor_span, s.engine().Position(), budget);
        depth = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(proposal.tokens.size()),
            static_cast<std::uint32_t>(models::gemma4::gpu::Engine::kStepRows -
                                       1));
        for (std::uint32_t i = 0; i < depth; ++i) {
          drafts[i] = static_cast<std::int32_t>(proposal.tokens[i]);
        }
      } catch (const std::exception& error) {
        // A backend refuse (position bookkeeping drift) misses this cycle
        // and disarms: the replies stay exact, the pace drops to plain.
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) {
          std::fprintf(stderr,
                       "gemma4 dflash: propose refused (%s); drafting "
                       "disarms\n",
                       error.what());
        }
        dflash_armed_ = false;
        depth = 0;
      }
    }
  }

  // 3) Verify the frontier token plus the proposals: d + 1 rows of exact
  // decode arithmetic, every row's logits bit-identical to its own single
  // decode step.
  std::int32_t rows_in[models::gemma4::gpu::Engine::kVerifyRows];
  std::int32_t argmax[models::gemma4::gpu::Engine::kVerifyRows];
  rows_in[0] = static_cast<std::int32_t>(frontier);
  for (std::uint32_t i = 0; i < depth; ++i) {
    rows_in[i + 1] = drafts[i];
  }
  // The logits come to the host only for a request that computes with them. A
  // greedy one takes the device's argmax, row by row as long as the sampler
  // says that it is the token: a budget, a guard or a ban can divert any row,
  // and that row is fetched then.
  auto* row_logits = s.verify_logits().data();
  static const bool ids_only = [] {
    const char* env = core::GetEnv("SUPERROC_G4_VERIFY_IDS");
    return env == nullptr || std::string_view(env) != "0";
  }();
  const auto& request = working.config();
  const bool computes =
      request.temperature != 0.0F || request.penalties_enabled();
  // A constrained request takes no device shortcut: the argmax is the best
  // token of the whole row, and the grammar may refuse it. Every row comes to
  // the host and the sampler picks through its mask, one row at a time (the
  // Qwen executor's SampleVerificationLogits does the same).
  const bool constrained = working.NeedsConstraintMask();
  // With the two-stage head such a request gets each row's tokens near the
  // best one. It asks for the whole row when they do not decide its token.
  const auto slack = !constrained && s.engine().HasTwoStageHead() && ids_only
                         ? working.PartialLogitSlack()
                         : std::optional<float>{};
  std::vector<sampling::PartialLogitRow> kept_rows;
  const bool host_rows = constrained || !ids_only ||
                         working.logprobs_enabled() || (computes && !slack);
  std::string verify_error;
  s.set_cycle_start(s.engine().Position());
  s.set_logits_current(false);
  if (!s.engine().Verify(rows_in, depth + 1, argmax,
                         host_rows ? row_logits : nullptr, &verify_error, slack,
                         computes ? &kept_rows : nullptr)) {
    throw std::runtime_error("gemma4 drafted verify failed: " + verify_error);
  }
  const auto logits_of = [&](std::uint32_t row) {
    return std::span<float>(row_logits + row * vocab, vocab);
  };
  const auto token_of = [&](std::uint32_t row) {
    if (constrained) {
      return static_cast<TextRunnerToken>(working.Sample(logits_of(row)));
    }
    const std::int32_t best = argmax[row];
    if (!host_rows && best >= 0 &&
        working.CanSelectArgmax(static_cast<sampling::TokenId>(best), false)) {
      return static_cast<TextRunnerToken>(best);
    }
    if (row < kept_rows.size() && kept_rows[row].complete) {
      if (const auto token = working.Sample(kept_rows[row].View())) {
        return static_cast<TextRunnerToken>(*token);
      }
    }
    if (!host_rows && !s.engine().CopyVerifyLogits(row, logits_of(row).data(),
                                                   &verify_error)) {
      throw std::runtime_error("gemma4 drafted verify failed: " + verify_error);
    }
    return static_cast<TextRunnerToken>(working.Sample(logits_of(row)));
  };

  // 4) Walk the rows: each row's token is what plain serving would publish;
  // a row continues the chain only when its token equals the proposal fed to
  // the next row.
  step.selections.reserve(depth + 1);
  step.selections.push_back(
      make_selection(s.logits(), frontier, std::move(frontier_logprobs)));
  std::uint32_t kept = 1;  // rows 0..kept-1 stay committed after the rollback
  std::uint32_t confirmed = 0;
  std::uint32_t walked = 0;
  bool stopped = false;
  // The drafter's window observes the verified rows' own tokens (what it
  // proposes next cycle), the kept ones only, like GenerateDrafted observes
  // the kept rows' argmax values.
  std::int32_t observed[models::gemma4::gpu::Engine::kVerifyRows];
  std::uint32_t observed_count = 0;
  if (draws && draw_rows.size() < depth) {
    throw std::runtime_error("gemma4 drafted verify failed: draw rows missing");
  }
  while (walked < depth) {
    std::span<const float> row = logits_of(walked);
    TextRunnerToken token = 0;
    bool draw_accepted = false;
    if (draws) {
      // The drawn proposal's accept by p/q: the target's filtered
      // distribution of this row, one accept uniform, and on rejection a
      // residual draw. A rejection ends the chain even when the residual
      // happens to equal the draft.
      std::optional<sampling::SamplingDistribution> kept_dist;
      if (walked < kept_rows.size() && kept_rows[walked].complete) {
        kept_dist = working.Distribution(kept_rows[walked].View());
      }
      sampling::SamplingDistribution distribution;
      if (kept_dist.has_value()) {
        distribution = *kept_dist;
        row = logits_of(walked);
      } else {
        const std::span<float> full = logits_of(walked);
        if (!host_rows &&
            !s.engine().CopyVerifyLogits(walked, full.data(), &verify_error)) {
          throw std::runtime_error("gemma4 drafted verify failed: " +
                                   verify_error);
        }
        distribution = working.Distribution(
            std::span<const float>(full.data(), full.size()));
        row = full;
      }
      const auto draft_token = static_cast<sampling::TokenId>(drafts[walked]);
      const float q = draw_rows[walked].q;
      if (working.Uniform() * q < distribution.probability(draft_token)) {
        token = static_cast<TextRunnerToken>(draft_token);
        draw_accepted = true;
      } else {
        token = static_cast<TextRunnerToken>(distribution.SampleResidual(
            std::span<const sampling::TokenId>(draw_rows[walked].ids.data(),
                                               draw_rows[walked].ids.size()),
            std::span<const float>(draw_rows[walked].probs.data(),
                                   draw_rows[walked].probs.size()),
            working.mutable_rng_state()));
        draw_accepted = false;
      }
    } else {
      token = token_of(walked);
    }
    if (!constrained) {
      const auto last = static_cast<TextRunnerToken>(rows_in[walked]);
      const auto before =
          walked == 0 ? tail_last_before
                      : static_cast<TextRunnerToken>(rows_in[walked - 1]);
      const auto formed = KeepThoughtForm(thought_form_, before, last, token);
      if (formed != token &&
          formed != static_cast<TextRunnerToken>(drafts[walked])) {
        draw_accepted = false;
      }
      token = formed;
    }
    if (IsStop(s, token)) {
      // The stop token is published by no selection and committed by no row:
      // rows 0..walked stay (their inputs are the published tokens), the
      // request ends. The stop token itself counts as this row's verified
      // token for the drafter's window.
      observed[observed_count++] = static_cast<std::int32_t>(token);
      stopped = true;
      break;
    }
    if (step.selections.size() >= max_tokens) {
      // No room to publish this row's token: it becomes the pending frontier
      // uncommitted (its row's input is the last published token), published
      // and committed by the next step.
      store_pending(token, row, walked);
      observed[observed_count++] = static_cast<std::int32_t>(token);
      break;
    }
    const bool confirmed_here =
        draws ? draw_accepted
              : token == static_cast<TextRunnerToken>(drafts[walked]);
    if (confirmed_here) {
      // Confirmed proposal: published here, committed as the next row's
      // input by keeping that row.
      step.selections.push_back(make_selection(row, token, std::nullopt));
      working.Accept(token);
      s.Commit(token);
      ++confirmed;
      kept = walked + 2;
      observed[observed_count++] = static_cast<std::int32_t>(token);
      ++walked;
    } else {
      // Correction: the target's own token after this row, uncommitted; it
      // is the pending frontier the next cycle verifies as its row 0.
      store_pending(token, row, walked);
      observed[observed_count++] = static_cast<std::int32_t>(token);
      break;
    }
  }
  if (!stopped && !pending.valid && walked == depth) {
    // Every proposal confirmed: row depth's own token is the next frontier.
    const std::span<const float> row = logits_of(depth);
    auto token = token_of(depth);
    if (!constrained) {
      const auto last = static_cast<TextRunnerToken>(rows_in[depth]);
      const auto before =
          depth == 0 ? tail_last_before
                     : static_cast<TextRunnerToken>(rows_in[depth - 1]);
      token = KeepThoughtForm(thought_form_, before, last, token);
    }
    if (IsStop(s, token)) {
      // The row's own token is the stop: like the walk's stop case, publish
      // and commit nothing more (the committed rows end at the published
      // tokens), and end the request.
      observed[observed_count++] = static_cast<std::int32_t>(token);
      stopped = true;
    } else {
      store_pending(token, row, depth);
      observed[observed_count++] = static_cast<std::int32_t>(token);
    }
  }
  const std::uint32_t rollback = depth + 1 - kept;
  if (rollback != 0 && !s.engine().Rollback(rollback)) {
    throw std::runtime_error("gemma4 drafted rollback failed");
  }
  if (stopped) {
    s.ClearPending();
    step.stop = true;
  }
  s.set_position(s.engine().Position());
  s.set_frontier_row(kept - 1);
  // Only the MTP drafter's own cycles feed its list/full window (AUTO: the
  // DFlash2 phase leaves it idle; the window only steers the shortlist
  // fallback, never the proposals, and the chain restarts from the live
  // row at the switch).
  if (drafter_ != nullptr && (!auto_both || mtp_cycle)) {
    drafter_->ObserveEmitted(observed, observed_count);
  }
  if (dflash_ != nullptr && !mtp_turn) {
    // The committed rows' inputs are the chunk's first `kept` tokens; the
    // drafter reads their captured taps before it proposes again, reports
    // the cycle's outcome (the proposal stays active until the feedback),
    // and the committed-token span must match the retained engine position.
    // AUTO: cycles after the switch leave the backend alone (no active
    // proposal; the bookkeeping would only trip its refuse path).
    // Without a proposal there is nothing to report, and a drafter that does
    // not follow this reply takes no rows.
    if (dflash_armed_) {
      FeedDFlashTaps(state, 0, kept);
    }
    if (depth != 0 && !copied) {
      try {
        // The proposal stays active until the feedback, armed or not.
        std::vector<tokenization::TokenId> accepted(drafts, drafts + confirmed);
        dflash_->AcceptFeedback(
            accepted, pending.valid
                          ? static_cast<tokenization::TokenId>(pending.token)
                          : tokenization::TokenId{0});
      } catch (const std::exception& error) {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) {
          std::fprintf(stderr,
                       "gemma4 dflash: proposal feedback refused (%s); "
                       "drafting disarms\n",
                       error.what());
        }
        dflash_armed_ = false;
      }
    }
    dflash_context_->Commit(frontier);
    for (std::uint32_t i = 1; i < kept; ++i) {
      dflash_context_->Commit(static_cast<TextRunnerToken>(drafts[i - 1]));
    }
  }
  if (s.copies() != nullptr) {
    s.copies()->Commit(frontier, std::span<const std::int32_t>(drafts, depth),
                       kept - 1);
  }
  step.draft_rounds = depth > 0 ? 1 : 0;
  step.draft_tokens = depth;
  step.draft_accepted_tokens = confirmed;
  step.lookup_tokens = copied ? depth : 0;
  step.lookup_accepted_tokens = copied ? confirmed : 0;
  if (auto_both && !copied) {
    // AUTO bookkeeping after the cycle: the rolling mean of accepted
    // tokens per cycle over the last 8 cycles, MTP for the rest of the
    // request when it drops below 2.5. One log line per switch.
    const bool was = s.draft_auto().DraftsWithMtp();
    s.draft_auto().Record(confirmed);
    if (!was && s.draft_auto().DraftsWithMtp()) {
      dflash_armed_ = false;
      std::fprintf(stderr,
                   "gemma4 draft-auto: mean accepted %.2f per cycle over "
                   "the last %u cycles is below 2.5; the rest of this "
                   "request drafts with MTP\n",
                   s.draft_auto().Mean(),
                   static_cast<unsigned>(Gemma4DraftAutoSwitch::kWindow));
    }
  }
  copy_rng_back();
  return step;
}

void Gemma4TextRunner::PrepareCancellation(TextRunnerState& state) const {
  Gemma4RunnerState& s = RequireGemma4State(state);
  // A stop sequence can land inside a published drafted block: the pool
  // published a prefix of the committed rows. Roll back to where the cycle
  // began so the retained state never runs ahead of the published tokens
  // (the checkpoint then clips to this position, and the next request
  // replays the block's tokens through its own prompt path, like the Qwen
  // sessions' verify rollback). Plain serving commits one token per step,
  // where the position already matches and this rolls back nothing.
  const auto start = s.cycle_start();
  const auto position = s.engine().Position();
  if (start.has_value() && position > *start) {
    s.DropTail(position - *start);
    s.set_frontier_row(std::nullopt);
    if (!s.engine().Rollback(position - *start)) {
      // The retained state would run ahead of the published tokens: drop it,
      // so the next request rebuilds its prompt state instead of reusing it.
      s.Invalidate();
      return;
    }
    s.set_position(s.engine().Position());
  }
  s.ClearPending();
}

void Gemma4TextRunner::CurrentLogits(Gemma4RunnerState& s) const {
  if (s.logits_current()) {
    return;
  }
  std::string error = "no token to read again";
  const auto row = s.frontier_row();
  if (!row.has_value() ||
      !s.engine().CopyVerifyLogits(*row, s.logits().data(), &error)) {
    // The last committed token is read once more: its row is the frontier's.
    const auto last = static_cast<std::int32_t>(s.tail_last());
    if (last == 0 || !s.engine().Rollback(1) ||
        !s.engine().Prefill(&last, 1, s.logits().data(), &error)) {
      throw std::runtime_error("gemma4 frontier row failed: " + error);
    }
  }
  s.kept() = {};
  s.set_logits_current(true);
  s.set_position(s.engine().Position());
}

void Gemma4TextRunner::Advance(TextRunnerState& state,
                               TextRunnerToken token) const {
  Step(state, token, std::nullopt);
}

void Gemma4TextRunner::Step(TextRunnerState& state, TextRunnerToken token,
                            std::optional<float> slack) const {
  Gemma4RunnerState& s = RequireGemma4State(state);
  std::string error;
  if (!s.engine().DecodeStep(static_cast<std::int32_t>(token),
                             s.logits().data(), &error, slack, &s.kept())) {
    throw std::runtime_error("gemma4 advance failed: " + error);
  }
  s.set_logits_current(true);
  s.set_position(s.engine().Position());
  s.Commit(token);
  if (s.copies() != nullptr)
    s.copies()->Commit(token, std::span<const std::int32_t>{}, 0);
  if (dflash_ != nullptr) {
    // A plain decode step is a committed row like a verify row: the
    // drafter reads its captured taps (the single-row block path captured
    // them into verify row 0).
    dflash_context_->Commit(token);
    if (dflash_armed_) {
      FeedDFlashTaps(state, 0, 1);
    }
  }
}

std::string Gemma4TextRunner::CallOpening(std::string_view name) const {
  return "<|tool_call>call:" + std::string(name) + "{";
}

bool Gemma4TextRunner::TakeBack(TextRunnerState& state,
                                std::size_t tokens) const {
  Gemma4RunnerState& s = RequireGemma4State(state);
  // The DFlash2 drafter has read the rows' taps and only goes forward.
  if (dflash_ != nullptr || tokens == 0 || tokens > s.engine().Position() ||
      !s.engine().Rollback(static_cast<std::uint32_t>(tokens)))
    return false;
  s.set_position(s.engine().Position());
  s.ClearPending();
  s.set_cycle_start(std::nullopt);
  s.DropTail(tokens);
  s.set_logits_current(false);
  s.kept() = {};
  if (s.copies() != nullptr)
    s.copies()->TakeBack(tokens);
  return true;
}

std::size_t Gemma4TextRunner::CheckpointPosition(
    const TextRunnerState& state) const {
  return RequireGemma4State(state).engine().Position();
}

std::size_t Gemma4TextRunner::SnapshotPayloadBytes(
    const TextRunnerState& state) const {
  // Must stay exactly the snapshot's PayloadBytes: the cache reserves this
  // prediction and skips the capture on any mismatch.
  return Gemma4SnapshotBytes(engine_->config(),
                             RequireGemma4State(state).engine().Position()) +
         RequireGemma4State(state).logits().size() * sizeof(float);
}

std::optional<std::size_t> Gemma4TextRunner::SavedConversationBytes(
    std::size_t tokens, const TextRunnerState*) const {
  return Gemma4SavedConversationBytes(engine_->config(),
                                      static_cast<std::uint32_t>(tokens));
}

std::unique_ptr<TextRunnerSnapshot> Gemma4TextRunner::Snapshot(
    const TextRunnerState& state) const {
  // The logits are a cache of the state's position: bringing them up to date
  // changes nothing the state stands for.
  auto& s = const_cast<Gemma4RunnerState&>(RequireGemma4State(state));
  CurrentLogits(s);
  auto& engine = s.engine();
  std::string error;
  // A step through the two-stage head left the whole row to its readers, and
  // whoever restores this state is one.
  std::vector<float> logits(s.logits().begin(), s.logits().end());
  if (s.kept().complete && !engine.StepLogits(logits.data(), &error)) {
    throw std::runtime_error("gemma4 snapshot failed: " + error);
  }
  models::gemma4::gpu::StateCopy snap;
  if (!engine.SaveSnapshot(snap, &error)) {
    throw std::runtime_error("gemma4 snapshot failed: " + error);
  }
  return std::make_unique<Gemma4RunnerSnapshot>(
      engine_, std::move(snap), engine.Position(), std::move(logits));
}

void Gemma4TextRunner::PrepareNextTurn(
    bool room, const std::function<bool()>& stop) const {
  ::superroc::core::hip::StateMemory::Shared().RefillLater(room, stop);
}

void Gemma4TextRunner::RestoreOrFork(TextRunnerState& state,
                                     const TextRunnerSnapshot& snapshot) const {
  const auto* gemma_snapshot =
      dynamic_cast<const Gemma4RunnerSnapshot*>(&snapshot);
  if (gemma_snapshot == nullptr ||
      gemma_snapshot->engine.get() != engine_.get() ||
      gemma_snapshot->state.size() == 0 ||
      gemma_snapshot->logits.size() != engine_->config().vocab_size) {
    throw std::invalid_argument(
        "gemma4 snapshot does not belong to this model");
  }
  auto& restored = RequireGemma4State(state);
  std::string error;
  if (!restored.engine().RestoreSnapshot(gemma_snapshot->state, &error)) {
    throw std::runtime_error("gemma4 snapshot restore failed: " + error);
  }
  if (dflash_ != nullptr) {
    // The DFlash drafter's history is request state, not snapshot payload.
    // The prompt step that follows primes it again (Gemma4DraftContext); a
    // restore that covers the whole prompt has none and runs undrafted.
    dflash_->Reset();
    dflash_armed_ = false;
  }
  // The frontier logits ride with the state: a restore that covers the whole
  // prompt is decode-ready without a prefill step, and its first token
  // samples these. The frontier capture precedes the first decode step, so
  // at the prompt frontier they are exact.
  const auto& logits = gemma_snapshot->logits;
  std::copy(logits.begin(), logits.end(), restored.logits().begin());
  restored.set_logits_current(true);
  restored.kept() = {};
  // A restored engine has no verify hidden rows, so the drafted chain
  // restarts undrafted from this request's first decode step; the drafter's
  // window restarts with the request, like the engine reset above.
  restored.ClearPending();
  restored.set_cycle_start(std::nullopt);
  // A restored request restarts the AUTO switch on DFlash2, like a fresh
  // prefill (per-request rule).
  restored.draft_auto() = Gemma4DraftAutoSwitch{};
  if (drafter_ != nullptr) {
    drafter_->ResetDraftMode();
  }
  restored.set_position(restored.engine().Position());
}

void Gemma4TextRunner::PreparePrefixReuse(
    TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
  auto& reused = RequireGemma4State(state);
  // The token the last request had waiting was drawn by its own sampler: this
  // request draws from the row itself.
  reused.ClearPending();
  reused.set_reply_begins(true);
  reused.SetTail(prefix);
  if (drafter_ != nullptr) {
    drafter_->BeginContext();
    drafter_->NoteContext(
        std::vector<std::int32_t>(prefix.begin(), prefix.end()));
  }
  if (auto* copies = RequireGemma4State(state).copies()) {
    copies->Start(prefix);
  }
}

std::size_t Gemma4TextRunner::PersistentSnapshotPayloadBytes(
    const TextRunnerSnapshot& snapshot) const {
  const auto* gemma_snapshot =
      dynamic_cast<const Gemma4RunnerSnapshot*>(&snapshot);
  const std::size_t vocab = engine_->config().vocab_size;
  if (gemma_snapshot == nullptr ||
      gemma_snapshot->engine.get() != engine_.get() ||
      gemma_snapshot->state.size() == 0 || gemma_snapshot->position == 0 ||
      gemma_snapshot->logits.size() != vocab ||
      gemma_snapshot->state.size() !=
          Gemma4SnapshotBytes(engine_->config(), gemma_snapshot->position)) {
    throw std::invalid_argument(
        "gemma4 persistent snapshot does not belong to this runner");
  }
  const std::size_t engine_bytes = gemma_snapshot->state.size();
  const std::size_t logits_bytes =
      gemma_snapshot->logits.size() * sizeof(float);
  return CheckedAdd(
      CheckedAdd(kGemma4PersistentSnapshotHeaderBytes, engine_bytes),
      logits_bytes);
}

std::size_t Gemma4TextRunner::SerializePersistentSnapshot(
    const TextRunnerSnapshot& snapshot,
    std::span<std::uint8_t> destination) const {
  const std::size_t expected_bytes = PersistentSnapshotPayloadBytes(snapshot);
  const auto* gemma_snapshot =
      dynamic_cast<const Gemma4RunnerSnapshot*>(&snapshot);
  if (gemma_snapshot == nullptr || destination.size() != expected_bytes) {
    throw std::invalid_argument(
        "gemma4 persistent snapshot destination size is invalid");
  }
  const std::size_t engine_bytes = gemma_snapshot->state.size();
  const std::size_t logits_bytes =
      gemma_snapshot->logits.size() * sizeof(float);
  // Zero first so the reserved words stay zero without clearing the large
  // payload the copies below overwrite.
  std::fill_n(destination.begin(), kGemma4PersistentSnapshotHeaderBytes,
              std::uint8_t{0});
  std::copy(kGemma4PersistentSnapshotMagic.begin(),
            kGemma4PersistentSnapshotMagic.end(), destination.begin());
  PutU32(destination, 8, kGemma4PersistentPayloadVersion);
  PutU32(destination, 12,
         static_cast<std::uint32_t>(kGemma4PersistentSnapshotHeaderBytes));
  PutU64(destination, 16, static_cast<std::uint64_t>(gemma_snapshot->position));
  PutU64(destination, 24, static_cast<std::uint64_t>(engine_bytes));
  PutU64(destination, 32,
         static_cast<std::uint64_t>(gemma_snapshot->logits.size()));
  PutU64(destination, 40, static_cast<std::uint64_t>(expected_bytes));
  PutU32(destination, 48,
         static_cast<std::uint32_t>(engine_->config().vocab_size));
  PutU32(destination, 52, kGemma4PersistentLogitsFlag);
  const std::size_t logits_offset =
      CheckedAdd(kGemma4PersistentSnapshotHeaderBytes, engine_bytes);
  // The disk thread may not share the serve thread's device.
  if (gemma_snapshot->state.device >= 0 &&
      hipSetDevice(gemma_snapshot->state.device) != hipSuccess) {
    throw std::runtime_error("gemma4 persistent snapshot device failed");
  }
  std::string copy_error;
  if (!gemma_snapshot->state.CopyTo(
          destination.subspan(kGemma4PersistentSnapshotHeaderBytes,
                              engine_bytes),
          &copy_error)) {
    throw std::runtime_error("gemma4 persistent snapshot copy failed: " +
                             copy_error);
  }
  std::memcpy(destination.data() + logits_offset, gemma_snapshot->logits.data(),
              logits_bytes);
  return destination.size();
}

std::vector<TextModelRunner::SnapshotRows>
Gemma4TextRunner::PersistentSnapshotRows(
    const TextRunnerSnapshot& snapshot) const {
  (void)PersistentSnapshotPayloadBytes(snapshot);
  return Gemma4FullBlockRows(
      engine_->config(),
      dynamic_cast<const Gemma4RunnerSnapshot&>(snapshot).position,
      kGemma4PersistentSnapshotHeaderBytes);
}

void Gemma4TextRunner::RestorePersistentSnapshot(
    TextRunnerState& state, std::span<const std::uint8_t> payload) const {
  const std::size_t vocab = engine_->config().vocab_size;
  if (payload.size() < kGemma4PersistentSnapshotHeaderBytes ||
      !std::equal(kGemma4PersistentSnapshotMagic.begin(),
                  kGemma4PersistentSnapshotMagic.end(), payload.begin()) ||
      GetU<std::uint32_t>(payload, 8) != kGemma4PersistentPayloadVersion ||
      GetU<std::uint32_t>(payload, 12) !=
          kGemma4PersistentSnapshotHeaderBytes) {
    throw std::invalid_argument("gemma4 persistent snapshot header is invalid");
  }
  const std::size_t position = GetU<std::uint64_t>(payload, 16);
  const std::size_t engine_bytes = GetU<std::uint64_t>(payload, 24);
  const std::size_t logits_count = GetU<std::uint64_t>(payload, 32);
  const std::size_t total_bytes = GetU<std::uint64_t>(payload, 40);
  const std::size_t vocab_size = GetU<std::uint32_t>(payload, 48);
  const std::uint32_t flags = GetU<std::uint32_t>(payload, 52);
  // Validate the counts before any size arithmetic that a corrupted header
  // could overflow.
  if (position == 0 || position > max_context_ ||
      position > std::numeric_limits<std::uint32_t>::max() ||
      (flags & ~kGemma4PersistentLogitsFlag) != 0 ||
      (flags & kGemma4PersistentLogitsFlag) == 0 ||
      GetU<std::uint32_t>(payload, 56) != 0 ||
      GetU<std::uint32_t>(payload, 60) != 0 || vocab_size != vocab ||
      logits_count != vocab || engine_bytes == 0) {
    throw std::invalid_argument(
        "gemma4 persistent snapshot metadata is invalid");
  }
  const std::size_t logits_bytes = logits_count * sizeof(float);
  if (engine_bytes !=
          Gemma4SnapshotBytes(engine_->config(),
                              static_cast<std::uint32_t>(position)) ||
      total_bytes != payload.size() ||
      CheckedAdd(CheckedAdd(kGemma4PersistentSnapshotHeaderBytes, engine_bytes),
                 logits_bytes) != payload.size()) {
    throw std::invalid_argument(
        "gemma4 persistent snapshot metadata is invalid");
  }
  std::vector<float> frontier_logits(logits_count);
  const std::size_t engine_offset = kGemma4PersistentSnapshotHeaderBytes;
  const std::size_t logits_offset = CheckedAdd(engine_offset, engine_bytes);
  std::memcpy(frontier_logits.data(), payload.data() + logits_offset,
              logits_bytes);
  // The engine snapshot bytes ride verbatim; RestoreOrFork runs the engine's
  // own geometry validation, restores the frontier logits, clears the drafted
  // cycle's markers and repositions the state, exactly like a RAM restore.
  const auto& c = engine_->config();
  const std::size_t head_bytes =
      sizeof(std::uint32_t) * 6 +
      (1 + 2 * sizeof(std::uint32_t)) * c.block_count;
  models::gemma4::gpu::StateCopy restored_state;
  std::string copy_error;
  if (!models::gemma4::gpu::StateCopy::FromBytes(
          payload.subspan(engine_offset, engine_bytes), head_bytes,
          &restored_state, &copy_error)) {
    throw std::runtime_error("gemma4 persistent snapshot restore failed: " +
                             copy_error);
  }
  const Gemma4RunnerSnapshot restored_snapshot(
      engine_, std::move(restored_state), static_cast<std::uint32_t>(position),
      std::move(frontier_logits));
  RestoreOrFork(state, restored_snapshot);
}

Gemma4RunnerState& RequireGemma4State(TextRunnerState& state) {
  auto* s = dynamic_cast<Gemma4RunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Gemma 4");
  }
  return *s;
}

const Gemma4RunnerState& RequireGemma4State(const TextRunnerState& state) {
  const auto* s = dynamic_cast<const Gemma4RunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Gemma 4");
  }
  return *s;
}

}  // namespace superroc::server
