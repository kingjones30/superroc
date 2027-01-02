#include "src/cli/serve/hy4_text_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "src/models/hy4_flash/dfly.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::server {
namespace {

using models::hy4_flash::Hy4FlashModel;

constexpr std::string_view kHy4StateAbi = "hy4-flash-session-v1";
/// The engine's own prompt pass.
constexpr std::size_t kPassTokens = 2048;
/// Rows of a decode step: the next token and seven drafts.
constexpr std::size_t kStepRows = 8;
/// A step of eight rows reads its dense matrices once and other experts for
/// every row.
constexpr speculative::WideCheck kStepCost{.rows_cost = true};
/// SUPERROC_SPEC_CTRL=0 keeps the fixed confidence cut; anything else prices
/// drafts with the controller. The prior is the measured reply pace: 64 ms
/// for one row, 12.5 ms a further row, 8.4 ms a proposal, corrected from
/// the run's own times. The acceptance prior is the DFlash2 one.
bool Hy4SpecCtrlOn() {
  const char* env = std::getenv("SUPERROC_SPEC_CTRL");
  return !(env != nullptr && env[0] == '0' && env[1] == '\0');
}
speculative::SpecConfig Hy4SpecConfig(std::size_t limit) {
  speculative::SpecConfig config{};
  config.limit = limit;
  config.prior = {64.0F, 12.5F, 8.4F, 8.4F, 0.0F};
  config.lam_seed = 0.080;
  config.frozen = false;
  config.accept_prior = speculative::kSpecDFlash2Prior;
  return config;
}

/// A conversation at `position` in host memory: the session image and behind it
/// the logits of the last row.
struct Hy4RunnerSnapshot final : public TextRunnerSnapshot {
  Hy4RunnerSnapshot(std::shared_ptr<Hy4FlashModel> model,
                    std::vector<std::uint8_t> image, std::vector<float> logits)
      : model(std::move(model)),
        image(std::move(image)),
        logits(std::move(logits)) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return image.size() + logits.size() * sizeof(float);
  }

  std::shared_ptr<Hy4FlashModel> model;
  std::vector<std::uint8_t> image;
  std::vector<float> logits;
};

Hy4RunnerState& Require(TextRunnerState& state) {
  auto* hy4 = dynamic_cast<Hy4RunnerState*>(&state);
  if (hy4 == nullptr)
    throw std::logic_error("text runner state is not Hy4 Flash");
  return *hy4;
}

const Hy4RunnerState& Require(const TextRunnerState& state) {
  const auto* hy4 = dynamic_cast<const Hy4RunnerState*>(&state);
  if (hy4 == nullptr)
    throw std::logic_error("text runner state is not Hy4 Flash");
  return *hy4;
}

}  // namespace

TextRunnerMeasuredResources Hy4RunnerState::MeasuredResources() const noexcept {
  TextRunnerMeasuredResources resources;
  resources.per_request_state_bytes =
      session_ != nullptr ? session_->AllocatedBytes() : 0;
  return resources;
}

void Hy4RunnerState::Invalidate() noexcept {
  logits_.clear();
  if (session_ != nullptr)
    session_->Reset();
}

Hy4TextRunner::Hy4TextRunner(
    std::shared_ptr<Hy4FlashModel> model,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    std::string model_name, std::uint32_t max_context, bool copies,
    std::shared_ptr<models::hy4_flash::Hy4Drafter> drafter,
    std::uint32_t draft_count, float min_confidence)
    : model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      model_name_(std::move(model_name)),
      max_context_(max_context != 0 ? max_context : model_->MaxContext()),
      copies_(copies),
      drafter_(std::move(drafter)),
      draft_count_(draft_count != 0 ? draft_count : 7),
      min_confidence_(min_confidence) {}

Hy4TextRunner::~Hy4TextRunner() = default;

TextRunnerDescriptor Hy4TextRunner::Descriptor() const {
  TextRunnerDescriptor d;
  d.model_id = model_name_;
  d.state_abi = std::string(kHy4StateAbi);
  d.max_context = max_context_;
  d.capabilities.incremental_prefill = true;
  d.capabilities.snapshot = true;
  d.capabilities.fork = true;
  // Every copy is a host buffer of its own: dropping one frees its memory.
  d.capabilities.snapshot_device_copies = true;
  d.capabilities.prefix_reuse = true;
  // A decode step with drafts publishes every token that held.
  d.capabilities.multi_token_decode = copies_ || drafter_ != nullptr;
  // Decode joins the pieces that are published token by token.
  d.capabilities.incremental_text_is_exact = true;
  return d;
}

TextRunnerResourceClaim Hy4TextRunner::ResourceClaim() const {
  TextRunnerResourceClaim c;
  c.resident_weights_bytes = model_->load_report().device_bytes;
  // With little free memory, eight conversations of 3,200 tokens stay.
  ClaimHostSnapshots(c, 8 * *SavedConversationBytes(3200, nullptr));
  c.requires_device_runtime_lock = true;
  return c;
}

std::vector<TextExecutionPlan> Hy4TextRunner::SupportedPlans() const {
  return {TextExecutionPlan{TextExecutionPlanKind::kSerial, 1}};
}

bool Hy4TextRunner::IsStop(TextRunnerToken token) const {
  return token == tokenization::Hy4ControlWords{}.hy_end ||
         tokenizer_->IsStopToken(token);
}

std::string Hy4TextRunner::Piece(TextRunnerToken token) const {
  if (const auto plain = Hy4PlainWord(token))
    return std::string(*plain);
  return tokenizer_->DecodeTokenCopy(token);
}

std::shared_ptr<const sampling::ConstraintVocabulary>
Hy4TextRunner::BuildConstraintVocabulary() const {
  return std::make_shared<const sampling::ConstraintVocabulary>(
      VocabularySize(), [this](std::uint32_t id) {
        return sampling::ConstraintVocabulary::Piece{Piece(id), IsStop(id)};
      });
}

std::uint32_t Hy4TextRunner::VocabularySize() const {
  return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
}

std::vector<TextRunnerToken> Hy4TextRunner::Tokenize(
    std::string_view text) const {
  std::vector<TextRunnerToken> out;
  const auto append = [&](std::string_view piece) {
    if (piece.empty())
      return;
    const auto ids = tokenizer_->Encode(piece);
    out.insert(out.end(), ids.begin(), ids.end());
  };
  while (!text.empty()) {
    const auto [at, word] = NextHy4Word(text);
    append(text.substr(0, at));
    if (at == text.size())
      break;
    out.push_back(word.id);
    text.remove_prefix(at + word.plain.size());
  }
  return out;
}

std::vector<TextRunnerToken> Hy4TextRunner::TokenizeText(
    std::string_view text) const {
  return tokenizer_->Encode(text, {.parse_special_tokens = false});
}

std::optional<std::vector<TextRunnerToken>> Hy4TextRunner::RenderAndTokenize(
    const ChatRequest& request) const {
  const AppliedThinking thinking =
      ApplyThinking(MakerProfileOf(Maker()), request.reasoning);
  tokenization::Hy4ChatOptions options;
  options.effort =
      thinking.off || thinking.level.empty()
          ? "no_think"
          : std::string(MakerProfileOf(Maker()).Written(thinking.level));
  std::vector<tokenization::ChatMessage> messages = request.messages;
  for (auto& message : messages) {
    if (!message.images.empty())
      throw std::invalid_argument("model does not support image input");
    message.content = tokenization::TextWithInstructions(message);
  }
  std::string error;
  auto ids = tokenization::RenderHy4ChatIds(*tokenizer_, messages,
                                            request.tools, options, &error);
  if (!ids)
    throw std::invalid_argument(error);
  return std::vector<TextRunnerToken>(ids->begin(), ids->end());
}

TextGenerationBackend::InitialOutputState Hy4TextRunner::InitialOutputState(
    const ChatRequest& request) const {
  // The prompt opens the thought, and closes it itself with thinking off.
  return ThinkingTurnedOff(request)
             ? TextGenerationBackend::InitialOutputState::kContent
             : TextGenerationBackend::InitialOutputState::kReasoning;
}

std::string Hy4TextRunner::Decode(
    std::span<const TextRunnerToken> tokens) const {
  std::string out;
  for (const TextRunnerToken token : tokens)
    out += Piece(token);
  return out;
}

std::unique_ptr<TextRunnerState> Hy4TextRunner::CreateState() const {
  std::string error;
  auto session = model_->CreateSession(max_context_, &error);
  if (session == nullptr)
    throw std::runtime_error("hy4_flash: cannot create a session: " + error);
  if (drafter_ != nullptr)
    session->ArmDrafter();
  return std::make_unique<Hy4RunnerState>(
      std::move(session),
      copies_ ? std::make_unique<CopyDrafts>(
                    speculative::MakeNumberedSource(*tokenizer_),
                    static_cast<std::uint32_t>(kStepRows), kStepCost)
              : nullptr);
}

TextPrefillStep Hy4TextRunner::Prefill(TextRunnerState& state,
                                       std::span<const TextRunnerToken> prompt,
                                       std::size_t offset,
                                       std::size_t max_input_tokens) const {
  Hy4RunnerState& s = Require(state);
  if (offset == 0) {
    s.Invalidate();
  } else if (offset != s.session().Position()) {
    throw std::logic_error(
        "hy4_flash: prefill offset does not match the session position");
  }
  const std::size_t rows =
      std::min({prompt.size() - offset, max_input_tokens, kPassTokens});
  if (rows != 0) {
    std::string error;
    if (!s.session().Forward(prompt.subspan(offset, rows), &s.logits(),
                             &error)) {
      s.Invalidate();
      throw std::runtime_error("hy4_flash prefill failed: " + error);
    }
  }
  TextPrefillStep step;
  step.consumed_tokens = rows;
  step.decode_ready =
      rows != 0 && offset + rows == prompt.size() && !s.logits().empty();
  if (step.decode_ready) {
    if (s.copies() != nullptr)
      s.copies()->Start(prompt);
    // The first token of a multi-token runner is published here, inside the
    // step that ends the prompt.
    const auto* hook = state.prompt_logits_hook();
    if (hook != nullptr && *hook)
      (*hook)();
  }
  return step;
}

TextDecodeSelection Hy4TextRunner::SelectNext(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  Hy4RunnerState& s = Require(state);
  const std::span<const float> logits = s.logits();
  if (logits.empty())
    throw std::runtime_error("hy4_flash: no logits to select from");
  const auto token = static_cast<TextRunnerToken>(sampler.Sample(logits));
  if (s.stop_at_eos() && IsStop(token))
    return TextDecodeSelection{true, 0, {}};
  std::string piece = Piece(token);
  std::optional<sampling::CapturedTokenLogprobs> logprobs;
  if (sampler.logprobs_enabled()) {
    logprobs = sampler.CaptureLogprobs(logits, token, sampler.logprobs_top_n());
    logprobs->text = piece;
  }
  return TextDecodeSelection{false, token, std::move(piece),
                             std::move(logprobs)};
}

std::optional<TextDecodeSelection> Hy4TextRunner::PreviewFirstToken(
    TextRunnerState& state, sampling::SamplerState& sampler) const {
  // Nothing advances, and `sampler` is the scheduler's copy.
  return SelectNext(state, sampler);
}

void Hy4TextRunner::Advance(TextRunnerState& state,
                            TextRunnerToken token) const {
  Hy4RunnerState& s = Require(state);
  std::string error;
  if (!s.session().Forward(std::span(&token, 1), &s.logits(), &error)) {
    s.Invalidate();
    throw std::runtime_error("hy4_flash advance failed: " + error);
  }
  if (s.copies() != nullptr)
    s.copies()->Commit(token, std::span<const TextRunnerToken>{}, 0);
}

TextDecodeStep Hy4TextRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  if (max_tokens == 0)
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  Hy4RunnerState& s = Require(state);
  // The pool accepts the published tokens on the request's own sampler; here a
  // copy accepts them, and only the generator goes back.
  sampling::SamplerState working = sampler;
  TextDecodeStep step;
  TextDecodeSelection first = SelectNext(state, working);
  if (first.stop) {
    sampler.SetRngState(working.rng_state());
    step.stop = true;
    return step;
  }
  std::vector<TextRunnerToken> rows{first.token};
  working.Accept(first.token);
  step.selections.push_back(std::move(first));

  const std::uint32_t position = s.session().Position();
  const std::size_t room =
      position < max_context_ ? max_context_ - position - 1 : 0;
  const std::size_t limit = std::min({max_tokens - 1, kStepRows - 1, room});
  if (s.copies() != nullptr) {
    const auto copy = s.copies()->Propose(
        rows.front(), position, static_cast<std::uint32_t>(limit),
        working.config().uses_random_sampling());
    rows.insert(rows.end(), copy.begin(), copy.end());
  }
  const std::size_t copies = rows.size() - 1;
  const bool priced = Hy4SpecCtrlOn();
  if (priced && s.spec_state() == 0 && drafter_ != nullptr) {
    const std::size_t ctrl_limit =
        std::min<std::size_t>(draft_count_, models::hy4_flash::kDflySlots);
    s.EnsureSpecCtrl(Hy4SpecConfig(ctrl_limit));
    s.spec_state() = 1;
  }
  if (!priced) {
    s.spec_state() = -1;
  }
  const bool use_ctrl =
      priced && s.spec_state() > 0 && s.spec_ctrl() != nullptr;
  std::int32_t proposed[models::hy4_flash::kDflySlots];
  float confidence[models::hy4_flash::kDflySlots];
  std::size_t proposed_n = 0;
  double draft_ms = 0.0;
  const auto ctrl_t0 = std::chrono::steady_clock::now();
  if (copies == 0 && drafter_ != nullptr && limit > 0) {
    models::hy4_flash::DflyView view;
    if (s.session().Drafts(&view)) {
      const std::uint32_t slots =
          static_cast<std::uint32_t>(std::min<std::size_t>(
              {draft_count_, limit, s.session().DraftMaxSlots(),
               models::hy4_flash::kDflySlots}));
      if (slots > 0) {
        if (use_ctrl) {
          s.spec_ctrl()->BeginRound();
          bool call =
              s.spec_ctrl()->Exploring() || s.spec_ctrl()->CallDrafter(0);
          if (call) {
            std::string draft_error;
            const auto d0 = std::chrono::steady_clock::now();
            if (drafter_->Propose(view, rows.front(), slots, proposed,
                                  confidence, &draft_error)) {
              draft_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - d0)
                             .count();
              proposed_n = slots;
              std::vector<float> p(confidence, confidence + slots);
              const std::size_t keep = std::min<std::size_t>(
                  s.spec_ctrl()->ChoosePrefix(p, position), slots);
              for (std::uint32_t i = 0; i < keep; ++i) {
                rows.push_back(proposed[i]);
              }
            }
          }
        } else {
          std::string draft_error;
          if (drafter_->Propose(view, rows.front(), slots, proposed, confidence,
                                &draft_error)) {
            proposed_n = slots;
            for (std::uint32_t i = 0; i < slots; ++i) {
              if (confidence[i] < min_confidence_)
                break;
              rows.push_back(proposed[i]);
            }
          }
        }
      }
    }
  }
  const std::size_t drafts = rows.size() - 1;
  // Confidences of the drafts the price kept, for the controller's report.
  std::vector<float> kept_p;
  kept_p.reserve(drafts);
  for (std::size_t i = 0; i < drafts && i < proposed_n; ++i) {
    kept_p.push_back(confidence[i]);
  }

  std::string error;
  const std::size_t vocab = model_->config().vocab_size;
  const auto verify_t0 = std::chrono::steady_clock::now();
  if (!s.session().Verify(rows, &s.step_logits(), &error)) {
    s.Invalidate();
    throw std::runtime_error("hy4_flash decode failed: " + error);
  }
  const auto take_row = [&](std::size_t row) {
    const float* from = s.step_logits().data() + row * vocab;
    s.logits().assign(from, from + vocab);
  };
  // Row i holds the logits behind draft i. The token drawn from them is the
  // reply's next one; the draft holds when it is the same.
  std::size_t kept = 0;
  take_row(0);
  while (kept < drafts) {
    const auto generator = working.rng_state();
    TextDecodeSelection next = SelectNext(state, working);
    if (next.stop || next.token != rows[kept + 1]) {
      // The next step draws this token again: same logits, same history, same
      // generator.
      working.SetRngState(generator);
      break;
    }
    working.Accept(next.token);
    step.selections.push_back(std::move(next));
    ++kept;
    take_row(kept);
  }
  if (kept != drafts &&
      !s.session().TakeBack(static_cast<std::uint32_t>(drafts - kept),
                            &error)) {
    s.Invalidate();
    throw std::runtime_error("hy4_flash decode failed: " + error);
  }
  const double verify_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - verify_t0)
                               .count();
  if (use_ctrl) {
    const std::size_t emitted = 1 + kept;
    const std::size_t verify_rows = 1 + drafts;
    if (copies > 0) {
      s.spec_ctrl()->ObserveRound({}, 0, emitted, 0, 0, 0.0, verify_ms,
                                  position);
    } else {
      const std::size_t judged = drafts == 0 ? 0 : std::min(drafts, kept + 1);
      s.spec_ctrl()->ObserveRound(std::span<const float>(kept_p.data(), judged),
                                  kept, emitted, verify_rows, drafts, draft_ms,
                                  verify_ms, position);
      if (!kept_p.empty()) {
        s.spec_ctrl()->ObserveChain(kept_p);
      }
    }
  }
  (void)ctrl_t0;
  sampler.SetRngState(working.rng_state());
  if (s.copies() != nullptr)
    s.copies()->Commit(rows.front(),
                       std::span<const TextRunnerToken>(rows).subspan(1), kept);
  step.draft_rounds = drafts != 0 ? 1 : 0;
  step.draft_tokens = drafts;
  step.draft_accepted_tokens = kept;
  step.lookup_tokens = copies;
  step.lookup_accepted_tokens = std::min(kept, copies);
  return step;
}

bool Hy4TextRunner::TakeBack(TextRunnerState& state, std::size_t tokens) const {
  Hy4RunnerState& s = Require(state);
  if (tokens == 0 || tokens > s.session().Position() ||
      !s.session().TakeBack(static_cast<std::uint32_t>(tokens)))
    return false;
  if (s.copies() != nullptr)
    s.copies()->TakeBack(tokens);
  return true;
}

void Hy4TextRunner::PreparePrefixReuse(
    TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
  if (auto* copies = Require(state).copies())
    copies->Start(prefix);
}

std::size_t Hy4TextRunner::CheckpointPosition(
    const TextRunnerState& state) const {
  return Require(state).session().Position();
}

std::size_t Hy4TextRunner::SnapshotPayloadBytes(
    const TextRunnerState& state) const {
  const Hy4RunnerState& s = Require(state);
  return model_->SessionBytes(s.session()) + s.logits().size() * sizeof(float);
}

std::optional<std::size_t> Hy4TextRunner::SavedConversationBytes(
    std::size_t tokens, const TextRunnerState*) const {
  return model_->SessionBytesAt(static_cast<std::uint32_t>(tokens)) +
         model_->config().vocab_size * sizeof(float);
}

std::unique_ptr<TextRunnerSnapshot> Hy4TextRunner::Snapshot(
    const TextRunnerState& state) const {
  const Hy4RunnerState& s = Require(state);
  std::vector<std::uint8_t> image(model_->SessionBytes(s.session()));
  std::string error;
  if (!model_->SaveSession(s.session(), image, &error))
    throw std::runtime_error("hy4_flash snapshot failed: " + error);
  return std::make_unique<Hy4RunnerSnapshot>(model_, std::move(image),
                                             s.logits());
}

void Hy4TextRunner::RestoreOrFork(TextRunnerState& state,
                                  const TextRunnerSnapshot& snapshot) const {
  const auto* saved = dynamic_cast<const Hy4RunnerSnapshot*>(&snapshot);
  if (saved == nullptr || saved->model.get() != model_.get())
    throw std::invalid_argument(
        "hy4_flash snapshot does not belong to this model");
  Hy4RunnerState& s = Require(state);
  std::string error;
  if (!model_->RestoreSession(s.session(), saved->image, &error)) {
    s.Invalidate();
    throw std::runtime_error("hy4_flash snapshot restore failed: " + error);
  }
  s.logits() = saved->logits;
}

}  // namespace superroc::server
