#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/core/speculative/lookup_draft_backend.hpp"
#include "src/core/speculative/numbered_source.hpp"
#include "src/core/speculative/speculative_verifier.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace {

using superroc::speculative::DraftProposal;
using superroc::speculative::DraftTargetContext;
using superroc::speculative::IDraftBackend;
using superroc::speculative::LookupDraftBackend;
using superroc::tokenization::TokenId;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

/// The request span type ProposeBatch takes, derived from the virtual
/// signature, so the test spells no engine namespace.
template<typename>
struct BatchArgument;
template<typename Result, typename Argument>
struct BatchArgument<Result (IDraftBackend::*)(Argument)> {
  using type = Argument;
};
using BatchRequests =
    BatchArgument<decltype(&IDraftBackend::ProposeBatch)>::type;
using BatchRequest = std::ranges::range_value_t<BatchRequests>;

/// Records every call it receives; Propose hands back one fixed token.
class RecordingDraftBackend final : public IDraftBackend {
public:
  struct AppendCall {
    std::vector<TokenId> tokens;
    std::vector<float> hidden;
    const float* hidden_device{nullptr};
    std::size_t hidden_size{0};
    TokenId first_token{0};
    std::uint32_t position{0};
    bool verified_rows{false};
  };
  struct DeviceRow {
    const float* row{nullptr};
    std::size_t width{0};
  };

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "Recording";
  }

  [[nodiscard]] DraftProposal Propose(std::span<const TokenId> prompt_tokens,
                                      std::uint32_t current_pos,
                                      std::uint32_t max_tokens) override {
    ++propose_calls;
    last_propose_position = current_pos;
    last_propose_max_tokens = max_tokens;
    (void)prompt_tokens;
    DraftProposal proposal;
    proposal.start_pos = current_pos;
    proposal.tokens = {kFixedToken};
    (void)max_tokens;
    return proposal;
  }

  [[nodiscard]] DraftProposal ProposeSampled(
      std::span<const TokenId> prompt_tokens, std::uint32_t current_pos,
      std::uint32_t max_tokens, float temperature,
      std::uint64_t* rng_state) override {
    ++sampled_calls;
    last_sampled_max_tokens = max_tokens;
    (void)prompt_tokens;
    (void)current_pos;
    (void)temperature;
    (void)rng_state;
    DraftProposal proposal;
    proposal.tokens = {kFixedToken};
    return proposal;
  }

  [[nodiscard]] std::vector<DraftProposal> ProposeBatch(
      BatchRequests requests) override {
    ++batch_calls;
    last_batch_requests = requests.size();
    std::vector<DraftProposal> proposals;
    proposals.reserve(requests.size());
    for (const auto& request : requests) {
      DraftProposal proposal;
      proposal.start_pos = request.position;
      proposal.tokens = {kFixedToken};
      proposals.push_back(std::move(proposal));
    }
    return proposals;
  }

  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return true;
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] bool AppendTargetContext(const DraftTargetContext& context,
                                         std::uint32_t position) override {
    AppendCall call;
    call.tokens.assign(context.prompt_tokens.begin(),
                       context.prompt_tokens.end());
    call.hidden.assign(context.prompt_hidden_states.begin(),
                       context.prompt_hidden_states.end());
    call.hidden_device = context.hidden_device;
    call.hidden_size = context.hidden_size;
    call.first_token = context.first_token;
    call.position = position;
    call.verified_rows = context.verified_rows;
    appends.push_back(std::move(call));
    return true;
  }

  [[nodiscard]] bool SupportsDeviceTargetHidden() const noexcept override {
    return true;
  }

  void UpdateTargetHiddenDevice(const float* device_row,
                                std::size_t width) override {
    device_rows.push_back({device_row, width});
  }

  void AcceptFeedback(std::span<const TokenId> accepted,
                      TokenId correction_token) override {
    ++feedback_calls;
    last_feedback_correction = correction_token;
    last_feedback_count = accepted.size();
  }

  static constexpr TokenId kFixedToken = 999;

  std::size_t propose_calls{0};
  std::size_t batch_calls{0};
  std::size_t last_batch_requests{0};
  std::size_t sampled_calls{0};
  std::size_t feedback_calls{0};
  std::uint32_t last_propose_position{0};
  std::uint32_t last_propose_max_tokens{0};
  std::uint32_t last_sampled_max_tokens{0};
  TokenId last_feedback_correction{0};
  std::size_t last_feedback_count{0};
  std::vector<AppendCall> appends;
  std::vector<DeviceRow> device_rows;
};

std::vector<TokenId> Sequence() {
  // A (20 tokens) + 20 fresh tokens + the first 14 tokens of A again.
  std::vector<TokenId> tokens;
  for (TokenId i = 10; i < 30; ++i)
    tokens.push_back(i);  // A
  for (TokenId i = 100; i < 120; ++i)
    tokens.push_back(i);  // fresh
  for (TokenId i = 10; i < 24; ++i)
    tokens.push_back(i);  // A[0..13]
  return tokens;
}

/// A request's first speculative step copies nothing, so the sequence that
/// establishes the request boundary must be shorter than the repeated one.
void ProposeOnce(IDraftBackend& backend, const std::vector<TokenId>& tokens,
                 std::uint32_t position) {
  (void)backend.Propose(tokens, position, 7);
}

/// A target whose text repeats every twelve tokens up to `repeats_until` and
/// never again.
class RepeatingTarget final
    : public superroc::speculative::ISpeculativeTargetExecutor {
public:
  explicit RepeatingTarget(std::uint32_t repeats_until, std::uint32_t rows = 8)
      : repeats_until_(repeats_until), rows_(rows) {}

  [[nodiscard]] TokenId At(std::uint32_t position) const {
    return position < repeats_until_ ? 100 + position % 12 : 1000 + position;
  }
  void Reset() noexcept override { state_.clear(); }
  TokenId ForwardPromptBatch(std::span<const TokenId> tokens) override {
    state_.assign(tokens.begin(), tokens.end());
    return At(static_cast<std::uint32_t>(state_.size()));
  }
  TokenId ForwardToken(TokenId token, std::uint32_t position, bool) override {
    Expect(position == state_.size(), "target position");
    state_.push_back(token);
    return At(position + 1);
  }
  void SaveState(std::uint32_t) override { saved_ = state_; }
  void RestoreState() override { state_ = saved_; }
  TokenId GetEosTokenId() const noexcept override { return 1; }
  std::string_view DecodeToken(TokenId) const noexcept override { return "t"; }
  std::uint32_t MaxVerificationRows() const noexcept override { return rows_; }
  superroc::speculative::VerificationChunkResult ForwardVerificationChunk(
      std::span<const TokenId> tokens, std::uint32_t position,
      bool capture_hidden, bool capture_logits) override {
    widest = std::max(widest, tokens.size());
    return ISpeculativeTargetExecutor::ForwardVerificationChunk(
        tokens, position, capture_hidden, capture_logits);
  }

  std::size_t widest{0};  // rows of the widest check

private:
  std::uint32_t repeats_until_;
  std::uint32_t rows_;
  std::vector<TokenId> state_;
  std::vector<TokenId> saved_;
};

/// One request over a RepeatingTarget. Its draft model, if it has one, always
/// proposes a single wrong token.
struct CountedRequest {
  CountedRequest(std::uint32_t repeats_until, bool model, bool batched,
                 std::uint32_t rows = 8)
      : target(repeats_until, rows), max_tokens(rows) {
    superroc::speculative::SpeculativeOptions options;
    options.use_batched_verification = batched;
    verifier = std::make_unique<superroc::speculative::SpeculativeVerifier>(
        target,
        std::make_unique<LookupDraftBackend>(
            model ? std::make_unique<superroc::speculative::MockDraftBackend>(
                        std::vector<TokenId>{7})
                  : nullptr),
        options);
    for (std::uint32_t i = 0; i < 30; ++i)
      sequence.push_back(target.At(i));
    sequence.push_back(verifier->Prime(sequence));
  }
  [[nodiscard]] superroc::speculative::SpeculativeVerifier::StepRequest
  Request() {
    return {*verifier,  sequence,   position, sequence.back(),
            TokenId{1}, max_tokens, sampler};
  }
  void Finish(
      const superroc::speculative::SpeculativeVerifier::StepResult& round) {
    superroc::server::TextDecodeStep step;
    superroc::server::CountDraftRound(step, round);
    rounds += step.draft_rounds;
    lookup += step.lookup_tokens;
    lookup_accepted += step.lookup_accepted_tokens;
    Expect(step.draft_tokens == round.draft_count &&
               step.draft_accepted_tokens == round.accepted_count,
           "(n) the draft counters");
    position += static_cast<std::uint32_t>(round.emitted_tokens.size());
    sequence.insert(sequence.end(), round.emitted_tokens.begin(),
                    round.emitted_tokens.end());
    for (std::size_t i = 0; i < sequence.size(); ++i)
      Expect(sequence[i] == target.At(static_cast<std::uint32_t>(i)),
             "(n) the text is the target's own");
  }

  RepeatingTarget target;
  std::uint32_t max_tokens;
  superroc::sampling::SamplerState sampler;
  std::unique_ptr<superroc::speculative::SpeculativeVerifier> verifier;
  std::vector<TokenId> sequence;
  std::uint32_t position{30};
  std::size_t rounds{0};
  std::size_t lookup{0};
  std::size_t lookup_accepted{0};
};

}  // namespace

/// Text a grammar added after a copy is no prompt lookup.
void TestGrammarTextIsNoLookup() {
  superroc::speculative::SpeculativeVerifier::StepResult round;
  round.draft_count = 7;
  round.accepted_count = 6;
  round.copied = true;
  round.grammar_count = 3;
  round.grammar_accepted_count = 2;
  superroc::server::TextDecodeStep step;
  superroc::server::CountDraftRound(step, round);
  Expect(step.draft_tokens == 7 && step.draft_accepted_tokens == 6,
         "grammar text counts as drafts");
  Expect(step.lookup_tokens == 4 && step.lookup_accepted_tokens == 4,
         "grammar text does not count as prompt lookup");
  Expect(step.grammar_tokens == 3 && step.grammar_accepted_tokens == 2,
         "grammar text has its own counters");
}

/// The copies a request proposes while its reply repeats `lines` distinct
/// tokens of the prompt, those in `edits` replaced. A `sampled` request has a
/// draft model beside it and copies from its prompt only. `limit`
/// ends the reply early. No copy but the last one may have eight to ten tokens,
/// and that one only where it uses up what is left of the reply.
std::vector<std::size_t> CopyLengths(std::uint32_t lines,
                                     const std::vector<std::uint32_t>& edits,
                                     std::uint32_t limit = 10000,
                                     bool alone = true, bool sampled = false) {
  auto drafter = sampled ? std::make_unique<RecordingDraftBackend>() : nullptr;
  const auto* const other = drafter.get();
  LookupDraftBackend backend(std::move(drafter));
  std::uint64_t rng = 7;
  const std::vector<float> rows(32, 1.0F);
  backend.SetTargetRowLimit(16);
  backend.SetAloneInPass(alone);
  backend.BeginRequest();
  std::vector<TokenId> text;
  for (std::uint32_t i = 0; i < lines; ++i)
    text.push_back(1000 + i);
  text.push_back(7);
  const std::size_t prompt = text.size();
  for (std::uint32_t i = 0; i < lines; ++i)
    text.push_back(std::ranges::find(edits, i) != edits.end() ? 9000 + i
                                                              : 1000 + i);
  for (TokenId behind = 20; behind < 40; ++behind)
    text.push_back(behind);
  const std::size_t end = std::min<std::size_t>(text.size(), prompt + limit);
  std::vector<std::size_t> lengths;
  for (std::size_t at = prompt; at < end;) {
    Expect(lengths.empty() || lengths.back() <= 7 || lengths.back() >= 11,
           "(o) nine to eleven rows were checked before the end of the reply");
    const std::size_t left = end - at - 1;
    const auto history = std::span<const TokenId>(text).first(at);
    const auto position = static_cast<std::uint32_t>(at);
    const auto most =
        static_cast<std::uint32_t>(std::min<std::size_t>(left, 15));
    const std::size_t drafted = sampled ? other->sampled_calls : 0;
    const auto proposal =
        sampled ? backend.ProposeSampled(history, position, most, 0.6F, &rng)
                : backend.Propose(history, position, most);
    const bool copied = !sampled || other->sampled_calls == drafted;
    const std::size_t count = proposal.tokens.size();
    Expect(count <= 7 || count >= 11 || count == left,
           "(o) nine to eleven rows were checked and the reply went on");
    std::size_t kept = 0;
    while (kept < proposal.tokens.size() &&
           proposal.tokens[kept] == text[at + kept])
      ++kept;
    if (copied && count > 0)
      lengths.push_back(count);
    for (std::size_t row = 0; sampled && row <= kept; ++row)
      backend.UpdateTargetHiddenDevice(rows.data() + row * 2, 2);
    backend.AcceptFeedback(std::span<const TokenId>(text).subspan(at, kept),
                           text[at + kept]);
    at += kept + 1;
  }
  return lengths;
}

/// A target that checks sixteen rows in one pass, at one price for nine and
/// sixteen of them: a copy takes seven tokens, fifteen once it stood in full,
/// and seven again after a rejection.
void TestCopiesOfFifteen() {
  const auto whole = CopyLengths(300, {});
  Expect(whole.size() > 15 && whole[0] == 7 &&
             std::all_of(whole.begin() + 1, whole.end() - 1,
                         [](std::size_t n) { return n == 15; }),
         "(o) a copy must go 7, 15, 15, ...");

  // The edit rejects inside a copy of fifteen; the copy goes on behind it.
  const auto edited = CopyLengths(300, {150});
  Expect(std::ranges::count(edited, 7U) == 2 &&
             std::ranges::count(edited, 15U) > 14,
         "(o) a rejection must take the copy back to seven tokens");

  // Requests that share a pass hold eight rows each.
  const auto shared = CopyLengths(300, {}, 10000, false);
  Expect(shared.size() > 30 && std::ranges::max(shared) == 7,
         "(o) a shared pass must keep copies of seven tokens");

  // CopyLengths checks every copy of eight to ten tokens. The reply ends at
  // each place of a pass, and so does the source of a sampled request, whose
  // reply goes on behind it.
  bool ended = false;
  for (std::uint32_t lines = 100; lines < 118; ++lines) {
    const auto last = CopyLengths(300, {}, lines).back();
    ended |= last >= 8 && last <= 10;
    const auto sampled = CopyLengths(lines, {}, 10000, true, true);
    Expect(std::ranges::max(sampled) == 15,
           "(o) a sampled copy that stands must grow to fifteen tokens too");
  }
  Expect(ended, "(o) a reply may end with a copy of eight to ten tokens");
}

/// The verifier tells its drafter whether a step shares its pass.
void TestSharedPassesKeepEightRows() {
  for (const bool together : {false, true}) {
    CountedRequest first(1000, false, true, 16);
    CountedRequest second(1000, false, true, 16);
    for (int step = 0; step < 20; ++step) {
      std::array requests{first.Request(), second.Request()};
      if (together) {
        const auto results =
            superroc::speculative::SpeculativeVerifier::VerifyBatch(requests);
        first.Finish(results[0]);
        second.Finish(results[1]);
        continue;
      }
      for (auto* const request : {&first, &second}) {
        const auto one = request->Request();
        request->Finish(one.verifier.VerifyStep(
            one.sequence, one.position, one.current_token, one.eos_id,
            one.max_emitted_tokens, one.sampler));
      }
    }
    Expect(first.target.widest == (together ? 8U : 16U) &&
               second.target.widest == first.target.widest,
           "(p) sixteen rows for a request alone, eight in a shared pass");
  }
}

int main() {
  TestGrammarTextIsNoLookup();
  TestCopiesOfFifteen();
  TestSharedPassesKeepEightRows();
  // (a) The first Propose of a request goes to the inner drafter.
  {
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    const std::vector<TokenId> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    const auto proposal = backend.Propose(tokens, 8, 7);
    Expect(inner_ptr->propose_calls == 1, "(a) inner drafter was not called");
    Expect(proposal.tokens.size() == 1 &&
               proposal.tokens[0] == RecordingDraftBackend::kFixedToken,
           "(a) proposal did not come from the inner drafter");
    Expect(!backend.ProposalBypassesAdaptiveLength(),
           "(a) first proposal must not claim a bypassing copy");
  }

  // (b) A repeated tail is copied from the session's own committed tokens.
  // (c) The inner drafter still receives the committed rows it never saw.
  {
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    backend.SetAdaptiveDraftLimit(5);
    const std::vector<TokenId> first{10, 11, 12, 13, 14, 15,
                                     16, 17, 18, 19, 20};
    ProposeOnce(backend, first, 21);
    const std::vector<TokenId> sequence = Sequence();
    const auto proposal = backend.Propose(sequence, sequence.size(), 7);
    Expect(inner_ptr->propose_calls == 1,
           "(b) a copied proposal must not reach the inner drafter");
    Expect(backend.ProposalBypassesAdaptiveLength(),
           "(b) copied proposal must bypass the adaptive length");
    const std::uint32_t start = 14;  // the repeat begins at sequence[14]
    Expect(proposal.tokens.size() == 3,
           "(b) a fresh match proposes three rows");
    Expect(proposal.start_pos == sequence.size(),
           "(b) proposal starts at the current position");
    for (std::size_t i = 0; i < proposal.tokens.size(); ++i) {
      Expect(proposal.tokens[i] == sequence[start + i],
             "(b) proposal tokens are not the tokens that followed in A");
    }
    Expect(proposal.tokens[0] == 24,
           "(b) proposals must continue the repeated prefix of A");

    // (c) The copy bypassed the neural drafter, so it is fed the committed
    // rows the verifier would have given it for a step without a proposal.
    const std::vector<float> row_a{1.0F, 2.0F};
    const std::vector<float> row_b{3.0F, 4.0F};
    backend.UpdateTargetHidden(row_a);
    backend.UpdateTargetHidden(row_b);
    const std::vector<TokenId> accepted{proposal.tokens.begin(),
                                        proposal.tokens.begin() + 2};
    backend.AcceptFeedback(accepted, 777);
    Expect(inner_ptr->feedback_calls == 0,
           "(c) a copied round must not feed the inner drafter's feedback");
    Expect(inner_ptr->appends.size() == 1,
           "(c) inner AppendTargetContext missing");
    const auto& call = inner_ptr->appends.front();
    Expect(call.verified_rows, "a copied round must stay droppable");
    Expect(call.tokens.size() == accepted.size() + 1 &&
               call.tokens.front() == sequence.back() &&
               call.tokens[1] == accepted[0] && call.tokens[2] == accepted[1],
           "(c) appended rows are not {current, accepted...}");
    Expect(call.hidden.size() == 4 && call.hidden[0] == 1.0F &&
               call.hidden[1] == 2.0F && call.hidden[2] == 3.0F &&
               call.hidden[3] == 4.0F,
           "(c) appended hidden rows do not match UpdateTargetHidden");
    Expect(call.hidden_size == 2, "(c) hidden width was not recorded");
    Expect(call.first_token == 777, "(c) correction token was not forwarded");
    Expect(call.position == sequence.size(),
           "(c) appended position is not the copied current position");
    Expect(!backend.ProposalBypassesAdaptiveLength(),
           "(c) the copy flag must clear after feedback");
  }

  // (b2) A copy earns its width: an accepted one widens the next, a rejected
  // one does not.
  {
    LookupDraftBackend backend(nullptr);
    const std::vector<TokenId> first{10, 11, 12, 13, 14, 15,
                                     16, 17, 18, 19, 20};
    ProposeOnce(backend, first, 21);
    std::vector<TokenId> committed = Sequence();
    const auto fresh = backend.Propose(committed, committed.size(), 7);
    Expect(fresh.tokens.size() == 3, "(b2) a fresh match proposes three rows");
    backend.AcceptFeedback(fresh.tokens, 27);
    committed.insert(committed.end(), fresh.tokens.begin(), fresh.tokens.end());
    committed.push_back(27);
    const auto wide = backend.Propose(committed, committed.size(), 7);
    Expect(wide.tokens.size() == 7, "(b2) a copy that held takes every row");
    Expect(wide.tokens[0] == 28, "(b2) the wide copy continues the source");
    backend.AcceptFeedback({}, 500);
    committed.push_back(500);
    const auto after = backend.Propose(committed, committed.size(), 7);
    Expect(after.tokens.empty(), "(b2) a rejected copy ends the run");
  }

  // (d) Without a repeat the inner drafter is used, with its length clamped.
  {
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    backend.SetAdaptiveDraftLimit(3);
    const std::vector<TokenId> tokens{50, 51, 52, 53, 54, 55, 56, 57};
    const auto proposal = backend.Propose(tokens, 8, 7);
    Expect(inner_ptr->propose_calls == 1, "(d) inner drafter was not called");
    Expect(inner_ptr->last_propose_max_tokens == 3,
           "(d) inner proposal length is not clamped by the adaptive limit");
    Expect(proposal.tokens.size() == 1 &&
               proposal.tokens[0] == RecordingDraftBackend::kFixedToken,
           "(d) proposal did not come from the inner drafter");
    Expect(!backend.ProposalBypassesAdaptiveLength(),
           "(d) a neural proposal must not claim a bypassing copy");
    const std::vector<TokenId> accepted{60, 61};
    backend.AcceptFeedback(accepted, 888);
    Expect(inner_ptr->feedback_calls == 1 &&
               inner_ptr->last_feedback_count == 2 &&
               inner_ptr->last_feedback_correction == 888,
           "(d) inner drafter did not receive the feedback");
    Expect(inner_ptr->appends.empty(),
           "(d) a neural round must not append target context");
  }

  // (d2) A target with wide rows stops copying after two copies that missed.
  // The inner drafter answers meanwhile: the request still has a drafter.
  {
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    backend.SetTargetRowLimit(16);
    backend.BeginRequest();
    std::vector<TokenId> tokens;
    const auto phrase = [&tokens](TokenId first, bool with_continuation) {
      for (TokenId i = 0; i < (with_continuation ? 24U : 12U); ++i)
        tokens.push_back(first + i);
    };
    for (const TokenId first : {1000U, 2000U, 3000U})
      phrase(first, true);
    // A request's first step copies nothing.
    ProposeOnce(backend, tokens, static_cast<std::uint32_t>(tokens.size()));
    const auto first_step_calls = inner_ptr->propose_calls;
    for (const TokenId first : {1000U, 2000U}) {
      phrase(first, false);
      const auto copy = backend.Propose(tokens, tokens.size(), 15);
      Expect(copy.tokens.size() > 1 && copy.tokens[0] == first + 12,
             "(d2) the repeated phrase is copied");
      backend.AcceptFeedback({}, 9000 + first);
      tokens.push_back(9000 + first);
    }
    Expect(inner_ptr->propose_calls == first_step_calls,
           "(d2) both rounds were copies");
    phrase(3000, false);
    const auto neural = backend.Propose(tokens, tokens.size(), 15);
    Expect(inner_ptr->propose_calls == first_step_calls + 1 &&
               neural.tokens.size() == 1 &&
               neural.tokens[0] == RecordingDraftBackend::kFixedToken,
           "(d2) the inner drafter answers while copies rest");
  }

  // (e) Without an inner drafter a miss is an empty proposal.
  {
    LookupDraftBackend backend(nullptr);
    const std::vector<TokenId> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    const auto proposal = backend.Propose(tokens, 8, 7);
    Expect(proposal.tokens.empty(), "(e) a miss must propose nothing");
    Expect(proposal.start_pos == 8, "(e) empty proposal position");
    Expect(backend.Snapshot() != nullptr, "(e) Snapshot() failed");
    Expect(backend.SnapshotPayloadBytes() == 0,
           "(e) snapshot payload must be empty");
  }

  // (f) A sampled request with nothing to copy asks the inner drafter.
  {
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    backend.SetAdaptiveDraftLimit(4);
    Expect(backend.SupportsSampledProposals(),
           "(f) sampled support must follow the inner drafter");
    const std::vector<TokenId> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    std::uint64_t rng = 7;
    const auto proposal = backend.ProposeSampled(tokens, 8, 9, 0.5F, &rng);
    Expect(inner_ptr->sampled_calls == 1,
           "(f) sampled proposal did not reach the inner drafter");
    Expect(inner_ptr->last_sampled_max_tokens == 4,
           "(f) sampled proposal length is not clamped");
    Expect(proposal.tokens.size() == 1 &&
               proposal.tokens[0] == RecordingDraftBackend::kFixedToken,
           "(f) sampled proposal did not come from the inner drafter");
    Expect(!backend.ProposalBypassesAdaptiveLength(),
           "(f) a sampled proposal must not claim a bypassing copy");
  }

  // (g) A pattern the text shows twice in full goes on past its end.
  {
    const std::vector<TokenId> start{1, 2, 3};
    const auto propose = [&start](std::vector<TokenId> unit, std::size_t rounds,
                                  std::size_t cut) {
      LookupDraftBackend backend(nullptr);
      ProposeOnce(backend, start, 3);
      std::vector<TokenId> text = start;
      for (std::size_t i = 0; i < rounds; ++i)
        text.insert(text.end(), unit.begin(), unit.end());
      text.resize(text.size() - cut);
      return backend.Propose(text, static_cast<std::uint32_t>(text.size()), 7);
    };
    const auto nines = propose({9}, 20, 0);
    Expect(nines.tokens == std::vector<TokenId>({9, 9, 9}),
           "(g) a run of one token fills the fresh copy width");
    const auto pair = propose({7, 8}, 12, 1);
    Expect(pair.tokens == std::vector<TokenId>({8, 7, 8}),
           "(g) a pattern of two tokens goes on in step");
    // Twelve tokens match, but the pattern is seven long: seen once and a
    // part, so the copy stops where the text does.
    const auto once = propose({11, 12, 13, 14, 15, 16, 17}, 3, 2);
    Expect(once.tokens.size() <= 7, "(g) one period and a part is no pattern");
    for (std::size_t i = 0; i < once.tokens.size(); ++i)
      Expect(once.tokens[i] == 11 + static_cast<TokenId>((5 + i) % 7),
             "(g) the copy follows the text");
    setenv("SUPERROC_LOOKUP_PERIODIC", "0", 1);
    const auto off = propose({9}, 20, 0);
    unsetenv("SUPERROC_LOOKUP_PERIODIC");
    Expect(off.tokens.size() <= 2,
           "(g) with the switch at 0 a copy stops at the end of the text");
  }

  // (h) A batch shares one inner ProposeBatch call.
  {
    auto inner_a = std::make_unique<RecordingDraftBackend>();
    auto* inner_a_ptr = inner_a.get();
    auto inner_b = std::make_unique<RecordingDraftBackend>();
    auto* inner_b_ptr = inner_b.get();
    LookupDraftBackend a(std::move(inner_a));
    LookupDraftBackend b(std::move(inner_b));
    const std::vector<TokenId> tokens_a{50, 51, 52, 53, 54, 55, 56, 57};
    const std::vector<TokenId> tokens_b{60, 61, 62, 63, 64, 65, 66, 67};
    const std::vector<BatchRequest> requests{
        {.backend = &a, .tokens = tokens_a, .position = 8, .max_tokens = 7},
        {.backend = &b, .tokens = tokens_b, .position = 8, .max_tokens = 7}};
    const auto proposals = a.ProposeBatch(requests);
    Expect(proposals.size() == 2, "(h) batched call returned the wrong size");
    Expect(inner_a_ptr->batch_calls == 1,
           "(h) the batch must reach the first inner drafter exactly once");
    Expect(inner_a_ptr->last_batch_requests == 2,
           "(h) the inner drafter must see both requests");
    Expect(inner_b_ptr->batch_calls == 0,
           "(h) only one inner ProposeBatch call may be made");
    Expect(inner_a_ptr->propose_calls == 0 && inner_b_ptr->propose_calls == 0,
           "(h) a batched call must not fall back to per-request proposals");
    Expect(proposals[0].start_pos == 8 && proposals[1].start_pos == 8,
           "(h) batched proposals lost their start position");

    setenv("SUPERROC_LOOKUP_BATCH", "0", 1);
    LookupDraftBackend c(std::make_unique<RecordingDraftBackend>());
    unsetenv("SUPERROC_LOOKUP_BATCH");
    const std::vector<BatchRequest> single{
        {.backend = &c, .tokens = tokens_a, .position = 8, .max_tokens = 7}};
    const auto calls = inner_a_ptr->batch_calls;
    (void)c.ProposeBatch(single);
    Expect(inner_a_ptr->batch_calls == calls,
           "(h) SUPERROC_LOOKUP_BATCH=0 drafts one request after another");
  }

  // (m) A request drafts the same alone and in a batch: copied or not, greedy
  // or sampled, with and without a draft model.
  for (const bool model : {true, false}) {
    for (const float temperature : {0.0F, 0.6F}) {
      for (const TokenId repeats : {TokenId{14}, TokenId{30}, TokenId{0}}) {
        const auto make = [&] {
          return std::make_unique<LookupDraftBackend>(
              model ? std::make_unique<RecordingDraftBackend>() : nullptr);
        };
        const auto alone = make();
        const auto together = make();
        const auto other = make();
        std::uint64_t rng_a = 7;
        std::uint64_t rng_b = 7;
        std::uint64_t rng_c = 7;
        // A prompt of 40 tokens; the answer repeats its first ones.
        std::vector<TokenId> tokens;
        for (TokenId i = 100; i < 140; ++i)
          tokens.push_back(i);
        const std::vector<TokenId> plain{50, 51, 52, 53, 54, 55, 56, 57};
        for (int step = 0; step < 2; ++step) {
          const auto position = static_cast<std::uint32_t>(tokens.size());
          const auto one = temperature > 0.0F
                               ? alone->ProposeSampled(tokens, position, 7,
                                                       temperature, &rng_a)
                               : alone->Propose(tokens, position, 7);
          const std::vector<BatchRequest> requests{{.backend = together.get(),
                                                    .tokens = tokens,
                                                    .position = position,
                                                    .max_tokens = 7,
                                                    .temperature = temperature,
                                                    .rng_state = &rng_b},
                                                   {.backend = other.get(),
                                                    .tokens = plain,
                                                    .position = 8,
                                                    .max_tokens = 7,
                                                    .temperature = temperature,
                                                    .rng_state = &rng_c}};
          const auto both = together->ProposeBatch(requests);
          Expect(both.size() == 2 && both[0].tokens == one.tokens,
                 "(m) a batch changed what a request drafts");
          Expect(
              both[0].candidates_per_token == one.candidates_per_token ||
                  one.tokens ==
                      std::vector<TokenId>{RecordingDraftBackend::kFixedToken},
              "(m) a batch changed the proposal's probabilities");
          Expect(step == 0 || repeats < 30 || one.tokens.size() > 1,
                 "(m) a long repeat was not copied");
          for (TokenId i = 0; step == 0 && i < repeats; ++i)
            tokens.push_back(100 + i);
        }
      }
    }
  }

  // (i) Device target rows forward to the inner drafter on a neural round,
  // and the wrapper reports the inner drafter's device support.
  {
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    Expect(backend.SupportsDeviceTargetHidden(),
           "(i) device support must follow the inner drafter");
    const std::vector<float> device_buffer{1, 2, 3, 4, 5, 6};
    backend.UpdateTargetHiddenDevice(device_buffer.data(), 2);
    backend.UpdateTargetHiddenDevice(device_buffer.data() + 2, 2);
    Expect(inner_ptr->device_rows.size() == 2 &&
               inner_ptr->device_rows[0].row == device_buffer.data() &&
               inner_ptr->device_rows[0].width == 2 &&
               inner_ptr->device_rows[1].row == device_buffer.data() + 2,
           "(i) device rows did not reach the inner drafter");
    LookupDraftBackend plain(nullptr);
    Expect(!plain.SupportsDeviceTargetHidden(),
           "(i) no inner drafter means no device support");
  }

  // (j) On a copied round the device rows ride through to the inner
  // drafter's committed-rows append instead of a host copy.
  {
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    backend.SetAdaptiveDraftLimit(5);
    const std::vector<TokenId> first{10, 11, 12, 13, 14, 15,
                                     16, 17, 18, 19, 20};
    ProposeOnce(backend, first, 21);
    const std::vector<TokenId> sequence = Sequence();
    const auto proposal = backend.Propose(sequence, sequence.size(), 7);
    Expect(proposal.tokens.size() == 3, "(j) a fresh match proposes 3 rows");
    const std::vector<float> device_buffer{1, 2, 3, 4, 5, 6};
    backend.UpdateTargetHiddenDevice(device_buffer.data(), 2);
    backend.UpdateTargetHiddenDevice(device_buffer.data() + 2, 2);
    backend.UpdateTargetHiddenDevice(device_buffer.data() + 4, 2);
    Expect(inner_ptr->device_rows.empty(),
           "(j) a copied round must hold its device rows");
    const std::vector<TokenId> accepted{proposal.tokens.begin(),
                                        proposal.tokens.begin() + 2};
    backend.AcceptFeedback(accepted, 777);
    Expect(inner_ptr->appends.size() == 1,
           "(j) inner AppendTargetContext missing");
    const auto& call = inner_ptr->appends.front();
    Expect(call.verified_rows, "a copied round must stay droppable");
    Expect(call.tokens.size() == 3 && call.hidden.empty() &&
               call.hidden_device == device_buffer.data() &&
               call.hidden_size == 2 && call.first_token == 777,
           "(j) append did not carry the device rows");
  }

  // (k) A file shown with line numbers is copied without them, across line
  // starts, and the inner drafter still sees every committed row.
  for (const bool numbered : {true, false}) {
    const auto encode = [](std::string_view text) {
      return std::vector<TokenId>(text.begin(), text.end());
    };
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(
        std::move(inner),
        numbered
            ? std::make_unique<superroc::speculative::NumberedSource>(
                  [](std::span<const std::int32_t> tokens) {
                    return std::string(tokens.begin(), tokens.end());
                  },
                  [](std::string_view text) {
                    return std::vector<std::int32_t>(text.begin(), text.end());
                  })
            : nullptr);
    backend.SetAdaptiveDraftLimit(5);
    std::string text =
        "read it:\n     1\tint first();\n     2\tint second();\n"
        "     3\tint third(long value);\nnow write it:\n";
    ProposeOnce(backend, encode(text), text.size());
    text += "int first();\nint se";
    const auto proposal = backend.Propose(encode(text), text.size(), 7);
    if (!numbered) {
      Expect(inner_ptr->propose_calls == 2,
             "(k) without the numbered source a line start ends the match");
      continue;
    }
    Expect(inner_ptr->propose_calls == 1 && proposal.tokens == encode("con"),
           "(k) the copy did not continue over the line start");
    const std::vector<float> rows(4 * 2, 1.0F);
    for (std::size_t row = 0; row < 4; ++row)
      backend.UpdateTargetHiddenDevice(rows.data() + row * 2, 2);
    backend.AcceptFeedback(proposal.tokens, 'd');
    Expect(inner_ptr->appends.size() == 1 &&
               inner_ptr->appends.front().tokens.size() == 4,
           "(k) the inner drafter missed the copied rows");
    text += "cond";
    const auto next = backend.Propose(encode(text), text.size(), 7);
    Expect(!next.tokens.empty() &&
               std::string("();\nint t")
                   .starts_with(
                       std::string(next.tokens.begin(), next.tokens.end())),
           "(k) the copy did not go on after an accepted round");
  }

  // (l) A sampled request copies as well. The copy is a draft of probability
  // one that draws no random number, and the inner drafter sees its rows.
  for (const bool enabled : {true, false}) {
    if (!enabled)
      setenv("SUPERROC_LOOKUP_SAMPLED", "0", 1);
    auto inner = std::make_unique<RecordingDraftBackend>();
    auto* inner_ptr = inner.get();
    LookupDraftBackend backend(std::move(inner));
    unsetenv("SUPERROC_LOOKUP_SAMPLED");
    backend.SetAdaptiveDraftLimit(5);
    // The prompt is 40 tokens; the answer repeats its first 24.
    std::vector<TokenId> tokens;
    for (TokenId i = 100; i < 140; ++i)
      tokens.push_back(i);
    std::uint64_t rng = 7;
    (void)backend.ProposeSampled(tokens, 40, 7, 0.6F, &rng);
    for (TokenId i = 100; i < 123; ++i)
      tokens.push_back(i);
    (void)backend.ProposeSampled(tokens, 63, 7, 0.6F, &rng);
    Expect(inner_ptr->sampled_calls == 2,
           "(l) 23 equal tokens are too few for a copy at temperature");
    tokens.push_back(123);
    const auto proposal = backend.ProposeSampled(tokens, 64, 7, 0.6F, &rng);
    if (!enabled) {
      Expect(inner_ptr->sampled_calls == 3,
             "(l) the switch did not turn it off");
      continue;
    }
    const auto count = proposal.tokens.size();
    Expect(inner_ptr->sampled_calls == 2 && count > 0 &&
               proposal.tokens.front() == 124,
           "(l) a repeated text was not copied");
    Expect(
        proposal.candidates_per_token == 1 &&
            proposal.candidate_ids == proposal.tokens &&
            proposal.candidate_probabilities == std::vector<float>(count, 1.0F),
        "(l) a copy must report probability one for each token");
    Expect(rng == 7, "(l) a copy must not draw a random number");
    Expect(backend.ProposalBypassesAdaptiveLength(),
           "(l) a copy must not teach the drafter's length policy");
    const std::vector<float> rows((count + 1) * 2, 1.0F);
    for (std::size_t row = 0; row < 2; ++row)
      backend.UpdateTargetHiddenDevice(rows.data() + row * 2, 2);
    backend.AcceptFeedback(std::span(proposal.tokens).first(1), 42);
    Expect(inner_ptr->appends.size() == 1 &&
               inner_ptr->appends.front().tokens ==
                   std::vector<TokenId>({123, 124}) &&
               inner_ptr->appends.front().first_token == 42,
           "(l) the inner drafter missed the copied rows");
  }

  // (n) A round of copied drafts is counted as prompt lookup, for a request
  // alone and for each one of a shared step; a draft model's round is not.
  for (const bool batched : {false, true}) {
    for (const bool together : {false, true}) {
      CountedRequest copies(1000, false, batched);
      CountedRequest breaks_off(60, true, batched);
      CountedRequest never(0, true, batched);
      const std::array all{&copies, &breaks_off, &never};
      for (int step = 0; step < 40; ++step) {
        std::vector<superroc::speculative::SpeculativeVerifier::StepRequest>
            requests;
        for (auto* const request : all)
          requests.push_back(request->Request());
        if (together) {
          const auto results =
              superroc::speculative::SpeculativeVerifier::VerifyBatch(requests);
          for (std::size_t i = 0; i < all.size(); ++i)
            all[i]->Finish(results[i]);
          continue;
        }
        for (std::size_t i = 0; i < all.size(); ++i) {
          const auto& request = requests[i];
          all[i]->Finish(request.verifier.VerifyStep(
              request.sequence, request.position, request.current_token,
              request.eos_id, request.max_emitted_tokens, request.sampler));
        }
      }
      const auto& copied = copies.verifier->GetStats();
      Expect(copies.lookup > 20 && copies.lookup == copied.total_draft_tokens &&
                 copies.lookup_accepted == copied.total_accepted_tokens &&
                 copies.lookup_accepted == copies.lookup,
             "(n) every draft of a request without a model is a copy");
      const auto& mixed = breaks_off.verifier->GetStats();
      Expect(breaks_off.lookup_accepted > 0 &&
                 breaks_off.lookup_accepted == mixed.total_accepted_tokens &&
                 breaks_off.lookup > breaks_off.lookup_accepted &&
                 breaks_off.lookup < mixed.total_draft_tokens,
             "(n) a rejected copy counts as proposed, the model's as neither");
      Expect(
          never.rounds > 0 && never.lookup == 0 && never.lookup_accepted == 0,
          "(n) a request that copied nothing reports no copies");
    }
  }

  // (p) A request that reads its whole prompt starts with the trust of a first
  // one, however long the copies of the request before it stood.
  {
    LookupDraftBackend backend(nullptr);
    backend.SetTargetRowLimit(48);
    backend.SetWideCheck({.cost = 3.3});  // a dear pass has to be earned
    // The reply repeats the prompt: twelve tokens of its own show the match,
    // then copies of seven stand until the long ones pay.
    const auto widths = [&backend] {
      std::vector<TokenId> text;
      for (TokenId token = 0; token < 400; ++token)
        text.push_back(1000 + token);
      std::vector<std::size_t> out;
      for (int round = 0; round < 24; ++round) {
        const auto position = static_cast<std::uint32_t>(text.size());
        const auto proposal = backend.Propose(text, position, 100);
        out.push_back(proposal.tokens.size());
        text.insert(text.end(), proposal.tokens.begin(), proposal.tokens.end());
        text.push_back(static_cast<TokenId>(600 + text.size()));
        backend.AcceptFeedback(proposal.tokens, text.back());
      }
      return out;
    };
    const auto first = widths();
    const auto copy = std::ranges::find_if(first, [](auto n) { return n > 0; });
    Expect(copy != first.end() && *copy == 7 && first.back() > 7,
           "(p) a copy that stands long enough goes further");
    backend.Reset();
    Expect(widths() == first, "(p) a new prompt starts from the beginning");
    backend.BeginRequest();
    Expect(widths() == first, "(p) and so does one with cached state");
  }

  std::cout << "All prompt lookup draft backend tests passed.\n";
  return 0;
}

#else
int main() {
  std::cout << "HIP disabled, skipping prompt lookup draft backend tests.\n";
  return 0;
}
#endif
