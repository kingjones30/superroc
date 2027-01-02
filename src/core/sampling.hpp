#ifndef SUPERROC_CORE_SAMPLING_HPP_
#define SUPERROC_CORE_SAMPLING_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/answer_watch.hpp"
#include "src/core/grammar_draft.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/thought_quotes.hpp"

namespace superroc::sampling {

using TokenId = std::uint32_t;

/// How a thought starts when the model opens it itself instead of the prompt.
/// Shared by everything that acts on the thought only: the budget, the loop
/// guard and the word ban.
struct ReasoningOpening {
  /// The opener, token by token. Empty where only the prompt opens thoughts:
  /// the reply starts inside one.
  std::vector<TokenId> tokens;
  /// The prompt ends inside a thought although the model opens its own: the
  /// reply starts inside it too.
  bool written{false};
  /// The family reads a thought only as the first thing of a reply. Once the
  /// reply starts with anything else, or the thought ended, no other is read
  /// as one: `tokens.front()` is banned for the rest and nothing is counted.
  bool leading_only{false};
  /// Indexed by token: white space only, which decides nothing about how a
  /// reply starts.
  std::shared_ptr<const std::vector<bool>> blank;
  /// An opener of ordinary words, such as the header of a message to the model
  /// itself. It is read as text, because a model writes it with other tokens
  /// and other white space now and then. No single token starts it, so once
  /// the thoughts are used up the word that makes it one is refused. It can
  /// only stand where a message begins: its words in an answer are just words.
  struct Header {
    /// The opener without its white space.
    std::string text;
    /// Where the word is complete that makes this header a thought's, or the
    /// whole text where another header may go on behind that word.
    std::size_t named{0};
    /// The tokens that spell a part of `text`, without their white space.
    std::unordered_map<TokenId, std::string> pieces;
    /// The control tokens around a message's text. Any other between them is
    /// part of the text, also one that starts a message elsewhere: a reply is
    /// read that way too.
    TokenId text_start{0};
    TokenId text_end{0};
  };
  /// Null where `tokens.front()` is a tag, which starts nothing but a thought.
  std::shared_ptr<const Header> header;
  /// The prompt ends in the text of a message, so the reply starts behind a
  /// header of the prompt.
  bool in_message{false};
  /// The reply does not start inside a thought.
  [[nodiscard]] bool waits() const noexcept {
    return !tokens.empty() && !written;
  }
};

/// A reasoning token budget, enforced like llama.cpp's reasoning-budget
/// sampler (#266). Tokens are counted after the reasoning start, including
/// reasoning text already in the prompt. Once the budget is spent, and the
/// last token completed its UTF-8 character, `forced` is emitted token by
/// token. Any token in `ends` closes reasoning early. Later tokens are answer
/// content, including literal reasoning tags, as in SuperROC's response
/// framing.
struct ReasoningBudget {
  std::size_t tokens{0};
  std::vector<TokenId> forced;
  /// The same behind a thought that ends in white space: words in front of the
  /// end begin without a space there. Empty where it makes no difference.
  std::vector<TokenId> forced_spaced;
  std::vector<TokenId> ends;
  std::vector<TokenId> prompt;
  /// Indexed by token: its text ends inside a UTF-8 character.
  std::shared_ptr<const std::vector<bool>> partial_utf8;
  /// Indexed by token: its text ends in white space.
  std::shared_ptr<const std::vector<bool>> ends_blank;
  /// Where the model opens its reasoning itself, counting starts behind the
  /// opener; a later block goes on with what is left. After `forced` closed a
  /// block no other opens: a model that is only told to stop opens the next.
  ReasoningOpening opening;
};

/// Exact-repetition detector for the reasoning phase, armed per request with
/// the periods of `SUPERROC_REASONING_LOOP_GUARD` or the server's own, together
/// with the reasoning end sequence of `BuildReasoningBudget`. Unlike
/// `ReasoningBudget` it never diverts the fast argmax path:
/// `SamplingConfig::can_use_unmodified_argmax()` ignores it, and the sampler
/// reports `ForcedToken()` only after the guard fires. Only tokens generated
/// in this request are scanned, never prompt history.
///
/// `SUPERROC_REASONING_ANSWER_WATCH` arms the same guard with a second reason
/// to end a thought: the same answer was stated often enough. Either reason
/// may stand alone.
struct ReasoningLoopGuard {
  /// All zero where only answers are watched.
  std::uint32_t min_period{0};
  std::uint32_t max_period{0};
  std::uint32_t repeats{0};
  /// See ReasoningLoopGuardPeriods.
  std::uint32_t least_tokens{0};
  /// Indexed by token: its text has no letter and no digit. A block of such
  /// tokens alone is a drawn line, not a loop. Null counts every block.
  std::shared_ptr<const std::vector<bool>> marks;
  /// Zero times where only repetition is.
  ReasoningAnswerRule answer;
  /// The text of the tokens, for `answer`.
  std::shared_ptr<const TokenTexts> texts;
  std::vector<TokenId> forced;
  std::vector<TokenId> forced_spaced;
  std::vector<TokenId> ends;
  /// Indexed by token: its text ends inside a UTF-8 character.
  std::shared_ptr<const std::vector<bool>> partial_utf8;
  /// Indexed by token: its text ends in white space.
  std::shared_ptr<const std::vector<bool>> ends_blank;
  ReasoningOpening opening;
};

/// Periods of `SUPERROC_REASONING_LOOP_GUARD=<min_period>:<max_period>:
/// <repeats>`, for example `16:512:3`. `SamplingConfig::Validate` requires
/// `1 <= min_period <= max_period`, `repeats >= 2` and
/// `max_period * repeats <= 65536` (the detection window bound).
struct ReasoningLoopGuardPeriods {
  std::uint32_t min_period{0};
  std::uint32_t max_period{0};
  std::uint32_t repeats{0};
  /// The copies of a block hold at least this many tokens together, so a short
  /// block has to repeat more often.
  std::uint32_t least_tokens{0};
};

/// Only accepted reasoning tokens count. Zero means no signal. No text,
/// candidate choice or token IDs leave the sampler.
struct DeciderReport {
  ReasoningDecider mode{ReasoningDecider::kOff};
  std::size_t choice_at{0};
  std::size_t repeated_at{0};
  std::size_t stalled_at{0};
  std::uint32_t period{0};
  bool choice_closed{false};
  /// Observe only, through the first signal or the end of reasoning.
  std::uint8_t choice_peak{0};  // Four or more is reported as four.
  bool choice_changed{false};
};

/// Parses the variable's value. Throws `std::invalid_argument` on any
/// malformed value. Callers treat unset or empty as off before calling.
[[nodiscard]] ReasoningLoopGuardPeriods ParseReasoningLoopGuardPeriods(
    std::string_view text);

/// Opt-in per-word ban for the reasoning phase, armed per request by
/// `SUPERROC_REASONING_BAN=<word>,<word>,...` together with the reasoning end
/// sequence of `BuildReasoningBudget`. `banned` is indexed by vocabulary
/// token: true when the token's decoded text, with leading whitespace
/// (`space`, `tab`, `newline`) removed and trailing `,.!?:;` removed, equals
/// one of the words exactly (case-sensitive). An empty `banned` set is inert.
/// Like the loop guard this never diverts the fast argmax path by itself:
/// `SamplingConfig::can_use_unmodified_argmax()` ignores it, and every
/// selection path keeps its raw argmax unless that token is banned.
struct ReasoningWordBan {
  std::vector<bool> banned;
  std::vector<TokenId> ends;
  ReasoningOpening opening;
};

/// What a request adds to the logits of single tokens before anything else
/// reads them.
struct LogitBias {
  /// Ascending tokens without repeats, finite values, none of them 0.
  std::vector<std::pair<TokenId, float>> entries;

  /// 0 for a token without an entry.
  [[nodiscard]] float Of(TokenId token) const noexcept;
  /// The largest value of any token, those without an entry included.
  [[nodiscard]] float Highest() const noexcept;
};

/// Model-independent controls for selecting a token from a logit row.
///
/// Filters run in this order: logit bias, penalties, temperature, top-k,
/// top-p, min-p.
/// The defaults preserve SuperROC's existing greedy decoding behavior.
struct SamplingConfig {
  float temperature{0.0F};
  /// Observability side-channel for the OpenAI logprobs fields. `logprobs`
  /// arms per-emitted-token reporting (off by default: no extra softmax or
  /// copy on the hot path); `logprobs_top_n` is the number of top tokens
  /// reported per position (0 keeps only the emitted token's logprob). Both
  /// never change which token is drawn: sampling paths ignore them, and the
  /// HTTP layer validates the endpoint-specific bound (N <= 20).
  bool logprobs{false};
  std::uint32_t logprobs_top_n{0};
  std::int32_t top_k{0};
  float top_p{1.0F};
  float min_p{0.0F};
  std::size_t min_keep{0};
  std::int64_t seed{-1};
  float repeat_penalty{1.0F};
  std::size_t repeat_last_n{64};
  float frequency_penalty{0.0F};
  float presence_penalty{0.0F};
  /// Null without one. Never empty.
  std::shared_ptr<const LogitBias> logit_bias;
  std::shared_ptr<const TokenConstraint> constraint;
  /// Set only for requests whose reply can hold a thought.
  std::shared_ptr<const ReasoningBudget> reasoning_budget;
  /// Set only for requests whose reply can hold a thought when the
  /// operator armed `SUPERROC_REASONING_LOOP_GUARD`. Unlike `reasoning_budget`
  /// this never diverts the fast argmax path: `can_use_unmodified_argmax()`
  /// ignores it, and every sampling path keeps its raw selection until the
  /// sampler reports `ForcedToken()` after the guard fires.
  std::shared_ptr<const ReasoningLoopGuard> reasoning_loop_guard;
  /// The tags of the open thought where the thought may quote its own end (see
  /// `ThoughtQuotes`). A quoted end ends nothing: not the budget, not the
  /// guards and not the thought of the grammar.
  std::shared_ptr<const ThoughtTags> thought_tags;
  /// Set only for requests whose reply can hold a thought when the
  /// operator armed `SUPERROC_REASONING_BAN`. Like the loop guard this never
  /// diverts the fast argmax path by itself: `can_use_unmodified_argmax()`
  /// ignores it, and only a step whose raw argmax is banned falls back to a
  /// masked host selection. Answer tokens are never banned.
  std::shared_ptr<const ReasoningWordBan> reasoning_word_ban;
  /// A text to read: the reply repeats these tokens, whatever the model would
  /// write, and only then goes on by itself. The log probabilities of the
  /// repeated tokens are those the model gives them, before penalties,
  /// temperature and every other setting. Never empty.
  std::shared_ptr<const std::vector<TokenId>> given;

  void Validate() const;

  /// A grammar, a logit bias or a text to read: only the host changes a row
  /// that way. Device samplers and shared passes leave such a request alone, or
  /// ask `SamplerState::CanSelectArgmax` about each of their tokens.
  [[nodiscard]] bool shapes_rows() const noexcept {
    return constraint != nullptr || logit_bias != nullptr || given != nullptr;
  }
  [[nodiscard]] bool penalties_enabled() const noexcept;
  [[nodiscard]] bool uses_random_sampling() const noexcept;
  [[nodiscard]] bool can_use_unmodified_argmax() const noexcept;
};

/// Unique token counts: repetition window and full generated response.
struct TokenPenalty {
  TokenId token{0};
  std::uint32_t generated_count{0};
  std::uint32_t repeated{0};
};

struct Probability {
  TokenId token{0};
  double value{0.0};
};

/// Per-emitted-token logprobs, captured from the target model's distribution.
/// `logprob` is the natural log of the token's probability (negative
/// infinity when the distribution assigns it zero mass). `top` holds the
/// highest-probability entries first, at most the requested N. `text` is
/// filled by the serving layer; the sampler leaves it empty.
struct CapturedTokenLogprobs {
  struct Entry {
    TokenId token{0};
    double logprob{0.0};
    std::string text;
  };
  TokenId token{0};
  double logprob{0.0};
  std::string text;
  std::vector<Entry> top;
};

/// A normalized, post-filter sampling distribution.
class SamplingDistribution {
public:
  SamplingDistribution() = default;
  explicit SamplingDistribution(std::vector<Probability> entries);

  [[nodiscard]] std::span<const Probability> entries() const noexcept;
  [[nodiscard]] TokenId best_token() const;
  [[nodiscard]] double probability(TokenId token) const noexcept;
  [[nodiscard]] TokenId Sample(std::uint64_t* rng_state) const;
  [[nodiscard]] TokenId SampleResidual(
      std::span<const TokenId> candidate_ids,
      std::span<const float> candidate_probabilities,
      std::uint64_t* rng_state) const;
  /// Draws add the odds up by token id from now on instead of best first. The
  /// odds stay the same; one random number then gives another token.
  void OrderByToken();

private:
  friend class SamplerState;
  // Entries generated internally have unique IDs; retain their stable order.
  SamplingDistribution(std::vector<Probability> entries, double total);
  std::vector<Probability> entries_;
};

/// The first `top_n` normalized entries of a distribution, highest
/// probability first (ties break toward the lower token ID).
[[nodiscard]] inline std::vector<CapturedTokenLogprobs::Entry>
TopLogprobEntries(const SamplingDistribution& distribution, std::size_t top_n) {
  std::vector<CapturedTokenLogprobs::Entry> ranked;
  const auto entries = distribution.entries();
  ranked.reserve(entries.size());
  for (const auto& entry : entries) {
    if (!(entry.value > 0.0) || !std::isfinite(entry.value))
      continue;
    ranked.push_back({entry.token, std::log(entry.value), {}});
  }
  if (ranked.size() > top_n) {
    std::ranges::partial_sort(
        ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(top_n),
        ranked.end(), [](const auto& left, const auto& right) {
          if (left.logprob == right.logprob)
            return left.token < right.token;
          return left.logprob > right.logprob;
        });
    ranked.resize(top_n);
  } else {
    std::ranges::sort(ranked, [](const auto& left, const auto& right) {
      if (left.logprob == right.logprob)
        return left.token < right.token;
      return left.logprob > right.logprob;
    });
  }
  return ranked;
}

/// Builds the exact distribution from prompt and request-generated tokens.
[[nodiscard]] SamplingDistribution BuildDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenId> prompt_tokens = {},
    std::span<const TokenId> generated_tokens = {});

/// A speculative residual draw retained for the next Sample call, with the
/// target model's logprobs report for the token when the deferring step
/// captured one.
struct PendingSample {
  TokenId token{0};
  std::optional<CapturedTokenLogprobs> logprobs;
};

/// The upper part of one logit row. `ids` ascend without repeats and
/// `logits` are their exact values. Every other token of the vocabulary has a
/// finite logit strictly below `floor`.
struct PartialLogits {
  std::span<const TokenId> ids;
  std::span<const float> logits;
  float floor{0.0F};
  std::size_t vocab{0};
};

/// Storage for one PartialLogits row. An incomplete row holds nothing.
struct PartialLogitRow {
  bool complete{false};
  float floor{0.0F};
  std::size_t vocab{0};
  std::vector<TokenId> ids;
  std::vector<float> logits;
  [[nodiscard]] PartialLogits View() const noexcept {
    return {ids, logits, floor, vocab};
  }
};

/// Request-owned controls, repetition window, full generated counts and RNG.
///
/// Call Accept only for committed tokens. The type is copyable so speculative
/// decode can work on a tentative state and discard it on rollback.
class SamplerState {
public:
  explicit SamplerState(SamplingConfig config = {},
                        std::span<const TokenId> initial_history = {});
  ~SamplerState() = default;
  SamplerState(const SamplerState& other);
  SamplerState& operator=(const SamplerState& other);
  SamplerState(SamplerState&&) noexcept = default;
  SamplerState& operator=(SamplerState&&) noexcept = default;

  [[nodiscard]] const SamplingConfig& config() const noexcept;
  /// Draft q may remain unconstrained; target p always uses this request's
  /// grammar and logit bias.
  [[nodiscard]] SamplerState WithoutConstraint() const;
  /// A finite argmax can bypass downloading logits if it satisfies the grammar.
  /// Set penalties_applied only for a winner computed with this state's exact
  /// penalty arithmetic and history; raw model argmaxes leave it false.
  [[nodiscard]] bool CanSelectArgmax(TokenId token,
                                     bool penalties_applied = false) const;
  /// Whether a reasoning word ban is armed and this token is banned: while
  /// reasoning, a banned raw argmax must fall back to a masked host selection
  /// instead of being emitted. False when no ban is armed (unset, empty match
  /// set, or reasoning already ended) and for every answer token. One
  /// bitset lookup on the token when armed, one branch when not.
  [[nodiscard]] bool IsBanned(TokenId token) const noexcept;
  /// True while a reasoning budget may still force a token. Before that ends
  /// every token has to pass through this sampler; afterwards the request is
  /// as free as one without a budget, except for `IsBanned`.
  [[nodiscard]] bool ReasoningBudgetActive() const noexcept {
    return reasoning_phase_ != ReasoningPhase::kOff;
  }
  /// True while the reply still repeats `SamplingConfig::given`.
  [[nodiscard]] bool Reads() const noexcept {
    return config_.given && given_next_ < config_.given->size();
  }
  /// Whether `GrammarDraft` can name tokens that come next.
  [[nodiscard]] bool KnowsAhead() const noexcept {
    return config_.constraint || Reads();
  }
  /// True while the tokens accepted next can change what may follow them: a
  /// budget is running, a loop guard or a word ban is armed. A step that
  /// commits several tokens then has to advance a copy of this state token by
  /// token and ask it for `ForcedToken()` and `IsBanned()` before each one.
  [[nodiscard]] bool FollowsReasoning() const noexcept {
    return Reads() || ReasoningBudgetActive() || loop_guard_armed_ ||
           loop_guard_pending_ || loop_guard_forcing_ || ban_armed_;
  }
  /// A loop or answer guard can start a forced end inside a greedy block of at
  /// most 32 tokens, including just after a partial UTF-8 character. A guard
  /// that sees no repetition near its end cannot. Observation never forces.
  [[nodiscard]] bool LoopGuardCanForce() const noexcept;
  /// `SamplingConfig::can_use_unmodified_argmax()` for the next token: a
  /// budget keeps a request off the raw path only while it is active.
  [[nodiscard]] bool CanUseUnmodifiedArgmax() const noexcept;
  /// Whether the reasoning word ban currently diverts banned raw argmaxes.
  /// True only while reasoning with a non-empty ban armed; installing a
  /// sampler bridge (DeepSeek) on this, rather than on the config, keeps
  /// answer tokens on the raw path.
  [[nodiscard]] bool ReasoningBanActive() const noexcept {
    return ban_armed_ || RefusedHeader().first != nullptr ||
           banned_opener_.has_value();
  }
  /// A lazy tool grammar can admit the entire vocabulary before a call.
  /// Retain ordinary CPU/GPU sampling while its mask makes no restriction.
  /// Also true while ForcedToken() is set, and with a logit bias, so GPU
  /// samplers defer to the host.
  [[nodiscard]] bool NeedsConstraintMask() const;
  /// Whether the upper part of a row is likely to hold what the grammar allows
  /// here. True without a grammar.
  [[nodiscard]] bool GrammarLeavesMostTokens() const;
  [[nodiscard]] std::span<const TokenId> history() const noexcept;
  /// The token every sampling path returns next, if any: the next one of a
  /// given text, or an exhausted reasoning budget forces its end sequence.
  [[nodiscard]] std::optional<TokenId> ForcedToken() const noexcept;
  /// Latched when the loop guard started emitting its forced end sequence.
  /// Stays false when the variable is unset, when no loop is found, and when
  /// reasoning ends or the token budget fires first.
  [[nodiscard]] bool LoopGuardFired() const noexcept {
    return loop_guard_fired_ && !answer_met_;
  }
  /// The same for the guard's other reason: the thought stated one answer as
  /// often as `ReasoningLoopGuard::answer` asks for.
  [[nodiscard]] bool AnswerWatchFired() const noexcept {
    return loop_guard_fired_ && answer_met_ && !decider_.choice_closed;
  }
  [[nodiscard]] DeciderReport decider() const noexcept {
    auto report = decider_;
    if (report.mode == ReasoningDecider::kObserve) {
      report.choice_peak =
          std::max(report.choice_peak, answer_scanner_.choice_peak());
      report.choice_changed |= answer_scanner_.choice_changed();
    }
    return report;
  }
  /// Latched when a spent token budget started emitting its forced end. Not
  /// set by a budget of nothing, which is thinking turned off.
  [[nodiscard]] bool ReasoningBudgetFired() const noexcept {
    return budget_fired_;
  }
  /// The repetition period that fired, valid only when `LoopGuardFired()`.
  [[nodiscard]] std::uint32_t LoopGuardPeriod() const noexcept {
    return loop_guard_period_;
  }
  /// The configured repeat count, valid only when `LoopGuardFired()`.
  [[nodiscard]] std::uint32_t LoopGuardRepeats() const noexcept {
    return loop_guard_repeats_;
  }
  /// Generated reasoning tokens accepted when the loop was found or the answer
  /// watch met, valid only when `LoopGuardFired()` or `AnswerWatchFired()`.
  [[nodiscard]] std::size_t LoopGuardReasoningTokens() const noexcept {
    return loop_guard_reasoning_tokens_;
  }
  [[nodiscard]] std::span<const TokenPenalty> penalties() const noexcept {
    return penalty_counts_;
  }
  [[nodiscard]] std::uint64_t rng_state() const noexcept;
  [[nodiscard]] std::uint64_t* mutable_rng_state() noexcept;
  void SetRngState(std::uint64_t state) noexcept;
  /// Publish RNG and any deferred draw without accepting tentative history.
  void CopyDrawStateFrom(const SamplerState& other) noexcept;
  struct DrawState {
    std::uint64_t rng;
    std::optional<PendingSample> pending;
  };
  [[nodiscard]] DrawState SaveDrawState() const noexcept {
    return {rng_state_, pending_sample_};
  }
  void RestoreDrawState(DrawState state) noexcept {
    rng_state_ = state.rng;
    pending_sample_ = state.pending;
  }

  /// Starts a request: tokens initialize repetition only; generated counts
  /// reset.
  void ResetHistory(std::span<const TokenId> tokens);
  void Accept(TokenId token);
  void Accept(std::span<const TokenId> tokens);
  /// Tokens this request's schema or tool grammar expects after `drafted`,
  /// for a draft that has its own tokens first (or none). Empty without a
  /// constraint, where the grammar leaves a choice, and with
  /// SUPERROC_GRAMMAR_DRAFT=0. The target still decides about each token.
  [[nodiscard]] GrammarProposal GrammarDraft(std::span<const TokenId> drafted,
                                             std::size_t max_tokens) const;

  [[nodiscard]] SamplingDistribution Distribution(
      std::span<const float> logits) const;
  /// Compact logits use token_ids for penalties; returned IDs index logits.
  [[nodiscard]] SamplingDistribution Distribution(
      std::span<const float> logits, std::span<const TokenId> token_ids) const;
  /// How far below the best raw logit the floor of a PartialLogits row should
  /// lie so that the overloads below almost always answer, or nothing when
  /// these settings read the whole row (logprobs, a grammar that refuses most
  /// tokens here, a nucleus over the whole vocabulary, penalties that can raise
  /// a logit).
  [[nodiscard]] std::optional<float> PartialLogitSlack() const;
  /// How many of the largest raw logits nearly always decide a draw by
  /// themselves, so that the floor of a PartialLogits row may rise to the last
  /// of them: top-k, and some more where a grammar or a ban takes tokens out
  /// of the row. 0 without top-k, and under penalties, which can lower any
  /// number of these. The overloads below stay exact with every floor.
  [[nodiscard]] std::size_t PartialLogitTop() const;
  /// The distribution of the complete row, bit for bit, or nothing when a
  /// token below the floor could change it.
  [[nodiscard]] std::optional<SamplingDistribution> Distribution(
      const PartialLogits& row) const;
  /// The target model's logprobs for an emitted token: its log-probability
  /// plus the top `top_n` entries of the distribution the sampler draws
  /// from (sampling.cpp `SamplerState::Distribution`). Greedy decoding has
  /// no distribution, so it reports a temperature-1 full-vocabulary ranking
  /// over the same penalty-adjusted logits, whose top entry is the greedy
  /// winner. Call only when `logprobs_enabled()`: zero `top_n` keeps an empty
  /// `top` but still fills the token's logprob. Call before Accept: penalties
  /// change the distribution.
  [[nodiscard]] CapturedTokenLogprobs CaptureLogprobs(
      std::span<const float> logits, TokenId token, std::size_t top_n) const;
  /// Per-emitted-token logprobs reporting is armed (off by default).
  [[nodiscard]] bool logprobs_enabled() const noexcept {
    return config_.logprobs;
  }
  /// This request's logprobs depth (top entries per token).
  [[nodiscard]] std::uint32_t logprobs_top_n() const noexcept {
    return config_.logprobs_top_n;
  }
  /// Retain a speculative residual draw for the next Sample call. Copies
  /// preserve this draw along with the RNG; resetting history discards it.
  /// The logprobs overload carries the target model's report for the
  /// deferred token, which the next step emits without recomputing.
  void DeferSample(TokenId token);
  void DeferSample(TokenId token, CapturedTokenLogprobs logprobs);
  /// The retained draw, if any. Read before Sample: consuming Sample resets
  /// it. The payload rides along so an emission can report the distribution
  /// that actually drew a deferred token.
  [[nodiscard]] std::optional<PendingSample> pending_sample() const noexcept {
    return pending_sample_;
  }
  [[nodiscard]] TokenId Sample(std::span<const float> logits);
  /// The token `Sample` draws from the complete row, with the same effect on
  /// this state, or nothing (and no effect) when the row does not decide it.
  [[nodiscard]] std::optional<TokenId> Sample(const PartialLogits& row);
  [[nodiscard]] TokenId SampleResidual(
      std::span<const float> target_logits,
      std::span<const TokenId> candidate_ids,
      std::span<const float> candidate_probabilities);
  [[nodiscard]] double Uniform();

private:
  [[nodiscard]] std::vector<float> ConstrainedLogits(
      std::span<const float> logits, std::span<const TokenId> ids = {}) const;
  /// The row with the request's logit bias added. `ids` names the tokens of
  /// a compact row.
  [[nodiscard]] std::vector<float> Biased(
      std::span<const float> logits, std::span<const TokenId> ids = {}) const;
  /// This state for a row that has its bias already.
  [[nodiscard]] SamplerState WithoutBias() const;
  void TrimHistory();
  void RebuildPenaltyCounts();
  [[nodiscard]] std::optional<TokenId> PresetToken(std::size_t vocab);
  /// Every penalty leaves a logit where it is or lowers it.
  [[nodiscard]] bool PenaltiesOnlyLower() const noexcept {
    return config_.repeat_penalty >= 1.0F &&
           config_.frequency_penalty >= 0.0F &&
           config_.presence_penalty >= 0.0F;
  }
  [[nodiscard]] double AdjustedLogit(TokenId token, float logit) const noexcept;
  [[nodiscard]] TokenId SampleGreedy(std::span<const float> logits) const;
  [[nodiscard]] TokenId SampleConstrainedGreedy(
      std::span<const float> logits) const;
  /// Whether the constraint admits this one token next, without its mask.
  [[nodiscard]] bool ConstraintAdmits(TokenId token) const;
  /// The greedy choice of a constrained reply, when it is the best token of the
  /// whole row; that takes no mask.
  [[nodiscard]] std::optional<TokenId> LegalArgmax(
      std::span<const float> logits) const;
  [[nodiscard]] SamplingDistribution LinearDistribution(
      std::span<const float> logits) const;
  [[nodiscard]] std::vector<Probability> PrepareSelected(
      std::span<const float> logits) const;
  void StartReasoning();
  /// One accepted token, after the grammar took it: `place` is where the
  /// reply stands then.
  using Thought = JsonConstraint::Thought;
  void AdvanceReasoning(TokenId token, Thought place = Thought::kUnknown);
  void AdvanceLoopGuard(TokenId token, Thought place);
  /// The guard has its reason to end the thought.
  void FireLoopGuard(TokenId token, Thought place) noexcept;
  [[nodiscard]] bool LoopGuardCharComplete(TokenId token) const noexcept;
  void AdvanceBan(TokenId token, Thought place);
  enum class Opening : std::uint8_t { kWaiting, kOpened, kNever };
  /// The text of a message, where no header can stand.
  static constexpr std::size_t kInMessage =
      std::numeric_limits<std::size_t>::max();
  /// One token of a reply that has not opened its thought. `matched` counts
  /// what is written of the opener: its tokens, or the bytes of its header. Or
  /// it is kInMessage.
  [[nodiscard]] static Opening AdvanceOpening(const ReasoningOpening& opening,
                                              TokenId token,
                                              std::size_t* matched) noexcept;
  /// No further thought may open in this reply, and none that never opened can
  /// close.
  void BanTags(const ReasoningOpening& opening, std::span<const TokenId> ends);
  /// `forced` closed the thought for the model.
  void CloseThoughts(const ReasoningOpening& opening,
                     std::span<const TokenId> forced,
                     std::span<const TokenId> ends);
  /// What closes the thought that `control` cut.
  template<typename Control>
  [[nodiscard]] std::span<const TokenId> ForcedEnd(
      const Control& control) const noexcept {
    return cut_spaced_ && !control.forced_spaced.empty() ? control.forced_spaced
                                                         : control.forced;
  }
  /// The header of a further thought, and how much of it is written, once the
  /// budget is spent or the loop guard ended a thought. Null before that, and
  /// in the text of a message.
  [[nodiscard]] std::pair<const ReasoningOpening::Header*, std::size_t>
  RefusedHeader() const noexcept {
    if (reasoning_phase_ == ReasoningPhase::kWaitingOpen &&
        reasoning_remaining_ == 0 && reasoning_opener_ != kInMessage)
      return {config_.reasoning_budget->opening.header.get(),
              reasoning_opener_};
    if (loop_guard_waiting_ && loop_guard_fired_ &&
        loop_guard_opener_ != kInMessage)
      return {config_.reasoning_loop_guard->opening.header.get(),
              loop_guard_opener_};
    return {};
  }

  SamplingConfig config_;
  JsonConstraint::State constraint_state_;
  /// The JSON whitespace of this reply so far; only GrammarDraft reads it.
  JsonLayout constraint_layout_;
  mutable std::shared_ptr<const std::vector<std::uint8_t>> constraint_mask_;
  mutable bool constraint_restricts_{false};
  std::vector<TokenId> history_;
  std::vector<TokenPenalty> penalty_counts_;
  std::uint64_t rng_state_{0};
  std::optional<PendingSample> pending_sample_;
  enum class ReasoningPhase : std::uint8_t {
    kOff,
    /// The model has not opened its (next) reasoning block.
    kWaitingOpen,
    kCounting,
    kWaiting,
    kForcing,
  };
  ReasoningPhase reasoning_phase_{ReasoningPhase::kOff};
  std::size_t reasoning_remaining_{0};
  std::size_t reasoning_forced_{0};
  /// How many tokens of `SamplingConfig::given` the reply holds.
  std::size_t given_next_{0};
  std::size_t reasoning_opener_{0};
  /// The cut thought ends in white space: `forced_spaced` closes it.
  bool cut_spaced_{false};
  /// The reply had the thoughts it may have: these tokens would open another
  /// or close one that is not there. They are control tokens: an answer about
  /// the tags still spells them in letters.
  std::optional<TokenId> banned_opener_;
  std::optional<TokenId> banned_end_;
  /// Exact-repetition loop guard: while armed, every accepted reasoning token
  /// extends a bounded window of the most recent generated reasoning tokens.
  /// Detection scans periods smallest-first with early exit, capped at
  /// `max_period * repeats` integer compares per token. The window reserves
  /// that suffix plus up to 256 slots for amortized compaction.
  /// A fired guard emits the same forced end sequence
  /// the token budget would, then disarms: answer tokens are never scanned.
  std::vector<TokenId> loop_guard_window_;
  bool loop_guard_armed_{false};
  /// Armed, but the model has not opened its (next) thought.
  bool loop_guard_waiting_{false};
  std::size_t loop_guard_opener_{0};
  /// A loop was found but the last token ends inside a UTF-8 character, so
  /// forcing waits for the completing token, exactly as the budget does.
  bool loop_guard_pending_{false};
  bool loop_guard_forcing_{false};
  std::size_t loop_guard_forced_{0};
  std::size_t loop_guard_seen_{0};
  bool loop_guard_fired_{false};
  std::uint32_t loop_guard_period_{0};
  std::uint32_t loop_guard_repeats_{0};
  std::size_t loop_guard_reasoning_tokens_{0};
  /// The answers of the running thought, and whether they were the reason.
  AnswerScanner answer_scanner_;
  DeciderReport decider_;
  ThoughtQuotes quotes_;
  // The token that is being accepted completes a quoted end of the thought.
  bool quoted_end_{false};
  bool answer_met_{false};
  bool budget_fired_{false};
  /// Reasoning word ban: armed at request start when the config carries a
  /// non-empty ban, disarmed when reasoning ends (an `ends` token, a spent
  /// budget or a fired guard completing). While armed, banned raw argmaxes
  /// divert to masked host selections; every other step keeps its raw path.
  bool ban_armed_{false};
  /// Armed, but the model has not opened its (next) thought.
  bool ban_waiting_{false};
  std::size_t ban_opener_{0};
};

[[nodiscard]] std::uint64_t NextRandom(std::uint64_t* state);
[[nodiscard]] double Uniform(std::uint64_t* state);

// Compatibility helpers for callers that have not yet adopted SamplerState.
[[nodiscard]] TokenId SampleLogits(std::span<const float> logits,
                                   float temperature, std::uint64_t* rng_state);
[[nodiscard]] double TokenProbability(std::span<const float> logits,
                                      float temperature, TokenId token);
[[nodiscard]] TokenId SampleResidual(
    std::span<const float> target_logits, float temperature,
    std::span<const TokenId> candidate_ids,
    std::span<const float> candidate_probabilities, std::uint64_t* rng_state);

}  // namespace superroc::sampling

#endif  // SUPERROC_CORE_SAMPLING_HPP_
