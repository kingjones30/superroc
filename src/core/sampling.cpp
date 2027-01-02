#include "src/core/sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/core/env.hpp"

namespace superroc::sampling {
namespace {

struct Candidate {
  TokenId token;
  double logit;
};

[[nodiscard]] bool IsBetterCandidate(const Candidate& left,
                                     const Candidate& right) noexcept {
  if (left.logit == right.logit) {
    return left.token < right.token;
  }
  return left.logit > right.logit;
}

[[nodiscard]] bool IsBetterProbability(const Probability& left,
                                       const Probability& right) noexcept {
  if (left.value == right.value) {
    return left.token < right.token;
  }
  return left.value > right.value;
}

[[nodiscard]] std::size_t MinimumKept(const SamplingConfig& config,
                                      std::size_t size) {
  return std::min(size, std::max<std::size_t>(config.min_keep, 1));
}

void SortCandidates(std::vector<Candidate>* candidates) {
  std::ranges::sort(*candidates, IsBetterCandidate);
}

[[nodiscard]] std::vector<double> SoftmaxWeights(
    std::span<const Candidate> candidates, double temperature) {
  if (candidates.empty()) {
    throw std::runtime_error("sampling filters removed every token");
  }
  const double maximum = candidates.front().logit;
  std::vector<double> weights;
  weights.reserve(candidates.size());
  double sum = 0.0;
  for (const auto& candidate : candidates) {
    const double weight = std::exp((candidate.logit - maximum) / temperature);
    weights.push_back(weight);
    sum += weight;
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    throw std::runtime_error("logit softmax normalization failed");
  }
  for (double& weight : weights) {
    weight /= sum;
  }
  return weights;
}

double Penalize(double logit, const SamplingConfig& config,
                const TokenPenalty& penalty) {
  if (penalty.repeated && config.repeat_penalty != 1.0F) {
    logit = logit <= 0 ? logit * config.repeat_penalty
                       : logit / config.repeat_penalty;
  }
  logit -=
      static_cast<double>(config.frequency_penalty) * penalty.generated_count;
  if (penalty.generated_count != 0)
    logit -= config.presence_penalty;
  return logit;
}

void ApplyPenalties(std::vector<Candidate>* candidates,
                    const SamplingConfig& config,
                    std::span<const TokenPenalty> penalties) {
  if (penalties.empty())
    return;
  for (auto& candidate : *candidates) {
    const auto found = std::ranges::lower_bound(penalties, candidate.token, {},
                                                &TokenPenalty::token);
    if (found != penalties.end() && found->token == candidate.token)
      candidate.logit = Penalize(candidate.logit, config, *found);
  }
}

void ApplyTopK(std::vector<Candidate>* candidates,
               const SamplingConfig& config) {
  if (config.top_k <= 0) {
    SortCandidates(candidates);
    return;
  }
  const auto configured = static_cast<std::size_t>(config.top_k);
  const std::size_t keep =
      std::min(candidates->size(),
               std::max(configured, MinimumKept(config, candidates->size())));
  if (keep < candidates->size()) {
    std::partial_sort(candidates->begin(),
                      candidates->begin() + static_cast<std::ptrdiff_t>(keep),
                      candidates->end(), IsBetterCandidate);
  } else {
    SortCandidates(candidates);
  }
  candidates->resize(keep);
}

void ApplyTopP(std::vector<Candidate>* candidates,
               const SamplingConfig& config) {
  if (config.top_p >= 1.0F || candidates->size() <= 1) {
    return;
  }
  const auto probabilities =
      SoftmaxWeights(*candidates, static_cast<double>(config.temperature));
  const std::size_t minimum = MinimumKept(config, candidates->size());
  double cumulative = 0.0;
  std::size_t keep = 0;
  while (keep < candidates->size()) {
    cumulative += probabilities[keep];
    ++keep;
    if (keep >= minimum && cumulative >= static_cast<double>(config.top_p)) {
      break;
    }
  }
  candidates->resize(keep);
}

void ApplyMinP(std::vector<Candidate>* candidates,
               const SamplingConfig& config) {
  if (config.min_p <= 0.0F || candidates->size() <= 1) {
    return;
  }
  const double threshold = static_cast<double>(config.temperature) *
                           std::log(static_cast<double>(config.min_p));
  const double maximum = candidates->front().logit;
  std::size_t keep = 0;
  while (keep < candidates->size() &&
         candidates->at(keep).logit - maximum >= threshold) {
    ++keep;
  }
  keep = std::max(keep, MinimumKept(config, candidates->size()));
  candidates->resize(std::min(keep, candidates->size()));
}

[[nodiscard]] std::uint64_t InitialRngState(std::int64_t seed) {
  if (seed >= 0) {
    return static_cast<std::uint64_t>(seed);
  }
  std::random_device random_device;
  return (static_cast<std::uint64_t>(random_device()) << 32U) ^
         static_cast<std::uint64_t>(random_device());
}

constexpr std::size_t kSkipBlock = 64;

/// Largest value in a block, ignoring NaN; +inf is returned as is.
[[nodiscard]] float BlockMaximum(std::span<const float> block) noexcept {
  if (block.size() == kSkipBlock) {
    // A fixed trip count with independent lanes lets the compiler vectorize.
    std::array<float, 8> lanes;
    lanes.fill(-std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < kSkipBlock; i += lanes.size())
      for (std::size_t lane = 0; lane < lanes.size(); ++lane)
        lanes[lane] =
            block[i + lane] > lanes[lane] ? block[i + lane] : lanes[lane];
    float maximum = lanes[0];
    for (const float lane : lanes)
      maximum = lane > maximum ? lane : maximum;
    return maximum;
  }
  float maximum = -std::numeric_limits<float>::infinity();
  for (const float value : block)
    maximum = value > maximum ? value : maximum;
  return maximum;
}

}  // namespace

ReasoningLoopGuardPeriods ParseReasoningLoopGuardPeriods(
    std::string_view text) {
  const auto fail = [&](std::string_view why) {
    throw std::invalid_argument(
        "SUPERROC_REASONING_LOOP_GUARD=\"" + std::string(text) +
        "\" is malformed (" + std::string(why) +
        "): want <min_period>:<max_period>:<repeats> with 1 <= min_period <= "
        "max_period, repeats >= 2 and max_period * repeats <= 65536, for "
        "example \"16:512:3\"");
  };
  // Strict unsigned decimal runs separated by exactly two colons; nothing else.
  std::uint64_t parts[3] = {0, 0, 0};
  std::size_t fields = 0;
  std::uint64_t value = 0;
  bool digits = false;
  const auto flush = [&] {
    if (!digits || fields >= 3)
      fail("expected three colon-separated integers");
    parts[fields++] = value;
    value = 0;
    digits = false;
  };
  for (const char c : text) {
    if (c == ':') {
      flush();
      continue;
    }
    if (c < '0' || c > '9')
      fail("expected three colon-separated integers");
    value = value * 10 + static_cast<std::uint64_t>(c - '0');
    // Any field above 65536 already breaks max_period * repeats <= 65536
    // (min_period >= 1 and repeats >= 2), and the cap keeps the product in
    // 32 bits.
    if (value > 65536)
      fail("a field exceeds 65536");
    digits = true;
  }
  flush();
  if (fields != 3)
    fail("expected three colon-separated integers");
  if (parts[0] < 1 || parts[0] > parts[1])
    fail("need 1 <= min_period <= max_period");
  if (parts[2] < 2)
    fail("need repeats >= 2");
  if (parts[1] * parts[2] > 65536)
    fail("need max_period * repeats <= 65536");
  return {.min_period = static_cast<std::uint32_t>(parts[0]),
          .max_period = static_cast<std::uint32_t>(parts[1]),
          .repeats = static_cast<std::uint32_t>(parts[2])};
}

void SamplingConfig::Validate() const {
  if (constraint && (!constraint->grammar || !constraint->vocabulary ||
                     constraint->vocabulary->size() == 0))
    throw std::invalid_argument("sampling constraint is incomplete");
  if (given && given->empty())
    throw std::invalid_argument("the text to read is empty");
  if (reasoning_budget && reasoning_budget->forced.empty())
    throw std::invalid_argument("reasoning budget has no forced end");
  if (reasoning_word_ban && reasoning_word_ban->ends.empty())
    throw std::invalid_argument("reasoning word ban has no reasoning ends");
  if (reasoning_loop_guard) {
    const auto& guard = *reasoning_loop_guard;
    // A zero or single repeat would fire on any suffix; an inverted range or
    // a zero period can never match. Reject all four up front.
    if (guard.forced.empty())
      throw std::invalid_argument("reasoning loop guard has no forced end");
    const bool answers = guard.answer.times != 0;
    if (answers && (guard.answer.times < 2 || !guard.texts))
      throw std::invalid_argument("reasoning answer watch is incomplete");
    if (answers && guard.answer.decider != ReasoningDecider::kOff &&
        (guard.answer.kinds != ReasoningAnswerRule::kLetters ||
         guard.answer.choices < 2 || guard.answer.choices > 10 ||
         guard.answer.decider == ReasoningDecider::kLoops))
      throw std::invalid_argument("reasoning decider needs lettered choices");
    const bool periods =
        guard.min_period != 0 || guard.max_period != 0 || guard.repeats != 0;
    if ((periods || !answers) &&
        (guard.min_period < 1 || guard.min_period > guard.max_period ||
         guard.repeats < 2 || guard.least_tokens > 65536 ||
         static_cast<std::size_t>(guard.max_period) * guard.repeats > 65536))
      throw std::invalid_argument("reasoning loop guard periods are invalid");
  }
  if (!std::isfinite(temperature) || temperature < 0.0F) {
    throw std::invalid_argument(
        "sampling temperature must be finite and nonnegative");
  }
  if (top_k < 0) {
    throw std::invalid_argument("sampling top-k must be nonnegative");
  }
  if (!std::isfinite(top_p) || top_p < 0.0F || top_p > 1.0F) {
    throw std::invalid_argument("sampling top-p must be in [0, 1]");
  }
  if (!std::isfinite(min_p) || min_p < 0.0F || min_p > 1.0F) {
    throw std::invalid_argument("sampling min-p must be in [0, 1]");
  }
  if (seed < -1) {
    throw std::invalid_argument("sampling seed must be -1 or nonnegative");
  }
  if (!std::isfinite(repeat_penalty) || repeat_penalty <= 0.0F) {
    throw std::invalid_argument(
        "sampling repeat penalty must be finite and positive");
  }
  if (!std::isfinite(frequency_penalty)) {
    throw std::invalid_argument("sampling frequency penalty must be finite");
  }
  if (!std::isfinite(presence_penalty)) {
    throw std::invalid_argument("sampling presence penalty must be finite");
  }
}

float LogitBias::Of(TokenId token) const noexcept {
  const auto found = std::ranges::lower_bound(
      entries, token, {}, &std::pair<TokenId, float>::first);
  return found != entries.end() && found->first == token ? found->second : 0.0F;
}

float LogitBias::Highest() const noexcept {
  float highest = 0.0F;
  for (const auto& [token, value] : entries)
    highest = std::max(highest, value);
  return highest;
}

bool SamplingConfig::penalties_enabled() const noexcept {
  return repeat_penalty != 1.0F || frequency_penalty != 0.0F ||
         presence_penalty != 0.0F;
}

bool SamplingConfig::uses_random_sampling() const noexcept {
  return temperature > 0.0F && (top_k != 1 || min_keep > 1);
}

bool SamplingConfig::can_use_unmodified_argmax() const noexcept {
  return !shapes_rows() && !reasoning_budget && temperature == 0.0F &&
         !penalties_enabled();
}

bool SamplerState::CanUseUnmodifiedArgmax() const noexcept {
  return !ReasoningBudgetActive() && !config_.shapes_rows() &&
         config_.temperature == 0.0F && !config_.penalties_enabled();
}

// How much of the header is written after `token`, `matched` bytes before it.
static std::size_t HeaderEnd(const ReasoningOpening::Header& header,
                             std::size_t matched, TokenId token) noexcept {
  const auto piece = header.pieces.find(token);
  if (piece == header.pieces.end())
    return 0;
  const std::string_view text = header.text;
  if (text.substr(matched).starts_with(piece->second))
    return matched + piece->second.size();
  return text.starts_with(piece->second) ? piece->second.size() : 0;
}

bool SamplerState::IsBanned(TokenId token) const noexcept {
  if (banned_opener_ == token || banned_end_ == token)
    return true;
  // A header of a further thought: its words are ordinary, only this one makes
  // it a thought.
  if (const auto [header, matched] = RefusedHeader();
      header != nullptr && HeaderEnd(*header, matched, token) >= header->named)
    return true;
  return ban_armed_ && !ban_waiting_ &&
         token < config_.reasoning_word_ban->banned.size() &&
         config_.reasoning_word_ban->banned[token];
}

namespace {
/// SUPERROC_JSON_ARGMAX=0: greedy replies under a response schema build the
/// full token mask for every token, as sampled ones do.
bool LegalArgmaxDecides() {
  static const bool on = [] {
    const char* env = core::GetEnv("SUPERROC_JSON_ARGMAX");
    return env == nullptr || env[0] != '0';
  }();
  return on;
}
}  // namespace

bool SamplerState::CanSelectArgmax(TokenId token,
                                   bool penalties_applied) const {
  if (const auto forced = ForcedToken())
    return !pending_sample_ && token == *forced;
  // A banned token is never a selectable argmax while reasoning: every call
  // site that trusts a raw device argmax diverts to a masked host selection.
  if (IsBanned(token))
    return false;
  if (pending_sample_ || config_.temperature != 0.0F ||
      (!penalties_applied && config_.penalties_enabled()))
    return false;
  // The best logit stays the best one when no other token gains more.
  if (config_.logit_bias &&
      config_.logit_bias->Of(token) < config_.logit_bias->Highest())
    return false;
  if (!config_.constraint)
    return true;
  // Padded vocabularies (Inkling 2) can argmax a token the constraint
  // vocabulary has no entry for. It is never legal output, so report it as
  // not selectable: every caller diverts to a masked host selection instead
  // of failing the request.
  if (token >= config_.constraint->vocabulary->size())
    return false;
  // The largest logit is also the largest one the grammar admits as soon as
  // the grammar admits it, and then no mask and no row download are needed.
  return (LegalArgmaxDecides() ||
          !config_.constraint->grammar->ClosedOutput(constraint_state_)) &&
         config_.constraint->vocabulary->Allows(*config_.constraint->grammar,
                                                constraint_state_, token);
}

SamplingDistribution::SamplingDistribution(std::vector<Probability> entries)
    : entries_(std::move(entries)) {
  if (entries_.empty()) {
    throw std::invalid_argument("sampling distribution cannot be empty");
  }
  std::unordered_set<TokenId> tokens;
  double sum = 0.0;
  for (const auto& entry : entries_) {
    if (!std::isfinite(entry.value) || entry.value < 0.0 ||
        !tokens.insert(entry.token).second) {
      throw std::invalid_argument("sampling distribution is malformed");
    }
    sum += entry.value;
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    throw std::invalid_argument("sampling distribution has no probability");
  }
  for (auto& entry : entries_) {
    entry.value /= sum;
  }
  std::erase_if(entries_, [](const auto& entry) { return entry.value == 0; });
  std::ranges::sort(entries_,
                    [](const Probability& left, const Probability& right) {
                      if (left.value == right.value) {
                        return left.token < right.token;
                      }
                      return left.value > right.value;
                    });
}

SamplingDistribution::SamplingDistribution(std::vector<Probability> entries,
                                           double total)
    : entries_(std::move(entries)) {
  if (!(total > 0) || !std::isfinite(total))
    throw std::runtime_error("logit softmax normalization failed");
  for (auto& entry : entries_)
    entry.value /= total;
  std::erase_if(entries_, [](const auto& entry) { return entry.value == 0; });
}

std::span<const Probability> SamplingDistribution::entries() const noexcept {
  return entries_;
}

TokenId SamplingDistribution::best_token() const {
  if (entries_.empty()) {
    throw std::logic_error("sampling distribution is empty");
  }
  return std::ranges::max_element(entries_,
                                  [](const auto& a, const auto& b) {
                                    return IsBetterProbability(b, a);
                                  })
      ->token;
}

double SamplingDistribution::probability(TokenId token) const noexcept {
  for (const auto& entry : entries_) {
    if (entry.token == token) {
      return entry.value;
    }
  }
  return 0.0;
}

TokenId SamplingDistribution::Sample(std::uint64_t* rng_state) const {
  if (entries_.empty()) {
    throw std::logic_error("sampling distribution is empty");
  }
  if (entries_.size() == 1) {
    return entries_.front().token;
  }
  double sample = superroc::sampling::Uniform(rng_state);
  for (const auto& entry : entries_) {
    sample -= entry.value;
    if (sample < 0.0) {
      return entry.token;
    }
  }
  return entries_.back().token;
}

void SamplingDistribution::OrderByToken() {
  std::ranges::sort(entries_, {}, &Probability::token);
}

TokenId SamplingDistribution::SampleResidual(
    std::span<const TokenId> candidate_ids,
    std::span<const float> candidate_probabilities,
    std::uint64_t* rng_state) const {
  if (candidate_ids.size() != candidate_probabilities.size()) {
    throw std::invalid_argument("sparse probability row is malformed");
  }
  std::unordered_map<TokenId, double> draft;
  for (std::size_t index = 0; index < candidate_ids.size(); ++index) {
    const float probability_value = candidate_probabilities[index];
    if (!std::isfinite(probability_value) || probability_value < 0.0F) {
      throw std::invalid_argument(
          "sparse probability row contains an invalid value");
    }
    draft[candidate_ids[index]] += static_cast<double>(probability_value);
  }

  std::vector<Probability> residual;
  residual.reserve(entries_.size());
  double sum = 0.0;
  for (const auto& entry : entries_) {
    const auto found = draft.find(entry.token);
    const double q = found == draft.end() ? 0.0 : found->second;
    const double value = std::max(entry.value - q, 0.0);
    if (value > 0.0) {
      residual.push_back({.token = entry.token, .value = value});
      sum += value;
    }
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    return Sample(rng_state);
  }
  return SamplingDistribution(std::move(residual), sum).Sample(rng_state);
}

static SamplingDistribution DistributionWithPenalties(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenPenalty> penalties) {
  config.Validate();
  if (logits.empty()) {
    throw std::invalid_argument("cannot sample an empty logit distribution");
  }
  if (logits.size() >
      static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
    throw std::invalid_argument("logit distribution exceeds token ID range");
  }

  std::vector<Candidate> candidates;
  candidates.reserve(logits.size());
  for (std::size_t index = 0; index < logits.size(); ++index) {
    if (std::isfinite(logits[index])) {
      candidates.push_back({
          .token = static_cast<TokenId>(index),
          .logit = static_cast<double>(logits[index]),
      });
    }
  }
  if (candidates.empty()) {
    throw std::runtime_error("logit distribution contains no finite values");
  }

  ApplyPenalties(&candidates, config, penalties);
  ApplyTopK(&candidates, config);
  if (config.temperature == 0.0F) {
    return SamplingDistribution(
        {{.token = candidates.front().token, .value = 1.0}});
  }
  ApplyTopP(&candidates, config);
  ApplyMinP(&candidates, config);
  const auto probabilities =
      SoftmaxWeights(candidates, static_cast<double>(config.temperature));
  std::vector<Probability> entries;
  entries.reserve(candidates.size());
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    entries.push_back(
        {.token = candidates[index].token, .value = probabilities[index]});
  }
  return SamplingDistribution(std::move(entries));
}

SamplingDistribution BuildDistribution(
    std::span<const float> logits, const SamplingConfig& config,
    std::span<const TokenId> prompt_tokens,
    std::span<const TokenId> generated_tokens) {
  if (config.shapes_rows() || config.reasoning_budget ||
      config.reasoning_word_ban) {
    SamplerState sampler(config, prompt_tokens);
    sampler.Accept(generated_tokens);
    return sampler.Distribution(logits);
  }
  std::unordered_map<TokenId, TokenPenalty> counts;
  if (config.frequency_penalty != 0 || config.presence_penalty != 0) {
    for (const auto token : generated_tokens) {
      auto& p = counts[token];
      p.token = token;
      ++p.generated_count;
    }
  }
  if (config.repeat_penalty != 1 && config.repeat_last_n != 0) {
    const auto tail = generated_tokens.last(
        std::min(generated_tokens.size(), config.repeat_last_n));
    const auto prompt_tail = prompt_tokens.last(
        std::min(prompt_tokens.size(), config.repeat_last_n - tail.size()));
    for (auto sequence : {prompt_tail, tail}) {
      for (const auto token : sequence) {
        auto& p = counts[token];
        p.token = token;
        p.repeated = 1;
      }
    }
  }
  std::vector<TokenPenalty> penalties;
  for (const auto& [token, penalty] : counts)
    penalties.push_back(penalty);
  std::ranges::sort(penalties, {}, &TokenPenalty::token);
  return DistributionWithPenalties(logits, config, penalties);
}

SamplerState::SamplerState(SamplingConfig config,
                           std::span<const TokenId> initial_history)
    : config_(config),
      history_(initial_history.begin(), initial_history.end()),
      rng_state_(InitialRngState(config.seed)) {
  config_.Validate();
  if (config_.constraint)
    constraint_state_ = config_.constraint->grammar->Start();
  StartReasoning();
  TrimHistory();
  RebuildPenaltyCounts();
}

SamplerState::SamplerState(const SamplerState& other)
    : config_(other.config_),
      constraint_state_(other.constraint_state_),
      constraint_layout_(other.constraint_layout_),
      constraint_mask_(other.constraint_mask_),
      constraint_restricts_(other.constraint_restricts_),
      history_(other.history_),
      penalty_counts_(other.penalty_counts_),
      rng_state_(other.rng_state_),
      pending_sample_(other.pending_sample_),
      reasoning_phase_(other.reasoning_phase_),
      reasoning_remaining_(other.reasoning_remaining_),
      reasoning_forced_(other.reasoning_forced_),
      given_next_(other.given_next_),
      reasoning_opener_(other.reasoning_opener_),
      cut_spaced_(other.cut_spaced_),
      banned_opener_(other.banned_opener_),
      banned_end_(other.banned_end_),
      loop_guard_window_(other.loop_guard_window_),
      loop_guard_armed_(other.loop_guard_armed_),
      loop_guard_waiting_(other.loop_guard_waiting_),
      loop_guard_opener_(other.loop_guard_opener_),
      loop_guard_pending_(other.loop_guard_pending_),
      loop_guard_forcing_(other.loop_guard_forcing_),
      loop_guard_forced_(other.loop_guard_forced_),
      loop_guard_seen_(other.loop_guard_seen_),
      loop_guard_fired_(other.loop_guard_fired_),
      loop_guard_period_(other.loop_guard_period_),
      loop_guard_repeats_(other.loop_guard_repeats_),
      loop_guard_reasoning_tokens_(other.loop_guard_reasoning_tokens_),
      answer_scanner_(other.answer_scanner_),
      decider_(other.decider_),
      quotes_(other.quotes_),
      answer_met_(other.answer_met_),
      budget_fired_(other.budget_fired_),
      ban_armed_(other.ban_armed_),
      ban_waiting_(other.ban_waiting_),
      ban_opener_(other.ban_opener_) {}

SamplerState& SamplerState::operator=(const SamplerState& other) {
  if (this == &other) {
    return *this;
  }
  config_ = other.config_;
  constraint_state_ = other.constraint_state_;
  constraint_layout_ = other.constraint_layout_;
  constraint_mask_ = other.constraint_mask_;
  constraint_restricts_ = other.constraint_restricts_;
  history_ = other.history_;
  penalty_counts_ = other.penalty_counts_;
  rng_state_ = other.rng_state_;
  pending_sample_ = other.pending_sample_;
  reasoning_phase_ = other.reasoning_phase_;
  reasoning_remaining_ = other.reasoning_remaining_;
  reasoning_forced_ = other.reasoning_forced_;
  given_next_ = other.given_next_;
  reasoning_opener_ = other.reasoning_opener_;
  cut_spaced_ = other.cut_spaced_;
  banned_opener_ = other.banned_opener_;
  banned_end_ = other.banned_end_;
  loop_guard_window_ = other.loop_guard_window_;
  loop_guard_armed_ = other.loop_guard_armed_;
  loop_guard_waiting_ = other.loop_guard_waiting_;
  loop_guard_opener_ = other.loop_guard_opener_;
  loop_guard_pending_ = other.loop_guard_pending_;
  loop_guard_forcing_ = other.loop_guard_forcing_;
  loop_guard_forced_ = other.loop_guard_forced_;
  loop_guard_seen_ = other.loop_guard_seen_;
  loop_guard_fired_ = other.loop_guard_fired_;
  loop_guard_period_ = other.loop_guard_period_;
  loop_guard_repeats_ = other.loop_guard_repeats_;
  loop_guard_reasoning_tokens_ = other.loop_guard_reasoning_tokens_;
  quotes_ = other.quotes_;
  answer_scanner_ = other.answer_scanner_;
  decider_ = other.decider_;
  answer_met_ = other.answer_met_;
  budget_fired_ = other.budget_fired_;
  ban_armed_ = other.ban_armed_;
  ban_waiting_ = other.ban_waiting_;
  ban_opener_ = other.ban_opener_;
  return *this;
}

SamplerState SamplerState::WithoutConstraint() const {
  auto copy = *this;
  copy.config_.logit_bias.reset();
  copy.config_.constraint.reset();
  copy.constraint_state_.clear();
  copy.constraint_mask_.reset();
  return copy;
}

bool SamplerState::NeedsConstraintMask() const {
  // Executors that sample on the GPU fall back to Sample/Distribution here,
  // which return the forced reasoning end.
  if (ForcedToken() || config_.logit_bias)
    return true;
  if (!config_.constraint)
    return false;
  if (!constraint_mask_) {
    if (config_.constraint->vocabulary->RefusesStop(
            *config_.constraint->grammar, constraint_state_))
      return true;
    constraint_mask_ = config_.constraint->Allowed(constraint_state_);
    constraint_restricts_ = std::ranges::any_of(
        *constraint_mask_, [](auto value) { return value == 0; });
  }
  return constraint_restricts_;
}

SamplerState SamplerState::WithoutBias() const {
  auto copy = *this;
  copy.config_.logit_bias.reset();
  return copy;
}

std::vector<float> SamplerState::Biased(std::span<const float> logits,
                                        std::span<const TokenId> ids) const {
  if (!ids.empty() && ids.size() != logits.size())
    throw std::invalid_argument("compact logits and token IDs differ in size");
  std::vector<float> row(logits.begin(), logits.end());
  if (!ids.empty()) {
    for (std::size_t i = 0; i < row.size(); ++i)
      row[i] += config_.logit_bias->Of(ids[i]);
    return row;
  }
  for (const auto& [token, value] : config_.logit_bias->entries) {
    if (token < row.size())
      row[token] += value;
  }
  return row;
}

std::vector<float> SamplerState::ConstrainedLogits(
    std::span<const float> logits, std::span<const TokenId> ids) const {
  const auto mask = config_.constraint->Allowed(constraint_state_);
  // Padded models (Inkling 2) run logits rows wider than the tokenizer the
  // constraint vocabulary was built from; the extra ids map to no text, so
  // masking them off is exact. A narrower row would hide legal tokens, so it
  // stays a hard error.
  if ((!ids.empty() && ids.size() != logits.size()) ||
      (ids.empty() && logits.size() < mask->size()))
    throw std::invalid_argument(
        "JSON constraint vocabulary differs from logits");
  std::vector<float> masked(logits.begin(), logits.end());
  for (std::size_t i = 0; i < masked.size(); ++i) {
    const auto token = ids.empty() ? static_cast<TokenId>(i) : ids[i];
    if (token >= mask->size() || !(*mask)[token] || IsBanned(token))
      masked[i] = -std::numeric_limits<float>::infinity();
  }
  return masked;
}

const SamplingConfig& SamplerState::config() const noexcept {
  return config_;
}

std::span<const TokenId> SamplerState::history() const noexcept {
  return history_;
}

std::uint64_t SamplerState::rng_state() const noexcept {
  return rng_state_;
}

std::uint64_t* SamplerState::mutable_rng_state() noexcept {
  return &rng_state_;
}

void SamplerState::SetRngState(std::uint64_t state) noexcept {
  rng_state_ = state;
  pending_sample_.reset();
}

void SamplerState::CopyDrawStateFrom(const SamplerState& other) noexcept {
  rng_state_ = other.rng_state_;
  pending_sample_ = other.pending_sample_;
}

void SamplerState::ResetHistory(std::span<const TokenId> tokens) {
  if (config_.constraint)
    constraint_state_ = config_.constraint->grammar->Start();
  constraint_layout_ = {};
  constraint_mask_.reset();
  pending_sample_.reset();
  given_next_ = 0;
  StartReasoning();
  penalty_counts_.clear();
  history_.assign(tokens.begin(), tokens.end());
  TrimHistory();
  RebuildPenaltyCounts();
}

void SamplerState::Accept(TokenId token) {
  Accept(std::span<const TokenId>(&token, 1));
}

std::optional<TokenId> SamplerState::ForcedToken() const noexcept {
  if (Reads())
    return (*config_.given)[given_next_];
  if (reasoning_phase_ == ReasoningPhase::kForcing)
    return ForcedEnd(*config_.reasoning_budget)[reasoning_forced_];
  if (loop_guard_forcing_)
    return ForcedEnd(*config_.reasoning_loop_guard)[loop_guard_forced_];
  return std::nullopt;
}

// Keep a contiguous suffix for block comparisons. Reclaim up to 256 slots
// at a time instead of moving the whole history for each new token.
static std::size_t GuardStorage(std::size_t window) noexcept {
  return window + std::min<std::size_t>(window, 256);
}

// The tokens that all copies of a block of `period` tokens hold together.
static std::size_t GuardedTokens(const ReasoningLoopGuard& guard,
                                 std::size_t period) noexcept {
  return period *
         std::max<std::size_t>(guard.repeats,
                               (guard.least_tokens + period - 1) / period);
}

// The most that GuardedTokens asks for.
static std::size_t GuardWindow(const ReasoningLoopGuard& guard) noexcept {
  const std::size_t longest = guard.max_period;
  return std::max(longest * guard.repeats,
                  longest == 0 ? 0 : guard.least_tokens + longest);
}

void SamplerState::StartReasoning() {
  reasoning_phase_ = ReasoningPhase::kOff;
  reasoning_opener_ = 0;
  cut_spaced_ = false;
  banned_opener_.reset();
  banned_end_.reset();
  // An empty match set arms nothing, so ban-only requests without a single
  // banned token keep today's path instruction for instruction.
  ban_armed_ = config_.reasoning_word_ban != nullptr &&
               std::ranges::any_of(config_.reasoning_word_ban->banned,
                                   [](bool banned) { return banned; });
  ban_waiting_ = ban_armed_ && config_.reasoning_word_ban->opening.waits();
  const auto first = [](const auto& control) {
    return control && control->opening.in_message ? kInMessage : 0;
  };
  ban_opener_ = first(config_.reasoning_word_ban);
  loop_guard_window_.clear();
  loop_guard_armed_ = config_.reasoning_loop_guard != nullptr;
  // A grammar without thoughts reports kUnknown for every token. A decider
  // must never mistake repeated JSON values for a thought it can close.
  if (loop_guard_armed_ && config_.constraint &&
      config_.reasoning_loop_guard->answer.decider != ReasoningDecider::kOff &&
      !config_.constraint->grammar->AdmitsReasoning())
    loop_guard_armed_ = false;
  loop_guard_waiting_ =
      loop_guard_armed_ && config_.reasoning_loop_guard->opening.waits();
  loop_guard_opener_ = first(config_.reasoning_loop_guard);
  loop_guard_pending_ = false;
  loop_guard_forcing_ = false;
  loop_guard_forced_ = 0;
  loop_guard_seen_ = 0;
  loop_guard_fired_ = false;
  loop_guard_period_ = 0;
  loop_guard_repeats_ = 0;
  loop_guard_reasoning_tokens_ = 0;
  answer_scanner_ = AnswerScanner();
  decider_ = {};
  answer_met_ = false;
  budget_fired_ = false;
  quotes_ = ThoughtQuotes(config_.thought_tags);
  quoted_end_ = false;
  if (loop_guard_armed_) {
    const auto& guard = *config_.reasoning_loop_guard;
    loop_guard_window_.reserve(GuardStorage(GuardWindow(guard)));
    answer_scanner_ = AnswerScanner(guard.answer);
    decider_.mode = guard.answer.decider;
  }
  const auto& budget = config_.reasoning_budget;
  if (!budget)
    return;
  reasoning_remaining_ = budget->tokens;
  reasoning_forced_ = 0;
  if (budget->opening.waits()) {
    reasoning_phase_ = ReasoningPhase::kWaitingOpen;
    reasoning_opener_ = first(budget);
    return;
  }
  reasoning_phase_ = budget->tokens == 0 ? ReasoningPhase::kForcing
                                         : ReasoningPhase::kCounting;
  for (const auto token : budget->prompt)
    AdvanceReasoning(token);
}

// Mirrors llama.cpp common_reasoning_budget_accept: the forcing phase advances
// one forced token per accepted token, and a spent budget waits for a token
// that completes its UTF-8 character.
namespace {

// One accepted token of a forced sequence; true when nothing is left to force.
// A step that commits several tokens can hand over some behind the one that
// started the forcing. They were not forced and must not use up the sequence,
// but an end of the reasoning among them settles the matter.
bool AdvanceForcedSequence(TokenId token, std::span<const TokenId> forced,
                           std::span<const TokenId> ends, std::size_t& next) {
  if (token == forced[next])
    return ++next >= forced.size();
  const auto is_end = [&](TokenId id) {
    return std::ranges::find(ends, id) != ends.end();
  };
  if (is_end(token) || std::ranges::any_of(forced.first(next), is_end))
    return true;
  next = token == forced.front() ? 1 : 0;
  return false;
}

}  // namespace

SamplerState::Opening SamplerState::AdvanceOpening(
    const ReasoningOpening& opening, TokenId token,
    std::size_t* matched) noexcept {
  const auto blank = [&](TokenId id) {
    return opening.blank && id < opening.blank->size() && (*opening.blank)[id];
  };
  const bool inside = *matched != 0;
  std::size_t size = opening.tokens.size();
  if (const auto* header = opening.header.get()) {
    if (*matched == kInMessage) {
      if (token == header->text_end)
        *matched = 0;
      return Opening::kWaiting;
    }
    if (inside && blank(token))
      return Opening::kWaiting;
    *matched = HeaderEnd(*header, *matched, token);
    size = header->text.size();
    if (*matched != size && token == header->text_start) {
      *matched = kInMessage;
      return Opening::kWaiting;
    }
  } else {
    // A line end that closes the opener may come joined with more white space.
    const bool ends = inside && *matched + 1 == size &&
                      blank(opening.tokens.back()) && blank(token);
    *matched = token == opening.tokens[*matched] || ends ? *matched + 1
               : token == opening.tokens.front()         ? 1
                                                         : 0;
  }
  if (*matched == size) {
    *matched = 0;
    return Opening::kOpened;
  }
  return opening.leading_only && *matched == 0 && (inside || !blank(token))
             ? Opening::kNever
             : Opening::kWaiting;
}

void SamplerState::BanTags(const ReasoningOpening& opening,
                           std::span<const TokenId> ends) {
  if (opening.tokens.empty() || opening.header)
    return;
  banned_opener_ = opening.tokens.front();
  // A model that wanted to think may do so in its answer and close it there.
  if (opening.leading_only && !ends.empty())
    banned_end_ = ends.front();
}

void SamplerState::CloseThoughts(const ReasoningOpening& opening,
                                 std::span<const TokenId> forced,
                                 std::span<const TokenId> ends) {
  BanTags(opening, ends);
  // No single token starts a header: the reply is watched for a further one.
  const bool watch = config_.reasoning_budget && opening.header;
  reasoning_phase_ =
      watch ? ReasoningPhase::kWaitingOpen : ReasoningPhase::kOff;
  reasoning_remaining_ = 0;
  reasoning_opener_ = 0;
  if (watch)
    for (const auto token : forced)
      (void)AdvanceOpening(opening, token, &reasoning_opener_);
}

static bool EndsBlank(const std::shared_ptr<const std::vector<bool>>& table,
                      TokenId token) {
  return table && token < table->size() && (*table)[token];
}

// Whether the thought that was running ended with this token. `ends` starts
// with the thought's own end; the calls behind it are the grammar's to judge
// where it follows the thought.
static bool ThoughtEnded(TokenId token, std::span<const TokenId> ends,
                         JsonConstraint::Thought place) {
  if (place == JsonConstraint::Thought::kUnknown)
    return std::ranges::find(ends, token) != ends.end();
  return place == JsonConstraint::Thought::kOutside ||
         (!ends.empty() && token == ends.front());
}

void SamplerState::AdvanceReasoning(TokenId token, Thought place) {
  // The loop guard won the race and its forced end is emitting: the budget
  // stands down, so exactly one forcing runs at a time. When the end
  // completes, the guard closes reasoning, as the budget's own forcing does.
  if (loop_guard_forcing_)
    return;
  const auto& budget = *config_.reasoning_budget;
  switch (reasoning_phase_) {
    case ReasoningPhase::kOff:
      return;
    case ReasoningPhase::kWaitingOpen:
      switch (AdvanceOpening(budget.opening, token, &reasoning_opener_)) {
        case Opening::kWaiting:
          return;
        case Opening::kOpened:
          if (place == Thought::kOutside)
            return;  // a tag in the client's data
          reasoning_forced_ = 0;
          cut_spaced_ = EndsBlank(budget.ends_blank, token);
          reasoning_phase_ = reasoning_remaining_ == 0
                                 ? ReasoningPhase::kForcing
                                 : ReasoningPhase::kCounting;
          return;
        case Opening::kNever:
          reasoning_phase_ = ReasoningPhase::kOff;
          BanTags(budget.opening, budget.ends);
          return;
      }
      return;
    case ReasoningPhase::kForcing:
      if (AdvanceForcedSequence(token, ForcedEnd(budget), budget.ends,
                                reasoning_forced_))
        CloseThoughts(budget.opening, ForcedEnd(budget), budget.ends);
      return;
    case ReasoningPhase::kCounting:
    case ReasoningPhase::kWaiting:
      break;
  }
  if (!quoted_end_ && ThoughtEnded(token, budget.ends, place)) {
    if (budget.opening.leading_only)
      BanTags(budget.opening, budget.ends);
    reasoning_phase_ =
        budget.opening.tokens.empty() || budget.opening.leading_only
            ? ReasoningPhase::kOff
            : ReasoningPhase::kWaitingOpen;
    return;
  }
  const bool complete = !budget.partial_utf8 ||
                        token >= budget.partial_utf8->size() ||
                        !(*budget.partial_utf8)[token];
  if (reasoning_phase_ == ReasoningPhase::kCounting &&
      --reasoning_remaining_ != 0)
    return;
  // Nothing is forced into a character, nor into a call that is being opened.
  // Nor right behind white space, for a few tokens: in the prompt of the next
  // turn it would make one token with the line break of the end, and the saved
  // conversation would stop matching there.
  constexpr std::size_t kLongestWait = 16;
  const bool spaced = EndsBlank(budget.ends_blank, token);
  if (reasoning_phase_ == ReasoningPhase::kCounting)
    reasoning_forced_ = 0;
  if (complete && place != Thought::kBoundary &&
      (!spaced || reasoning_forced_ >= kLongestWait)) {
    reasoning_phase_ = ReasoningPhase::kForcing;
    reasoning_forced_ = 0;
    budget_fired_ = true;
    cut_spaced_ = spaced;
  } else {
    reasoning_phase_ = ReasoningPhase::kWaiting;
    ++reasoning_forced_;
  }
}

bool SamplerState::LoopGuardCharComplete(TokenId token) const noexcept {
  const auto& partial = config_.reasoning_loop_guard->partial_utf8;
  return !partial || token >= partial->size() || !(*partial)[token];
}

void SamplerState::FireLoopGuard(TokenId token, Thought place) noexcept {
  loop_guard_armed_ = false;
  loop_guard_pending_ =
      !LoopGuardCharComplete(token) || place == Thought::kBoundary;
  if (loop_guard_pending_)
    return;
  loop_guard_forcing_ = true;
  loop_guard_forced_ = 0;
  cut_spaced_ = EndsBlank(config_.reasoning_loop_guard->ends_blank, token);
  loop_guard_fired_ = true;
  decider_.choice_closed =
      answer_met_ && decider_.mode == ReasoningDecider::kClose;
}

// After every accepted generated token while the request is still reasoning.
// The guard fires when the watched answers met their rule, or when, for some
// period P in [min_period, max_period], the last P*repeats reasoning tokens are
// `repeats` identical copies of one P-token block. Periods scan smallest-first
// from the most recent tokens. The maximum period times the repeat count
// bounds the history needed to check a suffix.
void SamplerState::AdvanceLoopGuard(TokenId token, Thought place) {
  const auto& guard = *config_.reasoning_loop_guard;
  // The token budget won the race: reasoning already forced its end or closed.
  // A closed budget with no natural end token cannot happen (only an end
  // token closes it), but the phase check below states the rule plainly.
  if (reasoning_phase_ == ReasoningPhase::kForcing ||
      (config_.reasoning_budget != nullptr &&
       reasoning_phase_ == ReasoningPhase::kOff)) {
    loop_guard_armed_ = false;
    loop_guard_pending_ = false;
    return;
  }
  if (loop_guard_forcing_) {
    if (AdvanceForcedSequence(token, ForcedEnd(guard), guard.ends,
                              loop_guard_forced_)) {
      loop_guard_forcing_ = false;
      loop_guard_pending_ = false;
      loop_guard_window_.clear();
      // The forced end closed reasoning, as the budget's own forcing does:
      // answer tokens are never scanned and a lingering budget can no longer
      // spend mid-answer.
      CloseThoughts(guard.opening, ForcedEnd(guard), guard.ends);
      // Without a budget the guard itself looks out for the header of a
      // further thought.
      loop_guard_waiting_ = config_.reasoning_budget == nullptr &&
                            guard.opening.header != nullptr;
      loop_guard_armed_ = loop_guard_waiting_;
      loop_guard_opener_ = 0;
      if (loop_guard_waiting_)
        for (const auto forced : ForcedEnd(guard))
          (void)AdvanceOpening(guard.opening, forced, &loop_guard_opener_);
    }
    return;
  }
  if (loop_guard_waiting_) {
    const auto opening =
        AdvanceOpening(guard.opening, token, &loop_guard_opener_);
    loop_guard_waiting_ =
        opening == Opening::kWaiting ||
        (opening == Opening::kOpened && place == Thought::kOutside);
    loop_guard_armed_ = opening != Opening::kNever;
    return;
  }
  if (!quoted_end_ && ThoughtEnded(token, guard.ends, place)) {
    loop_guard_pending_ = false;
    loop_guard_waiting_ =
        !guard.opening.tokens.empty() && !guard.opening.leading_only;
    loop_guard_armed_ = loop_guard_waiting_;
    loop_guard_window_.clear();
    // Save this thought before clearing its scanner. An early exit reads the
    // running scanner directly through decider().
    if (decider_.mode == ReasoningDecider::kObserve)
      decider_ = decider();
    answer_scanner_ = AnswerScanner(guard.answer);
    if (!loop_guard_fired_)
      answer_met_ = false;
    return;
  }
  if (!loop_guard_armed_ && !loop_guard_pending_)
    return;
  ++loop_guard_seen_;
  const std::size_t cap = GuardWindow(guard);
  if (cap != 0 && decider_.stalled_at == 0) {
    if (loop_guard_window_.size() >= GuardStorage(cap))
      loop_guard_window_.erase(loop_guard_window_.begin(),
                               loop_guard_window_.end() - cap);
    loop_guard_window_.push_back(token);
  }
  if (loop_guard_pending_) {
    // The reason was already found; only a token completing its UTF-8
    // character starts the forced end, exactly as the budget does.
    FireLoopGuard(token, place);
    return;
  }
  if (guard.answer.times != 0 && decider_.choice_at == 0 &&
      answer_scanner_.Read((*guard.texts)[token])) {
    if (decider_.mode != ReasoningDecider::kOff)
      decider_.choice_at = loop_guard_seen_;
    if (decider_.mode != ReasoningDecider::kObserve) {
      answer_met_ = true;
      loop_guard_reasoning_tokens_ = loop_guard_seen_;
      FireLoopGuard(token, place);
      return;
    }
  }
  if (cap == 0 || decider_.stalled_at != 0)
    return;
  const std::size_t n = loop_guard_window_.size();
  // Search only offsets whose last token matches. Until the first observed
  // pair, two copies suffice for telemetry. Forcing always needs all copies.
  const bool watch = decider_.mode != ReasoningDecider::kOff;
  const std::size_t copies = watch && !decider_.repeated_at ? 2 : guard.repeats;
  const auto last = std::min<std::size_t>(guard.max_period, n / copies);
  if (last < guard.min_period)
    return;
  const auto recent = loop_guard_window_.rbegin();
  const auto limit = recent + last + 1;
  const auto end = loop_guard_window_.end();
  for (auto at = recent + guard.min_period; at != limit; ++at) {
    at = std::find(at, limit, token);
    if (at == limit)
      break;
    const std::size_t step = at - recent;
    if (!std::equal(end - step, end, end - 2 * step))
      continue;
    if (watch && !decider_.repeated_at)
      decider_.repeated_at = loop_guard_seen_;
    const std::size_t need = GuardedTokens(guard, step);
    if (need > n)
      continue;
    // The adjacent pairs overlap. One offset comparison covers the rest.
    if (need > 2 * step &&
        !std::equal(end - need, end - 2 * step, end - need + step))
      continue;
    if (guard.marks && std::all_of(end - step, end, [&](TokenId each) {
          return each < guard.marks->size() && (*guard.marks)[each];
        }))
      continue;
    const auto period = static_cast<std::uint32_t>(step);
    if (watch) {
      decider_.stalled_at = loop_guard_seen_;
      decider_.period = period;
      if (decider_.mode == ReasoningDecider::kObserve)
        return;
    }
    loop_guard_period_ = period;
    loop_guard_repeats_ = static_cast<std::uint32_t>(need / step);
    loop_guard_reasoning_tokens_ = loop_guard_seen_;
    FireLoopGuard(token, place);
    return;
  }
}

bool SamplerState::LoopGuardCanForce() const noexcept {
  if (loop_guard_pending_ || loop_guard_forcing_)
    return true;
  if (!loop_guard_armed_ || decider_.mode == ReasoningDecider::kObserve)
    return false;
  constexpr std::size_t kReach = 32;
  const auto& guard = *config_.reasoning_loop_guard;
  // A loop of period P is found when the text matches itself P tokens earlier
  // over GuardedTokens(P) - P tokens. Where that can be less than one block,
  // or where answers are watched, the guard may act at any time.
  const std::size_t copies = guard.repeats;
  if (guard.answer.times != 0 || copies < 2 ||
      std::max<std::size_t>(guard.min_period * (copies - 1),
                            guard.least_tokens * (copies - 1) / copies) <=
          kReach)
    return true;
  const auto& seen = loop_guard_window_;
  const std::size_t n = seen.size();
  const std::size_t last =
      n == 0 ? 0 : std::min<std::size_t>(guard.max_period, n - 1);
  for (std::size_t step = guard.min_period; step <= last; ++step) {
    if (seen[n - 1 - step] != seen[n - 1])
      continue;
    const std::size_t enough = GuardedTokens(guard, step) - step - kReach;
    std::size_t same = 1;
    while (same < enough && same + step < n &&
           seen[n - 1 - same - step] == seen[n - 1 - same])
      ++same;
    if (same >= enough)
      return true;
  }
  return false;
}

// After the budget and guard advances for the same token. Disarms when
// reasoning ends: an `ends` token, a budget that closed (a natural end or a
// completed forcing), or a fired guard whose forcing completed. Answer tokens
// are never banned, and the forced message/end sequence itself bypasses the
// ban through `ForcedToken()`.
void SamplerState::AdvanceBan(TokenId token, Thought place) {
  const auto& ban = *config_.reasoning_word_ban;
  if (ban_waiting_) {
    const auto opening = AdvanceOpening(ban.opening, token, &ban_opener_);
    ban_waiting_ = opening == Opening::kWaiting ||
                   (opening == Opening::kOpened && place == Thought::kOutside);
    ban_armed_ = opening != Opening::kNever;
    return;
  }
  if (!quoted_end_ && ThoughtEnded(token, ban.ends, place)) {
    ban_waiting_ = !ban.opening.tokens.empty() && !ban.opening.leading_only;
    ban_armed_ = ban_waiting_;
    return;
  }
  if (config_.reasoning_budget != nullptr &&
      reasoning_phase_ == ReasoningPhase::kOff) {
    ban_armed_ = false;
    return;
  }
  if (config_.reasoning_loop_guard != nullptr && loop_guard_fired_ &&
      !loop_guard_forcing_ && !loop_guard_pending_) {
    ban_armed_ = false;
  }
}

void SamplerState::Accept(std::span<const TokenId> tokens) {
  const auto* grammar =
      config_.constraint ? config_.constraint->grammar.get() : nullptr;
  auto next = constraint_state_;
  auto* const layout =
      grammar && GrammarDraftEnabled() ? &constraint_layout_ : nullptr;
  for (const auto token : tokens) {
    if (Reads() && token == (*config_.given)[given_next_])
      ++given_next_;
    std::optional<std::string> marked;
    if (quotes_.inside() && config_.thought_tags->texts)
      marked = quotes_.Read(
          (*config_.thought_tags->texts)[token],
          reasoning_phase_ == ReasoningPhase::kForcing || loop_guard_forcing_);
    quoted_end_ = marked.has_value();
    if (grammar)
      next = marked ? config_.constraint->vocabulary->Read(*grammar, next,
                                                           *marked, layout)
                    : config_.constraint->vocabulary->Accept(*grammar, next,
                                                             token, layout);
    const bool guards =
        config_.reasoning_loop_guard != nullptr &&
        (loop_guard_armed_ || loop_guard_pending_ || loop_guard_forcing_);
    if (reasoning_phase_ == ReasoningPhase::kOff && !guards && !ban_armed_)
      continue;
    const auto place = grammar ? grammar->ThoughtAt(next) : Thought::kUnknown;
    if (reasoning_phase_ != ReasoningPhase::kOff)
      AdvanceReasoning(token, place);
    if (guards)
      AdvanceLoopGuard(token, place);
    if (ban_armed_)
      AdvanceBan(token, place);
  }
  if (grammar && banned_opener_)
    next = grammar->WithoutThought(std::move(next));
  if (grammar && next != constraint_state_) {
    constraint_state_ = std::move(next);
    constraint_mask_.reset();
  }
  if (config_.frequency_penalty != 0 || config_.presence_penalty != 0) {
    for (const auto token : tokens) {
      auto found = std::ranges::lower_bound(penalty_counts_, token, {},
                                            &TokenPenalty::token);
      if (found == penalty_counts_.end() || found->token != token)
        found = penalty_counts_.insert(found, TokenPenalty{.token = token});
      if (found->generated_count == std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("generated token count overflow");
      ++found->generated_count;
    }
  }
  if (config_.repeat_last_n != 0) {
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    TrimHistory();
  }
  // Accept already maintains generated counts in sorted order. Only a
  // repetition window needs to re-mark or retire earlier entries.
  if (config_.repeat_penalty != 1.0F)
    RebuildPenaltyCounts();
}

GrammarProposal SamplerState::GrammarDraft(std::span<const TokenId> drafted,
                                           std::size_t max_tokens) const {
  if (Reads() && GrammarDraftEnabled()) {
    const auto rest = std::span(*config_.given).subspan(given_next_);
    const auto legal = static_cast<std::size_t>(
        std::ranges::mismatch(drafted, rest).in1 - drafted.begin());
    const auto next =
        rest.subspan(legal, std::min(max_tokens, rest.size() - legal));
    return {.legal = legal,
            .tokens = {next.begin(), next.end()},
            .fixed = next.size()};
  }
  // A forced reasoning end comes before anything the grammar expects.
  if (!config_.constraint || !GrammarDraftEnabled() || ForcedToken())
    return {.legal = drafted.size(), .tokens = {}};
  return ProposeFromGrammar(*config_.constraint, constraint_state_,
                            constraint_layout_, drafted, max_tokens);
}

SamplingDistribution SamplerState::Distribution(
    std::span<const float> logits) const {
  if (const auto forced = ForcedToken()) {
    if (*forced >= logits.size())
      throw std::invalid_argument("forced token exceeds vocabulary");
    return SamplingDistribution({{*forced, 1.0}}, 1.0);
  }
  if (config_.logit_bias)
    return WithoutBias().Distribution(Biased(logits));
  if (const auto best = LegalArgmax(logits)) {
    config_.Validate();
    return SamplingDistribution({{*best, 1.0}}, 1.0);
  }
  if (NeedsConstraintMask()) {
    if (config_.temperature == 0) {
      config_.Validate();
      return SamplingDistribution({{SampleConstrainedGreedy(logits), 1.0}},
                                  1.0);
    }
    const auto masked = ConstrainedLogits(logits);
    return WithoutConstraint().Distribution(masked);
  }
  config_.Validate();
  if (logits.empty() || logits.size() > std::numeric_limits<TokenId>::max())
    throw std::invalid_argument("invalid sampling vocabulary size");
  if (config_.temperature == 0)
    return SamplingDistribution({{SampleGreedy(logits), 1.0}}, 1.0);
  const bool needs_floor = config_.min_p > 0 && config_.min_keep > 1;
  if (config_.top_k == 0 && config_.top_p == 1 && !needs_floor)
    return LinearDistribution(logits);
  auto candidates = PrepareSelected(logits);
  const double maximum = candidates.front().value;
  double total = 0;
  for (auto& candidate : candidates) {
    candidate.value =
        std::exp((candidate.value - maximum) / config_.temperature);
    total += candidate.value;
  }
  return SamplingDistribution(std::move(candidates), total);
}

SamplingDistribution SamplerState::Distribution(
    std::span<const float> logits, std::span<const TokenId> token_ids) const {
  if (const auto forced = ForcedToken()) {
    const auto found = std::ranges::find(token_ids, *forced);
    if (found != token_ids.end())
      return SamplingDistribution(
          {{static_cast<TokenId>(found - token_ids.begin()), 1.0}}, 1.0);
    // An MTP draft shortlist may miss the forced token. The proposal then
    // follows the shortlist, and the target's forced distribution rejects it
    // and emits the token as its correction.
    auto unforced = *this;
    unforced.reasoning_phase_ = ReasoningPhase::kOff;
    unforced.loop_guard_forcing_ = false;
    if (config_.given)
      unforced.given_next_ = config_.given->size();
    return unforced.Distribution(logits, token_ids);
  }
  if (config_.logit_bias)
    return WithoutBias().Distribution(Biased(logits, token_ids), token_ids);
  if (NeedsConstraintMask()) {
    const auto masked = ConstrainedLogits(logits, token_ids);
    return WithoutConstraint().Distribution(masked, token_ids);
  }
  if (logits.size() != token_ids.size())
    throw std::invalid_argument("compact logits and token IDs differ in size");
  // A drafted shortlist may hold a banned token: mask those entries so the
  // target correction never emits one. Indices are preserved, so the forced
  // end above still resolves; an all-banned shortlist fails closed below.
  std::vector<float> masked_logits;
  std::span<const float> selected = logits;
  if (ReasoningBanActive()) {
    for (std::size_t i = 0; i < token_ids.size(); ++i) {
      if (IsBanned(token_ids[i])) {
        masked_logits.assign(logits.begin(), logits.end());
        for (std::size_t j = 0; j < token_ids.size(); ++j) {
          if (IsBanned(token_ids[j]))
            masked_logits[j] = -std::numeric_limits<float>::infinity();
        }
        selected = masked_logits;
        break;
      }
    }
  }
  std::vector<TokenPenalty> penalties;
  penalties.reserve(token_ids.size());
  for (std::size_t i = 0; i < token_ids.size(); ++i) {
    const auto found = std::ranges::lower_bound(penalty_counts_, token_ids[i],
                                                {}, &TokenPenalty::token);
    if (found != penalty_counts_.end() && found->token == token_ids[i]) {
      auto penalty = *found;
      penalty.token = static_cast<TokenId>(i);
      penalties.push_back(penalty);
    }
  }
  return DistributionWithPenalties(selected, config_, penalties);
}

namespace {
// The log softmax of a row as it is, for one token and the `top_n` best. A
// text to read has thousands of rows, so nothing is sorted or copied.
CapturedTokenLogprobs LogprobsOfRow(std::span<const float> logits,
                                    TokenId token, std::size_t top_n) {
  // What lies further below the best one adds nothing to the sum.
  constexpr float kReach = 32.0F;
  CapturedTokenLogprobs captured;
  captured.token = token;
  float best = -std::numeric_limits<float>::infinity();
  for (const float logit : logits)
    best = logit > best ? logit : best;
  double sum = 0.0;
  using Best = std::pair<float, TokenId>;
  // Higher first, and the lower id among equals.
  const auto ahead = [](const Best& left, const Best& right) {
    return left.first != right.first ? left.first > right.first
                                     : left.second < right.second;
  };
  std::vector<Best> top;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float logit = logits[i];
    if (!(logit > best - kReach))
      continue;
    sum += std::exp(logit - best);
    if (top_n == 0 || (top.size() == top_n && logit <= top.back().first))
      continue;
    if (top.size() == top_n)
      top.pop_back();
    const Best entry{logit, static_cast<TokenId>(i)};
    top.insert(std::ranges::upper_bound(top, entry, ahead), entry);
  }
  const double level = static_cast<double>(best) + std::log(sum);
  if (!std::isfinite(level) || token >= logits.size() ||
      std::isnan(logits[token])) {
    captured.logprob = std::numeric_limits<double>::quiet_NaN();
    return captured;
  }
  captured.logprob = static_cast<double>(logits[token]) - level;
  for (const auto& [logit, id] : top)
    captured.top.push_back({id, static_cast<double>(logit) - level, {}});
  return captured;
}
}  // namespace

CapturedTokenLogprobs SamplerState::CaptureLogprobs(
    std::span<const float> logits, TokenId token, std::size_t top_n) const {
  CapturedTokenLogprobs captured;
  captured.token = token;
  if (logits.empty()) {
    // No distribution to quote: the entry keeps the token with a non-finite
    // logprob, which the transport serializes as null, never 0.0.
    captured.logprob = std::numeric_limits<double>::quiet_NaN();
    return captured;
  }
  if (Reads())
    return LogprobsOfRow(logits, token, top_n);
  if (const auto forced = ForcedToken()) {
    // A forced token's distribution is a point mass, whatever the sampler
    // would otherwise compute.
    if (token == *forced) {
      captured.logprob = 0.0;
      if (top_n > 0) {
        captured.top.push_back({token, 0.0, {}});
      }
    } else {
      captured.logprob = -std::numeric_limits<double>::infinity();
    }
    return captured;
  }
  if (config_.logit_bias)
    return WithoutBias().CaptureLogprobs(Biased(logits), token, top_n);
  const SamplerState* source = this;
  SamplerState tempered;
  if (!NeedsConstraintMask() && config_.temperature == 0.0F) {
    // Greedy decoding draws no distribution: rank the full vocabulary with
    // a temperature-1 softmax over the same penalty-adjusted logits. Its
    // top entry is the greedy winner, so the report stays calibrated.
    tempered = *this;
    tempered.config_.temperature = 1.0F;
    tempered.config_.top_k = 0;
    tempered.config_.top_p = 1.0F;
    tempered.config_.min_p = 0.0F;
    tempered.config_.min_keep = 0;
    source = &tempered;
  }
  const auto distribution = source->Distribution(logits);
  const double probability = distribution.probability(token);
  captured.logprob = probability > 0.0
                         ? std::log(probability)
                         : -std::numeric_limits<double>::infinity();
  captured.top = TopLogprobEntries(distribution, top_n);
  return captured;
}

void SamplerState::DeferSample(TokenId token) {
  if (pending_sample_) {
    throw std::logic_error("a sampled token is already pending");
  }
  pending_sample_ = PendingSample{.token = token};
}

void SamplerState::DeferSample(TokenId token, CapturedTokenLogprobs logprobs) {
  if (pending_sample_) {
    throw std::logic_error("a sampled token is already pending");
  }
  pending_sample_ =
      PendingSample{.token = token, .logprobs = std::move(logprobs)};
}

std::optional<TokenId> SamplerState::PresetToken(std::size_t vocab) {
  if (const auto forced = ForcedToken()) {
    if (*forced >= vocab)
      throw std::invalid_argument("forced token exceeds vocabulary");
    pending_sample_.reset();
    return *forced;
  }
  if (pending_sample_) {
    if (pending_sample_->token >= vocab) {
      throw std::invalid_argument("pending sample exceeds vocabulary");
    }
    const auto token = pending_sample_->token;
    // A padded vocabulary can defer a token the constraint vocabulary has no
    // entry for; it can never be legal output, so it violates the grammar
    // exactly like a refused token.
    if (config_.constraint && !ConstraintAdmits(token))
      throw std::runtime_error("pending sample violates JSON constraint");
    pending_sample_.reset();
    return token;
  }
  return std::nullopt;
}

bool SamplerState::GrammarLeavesMostTokens() const {
  // A greedy step asks the grammar about its best token alone, and that one is
  // nearly always allowed. A draw needs the best allowed tokens. In the text of
  // an argument the grammar refuses few, and the top of the row holds them; at
  // a name or a tag it refuses nearly all, and they may lie anywhere.
  if (config_.temperature == 0.0F || !config_.constraint ||
      !NeedsConstraintMask())
    return true;
  const auto mask = config_.constraint->Allowed(constraint_state_);
  const auto allowed = static_cast<std::size_t>(
      std::ranges::count_if(*mask, [](auto value) { return value != 0; }));
  return allowed >= mask->size() / 2;
}

std::optional<float> SamplerState::PartialLogitSlack() const {
  if (config_.logprobs || config_.logit_bias ||
      config_.repeat_penalty != 1.0F || config_.frequency_penalty != 0.0F ||
      !PenaltiesOnlyLower() || ForcedToken() || !GrammarLeavesMostTokens())
    return std::nullopt;
  double slack = config_.presence_penalty;
  if (config_.temperature > 0.0F) {
    if (config_.top_k > 0 && config_.top_p < 1.0F) {
      // A token that ends the nucleus of k candidates holds at least
      // (1 - top_p) / k of the mass; the last factor leaves the k candidates
      // below the floor two percent of the remainder.
      const double k = std::max<double>(config_.top_k,
                                        static_cast<double>(config_.min_keep));
      slack += static_cast<double>(config_.temperature) *
               std::log(k / (1.0 - static_cast<double>(config_.top_p)) / 0.02);
    } else if (config_.min_p > 0.0F && config_.top_p >= 1.0F &&
               config_.min_keep <= 1) {
      slack -= static_cast<double>(config_.temperature) *
                   std::log(static_cast<double>(config_.min_p)) -
               1e-3;
    } else if (config_.top_k != 1 || config_.min_keep > 1) {
      return std::nullopt;
    }
  }
  // Further down lies a large part of the vocabulary: reading the whole row
  // is then the cheaper way. The ceiling serves temperature 1 with top-k 20,
  // top-p 0.95 and the largest presence penalty (11.9), not temperature 1.5.
  constexpr double kMaxSlack = 12.0;
  if (!(slack <= kMaxSlack))
    return std::nullopt;
  return static_cast<float>(slack);
}

std::size_t SamplerState::PartialLogitTop() const {
  if (!(config_.temperature > 0.0F) || config_.top_k <= 0 ||
      config_.penalties_enabled() || !PartialLogitSlack())
    return 0;
  // Where a row is left most of its tokens, few of the best are refused.
  constexpr std::size_t kRefused = 8;
  return std::max(static_cast<std::size_t>(config_.top_k), config_.min_keep) +
         (ReasoningBanActive() || NeedsConstraintMask() ? kRefused : 0);
}

std::optional<SamplingDistribution> SamplerState::Distribution(
    const PartialLogits& row) const {
  if (row.ids.size() != row.logits.size())
    throw std::invalid_argument("partial logits and token IDs differ in size");
  if (const auto forced = ForcedToken()) {
    if (*forced >= row.vocab)
      throw std::invalid_argument("forced token exceeds vocabulary");
    return SamplingDistribution({{*forced, 1.0}}, 1.0);
  }
  config_.Validate();
  // A token below the floor can have gained enough to win.
  if (config_.logit_bias || !PenaltiesOnlyLower() || !std::isfinite(row.floor))
    return std::nullopt;
  // What the grammar refuses leaves the row, as in ConstrainedLogits. A greedy
  // step asks about its best token only, below.
  const auto mask = config_.temperature != 0 && NeedsConstraintMask()
                        ? config_.constraint->Allowed(constraint_state_)
                        : nullptr;
  // The known tokens at or above the floor after penalties. Penalties only
  // lower a logit, so every other token stays below it.
  const double floor = row.floor;
  std::vector<Probability> known;
  known.reserve(row.ids.size());
  auto penalty = penalty_counts_.begin();
  for (std::size_t i = 0; i < row.ids.size(); ++i) {
    const TokenId token = row.ids[i];
    if (token >= row.vocab || (i > 0 && token <= row.ids[i - 1]))
      throw std::invalid_argument("partial logit token IDs must ascend");
    if (!std::isfinite(row.logits[i]))
      return std::nullopt;
    if (IsBanned(token) || (mask && (token >= mask->size() || !(*mask)[token])))
      continue;
    penalty = std::lower_bound(
        penalty, penalty_counts_.end(), token,
        [](const TokenPenalty& p, TokenId id) { return p.token < id; });
    const double value =
        penalty != penalty_counts_.end() && penalty->token == token
            ? Penalize(row.logits[i], config_, *penalty)
            : static_cast<double>(row.logits[i]);
    if (!std::isfinite(value))
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    if (value >= floor)
      known.push_back({token, value});
  }
  if (known.empty())
    return std::nullopt;
  if (config_.temperature == 0) {
    // Ascending tokens: the first of equal values wins, as in SampleGreedy.
    const auto best = std::ranges::max_element(known, {}, &Probability::value);
    if (config_.constraint && !ConstraintAdmits(best->token))
      return std::nullopt;
    return SamplingDistribution({{best->token, 1.0}}, 1.0);
  }
  const double temperature = config_.temperature;
  const double min_p_drop =
      config_.min_p > 0
          ? temperature * std::log(static_cast<double>(config_.min_p))
          : -std::numeric_limits<double>::infinity();
  if (config_.top_k == 0) {
    // LinearDistribution: the min-p filter alone, in token order.
    if (config_.top_p != 1.0F || config_.min_p <= 0 || config_.min_keep > 1)
      return std::nullopt;
    const double maximum =
        std::ranges::max_element(known, {}, &Probability::value)->value;
    const double threshold = maximum + min_p_drop;
    if (floor > threshold)
      return std::nullopt;
    double total = 0;
    for (auto& candidate : known) {
      candidate.value =
          candidate.value >= threshold
              ? std::exp((candidate.value - maximum) / temperature)
              : 0;
      total += candidate.value;
    }
    return SamplingDistribution(std::move(known), total);
  }
  // PrepareSelected: the top-k list, sorted, then top-p, then min-p. The
  // first known.size() entries of the complete list are `known`; `hidden`
  // further ones lie below the floor.
  const std::size_t limit = std::min(
      row.vocab, std::max<std::size_t>({static_cast<std::size_t>(config_.top_k),
                                        config_.min_keep, std::size_t{1}}));
  if (known.size() > limit) {
    std::ranges::partial_sort(
        known, known.begin() + static_cast<std::ptrdiff_t>(limit),
        IsBetterProbability);
    known.resize(limit);
  } else {
    std::ranges::sort(known, IsBetterProbability);
  }
  const std::size_t hidden = limit - known.size();
  const std::size_t minimum = MinimumKept(config_, limit);
  if (minimum > known.size())
    return std::nullopt;
  const double maximum = known.front().value;
  const auto weight = [&](double value) {
    return std::exp((value - maximum) / temperature);
  };
  // How many entries stay; `limit` while no filter has cut the list.
  std::size_t keep = limit;
  if (config_.top_p < 1.0F && limit > 1) {
    double sum = 0.0;
    for (const auto& candidate : known)
      sum += weight(candidate.value);
    const double top_p = config_.top_p;
    // With hidden entries the complete sum lies in [low, high]. The guard is
    // far above the rounding of a sum of `limit` weights.
    constexpr double kGuard = 1e-9;
    const double low = hidden == 0 ? top_p * sum : top_p * sum * (1 - kGuard);
    const double high =
        hidden == 0
            ? low
            : top_p * (sum + static_cast<double>(hidden) * weight(floor)) *
                  (1 + kGuard);
    double cumulative = 0.0;
    for (std::size_t kept = 1; kept <= known.size(); ++kept) {
      cumulative += weight(known[kept - 1].value);
      if (kept < minimum)
        continue;
      if (cumulative >= high) {
        keep = kept;
        break;
      }
      if (cumulative >= low)
        return std::nullopt;
    }
  }
  if (config_.min_p > 0 && keep > 1) {
    const double threshold = maximum + min_p_drop;
    std::size_t kept = 0;
    while (kept < std::min(keep, known.size()) &&
           known[kept].value >= threshold)
      ++kept;
    // Hidden entries are below the floor: a lower threshold may keep some.
    if (kept == known.size() && kept < keep && threshold < floor)
      return std::nullopt;
    keep = std::min(keep, std::max(kept, minimum));
  }
  if (keep > known.size())
    return std::nullopt;
  known.resize(keep);
  double total = 0;
  for (auto& candidate : known) {
    candidate.value = weight(candidate.value);
    total += candidate.value;
  }
  return SamplingDistribution(std::move(known), total);
}

std::optional<TokenId> SamplerState::Sample(const PartialLogits& row) {
  config_.Validate();
  if (const auto token = PresetToken(row.vocab))
    return token;
  const auto distribution = Distribution(row);
  if (!distribution)
    return std::nullopt;
  return config_.temperature == 0 ? distribution->best_token()
                                  : distribution->Sample(&rng_state_);
}

TokenId SamplerState::Sample(std::span<const float> logits) {
  config_.Validate();
  if (logits.empty()) {
    throw std::invalid_argument("cannot sample an empty logit distribution");
  }
  if (logits.size() >
      static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
    throw std::invalid_argument("logit distribution exceeds token ID range");
  }
  if (const auto token = PresetToken(logits.size()))
    return *token;
  if (config_.shapes_rows()) {
    const auto distribution = Distribution(logits);
    return config_.temperature == 0 ? distribution.best_token()
                                    : distribution.Sample(&rng_state_);
  }
  if (config_.temperature == 0.0F) {
    return SampleGreedy(logits);
  }
  return Distribution(logits).Sample(&rng_state_);
}

TokenId SamplerState::SampleResidual(
    std::span<const float> target_logits,
    std::span<const TokenId> candidate_ids,
    std::span<const float> candidate_probabilities) {
  return Distribution(target_logits)
      .SampleResidual(candidate_ids, candidate_probabilities, &rng_state_);
}

double SamplerState::Uniform() {
  return superroc::sampling::Uniform(&rng_state_);
}

void SamplerState::TrimHistory() {
  if (config_.repeat_last_n == 0) {
    history_.clear();
    return;
  }
  if (history_.size() > config_.repeat_last_n) {
    history_.erase(
        history_.begin(),
        history_.end() - static_cast<std::ptrdiff_t>(config_.repeat_last_n));
  }
}

void SamplerState::RebuildPenaltyCounts() {
  if (!config_.penalties_enabled())
    return;
  for (auto& penalty : penalty_counts_)
    penalty.repeated = 0;
  if (config_.repeat_penalty != 1) {
    for (const auto token : history_) {
      auto found = std::ranges::lower_bound(penalty_counts_, token, {},
                                            &TokenPenalty::token);
      if (found == penalty_counts_.end() || found->token != token)
        found = penalty_counts_.insert(found, TokenPenalty{.token = token});
      found->repeated = 1;
    }
  }
  std::erase_if(penalty_counts_, [](const auto& p) {
    return p.generated_count == 0 && p.repeated == 0;
  });
}

double SamplerState::AdjustedLogit(TokenId token, float logit) const noexcept {
  const auto found = std::ranges::lower_bound(penalty_counts_, token, {},
                                              &TokenPenalty::token);
  return found == penalty_counts_.end() || found->token != token
             ? static_cast<double>(logit)
             : Penalize(logit, config_, *found);
}

TokenId SamplerState::SampleGreedy(std::span<const float> logits) const {
  double best_logit = -std::numeric_limits<double>::infinity();
  TokenId best_token = 0;
  bool found = false;
  auto penalty = penalty_counts_.begin();
  for (std::size_t begin = 0; begin < logits.size(); begin += kSkipBlock) {
    const std::size_t end = std::min(begin + kSkipBlock, logits.size());
    while (penalty != penalty_counts_.end() && penalty->token < begin)
      ++penalty;
    // An unpenalized block that cannot exceed the best value is skipped; an
    // equal later value never replaces the earlier token.
    if (found && (penalty == penalty_counts_.end() || penalty->token >= end) &&
        static_cast<double>(BlockMaximum(logits.subspan(begin, end - begin))) <=
            best_logit)
      continue;
    for (std::size_t index = begin; index < end; ++index) {
      if (!std::isfinite(logits[index])) {
        continue;
      }
      // A banned token can never win while reasoning; every other step keeps
      // the raw argmax. Checked only on this masked-selection path, never on
      // the device fast path (call sites divert there with one lookup).
      if (IsBanned(static_cast<TokenId>(index))) {
        continue;
      }
      // Both vocab IDs and sparse penalties are sorted. Walk them together
      // instead of binary-searching the history for every vocabulary entry.
      while (penalty != penalty_counts_.end() && penalty->token < index)
        ++penalty;
      const double adjusted =
          penalty != penalty_counts_.end() && penalty->token == index
              ? Penalize(logits[index], config_, *penalty)
              : static_cast<double>(logits[index]);
      if (!std::isfinite(adjusted)) {
        throw std::runtime_error(
            "sampling penalties produced a non-finite logit");
      }
      if (!found || adjusted > best_logit) {
        best_logit = adjusted;
        best_token = static_cast<TokenId>(index);
        found = true;
      }
    }
  }
  if (!found) {
    throw std::runtime_error("logit distribution contains no finite values");
  }
  return best_token;
}

bool SamplerState::ConstraintAdmits(TokenId token) const {
  const auto& constraint = *config_.constraint;
  return token < constraint.vocabulary->size() &&
         constraint.vocabulary->Allows(*constraint.grammar, constraint_state_,
                                       token);
}

std::optional<TokenId> SamplerState::LegalArgmax(
    std::span<const float> logits) const {
  // Most replies follow the grammar on their own: the best token of the whole
  // row, once the grammar admits it, is also the best one of the masked row.
  if (!config_.constraint || config_.temperature != 0 ||
      !LegalArgmaxDecides() ||
      logits.size() < config_.constraint->vocabulary->size())
    return std::nullopt;
  const auto best = SampleGreedy(logits);
  return ConstraintAdmits(best) ? std::optional(best) : std::nullopt;
}

TokenId SamplerState::SampleConstrainedGreedy(
    std::span<const float> logits) const {
  const auto mask = config_.constraint->Allowed(constraint_state_);
  // Padded models (Inkling 2) run logits rows wider than the constraint mask;
  // the tail ids map to no text and can never be legal output, so the loop
  // skips them. A narrower row would hide legal tokens: hard error.
  if (logits.size() < mask->size())
    throw std::invalid_argument(
        "JSON constraint vocabulary differs from logits");
  // Read the mask directly: greedy constraints need neither a copied vocabulary
  // of masked logits nor a cloned sampler/history. Preserve token-ID tie order.
  double best_logit = -std::numeric_limits<double>::infinity();
  TokenId best_token = 0;
  bool found = false;
  for (std::size_t index = 0; index < logits.size(); ++index) {
    if (index >= mask->size() || !(*mask)[index] ||
        !std::isfinite(logits[index]) || IsBanned(static_cast<TokenId>(index)))
      continue;
    const double value = penalty_counts_.empty()
                             ? static_cast<double>(logits[index])
                             : AdjustedLogit(index, logits[index]);
    if (!std::isfinite(value))
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    if (value > best_logit) {
      best_logit = value;
      best_token = static_cast<TokenId>(index);
      found = true;
    }
  }
  if (!found)
    throw std::runtime_error("logit distribution contains no finite values");
  return best_token;
}

SamplingDistribution SamplerState::LinearDistribution(
    std::span<const float> logits) const {
  std::vector<Probability> candidates;
  // For large unmodified rows the min-p filter usually keeps very few
  // candidates. Preserve token order and double-precision normalization,
  // but avoid writing and compacting a full vocabulary of zero weights. A
  // banned token is seldom among them; only then the whole row is walked.
  if (config_.min_p > 0 && logits.size() >= 32768 && penalty_counts_.empty()) {
    float peak = -std::numeric_limits<float>::infinity();
    for (std::size_t begin = 0; begin < logits.size(); begin += kSkipBlock) {
      const auto block =
          logits.subspan(begin, std::min(kSkipBlock, logits.size() - begin));
      const float maximum = BlockMaximum(block);
      if (maximum == std::numeric_limits<float>::infinity()) {
        // An infinite logit is masked. Recover the best finite value in
        // this block, which can still contain the winning token.
        for (const float v : block) {
          if (std::isfinite(v))
            peak = std::max(peak, v);
        }
      } else {
        peak = std::max(peak, maximum);
      }
    }
    if (!std::isfinite(peak))
      throw std::runtime_error("logit distribution contains no finite values");
    const double threshold = static_cast<double>(peak) +
                             static_cast<double>(config_.temperature) *
                                 std::log(static_cast<double>(config_.min_p));
    candidates.reserve(64);
    double total = 0;
    bool banned = false;
    for (std::size_t i = 0; i < logits.size() && !banned; ++i) {
      const double v = logits[i];
      if (v >= threshold && std::isfinite(v)) {
        banned = IsBanned(static_cast<TokenId>(i));
        const double weight = std::exp((v - peak) / config_.temperature);
        candidates.push_back({static_cast<TokenId>(i), weight});
        total += weight;
      }
    }
    if (!banned)
      return SamplingDistribution(std::move(candidates), total);
    candidates.clear();
  }
  candidates.reserve(logits.size());
  double maximum = -std::numeric_limits<double>::infinity();
  // Penalties are sorted by token. Walk the sparse list once, including
  // entries skipped because their logits were masked or non-finite.
  auto penalty = penalty_counts_.begin();
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i]) || IsBanned(static_cast<TokenId>(i)))
      continue;
    while (penalty != penalty_counts_.end() && penalty->token < i)
      ++penalty;
    const double value = penalty != penalty_counts_.end() && penalty->token == i
                             ? Penalize(logits[i], config_, *penalty)
                             : static_cast<double>(logits[i]);
    if (!std::isfinite(value))
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    maximum = std::max(maximum, value);
    candidates.push_back({static_cast<TokenId>(i), value});
  }
  if (candidates.empty())
    throw std::runtime_error("logit distribution contains no finite values");
  const double threshold =
      config_.min_p > 0
          ? maximum + static_cast<double>(config_.temperature) *
                          std::log(static_cast<double>(config_.min_p))
          : -std::numeric_limits<double>::infinity();
  double total = 0;
  for (auto& candidate : candidates) {
    candidate.value =
        candidate.value >= threshold
            ? std::exp((candidate.value - maximum) / config_.temperature)
            : 0;
    total += candidate.value;
  }
  return SamplingDistribution(std::move(candidates), total);
}

std::vector<Probability> SamplerState::PrepareSelected(
    std::span<const float> logits) const {
  std::vector<Probability> candidates;
  // Vocabulary IDs and sparse penalties are both sorted. Walk them together
  // instead of searching the penalties for every vocabulary entry.
  const auto adjusted_at = [&](std::size_t index, auto& penalty) {
    while (penalty != penalty_counts_.end() && penalty->token < index)
      ++penalty;
    if (penalty == penalty_counts_.end() || penalty->token != index)
      return static_cast<double>(logits[index]);
    const double adjusted = Penalize(logits[index], config_, *penalty);
    if (!std::isfinite(adjusted)) {
      throw std::runtime_error(
          "sampling penalties produced a non-finite logit");
    }
    return adjusted;
  };
  const auto for_each_adjusted = [&](auto&& visit) {
    auto penalty = penalty_counts_.begin();
    for (std::size_t index = 0; index < logits.size(); ++index) {
      // Sampled requests renormalise without the banned tokens.
      if (std::isfinite(logits[index]) &&
          !IsBanned(static_cast<TokenId>(index)))
        visit(index, adjusted_at(index, penalty));
    }
  };
  const auto select_best = [&](std::size_t limit) {
    candidates.clear();
    candidates.reserve(limit);
    auto penalty = penalty_counts_.begin();
    const auto offer = [&](std::size_t index) {
      if (!std::isfinite(logits[index]) ||
          IsBanned(static_cast<TokenId>(index))) {
        return;
      }
      const Probability candidate{
          .token = static_cast<TokenId>(index),
          .value = adjusted_at(index, penalty),
      };
      if (candidates.size() < limit) {
        candidates.push_back(candidate);
        std::push_heap(candidates.begin(), candidates.end(),
                       IsBetterProbability);
      } else if (IsBetterProbability(candidate, candidates.front())) {
        std::pop_heap(candidates.begin(), candidates.end(),
                      IsBetterProbability);
        candidates.back() = candidate;
        std::push_heap(candidates.begin(), candidates.end(),
                       IsBetterProbability);
      }
    };
    for (std::size_t begin = 0; begin < logits.size(); begin += kSkipBlock) {
      const std::size_t end = std::min(begin + kSkipBlock, logits.size());
      while (penalty != penalty_counts_.end() && penalty->token < begin)
        ++penalty;
      // Once the heap is full, skip an unpenalized block whose largest logit
      // cannot beat the weakest kept entry. Every kept entry has a lower token
      // ID, so an equal later value loses the tie as well. NaN never raises the
      // block maximum and +inf keeps the block for the exact per-token path.
      if (candidates.size() == limit &&
          (penalty == penalty_counts_.end() || penalty->token >= end)) {
        const float maximum = BlockMaximum(logits.subspan(begin, end - begin));
        if (static_cast<double>(maximum) <= candidates.front().value)
          continue;
      }
      for (std::size_t index = begin; index < end; ++index)
        offer(index);
    }
    std::ranges::sort(candidates, IsBetterProbability);
  };
  const auto collect_all = [&]() {
    candidates.clear();
    candidates.reserve(logits.size());
    for_each_adjusted([&](std::size_t index, double adjusted) {
      candidates.push_back({
          .token = static_cast<TokenId>(index),
          .value = adjusted,
      });
    });
  };

  double full_softmax_sum = 0.0;
  bool has_full_softmax_sum = false;
  bool partition_top_p = false;
  if (config_.top_k > 0) {
    const std::size_t keep = std::min(
        logits.size(),
        std::max<std::size_t>(static_cast<std::size_t>(config_.top_k),
                              std::max<std::size_t>(config_.min_keep, 1)));
    select_best(keep);
  } else if (config_.top_p < 1.0F && logits.size() > 1024) {
    double maximum = -std::numeric_limits<double>::infinity();
    bool found = false;
    for_each_adjusted([&](std::size_t, double adjusted) {
      maximum = std::max(maximum, adjusted);
      found = true;
    });
    if (!found) {
      throw std::runtime_error("logit distribution contains no finite values");
    }
    for_each_adjusted([&](std::size_t, double adjusted) {
      full_softmax_sum += std::exp((adjusted - maximum) / config_.temperature);
    });
    if (!(full_softmax_sum > 0.0) || !std::isfinite(full_softmax_sum)) {
      throw std::runtime_error("logit softmax normalization failed");
    }
    has_full_softmax_sum = true;

    constexpr std::size_t initial_top_p_candidates = 256;
    const std::size_t initial_keep = std::min(
        logits.size(), std::max(initial_top_p_candidates,
                                std::max<std::size_t>(config_.min_keep, 1)));
    select_best(initial_keep);

    double selected_mass = 0.0;
    for (const auto& candidate : candidates) {
      selected_mass +=
          std::exp((candidate.value - maximum) / config_.temperature);
    }
    if (selected_mass < static_cast<double>(config_.top_p) * full_softmax_sum) {
      collect_all();
      partition_top_p = true;
    }
  } else {
    collect_all();
    std::ranges::sort(candidates, IsBetterProbability);
  }
  if (candidates.empty()) {
    throw std::runtime_error("logit distribution contains no finite values");
  }

  std::size_t keep = candidates.size();
  const std::size_t minimum = MinimumKept(config_, candidates.size());
  if (config_.top_p < 1.0F && keep > 1) {
    // When 256 candidates cannot cover the target, sort only the bands
    // needed to reach it. The total order includes the token id, so even
    // ties are accumulated in exactly the order of a full sort.
    std::size_t sorted = partition_top_p ? 0 : keep;
    const auto extend = [&]() {
      const auto end = std::min(keep, std::max<std::size_t>(4096, sorted * 4));
      auto rest = std::span(candidates).subspan(sorted);
      if (end < keep)
        std::ranges::nth_element(rest, rest.begin() + (end - sorted),
                                 IsBetterProbability);
      std::ranges::sort(rest.first(end - sorted), IsBetterProbability);
      sorted = end;
    };
    if (sorted == 0)
      extend();
    const double maximum = candidates.front().value;
    double sum = full_softmax_sum;
    if (!has_full_softmax_sum) {
      sum = 0.0;
      for (const auto& candidate : candidates) {
        sum += std::exp((candidate.value - maximum) / config_.temperature);
      }
    }
    const double target = static_cast<double>(config_.top_p) * sum;
    double cumulative = 0.0;
    std::size_t top_p_keep = 0;
    while (top_p_keep < keep) {
      if (top_p_keep == sorted)
        extend();
      cumulative += std::exp((candidates[top_p_keep].value - maximum) /
                             config_.temperature);
      ++top_p_keep;
      if (top_p_keep >= minimum && cumulative >= target) {
        break;
      }
    }
    keep = top_p_keep;
  }
  if (config_.min_p > 0.0F && keep > 1) {
    const double threshold = candidates.front().value +
                             static_cast<double>(config_.temperature) *
                                 std::log(static_cast<double>(config_.min_p));
    std::size_t min_p_keep = 0;
    while (min_p_keep < keep && candidates[min_p_keep].value >= threshold) {
      ++min_p_keep;
    }
    keep = std::min(keep, std::max(min_p_keep, minimum));
  }
  candidates.resize(keep);
  return candidates;
}

std::uint64_t NextRandom(std::uint64_t* state) {
  if (state == nullptr) {
    throw std::invalid_argument("sampling requires RNG state");
  }
  std::uint64_t value = *state;
  if (value == 0) {
    value = UINT64_C(0x9e3779b97f4a7c15);
  }
  value ^= value >> 12U;
  value ^= value << 25U;
  value ^= value >> 27U;
  *state = value;
  return value * UINT64_C(0x2545f4914f6cdd1d);
}

double Uniform(std::uint64_t* state) {
  const std::uint64_t value = NextRandom(state);
  return static_cast<double>(value >> 11U) * 0x1.0p-53;
}

TokenId SampleLogits(std::span<const float> logits, float temperature,
                     std::uint64_t* rng_state) {
  if (temperature > 0.0F && rng_state == nullptr) {
    throw std::invalid_argument("sampling requires RNG state");
  }
  SamplingConfig config;
  config.temperature = temperature;
  config.seed = 0;
  SamplerState sampler(config);
  if (rng_state != nullptr) {
    sampler.SetRngState(*rng_state);
  }
  const TokenId token = sampler.Sample(logits);
  if (rng_state != nullptr) {
    *rng_state = sampler.rng_state();
  }
  return token;
}

double TokenProbability(std::span<const float> logits, float temperature,
                        TokenId token) {
  if (token >= logits.size()) {
    throw std::out_of_range("sampled token exceeds target vocabulary");
  }
  SamplingConfig config;
  config.temperature = temperature;
  return BuildDistribution(logits, config).probability(token);
}

TokenId SampleResidual(std::span<const float> target_logits, float temperature,
                       std::span<const TokenId> candidate_ids,
                       std::span<const float> candidate_probabilities,
                       std::uint64_t* rng_state) {
  SamplingConfig config;
  config.temperature = temperature;
  return BuildDistribution(target_logits, config)
      .SampleResidual(candidate_ids, candidate_probabilities, rng_state);
}

}  // namespace superroc::sampling
