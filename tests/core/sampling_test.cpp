#include "src/core/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json_constraint.hpp"

namespace {

using superroc::sampling::CapturedTokenLogprobs;
using superroc::sampling::ConstraintVocabulary;
using superroc::sampling::JsonConstraint;
using superroc::sampling::LogitBias;
using superroc::sampling::PartialLogits;
using superroc::sampling::ReasoningBudget;
using superroc::sampling::ReasoningLoopGuard;
using superroc::sampling::ReasoningOpening;
using superroc::sampling::ReasoningWordBan;
using superroc::sampling::SamplerState;
using superroc::sampling::SamplingConfig;
using superroc::sampling::SamplingDistribution;
using superroc::sampling::TokenConstraint;
using superroc::sampling::TokenId;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
  }
}

// Greedy logits whose argmax is `winner`; token 3 stands for `</think>`.
std::vector<float> Logits(TokenId winner) {
  std::vector<float> logits(8, 0.0F);
  logits[winner] = 5.0F;
  return logits;
}

std::shared_ptr<const ReasoningBudget> Budget(
    std::size_t tokens, std::vector<TokenId> forced = {3},
    std::vector<TokenId> prompt = {}) {
  auto budget = std::make_shared<ReasoningBudget>();
  budget->tokens = tokens;
  budget->forced = std::move(forced);
  budget->ends = {3};
  budget->prompt = std::move(prompt);
  return budget;
}

void TestReasoningBudgetForcesTheEnd() {
  SamplingConfig config;
  config.reasoning_budget = Budget(2);
  SamplerState sampler(config);
  Expect(!config.can_use_unmodified_argmax(),
         "a budget keeps requests off the unmodified argmax path");
  Expect(!sampler.ForcedToken() && sampler.CanSelectArgmax(1) &&
             !sampler.NeedsConstraintMask(),
         "the budget does not restrict reasoning before it is spent");
  sampler.Accept(sampler.Sample(Logits(1)));
  sampler.Accept(sampler.Sample(Logits(2)));
  Expect(sampler.ForcedToken() == TokenId{3},
         "two reasoning tokens exhaust a budget of two");
  Expect(sampler.NeedsConstraintMask(),
         "GPU sampling paths defer the forced end to the host sampler");
  Expect(!sampler.CanSelectArgmax(1) && sampler.CanSelectArgmax(3),
         "only the reasoning end is a selectable argmax");
  Expect(sampler.Sample(Logits(1)) == 3 &&
             sampler.Distribution(Logits(1)).best_token() == 3,
         "sampling and distributions return the forced end");
  const std::vector<TokenId> ids{5, 3, 1};
  const std::vector<float> compact{1.0F, 0.0F, 2.0F};
  Expect(sampler.Distribution(compact, ids).best_token() == 1,
         "compact distributions index the forced end among their IDs");
  // An MTP draft shortlist may not contain the forced end. Its proposal then
  // follows the shortlist; target verification rejects it and emits the end.
  const std::vector<TokenId> shortlist{5, 4, 1};
  Expect(sampler.Distribution(compact, shortlist).best_token() == 2,
         "a shortlist without the forced end keeps its own distribution");
  auto copy = sampler;
  copy.Accept(3);
  Expect(!copy.ForcedToken() && !copy.NeedsConstraintMask() &&
             sampler.ForcedToken(),
         "copies advance independently, as speculative verification needs");
  Expect(copy.Sample(Logits(6)) == 6, "the answer is sampled normally");
  copy.ResetHistory({});
  Expect(!copy.ForcedToken(), "a restart resets the reasoning budget");
}

// A model that opens its reasoning itself with token 1; token 3 ends a block
// and {3, 2} also starts the next message.
void TestReasoningBudgetWaitsForTheModel() {
  auto budget = std::make_shared<ReasoningBudget>(*Budget(2, {3, 2}));
  budget->opening.tokens = {1};
  SamplingConfig config;
  config.reasoning_budget = budget;
  // The model wants to think (token 1) and would call a tool (token 7) next.
  std::vector<float> logits = Logits(1);
  logits[7] = 1.0F;
  const auto closes = [&logits](SamplerState& sampler) {
    for (const TokenId token : {TokenId{3}, TokenId{2}}) {
      if (sampler.ForcedToken() != token || sampler.Sample(logits) != token)
        return false;
      sampler.Accept(token);
    }
    return !sampler.ForcedToken().has_value();
  };
  SamplerState sampler(config);
  Expect(sampler.Sample(logits) == 1 && !sampler.ReasoningBanActive(),
         "the model may open its reasoning");
  Expect(!sampler.CanUseUnmodifiedArgmax() && sampler.FollowsReasoning(),
         "every token passes the sampler while the budget may still force");
  sampler.Accept(std::vector<TokenId>{2, 5, 5, 5, 5});
  Expect(!sampler.ForcedToken(), "nothing is counted before a block opens");
  sampler.Accept(std::vector<TokenId>{1, 5});
  Expect(!sampler.ForcedToken(), "the opening token itself does not count");
  sampler.Accept(5);
  auto copy = sampler;
  Expect(closes(sampler), "a spent budget closes the block");
  Expect(sampler.IsBanned(1) && !sampler.CanSelectArgmax(1) &&
             sampler.ReasoningBanActive() && sampler.Sample(logits) == 7 &&
             sampler.Distribution(logits).best_token() == 7,
         "then no block opens: the model takes its next choice");
  const std::vector<TokenId> ids{5, 1, 7};
  const std::vector<float> compact{0.0F, 5.0F, 1.0F};
  Expect(sampler.Distribution(compact, ids).best_token() == 2,
         "a draft shortlist skips the banned token too");
  config.temperature = 1.0F;
  config.seed = 7;
  SamplerState warm(config);
  warm.Accept(std::vector<TokenId>{1, 5, 5, 3, 2});
  bool opened = false;
  for (int draw = 0; draw < 200; ++draw)
    opened = opened || warm.Sample(logits) == 1;
  Expect(!opened, "sampling at a temperature never opens one either");
  config.temperature = 0.0F;
  sampler.Accept(std::vector<TokenId>{7, 5, 3, 2, 5});
  Expect(!sampler.ForcedToken() && sampler.IsBanned(1),
         "the rest of the reply is free, without another block");
  Expect(sampler.CanUseUnmodifiedArgmax() && !copy.CanUseUnmodifiedArgmax(),
         "and back on the raw path, where a ban is one lookup");
  Expect(!copy.IsBanned(1) && closes(copy) && copy.IsBanned(1),
         "a copy goes on by itself");
  SamplerState early(config);
  early.Accept(std::vector<TokenId>{1, 5, 3, 2});
  Expect(!early.IsBanned(1), "a block that ends by itself bans nothing");
  early.Accept(std::vector<TokenId>{1, 5});
  Expect(early.ForcedToken() == TokenId{3},
         "a second block goes on with what the first one left");
  Expect(closes(early) && early.IsBanned(1), "and is the last one");
  early.ResetHistory({});
  early.Accept(std::vector<TokenId>{1, 5});
  Expect(!early.ForcedToken() && !early.IsBanned(1),
         "a restart starts with the whole budget");
  auto off = std::make_shared<ReasoningBudget>(*budget);
  off->tokens = 0;
  config.reasoning_budget = off;
  SamplerState none(config);
  Expect(!none.ForcedToken() && !none.IsBanned(1),
         "thinking off waits for the block as well");
  none.Accept(std::vector<TokenId>{2, 1});
  Expect(closes(none) && none.IsBanned(1), "keeps it empty, and the only one");
}

// Tokens 1 and 2 are the opener, token 3 ends a thought, token 0 is blank.
std::shared_ptr<ReasoningBudget> OpenedBudget(std::size_t tokens,
                                              std::vector<TokenId> opener,
                                              bool leading_only) {
  auto budget = std::make_shared<ReasoningBudget>(*Budget(tokens));
  budget->opening.tokens = std::move(opener);
  budget->opening.leading_only = leading_only;
  budget->opening.blank = std::make_shared<std::vector<bool>>(
      std::vector<bool>{true, false, false, false, false, false, false, false});
  return budget;
}

// A family whose thought counts only as the first thing of the reply.
void TestReasoningBudgetLeadingThoughtOnly() {
  SamplingConfig config;
  for (const std::size_t tokens : {0U, 2U}) {
    config.reasoning_budget = OpenedBudget(tokens, {1}, true);
    SamplerState answer(config);
    answer.Accept(0);
    Expect(!answer.CanUseUnmodifiedArgmax() && !answer.IsBanned(1),
           "blank text in front does not decide how the reply starts");
    answer.Accept(5);
    Expect(answer.CanUseUnmodifiedArgmax() && !answer.FollowsReasoning() &&
               answer.IsBanned(1),
           "an answer first: no thought can follow and nothing is counted");
    answer.Accept(std::vector<TokenId>{5, 5, 5, 5, 5});
    Expect(!answer.ForcedToken(), "no end is forced into an answer");
    Expect(answer.Sample(Logits(1)) != 1 && answer.Sample(Logits(3)) != 3 &&
               answer.Sample(Logits(5)) == 5,
           "only the tags of a thought are out of reach");
    SamplerState thought(config);
    thought.Accept(std::vector<TokenId>{0, 0, 1});
    if (tokens == 0) {
      Expect(thought.ForcedToken() == TokenId{3},
             "thinking off closes the thought at once");
    } else {
      Expect(!thought.ForcedToken(), "a budget counts behind the opener");
      thought.Accept(std::vector<TokenId>{5, 5});
      Expect(thought.ForcedToken() == TokenId{3}, "and ends it when spent");
    }
    thought.Accept(3);
    Expect(thought.CanUseUnmodifiedArgmax() && thought.IsBanned(1) &&
               thought.IsBanned(3),
           "the answer runs free, without a second thought or its end");
  }
  SamplerState natural(config);
  natural.Accept(std::vector<TokenId>{1, 5});
  Expect(!natural.IsBanned(3), "a thought that runs may end");
  natural.Accept(3);
  Expect(natural.CanUseUnmodifiedArgmax() && natural.IsBanned(1),
         "a thought that ends by itself is the only one too");
  natural.Accept(std::vector<TokenId>{5, 5, 5, 5});
  Expect(!natural.ForcedToken(), "nothing is counted in the answer");
}

void TestReasoningBudgetOpenerOfSeveralTokens() {
  SamplingConfig config;
  config.reasoning_budget = OpenedBudget(1, {1, 2}, false);
  SamplerState sampler(config);
  sampler.Accept(std::vector<TokenId>{1, 5, 5, 2, 5, 5});
  Expect(!sampler.ForcedToken(), "half an opener opens nothing");
  sampler.Accept(std::vector<TokenId>{1, 1, 2});
  Expect(!sampler.ForcedToken(), "the opener is not counted");
  sampler.Accept(5);
  Expect(sampler.ForcedToken() == TokenId{3}, "the text behind it is");
  sampler.Accept(3);
  Expect(sampler.IsBanned(1) && !sampler.IsBanned(2),
         "the first token of the opener is out of reach afterwards");

  // A message header is ordinary text. Tokens: 1 "to", 2 "=self", 3 the end,
  // 4 "=", 5 a word, 6 "self", 7 the control token that closes a header, 8 one
  // that starts a message.
  auto header = OpenedBudget(1, {1, 2, 7}, false);
  auto words = std::make_shared<ReasoningOpening::Header>();
  words->text = "to=self|";
  words->named = 7;
  words->pieces = {{1, "to"}, {2, "=self"}, {4, "="}, {6, "self"}, {7, "|"}};
  words->text_start = 7;
  words->text_end = 3;
  header->opening.header = words;
  config.reasoning_budget = header;
  for (const std::vector<TokenId>& opener : {std::vector<TokenId>{1, 2, 7},
                                             {0, 1, 2, 7},
                                             {1, 4, 6, 7},
                                             {1, 4, 0, 6, 7},
                                             {1, 0, 2, 0, 7},
                                             {1, 5, 1, 1, 2, 7}}) {
    SamplerState reads(config);
    reads.Accept(opener);
    Expect(!reads.ForcedToken() && !reads.ReasoningBanActive(),
           "the header is not counted");
    reads.Accept(5);
    Expect(reads.ForcedToken() == TokenId{3}, "however it is written");
  }
  for (const std::vector<TokenId>& other :
       {std::vector<TokenId>{1, 5, 7}, {1, 4, 5, 7}, {2, 7}, {1, 2, 5}}) {
    SamplerState reads(config);
    reads.Accept(other);
    reads.Accept(5);
    Expect(!reads.ForcedToken() && !reads.IsBanned(2),
           "another header opens nothing");
  }
  // Behind the forced end the reply goes on with a header of the model's
  // choice, and a further thought is refused at the word that makes it one.
  SamplerState again(config);
  again.Accept(std::vector<TokenId>{1, 2, 7, 5, 3});
  Expect(!again.ForcedToken() && again.ReasoningBanActive() &&
             !again.IsBanned(1) && !again.IsBanned(2) && !again.IsBanned(6),
         "the words of the header alone mean nothing");
  again.Accept(1);
  Expect(again.IsBanned(2) && !again.IsBanned(4) && !again.IsBanned(5),
         "no further thought");
  const std::vector<float> logits{0, 1, 9, 1, 8, 3, 1, 1};
  Expect(again.Sample(logits) == 4, "the best other token is taken");
  again.Accept(std::vector<TokenId>{4, 0});
  Expect(again.IsBanned(6) && !again.IsBanned(5), "nor with other tokens");
  again.Accept(std::vector<TokenId>{5, 7, 5, 5});
  Expect(!again.ForcedToken() && !again.IsBanned(6), "the answer runs free");
  // Its words in a text are no header, however they are spelled.
  again.Accept(1);
  Expect(!again.IsBanned(2) && !again.ReasoningBanActive(), "to=self");
  again.Accept(std::vector<TokenId>{0, 4, 0});
  Expect(!again.IsBanned(6), "to = self");
  again.Accept(std::vector<TokenId>{6, 7, 5, 5});
  Expect(!again.ForcedToken(), "and open no thought");
  again.Accept(std::vector<TokenId>{8, 1});
  Expect(!again.IsBanned(2), "nor behind the start of a message in the text");
  again.Accept(std::vector<TokenId>{2, 7, 5});
  Expect(!again.ForcedToken(), "which is a quote and no message");
  again.Accept(std::vector<TokenId>{3, 8, 1});
  Expect(again.IsBanned(2), "the next message has a header again");
  // A tool whose name goes on behind the word can be called: the end of the
  // header is refused instead.
  auto whole = std::make_shared<ReasoningOpening::Header>(*words);
  whole->named = whole->text.size();
  header->opening.header = whole;
  SamplerState tool(config);
  tool.Accept(std::vector<TokenId>{1, 2, 7, 5, 3, 1});
  Expect(!tool.IsBanned(2), "the word may begin a longer name");
  SamplerState bare = tool;
  bare.Accept(2);
  Expect(bare.IsBanned(7) && !bare.IsBanned(5), "but not end the header");
  tool.Accept(std::vector<TokenId>{2, 5});
  Expect(!tool.IsBanned(7), "a longer name is no thought");
  tool.Accept(std::vector<TokenId>{7, 5, 5});
  Expect(!tool.ForcedToken(), "and is not counted");
  header->opening.header = words;
  // The loop guard closes a thought for good as well, with or without a budget.
  auto guard = std::make_shared<ReasoningLoopGuard>();
  guard->min_period = 1;
  guard->max_period = 1;
  guard->repeats = 3;
  guard->forced = {3};
  guard->ends = {3};
  guard->opening = header->opening;
  for (const bool budget : {false, true}) {
    SamplingConfig loops;
    loops.reasoning_loop_guard = guard;
    if (budget) {
      auto wide = std::make_shared<ReasoningBudget>(*header);
      wide->tokens = 100;
      loops.reasoning_budget = wide;
    }
    SamplerState looped(loops);
    looped.Accept(std::vector<TokenId>{1, 2, 7, 5, 3, 1});
    Expect(!looped.IsBanned(2), "a thought that ended itself may be followed");
    looped.Accept(std::vector<TokenId>{2, 7, 5, 5, 5});
    Expect(looped.ForcedToken() == TokenId{3}, "a loop is closed");
    looped.Accept(3);
    Expect(!looped.ForcedToken() && !looped.IsBanned(1) && !looped.IsBanned(2),
           "the next message is the model's");
    looped.Accept(1);
    Expect(looped.IsBanned(2) && !looped.IsBanned(4) && !looped.IsBanned(5) &&
               looped.ReasoningBanActive() && looped.FollowsReasoning(),
           "but no further thought");
    looped.Accept(std::vector<TokenId>{5, 7, 5, 5, 5, 5});
    looped.Accept(1);
    Expect(!looped.ForcedToken() && !looped.IsBanned(2) &&
               !looped.ReasoningBanActive(),
           "the answer runs free");
    looped.Accept(std::vector<TokenId>{3, 8, 1});
    Expect(looped.IsBanned(2), "the next header does not");
  }
  // The forced end may write a part of the next header itself.
  header->forced = {3, 1, 4};
  SamplerState open(config);
  open.Accept(std::vector<TokenId>{1, 2, 7, 5, 3, 1, 4});
  Expect(!open.ForcedToken() && open.IsBanned(6) && !open.IsBanned(5),
         "a header that is open already");
  // A budget of nothing.
  header->tokens = 0;
  SamplerState none(config);
  none.Accept(1);
  Expect(none.IsBanned(2) && !none.IsBanned(4), "no thought from the start");
  header->opening.in_message = true;
  SamplerState answer(config);
  answer.Accept(1);
  Expect(!answer.IsBanned(2) && !answer.ReasoningBanActive(),
         "a prompt that ends in the header of the answer");

  // Off for a leading thought with an opener of several tokens.
  config.reasoning_budget = OpenedBudget(0, {1, 2}, true);
  SamplerState off(config);
  off.Accept(1);
  Expect(!off.ForcedToken(), "the opener is written to its end");
  off.Accept(2);
  Expect(off.ForcedToken() == TokenId{3}, "then the thought is closed");
  SamplerState other(config);
  other.Accept(std::vector<TokenId>{1, 5});
  Expect(other.IsBanned(1) && other.CanUseUnmodifiedArgmax(),
         "a reply that leaves the opener half-way starts with its answer");

  // The line end that closes the header may come joined with the next one.
  auto lines = OpenedBudget(0, {1, 2}, true);
  lines->opening.blank = std::make_shared<const std::vector<bool>>(
      std::vector<bool>{false, false, true, false, false, true});
  config.reasoning_budget = lines;
  SamplerState joined(config);
  joined.Accept(std::vector<TokenId>{1, 5});
  Expect(joined.ForcedToken() == TokenId{3},
         "a header that ends in more white space is one as well");
}

// The loop guard and the word ban look at the thought only, also where the
// model opens it itself.
void TestReasoningGuardAndBanWaitForTheModel() {
  auto guard = std::make_shared<ReasoningLoopGuard>();
  guard->min_period = 1;
  guard->max_period = 2;
  guard->repeats = 3;
  guard->forced = {3};
  guard->ends = {3};
  guard->opening = OpenedBudget(0, {1}, true)->opening;
  auto ban = std::make_shared<ReasoningWordBan>();
  ban->banned.assign(8, false);
  ban->banned[6] = true;
  ban->ends = {3};
  ban->opening = guard->opening;
  SamplingConfig config;
  config.reasoning_loop_guard = guard;
  config.reasoning_word_ban = ban;
  SamplerState answer(config);
  Expect(!answer.IsBanned(6) && answer.FollowsReasoning(),
         "a word is banned in the thought, not before it");
  answer.Accept(std::vector<TokenId>{5, 5, 5, 5, 5, 5});
  Expect(!answer.ForcedToken() && !answer.IsBanned(6) &&
             !answer.FollowsReasoning(),
         "an answer that repeats itself is the model's own");
  SamplerState thought(config);
  thought.Accept(std::vector<TokenId>{0, 1});
  Expect(thought.IsBanned(6), "the ban starts with the thought");
  thought.Accept(std::vector<TokenId>{5, 5});
  Expect(!thought.ForcedToken(), "two copies are not a loop yet");
  thought.Accept(5);
  Expect(thought.ForcedToken() == TokenId{3} && thought.LoopGuardFired() &&
             thought.LoopGuardReasoningTokens() == 3,
         "the guard counts from the opener");
  thought.Accept(3);
  Expect(!thought.IsBanned(6) && thought.IsBanned(1) &&
             !thought.FollowsReasoning(),
         "a thought the guard closed is the last one");
  thought.Accept(std::vector<TokenId>(9, 5));
  Expect(!thought.ForcedToken(), "the answer is not scanned");
  auto copy = SamplerState(config);
  copy.Accept(1);
  const auto kept = copy;
  copy.Accept(std::vector<TokenId>{5, 5, 5});
  Expect(copy.ForcedToken() && !kept.ForcedToken() && kept.IsBanned(6),
         "a copy goes on by itself");
}

void TestEarlyEndAndNoBudget() {
  SamplingConfig config;
  config.reasoning_budget = Budget(4);
  SamplerState sampler(config);
  sampler.Accept(std::vector<TokenId>{1, 3, 1, 1, 1, 1});
  Expect(!sampler.ForcedToken() && sampler.CanUseUnmodifiedArgmax(),
         "a reasoning end within the budget closes the phase for good");
  SamplerState unlimited(SamplingConfig{});
  unlimited.Accept(std::vector<TokenId>(100, 1));
  Expect(!unlimited.ForcedToken(), "requests without a budget are unchanged");
  config.reasoning_budget = Budget(0);
  Expect(SamplerState(config).ForcedToken() == TokenId{3},
         "a zero budget closes reasoning immediately");
}

// Qwen as llama.cpp runs it: the prompt ends with "<think>\n", the forced end
// is "\n</think>" (tokens 4, 3) and token 7 (a tool call) also ends reasoning.
void TestReasoningBudgetMatchesLlamaCpp() {
  SamplingConfig config;
  for (const std::size_t tokens : {1U, 2U, 4U}) {
    config.reasoning_budget = Budget(tokens, {4, 3}, {4});
    SamplerState sampler(config);
    std::vector<TokenId> emitted;
    for (int step = 0; step < 8; ++step) {
      const auto token = sampler.Sample(Logits(1));
      sampler.Accept(token);
      emitted.push_back(token);
    }
    std::vector<TokenId> expected(tokens - 1, 1);
    expected.insert(expected.end(), {4, 3});
    expected.resize(8, 1);
    Expect(emitted == expected,
           "the prompt newline counts and the newline end is forced");
  }
  config.reasoning_budget = Budget(0, {4, 3}, {4});
  SamplerState zero(config);
  Expect(zero.ForcedToken() == TokenId{3},
         "a zero budget's prompt newline stands for the forced newline");
  zero.Accept(3);
  Expect(!zero.ForcedToken(), "the forced end completes reasoning");

  auto ending = std::make_shared<ReasoningBudget>(*Budget(2, {4, 3}));
  ending->ends.push_back(7);
  config.reasoning_budget = ending;
  SamplerState tool(config);
  tool.Accept(7);
  tool.Accept(std::vector<TokenId>(4, 1));
  Expect(!tool.ForcedToken(), "a tool call ends reasoning before the budget");

  // Token 5 ends inside a UTF-8 character and token 6 completes it.
  auto utf8 = std::make_shared<ReasoningBudget>(*Budget(2));
  utf8->partial_utf8 = std::make_shared<std::vector<bool>>(
      std::vector<bool>{false, false, false, false, false, true, false, false});
  config.reasoning_budget = utf8;
  SamplerState split(config);
  split.Accept(std::vector<TokenId>{1, 5, 5});
  Expect(!split.ForcedToken(), "a spent budget waits for a whole character");
  split.Accept(6);
  Expect(split.ForcedToken() == TokenId{3},
         "the end is forced after the character completes");
}

void TestReasoningBudgetKeepsLiteralAnswer() {
  SamplingConfig config;
  config.reasoning_budget = Budget(2, {4, 3}, {4});
  for (const bool natural_end : {false, true}) {
    SamplerState sampler(config);
    if (natural_end) {
      sampler.Accept(3);
    } else {
      sampler.Accept(std::vector<TokenId>{1, 4, 3});
    }
    // Token 0 stands for a literal <think> inside answer/tool data. SuperROC's
    // framing recognizes reasoning markup only in the initial phase.
    sampler.Accept(std::vector<TokenId>{6, 0, 1, 2, 1, 2, 1, 2});
    Expect(!sampler.ForcedToken() && sampler.Sample(Logits(6)) == 6,
           "literal answer tokens must not restart a completed budget");
  }

  const std::vector<TokenId> thinking{1};
  Expect(superroc::sampling::BuildDistribution(Logits(1), config, {}, thinking)
                 .best_token() == 4,
         "distribution construction enforces an exhausted reasoning budget");
  const std::vector<TokenId> answer{1, 4, 3, 6, 0, 1, 2};
  Expect(superroc::sampling::BuildDistribution(Logits(1), config, {}, answer)
                 .best_token() == 1,
         "distribution construction preserves literal answer content");
}

// With a tool or format grammar, the forced end must be a legal grammar step
// and the answer after it stays constrained.
std::shared_ptr<const ReasoningLoopGuard> Guard(
    std::uint32_t min_period, std::uint32_t max_period, std::uint32_t repeats,
    std::vector<TokenId> forced = {3}, std::vector<TokenId> ends = {3}) {
  auto guard = std::make_shared<ReasoningLoopGuard>();
  guard->min_period = min_period;
  guard->max_period = max_period;
  guard->repeats = repeats;
  guard->forced = std::move(forced);
  guard->ends = std::move(ends);
  // No partial_utf8 table: every token completes its character, so a found
  // loop forces immediately.
  return guard;
}

// Twenty distinct tokens: no period below 20 divides the stream, so only a
// period-20 check can match it.
std::vector<TokenId> TwentyBlock() {
  std::vector<TokenId> block;
  for (TokenId token = 10; token < 30; ++token)
    block.push_back(token);
  return block;
}

void TestLoopGuardFiresOnThirdCopy() {
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3);
  SamplerState sampler(config);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "the guard is quiet before any reasoning token");
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 2; ++copy)
    sampler.Accept(block);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "two copies are not a loop");
  for (std::size_t i = 0; i + 1 < block.size(); ++i)
    sampler.Accept(block[i]);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "an incomplete third copy does not fire");
  sampler.Accept(block.back());
  Expect(sampler.ForcedToken() == TokenId{3}, "the third copy fires the guard");
  Expect(sampler.LoopGuardFired() && sampler.LoopGuardPeriod() == 20 &&
             sampler.LoopGuardRepeats() == 3 &&
             sampler.LoopGuardReasoningTokens() == 60,
         "the firing latches the period, repeats and token count");
}

// A block of `size` distinct tokens repeated three times fires a 16:512:3
// guard exactly on the last token of the third copy, for periods across the
// whole range (an early version checked only the low periods each token).
void TestLoopGuardFiresAtLongPeriods() {
  for (const std::uint32_t size : {41u, 42u, 64u, 300u, 512u}) {
    SamplingConfig config;
    config.reasoning_loop_guard = Guard(16, 512, 3);
    SamplerState sampler(config);
    std::vector<TokenId> block;
    for (TokenId token = 1000; token < 1000 + size; ++token)
      block.push_back(token);
    for (int copy = 0; copy < 2; ++copy)
      sampler.Accept(block);
    for (std::size_t i = 0; i + 1 < block.size(); ++i)
      sampler.Accept(block[i]);
    Expect(!sampler.ForcedToken(),
           "an incomplete third long copy does not fire");
    sampler.Accept(block.back());
    Expect(sampler.ForcedToken() == TokenId{3} &&
               sampler.LoopGuardPeriod() == size,
           "a long period fires on its third copy");
  }
}

void TestLoopGuardCopiesCarryState() {
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3);
  SamplerState sampler(config);
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 2; ++copy)
    sampler.Accept(block);
  SamplerState twin(sampler);
  SamplerState assigned;
  assigned = sampler;
  for (std::size_t i = 0; i < block.size(); ++i) {
    sampler.Accept(block[i]);
    twin.Accept(block[i]);
    assigned.Accept(block[i]);
    const bool last = i + 1 == block.size();
    Expect(!sampler.ForcedToken() == !last, "the original fires on time");
    Expect((twin.ForcedToken() == TokenId{3}) == last,
           "a copied sampler fires in step");
    Expect((assigned.ForcedToken() == TokenId{3}) == last,
           "an assigned sampler fires in step");
  }
  Expect(sampler.LoopGuardPeriod() == 20 && twin.LoopGuardPeriod() == 20 &&
             assigned.LoopGuardPeriod() == 20,
         "the period latch survives copies");
}

void TestLoopGuardIgnoresCorruptedCopy() {
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3);
  SamplerState sampler(config);
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 2; ++copy)
    sampler.Accept(block);
  auto corrupted = block;
  corrupted[7] = 100;
  sampler.Accept(corrupted);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "one changed token in the third copy is not a loop");
  // A fourth clean copy still holds the corrupted token in every period-20
  // window, so nothing fires.
  sampler.Accept(block);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "the corrupted token keeps later windows from matching");
}

void TestLoopGuardHonoursMinPeriod() {
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3);
  SamplerState sampler(config);
  std::vector<TokenId> block;
  for (TokenId token = 10; token < 20; ++token)
    block.push_back(token);
  for (int copy = 0; copy < 3; ++copy)
    sampler.Accept(block);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "a period-10 loop is below the minimum period");
}

void TestLoopGuardForcesEndThenAnswers() {
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3, {4, 3});
  SamplerState sampler(config);
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 3; ++copy)
    sampler.Accept(block);
  Expect(sampler.ForcedToken() == TokenId{4}, "the forced end comes first");
  Expect(sampler.NeedsConstraintMask(),
         "GPU sampling paths defer the forced end to the host sampler");
  Expect(sampler.CanSelectArgmax(4) && !sampler.CanSelectArgmax(1),
         "only the forced token is a selectable argmax");
  Expect(sampler.Sample(Logits(1)) == 4 &&
             sampler.Distribution(Logits(1)).best_token() == 4,
         "sampling and distributions return the forced end");
  sampler.Accept(4);
  Expect(sampler.ForcedToken() == TokenId{3}, "the end emits in order");
  sampler.Accept(3);
  Expect(!sampler.ForcedToken(), "the sequence ends after the forced tokens");
  Expect(sampler.LoopGuardFired(), "the firing latches for the request log");
  for (int copy = 0; copy < 3; ++copy)
    sampler.Accept(block);
  Expect(!sampler.ForcedToken(),
         "the answer tokens are not scanned, even when they repeat");
}

// A drafted step hands over several tokens at once. The guard can fire on any
// of them; those behind it were not forced and must not use up the end.
void TestForcedEndSurvivesTheRestOfAStep() {
  const auto block = TwentyBlock();
  std::vector<TokenId> step;
  for (int copy = 0; copy < 4; ++copy)
    step.insert(step.end(), block.begin(), block.end());
  for (const std::size_t extra : {0U, 1U, 5U, 19U}) {
    SamplingConfig config;
    config.reasoning_loop_guard = Guard(16, 512, 3, {4, 3});
    SamplerState sampler(config);
    sampler.Accept(std::span(step).first(60 + extra));
    Expect(sampler.LoopGuardFired() && sampler.ForcedToken() == TokenId{4},
           "tokens behind the firing do not count as the forced end");
    sampler.Accept(4);
    Expect(sampler.ForcedToken() == TokenId{3}, "the end emits in order");
    sampler.Accept(3);
    Expect(!sampler.ForcedToken(), "and then the answer is free");
  }
  // Those tokens may hold the first forced one: it does not count alone.
  {
    SamplingConfig config;
    config.reasoning_loop_guard = Guard(16, 512, 3, {10, 3});
    SamplerState sampler(config);
    sampler.Accept(std::span(step).first(62));
    Expect(sampler.ForcedToken() == TokenId{10},
           "a sequence the model did not finish starts over");
  }
  // An end that starts the forced header (`<|eom|>` ... `to=user`), and the
  // model goes on to a tool call instead: its own header stands.
  {
    SamplingConfig config;
    config.reasoning_loop_guard = Guard(16, 512, 3, {3, 4, 5, 6});
    SamplerState sampler(config);
    sampler.Accept(std::span(step).first(60));
    sampler.Accept(std::vector<TokenId>{3, 4, 5, 9});
    Expect(!sampler.ForcedToken(), "a natural exit is not patched up");
  }
  // The model ended its reasoning itself within that step.
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3, {4, 3});
  SamplerState sampler(config);
  sampler.Accept(std::span(step).first(62));
  sampler.Accept(3);
  Expect(!sampler.ForcedToken(), "a natural end leaves nothing to force");
}

void TestLoopGuardEndsNaturally() {
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3);
  SamplerState sampler(config);
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 2; ++copy)
    sampler.Accept(block);
  sampler.Accept(3);
  for (int copy = 0; copy < 3; ++copy)
    sampler.Accept(block);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "a reasoning end before any loop stops guarding for good");
}

void TestLoopGuardUnsetIsUnchanged() {
  SamplerState sampler(SamplingConfig{});
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 3; ++copy)
    sampler.Accept(block);
  Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
         "an unset guard never reports a forced token");
  auto copy = sampler;
  copy.Accept(block);
  Expect(!copy.ForcedToken() && !copy.LoopGuardFired(),
         "copies of an unguarded sampler stay unguarded");
}

void TestLoopGuardWithBudget() {
  // The budget fires first: two reasoning tokens spend a budget of two.
  {
    SamplingConfig config;
    config.reasoning_budget = Budget(2);
    config.reasoning_loop_guard = Guard(16, 512, 3);
    SamplerState sampler(config);
    sampler.Accept(1);
    sampler.Accept(2);
    Expect(sampler.ForcedToken() == TokenId{3}, "the budget spends first");
    sampler.Accept(3);
    Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
           "the budget's end disarms the guard");
    const auto block = TwentyBlock();
    for (int copy = 0; copy < 3; ++copy)
      sampler.Accept(block);
    Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired(),
           "a later repeat does not fire after the budget won");
  }
  // The guard fires first: a loop at token 60 of a budget of 1000.
  {
    SamplingConfig config;
    config.reasoning_budget = Budget(1000);
    config.reasoning_loop_guard = Guard(16, 512, 3);
    SamplerState sampler(config);
    const auto block = TwentyBlock();
    for (int copy = 0; copy < 3; ++copy)
      sampler.Accept(block);
    Expect(sampler.ForcedToken() == TokenId{3}, "the guard fires first");
    Expect(sampler.LoopGuardFired(), "the guard's firing latches");
    sampler.Accept(3);
    Expect(!sampler.ForcedToken(),
           "the forced end completes and the budget stays down");
    for (int round = 0; round < 100; ++round)
      sampler.Accept(std::vector<TokenId>(10, 6));
    Expect(!sampler.ForcedToken(),
           "a lingering budget cannot spend mid-answer after the guard won");
  }
}

// The answer watch is the guard's other reason to end a thought. Tokens 10 to
// 15 spell statements, the others say nothing.
std::shared_ptr<const ReasoningLoopGuard> AnswerGuard(
    std::uint32_t times, std::uint32_t gap, std::uint32_t max_period = 0,
    std::vector<TokenId> forced = {4, 3}) {
  auto guard = std::make_shared<ReasoningLoopGuard>(*Guard(
      max_period == 0 ? 0 : 1, max_period, max_period == 0 ? 0 : 3, forced));
  guard->answer = {.times = times, .gap = gap};
  auto texts = std::make_shared<superroc::sampling::TokenTexts>();
  for (const std::string_view text :
       {"", "", "", "", "", "", "", "", "", "", "The answer", " is", " B", ". ",
        " C", "\xCF"})
    texts->Add(text);
  guard->texts = texts;
  return guard;
}

void TestAnswerWatchEndsTheThought() {
  const std::vector<TokenId> say = {10, 11, 12, 13};
  SamplingConfig config;
  config.reasoning_loop_guard = AnswerGuard(3, 5);
  config.Validate();
  Expect(config.can_use_unmodified_argmax(),
         "the watch leaves a request on the fast argmax path");
  SamplerState sampler(config);
  Expect(sampler.FollowsReasoning(), "a step of several tokens is looked at");
  sampler.Accept(say);
  sampler.Accept(say);
  sampler.Accept(std::span(say).first(3));
  Expect(!sampler.ForcedToken(), "a statement is known behind its end");
  auto copy = sampler;
  sampler.Accept(13);
  Expect(sampler.ForcedToken() == TokenId{4} && sampler.AnswerWatchFired() &&
             !sampler.LoopGuardFired() &&
             sampler.LoopGuardReasoningTokens() == 12,
         "the third statement ends the thought, and the reason is told");
  sampler.Accept(std::vector<TokenId>{4, 3});
  for (int i = 0; i < 4; ++i)
    sampler.Accept(say);
  Expect(!sampler.ForcedToken() && !sampler.FollowsReasoning(),
         "nobody reads the answer behind it");
  copy.Accept(1);
  Expect(!copy.ForcedToken(), "a copy goes on from where it was made");
  copy.Accept(13);
  Expect(copy.ForcedToken() == TokenId{4}, "and counts what it had read");

  // Another answer in between, and a thought that the model ends itself.
  sampler.ResetHistory({});
  sampler.Accept(say);
  sampler.Accept(say);
  sampler.Accept(std::vector<TokenId>{10, 11, 14, 13});
  sampler.Accept(say);
  sampler.Accept(say);
  Expect(!sampler.ForcedToken(), "another answer starts the count again");
  sampler.Accept(3);
  sampler.Accept(say);
  Expect(!sampler.ForcedToken() && !sampler.AnswerWatchFired(),
         "a thought that ended is not watched any more");
}

void TestWholeNumberWatchAcrossTokens() {
  auto guard = std::make_shared<ReasoningLoopGuard>(*AnswerGuard(2, 0));
  auto texts = std::make_shared<superroc::sampling::TokenTexts>();
  for (const auto text :
       {"", "", "", "", "", "answer is 12", ":", "45. ", "50. ", " minutes."})
    texts->Add(text);
  guard->texts = texts;
  SamplingConfig config;
  config.reasoning_loop_guard = guard;
  config.Validate();
  SamplerState sampler(config);
  sampler.Accept(std::vector<TokenId>{5, 6, 7, 5, 6});
  Expect(!sampler.ForcedToken(), "wait for the rest of the time");
  sampler.Accept(8);
  Expect(!sampler.AnswerWatchFired(), "12:45 and 12:50 disagree");
  sampler.Accept(std::vector<TokenId>{5, 9, 5, 9});
  Expect(sampler.AnswerWatchFired() && sampler.ForcedToken() == TokenId{4},
         "two later whole numbers still end the thought");
}

void TestReasoningDecider() {
  using superroc::ReasoningDecider;
  using superroc::sampling::ReasoningAnswerRule;
  // A complete choice in one piece and an ambiguous A split across pieces.
  auto texts = std::make_shared<superroc::sampling::TokenTexts>();
  texts->Add("Answer: B." + std::string(200, ' '));
  texts->Add("The draft answer: A");
  texts->Add("\n  ");
  texts->Add("</think>");
  texts->Add("Enough.");
  texts->Add("small step may suffice. " + std::string(200, ' '));
  texts->Add("We can check it. " + std::string(200, ' '));
  texts->Add("is correct. " + std::string(200, ' '));
  texts->Add("Incor");
  texts->Add("rect an");
  texts->Add("swer: B");
  texts->Add("." + std::string(200, ' '));
  const auto alternate = static_cast<TokenId>(texts->size());
  texts->Add("Answer: C." + std::string(200, ' '));
  const auto question = static_cast<TokenId>(texts->size());
  texts->Add("Answer: B?");
  const auto config = [&](ReasoningDecider mode) {
    auto guard = std::make_shared<ReasoningLoopGuard>(*Guard(0, 0, 0, {4, 3}));
    guard->texts = texts;
    guard->answer = {.times = 2,
                     .gap = 200,
                     .kinds = ReasoningAnswerRule::kLetters,
                     .decider = mode,
                     .choices = 3};
    SamplingConfig result;
    result.reasoning_loop_guard = guard;
    result.Validate();
    return result;
  };
  for (const auto mode :
       {ReasoningDecider::kObserve, ReasoningDecider::kClose}) {
    SamplerState prefix(config(mode));
    prefix.Accept(std::vector<TokenId>{0, 0});
    auto fork = prefix;
    fork.Accept(std::vector<TokenId>{8, 9, 10, 11, 0});
    Expect(!fork.decider().choice_at && !fork.ForcedToken(),
           "a split rejection cannot end the speculative thought");
    prefix.Accept(0);
    Expect(prefix.decider().choice_at == 3 &&
               prefix.ForcedToken().has_value() ==
                   (mode == ReasoningDecider::kClose),
           "a speculative rejection leaves the original choice intact");
    SamplerState articles(config(mode));
    articles.Accept(std::vector<TokenId>{1, 2, 5, 1, 2, 5, 1, 2});
    Expect(!articles.ForcedToken() && !articles.decider().choice_at,
           "indentation after A must wait for the next word");
    articles.Accept(5);
    Expect(!articles.ForcedToken() && !articles.decider().choice_at,
           "a wrapped indefinite article is not a repeated choice");
    SamplerState ambiguous(config(mode));
    ambiguous.Accept(std::vector<TokenId>{1, 2, 6, 1, 2, 6, 1, 2, 6});
    Expect(!ambiguous.ForcedToken() && !ambiguous.decider().choice_at,
           "an unrelated next sentence is not an endorsement");
    SamplerState choices(config(mode));
    choices.Accept(std::vector<TokenId>{1, 2, 7, 1, 2, 7, 1, 2, 7});
    Expect(choices.decider().choice_at == 9 &&
               choices.ForcedToken().has_value() ==
                   (mode == ReasoningDecider::kClose),
           "an actual choice A counts once the clause confirms it");
  }
  SamplerState observe(config(ReasoningDecider::kObserve));
  SamplerState active(config(ReasoningDecider::kClose));
  const std::vector<TokenId> three{0, 0, 0};
  observe.Accept(three);
  auto rejected = active;
  rejected.Accept(three);
  Expect(observe.decider().choice_peak == 3 &&
             !observe.decider().choice_changed &&
             observe.decider().choice_at == 3 && !observe.ForcedToken() &&
             !observe.decider().choice_closed && !observe.AnswerWatchFired(),
         "observation reports a choice and leaves the draw alone");
  Expect(!rejected.decider().choice_peak &&
             !rejected.decider().choice_changed &&
             rejected.ForcedToken() == 4 && rejected.decider().choice_closed &&
             !rejected.AnswerWatchFired() && !rejected.LoopGuardFired() &&
             !active.ForcedToken() && !active.decider().choice_at,
         "a speculative copy never publishes a decision to the source");
  active.Accept(three);
  active.Accept(4);
  Expect(active.ForcedToken() == 3, "choice forces the whole closing sequence");
  active.Accept(3);
  active.Accept(three);
  Expect(!active.ForcedToken() && !active.FollowsReasoning(),
         "the answer is not scanned");
  active.ResetHistory(three);
  Expect(!active.decider().choice_at && !active.decider().choice_closed,
         "prompt tokens never enter the classifier");
  observe.Accept(std::vector<TokenId>{alternate, 3, alternate});
  Expect(
      observe.decider().choice_peak == 3 && !observe.decider().choice_changed,
      "observation stops at the first signal");
  observe.ResetHistory(three);
  observe.Accept(question);
  Expect(!observe.decider().choice_peak && !observe.decider().choice_changed,
         "reset clears the summary and questions are not statements");
  observe.ResetHistory({});
  observe.Accept(std::vector<TokenId>{0, 0});
  auto fork = observe;
  fork.Accept(std::vector<TokenId>{alternate, 3, 0, 0, 0});
  Expect(fork.decider().choice_peak == 2 && fork.decider().choice_changed &&
             !fork.decider().choice_at && !fork.ForcedToken() &&
             !observe.decider().choice_changed,
         "a switch preserves the peak across a natural end only in the copy");
  fork.ResetHistory({});
  Expect(!fork.decider().choice_peak && !fork.decider().choice_changed,
         "a new request inherits neither observation");
  auto limited = config(ReasoningDecider::kClose);
  limited.reasoning_budget = Budget(2);
  SamplerState budget(limited);
  budget.Accept(std::vector<TokenId>{0, 0});
  Expect(budget.ReasoningBudgetFired() && !budget.decider().choice_at,
         "a shorter budget wins");
  limited = config(ReasoningDecider::kObserve);
  limited.reasoning_budget = Budget(2);
  SamplerState cut(limited);
  cut.Accept(std::vector<TokenId>{0, alternate, 3});
  Expect(cut.ReasoningBudgetFired() && cut.decider().choice_peak == 1 &&
             !cut.decider().choice_changed && !cut.decider().choice_at,
         "only cues read before the budget took over are reported");
}

void TestDeciderLoops() {
  using superroc::ReasoningDecider;
  const auto block = TwentyBlock();
  for (const auto mode : {ReasoningDecider::kOff, ReasoningDecider::kObserve,
                          ReasoningDecider::kLoops}) {
    SamplingConfig config;
    if (mode != ReasoningDecider::kOff) {
      auto guard = std::make_shared<ReasoningLoopGuard>(*Guard(16, 256, 4));
      guard->answer.decider = mode;
      config.reasoning_loop_guard = guard;
    }
    config.Validate();
    SamplerState sampler(config);
    for (int i = 0; i < 3; ++i)
      sampler.Accept(block);
    Expect(!sampler.ForcedToken() && !sampler.decider().stalled_at,
           "a repeated span alone never closes the thought");
    sampler.Accept(block);
    const auto report = sampler.decider();
    const bool enabled = mode != ReasoningDecider::kOff;
    Expect(!report.choice_peak && !report.choice_changed &&
               report.repeated_at == (enabled ? 40U : 0U) &&
               report.stalled_at == (enabled ? 80U : 0U) &&
               report.period == (enabled ? 20U : 0U),
           "a pair and a stalled run have separate observations");
    const bool fire = mode == ReasoningDecider::kLoops;
    Expect(sampler.LoopGuardFired() == fire &&
               (sampler.ForcedToken() == 3) == fire,
           "only opt-in loop intervention closes a pathological thought");
    sampler.Accept(3);
    for (int i = 0; i < 5; ++i)
      sampler.Accept(block);
    Expect(!sampler.ForcedToken(), "legitimate repetition in a reply is free");
  }
}

void TestGreedyBlockGuard() {
  using superroc::ReasoningDecider;
  SamplingConfig config;
  Expect(!SamplerState(config).LoopGuardCanForce(), "unguarded greedy block");
  auto guard = std::make_shared<ReasoningLoopGuard>(*Guard(16, 256, 4, {4, 3}));
  guard->answer.decider = ReasoningDecider::kObserve;
  config.reasoning_loop_guard = guard;
  Expect(!SamplerState(config).LoopGuardCanForce(), "observe keeps drafting");

  guard->answer.decider = ReasoningDecider::kLoops;
  auto partial = std::make_shared<std::vector<bool>>(30, false);
  (*partial)[29] = true;
  guard->partial_utf8 = partial;
  SamplerState sampler(config);
  for (int copy = 0; copy < 2; ++copy) {
    Expect(!sampler.LoopGuardCanForce(), "a guard far from its end is calm");
    sampler.Accept(TwentyBlock());
  }
  sampler.Accept(TwentyBlock());
  Expect(sampler.LoopGuardCanForce() && !sampler.ForcedToken(),
         "near the end of a loop it can force a row of a greedy block");
  sampler.Accept(TwentyBlock());
  Expect(sampler.decider().stalled_at == 80 && !sampler.ForcedToken() &&
             sampler.LoopGuardCanForce(),
         "a pending end waits for a complete character");
  sampler.Accept(6);
  Expect(sampler.LoopGuardCanForce() && sampler.ForcedToken() == 4 &&
             !sampler.CanSelectArgmax(5),
         "a draft cannot replace the forced end");
  sampler.Accept(4);
  Expect(sampler.LoopGuardCanForce() && sampler.ForcedToken() == 3,
         "the rest of the forced end stays guarded");
  sampler.Accept(3);
  Expect(!sampler.LoopGuardCanForce(), "the answer can draft again");
}

// The server's own guard: a short block repeats more often, a line of signs
// never counts, and the guard says in time that it is about to act.
void TestOwnLoopGuard() {
  auto guard = std::make_shared<ReasoningLoopGuard>(*Guard(1, 512, 4));
  guard->least_tokens = 128;
  auto marks = std::make_shared<std::vector<bool>>(700, false);
  (*marks)[8] = (*marks)[9] = true;
  guard->marks = marks;
  SamplingConfig config;
  config.reasoning_loop_guard = guard;
  config.Validate();
  const auto fires_after = [&](const std::vector<TokenId>& block) {
    SamplerState sampler(config);
    for (TokenId lead = 100; lead < 160; ++lead)
      sampler.Accept(lead);
    std::size_t calm = 0;
    for (std::size_t count = 1; count <= 3000; ++count) {
      const bool near = sampler.LoopGuardCanForce();
      sampler.Accept(block[(count - 1) % block.size()]);
      if (!near)
        calm = count;
      if (sampler.LoopGuardFired()) {
        Expect(count - calm >= 31, "a block of 32 tokens sees it coming");
        return count;
      }
    }
    return std::size_t{0};
  };
  std::vector<TokenId> forty(40), long_block(512);
  std::iota(forty.begin(), forty.end(), 200);
  std::iota(long_block.begin(), long_block.end(), 180);
  Expect(fires_after({11}) == 128, "one token 128 times");
  Expect(fires_after({11, 12, 13}) == 129, "three tokens 43 times");
  Expect(fires_after(forty) == 160, "forty tokens four times");
  Expect(fires_after(long_block) == 2048, "the longest block four times");
  Expect(fires_after({8}) == 0 && fires_after({8, 9}) == 0,
         "drawn lines are no loop");
  Expect(fires_after({8, 11}) == 128, "signs between words are");
}

// A matching last token is only a candidate. A shorter false period must
// not hide the full one, including after an earlier abandoned pair.
void TestDeciderPeriodSearch() {
  using superroc::ReasoningDecider;
  for (const auto mode :
       {ReasoningDecider::kObserve, ReasoningDecider::kLoops}) {
    auto guard = std::make_shared<ReasoningLoopGuard>(*Guard(2, 5, 4));
    guard->answer.decider = mode;
    SamplingConfig config;
    config.reasoning_loop_guard = guard;
    SamplerState state(config);
    state.Accept(std::vector<TokenId>{9, 8, 9, 8, 100});
    Expect(state.decider().repeated_at == 4 && !state.ForcedToken(),
           "an early pair is observed without forcing");
    const std::vector<TokenId> block{10, 11, 12, 13, 12};
    for (int i = 0; i < 3; ++i)
      state.Accept(block);
    state.Accept(std::span(block).first(4));
    auto other = state;
    other.Accept(14);
    Expect(!other.decider().stalled_at && !other.ForcedToken(),
           "a speculative mismatch is not a full run");
    state.Accept(12);
    const auto report = state.decider();
    Expect(report.repeated_at == 4 && report.stalled_at == 25 &&
               report.period == 5 &&
               state.ForcedToken().has_value() ==
                   (mode == ReasoningDecider::kLoops),
           "a false period two cannot mask a period five run");

    auto pair = std::make_shared<ReasoningLoopGuard>(*Guard(1, 4, 2));
    pair->answer.decider = mode;
    config.reasoning_loop_guard = pair;
    SamplerState twice(config);
    twice.Accept(std::vector<TokenId>{21, 22, 23, 24, 21, 22, 23, 24});
    Expect(twice.decider().repeated_at == 8 &&
               twice.decider().stalled_at == 8 && twice.decider().period == 4,
           "two repeats can produce both events on the same token");
  }
}

void TestDeciderLongHistory() {
  using superroc::ReasoningDecider;
  for (unsigned period : {1U, 16U, 64U, 256U}) {
    for (unsigned offset : {0U, 1U, 255U, 256U, 257U}) {
      auto guard =
          std::make_shared<ReasoningLoopGuard>(*Guard(period, period, 4));
      guard->answer.decider = ReasoningDecider::kObserve;
      SamplingConfig config;
      config.reasoning_loop_guard = guard;
      SamplerState sampler(config);
      const auto length = 4096 + offset;
      for (unsigned i = 0; i < length; ++i)
        sampler.Accept(static_cast<TokenId>(10000 + i));
      Expect(!sampler.decider().repeated_at, "unique prefix never repeats");
      for (unsigned i = 0; i < 4 * period - 1; ++i)
        sampler.Accept(static_cast<TokenId>(20 + i % period));
      SamplerState fork(sampler);
      fork.Accept(9000);
      Expect(!fork.decider().stalled_at, "different tail breaks the loop");
      sampler.Accept(static_cast<TokenId>(19 + period));
      Expect(sampler.decider().repeated_at == length + 2 * period &&
                 sampler.decider().stalled_at == length + 4 * period &&
                 sampler.decider().period == period && !sampler.ForcedToken(),
             "history compaction preserves exact pair and stall positions");
    }
  }
}

void TestDeciderSkipsJsonData() {
  using superroc::ReasoningDecider;
  const std::vector<std::string> pieces{R"({"data":[)", "0,", "0]}", "</think>",
                                        ""};
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::Object();
  binding->vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == 4};
      });
  for (auto mode : {ReasoningDecider::kLoops, ReasoningDecider::kObserve}) {
    auto guard = std::make_shared<ReasoningLoopGuard>(*Guard(16, 256, 4));
    guard->answer.decider = mode;
    SamplingConfig config;
    config.reasoning_loop_guard = guard;
    config.constraint = binding;
    SamplerState sampler(config);
    sampler.Accept(0);
    sampler.Accept(std::vector<TokenId>(64, 1));
    Expect(!sampler.ForcedToken() && !sampler.LoopGuardFired() &&
               !sampler.decider().repeated_at && !sampler.decider().stalled_at,
           "a repeated array is data even when a decider was requested");
    Expect(sampler.Sample(Logits(2)) == 2, "the array can finish normally");
    sampler.Accept(2);
    Expect(sampler.Sample(Logits(4)) == 4, "the complete object may stop");
  }
}

void TestAnswerWatchBesideTheOthers() {
  const std::vector<TokenId> say = {10, 11, 12, 13};
  // A character that is not complete is finished first.
  auto guard = std::make_shared<ReasoningLoopGuard>(*AnswerGuard(2, 0));
  auto partial = std::make_shared<std::vector<bool>>(20, false);
  (*partial)[13] = true;
  guard->partial_utf8 = partial;
  SamplingConfig config;
  config.reasoning_loop_guard = guard;
  SamplerState cut(config);
  cut.Accept(say);
  cut.Accept(say);
  Expect(!cut.ForcedToken() && !cut.AnswerWatchFired(),
         "no end is forced into a character");
  cut.Accept(15);
  Expect(cut.ForcedToken() == TokenId{4} && cut.AnswerWatchFired(),
         "it waits for the end of the character");

  // Whichever reason comes first counts, and only that one is told.
  config.reasoning_loop_guard = AnswerGuard(9, 0, 8);
  SamplerState loop(config);
  for (int i = 0; i < 3; ++i)
    loop.Accept(say);
  Expect(loop.LoopGuardFired() && !loop.AnswerWatchFired(),
         "three copies are a loop before nine answers are said");
  config.reasoning_loop_guard = AnswerGuard(2, 0);
  config.reasoning_budget = Budget(100);
  SamplerState both(config);
  both.Accept(say);
  both.Accept(say);
  both.Accept(std::vector<TokenId>{4, 3});
  for (int i = 0; i < 100; ++i)
    both.Accept(1);
  Expect(both.AnswerWatchFired() && !both.ReasoningBudgetFired() &&
             !both.ForcedToken(),
         "a budget that is left does not spend in the answer");
  config.reasoning_budget = Budget(2);
  SamplerState spent(config);
  spent.Accept(std::vector<TokenId>{1, 1});
  Expect(spent.ReasoningBudgetFired() && !spent.AnswerWatchFired(),
         "a budget that is spent first is told as well");

  config.reasoning_budget.reset();
  auto broken = std::make_shared<ReasoningLoopGuard>(*AnswerGuard(2, 0));
  broken->texts.reset();
  config.reasoning_loop_guard = broken;
  bool threw = false;
  try {
    config.Validate();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "a watch without the texts of the tokens is refused");
}

void TestLoopGuardPeriodParsing() {
  const auto parsed =
      superroc::sampling::ParseReasoningLoopGuardPeriods("16:512:3");
  Expect(parsed.min_period == 16 && parsed.max_period == 512 &&
             parsed.repeats == 3,
         "a well-formed value parses");
  for (const std::string_view bad :
       {"16:512", "16:512:3:4", "16:512:1", "0:512:3", "512:16:3", "16::3",
        ":16:3", "16:512:3:", "16:512:x", "16:512:100000", "-1:512:3"}) {
    bool threw = false;
    try {
      (void)superroc::sampling::ParseReasoningLoopGuardPeriods(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Expect(threw,
           std::string("a malformed value is rejected: ") + std::string(bad));
  }
}

// A ban over the 8-token test vocabulary: `banned[i]` marks token `i`.
// Ends default to token 3 (`</think>` in the other tests).
std::shared_ptr<const ReasoningWordBan> Ban(std::vector<bool> banned,
                                            std::vector<TokenId> ends = {3}) {
  auto ban = std::make_shared<ReasoningWordBan>();
  ban->banned = std::move(banned);
  ban->ends = std::move(ends);
  return ban;
}

// Eight-token row whose argmax is 5, then 7, then 6.
std::vector<float> BannedRow() {
  return {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 9.0F, 6.0F, 7.0F};
}

void TestReasoningCloseMessageWithBudget() {
  // Forced end `{4, 3}` with a one-token closing message `7`: the message
  // emits exactly once, then the end, then the model answers.
  SamplingConfig config;
  config.reasoning_budget = Budget(2, {7, 4, 3});
  SamplerState sampler(config);
  Expect(sampler.Sample(Logits(1)) == 1, "reasoning still selects freely");
  sampler.Accept(1);
  Expect(sampler.Sample(Logits(2)) == 2, "the budget is not spent yet");
  sampler.Accept(2);
  Expect(sampler.ForcedToken() == TokenId{7}, "the message comes first");
  Expect(!sampler.CanSelectArgmax(1) && sampler.CanSelectArgmax(7),
         "only the message token is selectable while forcing");
  std::vector<TokenId> emitted;
  for (int step = 0; step < 3; ++step) {
    emitted.push_back(sampler.Sample(Logits(1)));
    sampler.Accept(emitted.back());
  }
  Expect(emitted == std::vector<TokenId>{7, 4, 3},
         "message then forced end, each exactly once");
  Expect(!sampler.ForcedToken() && sampler.Sample(Logits(6)) == 6,
         "the closed budget answers normally");
}

// Words that begin with a space are written without it where the thought
// already ends in one: token 2 is such a token here.
void TestReasoningCloseMessageBehindWhiteSpace() {
  auto blank = std::make_shared<std::vector<bool>>(8, false);
  (*blank)[2] = true;
  const auto closing = [](SamplerState sampler) {
    std::vector<TokenId> emitted;
    while (sampler.ForcedToken()) {
      emitted.push_back(sampler.Sample(Logits(1)));
      sampler.Accept(emitted.back());
    }
    return emitted;
  };
  auto budget = std::make_shared<ReasoningBudget>(*Budget(2, {7, 3}));
  budget->forced_spaced = {6, 3};
  budget->ends_blank = blank;
  SamplingConfig config;
  config.reasoning_budget = budget;
  // A spent budget waits for the next word, for 16 tokens at most.
  for (const std::size_t blanks : {0, 1, 16, 17}) {
    SamplerState sampler(config);
    sampler.Accept(TokenId{1});
    for (std::size_t i = 0; i < blanks; ++i) {
      Expect(!sampler.ForcedToken(), "nothing is forced behind white space");
      sampler.Accept(TokenId{2});
    }
    if (blanks < 17)
      sampler.Accept(TokenId{1});
    Expect(closing(sampler) == std::vector<TokenId>{blanks == 17 ? 6U : 7U, 3},
           "a budget closes with the words that fit behind the thought");
  }
  auto guard =
      std::make_shared<ReasoningLoopGuard>(*Guard(16, 512, 3, {7, 4, 3}));
  guard->forced_spaced = {6, 4, 3};
  guard->ends_blank = blank;
  SamplingConfig looping;
  looping.reasoning_loop_guard = guard;
  for (const TokenId last : {TokenId{1}, TokenId{2}}) {
    auto block = TwentyBlock();
    block.back() = last;
    SamplerState sampler(looping);
    for (int copy = 0; copy < 3; ++copy)
      sampler.Accept(block);
    Expect(closing(sampler) == std::vector<TokenId>{last == 2 ? 6U : 7U, 4, 3},
           "so does the loop guard");
  }
}

void TestReasoningCloseMessageWithGuard() {
  SamplingConfig config;
  config.reasoning_loop_guard = Guard(16, 512, 3, {7, 4, 3});
  SamplerState sampler(config);
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 3; ++copy)
    sampler.Accept(block);
  Expect(sampler.LoopGuardFired(), "the loop fires the guard");
  Expect(sampler.Sample(Logits(1)) == 7, "the message precedes the end");
  sampler.Accept(7);
  Expect(sampler.Sample(Logits(1)) == 4, "the forced end follows in order");
  sampler.Accept(4);
  Expect(sampler.Sample(Logits(1)) == 3, "the end completes the sequence");
  sampler.Accept(3);
  Expect(!sampler.ForcedToken() && sampler.Sample(Logits(1)) == 1,
         "answers follow the message and the end");
}

void TestReasoningWordBanGreedy() {
  SamplingConfig config;
  config.reasoning_word_ban =
      Ban({false, false, false, false, false, true, false, false});
  SamplerState sampler(config);
  Expect(sampler.ReasoningBanActive(), "a matching ban arms the request");
  Expect(!sampler.CanSelectArgmax(5) && sampler.CanSelectArgmax(7),
         "a banned raw argmax is rejected while reasoning");
  Expect(config.can_use_unmodified_argmax(),
         "the ban keeps the raw-argmax fast path armed");
  Expect(sampler.Sample(BannedRow()) == 7,
         "greedy picks the best non-banned token");
  Expect(sampler.Distribution(BannedRow()).best_token() == 7 &&
             sampler.Distribution(BannedRow()).probability(5) == 0.0,
         "distributions exclude the banned token");
  const std::vector<TokenId> ids{5, 7, 6};
  const std::vector<float> compact{9.0F, 7.0F, 6.0F};
  Expect(sampler.Distribution(compact, ids).best_token() == 1,
         "a shortlist with the banned argmax resolves to the next best");
}

void TestReasoningWordBanSampled() {
  SamplingConfig config;
  config.temperature = 1.0F;
  config.reasoning_word_ban =
      Ban({false, false, false, false, false, true, false, false});
  SamplerState sampler(config);
  const auto distribution = sampler.Distribution(BannedRow());
  Expect(distribution.probability(5) == 0.0,
         "a sampled request renormalises without the banned token");
  double total = 0.0;
  for (const auto& entry : distribution.entries())
    total += entry.value;
  Expect(total > 0.999 && total < 1.001,
         "the renormalised distribution still sums to one");
}

void TestReasoningWordBanEndsAfterReasoning() {
  SamplingConfig config;
  config.reasoning_word_ban =
      Ban({false, false, false, false, false, true, false, false});
  SamplerState sampler(config);
  sampler.Accept(std::vector<TokenId>{1, 2});
  Expect(sampler.Sample(BannedRow()) == 7, "the ban applies while reasoning");
  sampler.Accept(3);
  Expect(!sampler.ReasoningBanActive(), "the ends token disarms the ban");
  Expect(sampler.Sample(BannedRow()) == 5 && sampler.CanSelectArgmax(5) &&
             sampler.Distribution(BannedRow()).best_token() == 5,
         "answer tokens are not affected");
}

void TestReasoningWordBanEmptyMatchSet() {
  SamplingConfig config;
  config.reasoning_word_ban = Ban({});
  SamplerState sampler(config);
  Expect(!sampler.ReasoningBanActive(),
         "an empty match set arms nothing at all");
  Expect(sampler.CanSelectArgmax(5) && sampler.Sample(Logits(5)) == 5,
         "an empty match set selects exactly like no ban");
  SamplingConfig all_clear;
  all_clear.reasoning_word_ban =
      Ban({false, false, false, false, false, false, false, false});
  SamplerState quiet(all_clear);
  Expect(!quiet.ReasoningBanActive() && quiet.Sample(Logits(5)) == 5,
         "an all-false set is inert too");
}

void TestReasoningWordBanDraftRejected() {
  // Models the verifier's row decision (select_row, the sequential replay and
  // the non-sampled correction): a drafted token equal to a banned target
  // argmax is rejected through CanSelectArgmax and corrected with the masked
  // argmax of that row.
  SamplingConfig config;
  config.reasoning_word_ban =
      Ban({false, false, false, false, false, true, false, false});
  SamplerState sampler(config);
  const TokenId draft = 5;
  const auto row = BannedRow();
  TokenId raw = 5;
  for (std::size_t i = 0; i < row.size(); ++i)
    if (row[i] > row[raw])
      raw = static_cast<TokenId>(i);
  Expect(raw == draft, "the draft equals the target raw argmax");
  Expect(!sampler.CanSelectArgmax(raw),
         "the banned target argmax is rejected as a draft");
  const TokenId correction = sampler.Sample(row);
  Expect(correction == 7 && correction != draft,
         "the correction is the masked argmax of the same row");
}

void TestReasoningBudgetGuardMessageBanCombined() {
  // Budget 1000, guard 16:512:3, one-token message, token 6 banned. The loop
  // uses unbanned tokens so the guard fires first; forcing emits the message
  // then the end exactly once; afterwards the ban is off for answers.
  SamplingConfig config;
  config.reasoning_budget = Budget(1000, {7, 4, 3});
  config.reasoning_loop_guard = Guard(16, 512, 3, {7, 4, 3});
  config.reasoning_word_ban =
      Ban({false, false, false, false, false, false, true, false});
  SamplerState sampler(config);
  Expect(sampler.ReasoningBanActive(), "the ban arms beside budget and guard");
  Expect(sampler.Sample(BannedRow()) == 5,
         "token 6 is banned, so greedy takes token 5 while counting");
  const auto block = TwentyBlock();
  for (int copy = 0; copy < 3; ++copy)
    sampler.Accept(block);
  Expect(sampler.LoopGuardFired(), "the guard wins the race at 60 tokens");
  Expect(sampler.ForcedToken() == TokenId{7}, "the message emits first");
  // Row whose argmax (token 6) is banned: forcing still emits message/end.
  const std::vector<float> banned_winner{1.0F, 2.0F, 3.0F, 4.0F,
                                         5.0F, 6.0F, 9.0F, 7.0F};
  Expect(sampler.Sample(banned_winner) == 7,
         "forcing bypasses the ban even off a banned row");
  std::vector<TokenId> emitted;
  for (int step = 0; step < 3; ++step) {
    emitted.push_back(sampler.Sample(banned_winner));
    sampler.Accept(emitted.back());
  }
  Expect(emitted == std::vector<TokenId>{7, 4, 3},
         "forcing emits message then end, each exactly once");
  Expect(!sampler.ForcedToken() && !sampler.ReasoningBanActive(),
         "the completed forcing closes reasoning and disarms the ban");
  Expect(sampler.Sample(BannedRow()) == 5,
         "the answer ignores the ban, and no message repeats");
}

void TestReasoningBudgetWithGrammar() {
  const std::vector<std::string> pieces{
      "thinking", "</think>", "{\"x\":", "true}", "prose", ""};
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::WithReasoning(JsonConstraint::Object());
  binding->vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == 5};
      });
  SamplingConfig config;
  config.constraint = binding;
  auto budget = std::make_shared<ReasoningBudget>();
  budget->tokens = 1;
  budget->forced = {1};
  budget->ends = {1};
  config.reasoning_budget = budget;
  SamplerState sampler(config);
  sampler.Accept(sampler.Sample(std::vector<float>{5, 0, 0, 0, 0, 0}));
  const auto forced = sampler.Sample(std::vector<float>{5, 0, 0, 0, 4, 0});
  Expect(forced == 1, "the grammar request also closes at its budget");
  sampler.Accept(forced);
  Expect(!sampler.ForcedToken() &&
             sampler.Sample(std::vector<float>{5, 0, 1, 0, 4, 0}) == 2,
         "after the forced end the answer still follows the grammar");
}

}  // namespace

// A thinking limit beside a logit bias: the bias moves the words of the thought
// and of the answer, and the end that the limit forces comes whatever the bias
// says about its tokens.
void TestThinkingLimitBesideALogitBias() {
  // 0 is what the model would write everywhere, 3 its second choice, 1 the end
  // of thinking and 4 a word in front of it.
  const std::vector<float> logits{9.0F, 2.0F, 0.0F, 6.0F, 1.0F, 0.0F};
  auto budget = std::make_shared<ReasoningBudget>();
  budget->tokens = 3;
  budget->forced = {4, 1};
  budget->ends = {1};
  const auto bias = std::make_shared<LogitBias>(
      LogitBias{{{0, -100.0F}, {1, -100.0F}, {4, -100.0F}}});
  for (const float temperature : {0.0F, 0.2F}) {
    const auto reply = [&](bool limited, bool biased) {
      SamplingConfig config;
      config.temperature = temperature;
      config.seed = 11;
      if (limited)
        config.reasoning_budget = budget;
      if (biased)
        config.logit_bias = bias;
      SamplerState sampler(config);
      std::vector<TokenId> out;
      while (out.size() < 8) {
        const TokenId token = sampler.Sample(logits);
        if (temperature == 0.0F)
          Expect(sampler.CanSelectArgmax(token) &&
                     (token == 0 || !sampler.CanSelectArgmax(0)),
                 "a drafted word is checked by the same rule");
        const auto row = sampler.Distribution(logits);
        Expect(row.probability(token) > 0.99 &&
                   (token == 0 || row.probability(0) < 1e-6),
               "a sampled draft is checked against the same row");
        out.push_back(token);
        sampler.Accept(token);
      }
      return out;
    };
    Expect(reply(true, true) == std::vector<TokenId>{3, 3, 3, 4, 1, 3, 3, 3},
           "the bias acts in the thought and in the answer, and the end comes");
    Expect(reply(true, false) == std::vector<TokenId>{0, 0, 0, 4, 1, 0, 0, 0},
           "the same request without the bias");
    Expect(reply(false, true) == std::vector<TokenId>(8, 3),
           "without the limit the banned end never comes");
  }
}

// A vocabulary of six pieces plus a logits row of twelve, as a padded model
// (Inkling 2) hands them to the sampler: ids past the vocabulary are padding
// and must be masked off, never sampled, and never a hard error.
void TestConstraintToleratesPaddedLogits() {
  const std::vector<std::string> pieces{
      "thinking", "</think>", "{\"x\":", "true}", "prose", ""};
  const std::size_t vocabulary = pieces.size();
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::WithReasoning(JsonConstraint::Object());
  binding->vocabulary = std::make_shared<ConstraintVocabulary>(
      pieces.size(), [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{pieces[i], i == 5};
      });
  SamplingConfig config;
  config.constraint = binding;

  // Greedy: the two largest logits sit on padding ids, so the winner is the
  // best legal token, not the row argmax.
  std::vector<float> wide(12, 0.0F);
  wide[0] = 3.0F;
  wide[9] = 9.0F;
  wide[11] = 8.0F;
  SamplerState greedy(config);
  const TokenId greedy_token = greedy.Sample(wide);
  Expect(greedy_token == 0,
         "greedy constrained sampling never returns a padding id");

  // Equal sizes keep today's selection exactly.
  SamplerState equal(config);
  Expect(equal.Sample(std::vector<float>{3, 0, 0, 0, 0, 0}) == greedy_token,
         "an equal-size row keeps the unchanged greedy result");

  // Sampled with a fixed seed: padding logits tower over the row, and the
  // draw is still the token the equal-size row draws.
  SamplingConfig sampled_config = config;
  sampled_config.temperature = 0.8F;
  sampled_config.seed = 7;
  std::vector<float> sampled_wide(12, 0.5F);
  sampled_wide[0] = 2.0F;
  sampled_wide[4] = 1.0F;
  sampled_wide[7] = 6.0F;
  sampled_wide[10] = 5.0F;
  SamplerState padded(sampled_config);
  const TokenId drawn = padded.Sample(sampled_wide);
  Expect(drawn < vocabulary,
         "sampled constrained requests never draw a padding id");
  SamplerState exact(sampled_config);
  const std::vector<float> sampled_exact(sampled_wide.begin(),
                                         sampled_wide.begin() + 6);
  Expect(exact.Sample(sampled_exact) == drawn,
         "a fixed seed draws the same token with and without padding");

  // A compact proposal carrying a padding id is masked, not rejected.
  SamplerState compact(config);
  const std::vector<TokenId> ids{0, static_cast<TokenId>(vocabulary + 3)};
  const std::vector<float> shortlist{1.0F, 5.0F};
  Expect(compact.Distribution(shortlist, ids).best_token() == 0,
         "a padding shortlist entry is dropped, not an error");

  // A padding argmax is refused so the caller selects host-side instead.
  SamplerState gate(config);
  bool gate_threw = false;
  bool padding_selectable = true;
  try {
    padding_selectable =
        gate.CanSelectArgmax(static_cast<TokenId>(vocabulary + 3));
  } catch (const std::out_of_range&) {
    gate_threw = true;
  }
  Expect(!gate_threw && !padding_selectable,
         "a padding argmax is rejected, not an error");

  // A deferred padding token can never be legal output.
  SamplerState deferred(config);
  deferred.DeferSample(static_cast<TokenId>(vocabulary + 1));
  bool deferred_threw = false;
  try {
    (void)deferred.Sample(wide);
  } catch (const std::runtime_error& error) {
    const std::string_view what(error.what());
    deferred_threw = what.find("pending sample violates JSON constraint") !=
                     std::string_view::npos;
  }
  Expect(deferred_threw, "a deferred padding token violates the grammar");

  // Narrower rows than the mask stay a hard error, with the same message.
  bool greedy_narrow = false;
  try {
    (void)SamplerState(config).Sample(std::vector<float>(5, 0.0F));
  } catch (const std::invalid_argument& error) {
    greedy_narrow =
        std::string_view(error.what())
            .find("JSON constraint vocabulary differs from logits") !=
        std::string_view::npos;
  }
  Expect(greedy_narrow, "a greedy row narrower than the mask still throws");
  bool sampled_narrow = false;
  try {
    (void)SamplerState(sampled_config).Sample(std::vector<float>(5, 0.0F));
  } catch (const std::invalid_argument& error) {
    sampled_narrow =
        std::string_view(error.what())
            .find("JSON constraint vocabulary differs from logits") !=
        std::string_view::npos;
  }
  Expect(sampled_narrow, "a sampled row narrower than the mask still throws");
}

// Exercise a nucleus that crosses both the shortlist and successive
// partition boundaries, with ties spanning the cut and a masked tail.
void TestWideNucleus() {
  constexpr std::size_t n = 32768;
  std::vector<float> logits(n + 1, 0.0F);
  logits.back() = -std::numeric_limits<float>::infinity();
  for (float p : {0.125F, 0.25F, 0.75F}) {
    SamplingConfig cfg;
    cfg.temperature = 1.0F;
    cfg.top_p = p;
    cfg.seed = 5;
    const auto result = SamplerState(cfg).Distribution(logits);
    const auto count = static_cast<std::size_t>(n * p);
    Expect(result.entries().size() == count, "wrong nucleus size");
    for (std::size_t i = 0; i < count; ++i)
      Expect(result.entries()[i].token == i &&
                 result.entries()[i].value == 1.0 / count,
             "wide nucleus changed a tie or probability");
  }
}

void TestSparsePenaltiesWithMaskedTokens() {
  SamplingConfig config;
  config.temperature = 0.75F;
  config.frequency_penalty = 0.5F;
  config.repeat_penalty = 2.0F;
  const std::vector<TokenId> generated{0, 1, 3, 3, 4, 6};
  const auto inf = std::numeric_limits<float>::infinity();
  const std::vector<float> logits{-inf, 2, 1, -2, inf, 0, 4};
  const std::vector<float> adjusted{-inf, 0.5F, 1, -5, inf, 0, 1.5F};
  for (float min_p : {0.0F, 0.25F}) {
    config.min_p = min_p;
    SamplerState sampler(config);
    sampler.Accept(generated);
    const auto actual = sampler.Distribution(logits);
    auto plain = config;
    plain.repeat_penalty = 1.0F;
    plain.frequency_penalty = 0.0F;
    const auto expected = SamplerState(plain).Distribution(adjusted);
    Expect(actual.entries().size() == expected.entries().size(),
           "masked penalty changed candidate count");
    for (std::size_t i = 0; i < actual.entries().size(); ++i) {
      Expect(actual.entries()[i].token == expected.entries()[i].token &&
                 actual.entries()[i].value == expected.entries()[i].value,
             "sparse penalty changed order or probability");
    }
  }
}

void TestMinPLargeVocabulary() {
  for (float p : {0.005F, 0.2F, 1.0F}) {
    SamplingConfig cfg;
    cfg.seed = 130;
    cfg.temperature = 0.73F;
    cfg.min_p = p;
    std::vector<float> small{-1.0F, 0.0F, 0.0F, -3.99F, -2.0F, -0.7F};
    auto padded = small;
    padded.resize(262147, -1000.0F);
    padded[7] = std::numeric_limits<float>::infinity();
    padded.back() = std::numeric_limits<float>::quiet_NaN();
    padded[2000] = std::numeric_limits<float>::quiet_NaN();
    padded[2100] = std::numeric_limits<float>::infinity();
    SamplerState a(cfg), b(cfg);
    const auto x = a.Distribution(small), y = b.Distribution(padded);
    Expect(x.entries().size() == y.entries().size(), "min-p retained support");
    for (std::size_t j = 0; j < x.entries().size(); ++j) {
      Expect(x.entries()[j].token == y.entries()[j].token &&
                 x.entries()[j].value == y.entries()[j].value,
             "exact min-p");
    }
    Expect(a.Sample(small) == b.Sample(padded), "seeded draw");
  }
}

// A row holding only the tokens at or above `floor` decides the same
// distribution and draw as the complete row, or decides nothing.
struct PartialRow {
  std::vector<TokenId> ids;
  std::vector<float> values;
  PartialLogits row;
  PartialRow(const std::vector<float>& logits, float floor) {
    for (std::size_t i = 0; i < logits.size(); ++i) {
      if (logits[i] >= floor) {
        ids.push_back(static_cast<TokenId>(i));
        values.push_back(logits[i]);
      }
    }
    row = {ids, values, floor, logits.size()};
  }
};

bool SameDistribution(const SamplingDistribution& a,
                      const SamplingDistribution& b) {
  if (a.entries().size() != b.entries().size())
    return false;
  for (std::size_t i = 0; i < a.entries().size(); ++i) {
    if (a.entries()[i].token != b.entries()[i].token ||
        a.entries()[i].value != b.entries()[i].value)
      return false;
  }
  return true;
}

void TestPartialLogitsMatchTheCompleteRow() {
  struct Case {
    float temperature;
    int top_k;
    float top_p, min_p, presence;
    std::size_t min_keep;
  };
  const Case cases[] = {
      {0.0F, 0, 1.0F, 0.0F, 0.0F, 0},   {0.0F, 20, 0.8F, 0.0F, 1.5F, 0},
      {1.0F, 20, 0.95F, 0.0F, 0.0F, 0}, {0.7F, 20, 0.8F, 0.0F, 1.5F, 0},
      {0.7F, 40, 0.9F, 0.05F, 0.0F, 3}, {1.2F, 20, 0.95F, 0.0F, 0.0F, 0},
      {0.8F, 0, 1.0F, 0.05F, 0.0F, 0},  {0.8F, 0, 1.0F, 0.02F, 0.5F, 0},
      {0.6F, 1, 1.0F, 0.0F, 0.0F, 0},   {0.9F, 50, 1.0F, 0.1F, 0.0F, 0},
  };
  std::uint64_t random = 7;
  for (const auto& c : cases) {
    SamplingConfig config;
    config.seed = 11;
    config.temperature = c.temperature;
    config.top_k = c.top_k;
    config.top_p = c.top_p;
    config.min_p = c.min_p;
    config.presence_penalty = c.presence;
    config.min_keep = c.min_keep;
    int decided = 0;
    constexpr int kRows = 60;
    for (int trial = 0; trial < kRows; ++trial) {
      std::vector<float> logits(4096);
      for (auto& value : logits) {
        const double u = superroc::sampling::Uniform(&random);
        value = static_cast<float>(-3.0 * std::log(u + 1e-9) - 20.0);
      }
      // Ties, and from a flat to a peaked top.
      logits[100] = logits[3000] = logits[40];
      const auto top =
          static_cast<std::size_t>(superroc::sampling::Uniform(&random) * 4096);
      logits[top] += static_cast<float>(trial % 12);
      float best = logits[0];
      for (const float value : logits)
        best = std::max(best, value);
      SamplerState sampler(config);
      sampler.Accept(std::vector<TokenId>{static_cast<TokenId>(top), 40, 7});
      const auto expected = sampler.Distribution(logits);
      const auto slack = sampler.PartialLogitSlack();
      Expect(slack.has_value(), "partial rows serve these settings");
      for (const float below : {0.0F, 0.5F, 1.0F, 2.0F, 4.0F, *slack}) {
        const PartialRow part(logits, best - below);
        const auto actual = sampler.Distribution(part.row);
        Expect(!actual || SameDistribution(*actual, expected),
               "a partial row changed the distribution");
        auto a = sampler, b = sampler;
        const auto drawn = a.Sample(part.row);
        Expect(drawn.has_value() == actual.has_value(),
               "draw and distribution disagree");
        if (drawn) {
          Expect(*drawn == b.Sample(logits) && a.rng_state() == b.rng_state(),
                 "a partial row changed the draw");
        } else {
          Expect(a.rng_state() == sampler.rng_state(),
                 "an undecided row consumed randomness");
        }
        if (below == *slack && actual)
          ++decided;
      }
    }
    Expect(decided >= kRows * 3 / 4, "partial rows rarely decide");
  }
}

// A floor at the last of PartialLogitTop's tokens decides the rows whose slack
// lets thousands of tokens through, with a few of the best ones banned too.
void TestTopDecidesAFlatRow() {
  constexpr std::size_t kVocab = 4096;
  auto ban = std::make_shared<ReasoningWordBan>();
  ban->banned.resize(kVocab);
  for (std::size_t i = 0; i < kVocab; i += 11)
    ban->banned[i] = true;
  ban->ends = {3};
  std::uint64_t random = 23;
  for (const bool banned : {false, true}) {
    SamplingConfig config;
    config.seed = 5;
    config.temperature = 1.0F;
    config.top_k = 20;
    config.top_p = 0.95F;
    if (banned)
      config.reasoning_word_ban = ban;
    int refused = 0;
    for (int trial = 0; trial < 200; ++trial) {
      std::vector<float> logits(kVocab);
      for (auto& value : logits)
        value = static_cast<float>(4.0 * superroc::sampling::Uniform(&random));
      const SamplerState sampler(config);
      const std::size_t top = sampler.PartialLogitTop();
      Expect(top >= 20 && top <= 40, "the tokens of a top-k draw");
      auto order = logits;
      std::ranges::sort(order, std::greater<>());
      const float floor = order[top - 1];
      Expect(static_cast<std::size_t>(std::ranges::count_if(
                 logits,
                 [&](float v) {
                   return v >= order[0] - *sampler.PartialLogitSlack();
                 })) > 2048,
             "the slack alone lets most of this row through");
      for (std::size_t i = 0; i < kVocab; i += 11)
        refused += banned && logits[i] >= order[19];
      const PartialRow part(logits, floor);
      const auto odds = sampler.Distribution(part.row);
      Expect(odds && SameDistribution(*odds, sampler.Distribution(logits)),
             "the best tokens decide a flat row");
      auto a = sampler, b = sampler;
      Expect(a.Sample(part.row) == b.Sample(logits) &&
                 a.rng_state() == b.rng_state(),
             "the draw of the complete row");
    }
    Expect(banned == (refused > 100), "the ban meets the best tokens");
    config.presence_penalty = 0.5F;
    Expect(SamplerState(config).PartialLogitTop() == 0,
           "a penalty can lower any of them");
    config.presence_penalty = 0.0F;
    config.top_k = 0;
    Expect(SamplerState(config).PartialLogitTop() == 0, "no top-k");
    config.top_k = 20;
    config.temperature = 0.0F;
    Expect(SamplerState(config).PartialLogitTop() == 0, "greedy");
  }
}

void TestPartialLogitsRefuseWhatTheyCannotDecide() {
  // Three of four candidates known: the fourth lies anywhere below 1, so the
  // nucleus ends after one or two tokens depending on it.
  SamplingConfig config;
  config.seed = 3;
  config.temperature = 1.0F;
  config.top_k = 4;
  std::vector<float> logits{5.0F, 4.0F, 2.0F, 0.999F, -9.0F, -9.0F};
  const auto nucleus = [&](float fourth, float top_p) {
    auto row = logits;
    row[3] = fourth;
    config.top_p = top_p;
    return SamplerState(config).Distribution(row).entries().size();
  };
  // The share of the best token with the fourth at -inf and at the floor.
  const double one = 1.0 + std::exp(-1.0) + std::exp(-3.0);
  const float between =
      static_cast<float>(0.5 / one + 0.5 / (one + std::exp(-4.0)));
  Expect(nucleus(-9.0F, between) == 1 && nucleus(0.999F, between) == 2,
         "the hidden token decides this nucleus");
  config.top_p = between;
  const PartialRow part(logits, 1.0F);
  Expect(!SamplerState(config).Distribution(part.row),
         "an open nucleus was reported as decided");
  config.top_p = 0.5F;
  Expect(SamplerState(config).Distribution(part.row).has_value(),
         "a closed nucleus was refused");
  // Without a nucleus the hidden fourth candidate belongs to the support.
  config.top_p = 1.0F;
  Expect(!SamplerState(config).Distribution(part.row), "a missing candidate");
  Expect(!SamplerState(config).PartialLogitSlack(), "top-k alone has no floor");
  // A penalty takes the only known token below the floor.
  config = {};
  config.presence_penalty = 3.0F;
  SamplerState greedy(config);
  greedy.Accept(TokenId{0});
  greedy.Accept(TokenId{1});
  Expect(!greedy.Sample(PartialRow(logits, 3.0F).row), "a penalized argmax");
  Expect(greedy.Sample(PartialRow(logits, 1.0F).row) == TokenId{0},
         "a decided penalized argmax");
  // Penalties that can raise a logit, and settings that read every token.
  config.presence_penalty = -1.0F;
  Expect(!SamplerState(config).PartialLogitSlack() &&
             !SamplerState(config).Distribution(PartialRow(logits, 1.0F).row),
         "a raising penalty");
  config = {};
  config.temperature = 1.0F;
  Expect(!SamplerState(config).PartialLogitSlack(), "the plain softmax");
  config.top_p = 0.9F;
  Expect(!SamplerState(config).PartialLogitSlack(), "a full nucleus");
  config = {};
  config.logprobs = true;
  Expect(!SamplerState(config).PartialLogitSlack(), "logprobs");
}

// In the text of an argument a grammar refuses few tokens. The upper part of a
// row then decides as the complete row does, also when a refused token leads.
void TestPartialLogitsUnderAGrammar() {
  constexpr std::size_t kVocab = 640;
  const std::vector<std::string> pieces{"{", "\"a\"", ":", "\"", "\n", "\t"};
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::Object();
  binding->vocabulary =
      std::make_shared<ConstraintVocabulary>(kVocab, [&](std::uint32_t i) {
        return ConstraintVocabulary::Piece{
            i < pieces.size() ? pieces[i]
                              : std::string(1 + i % 3, 'a' + i % 26),
            i == 6};
      });
  struct Kind {
    float temperature, top_p, presence;
    std::int32_t top_k;
  };
  for (const Kind kind :
       {Kind{0.0F, 1.0F, 0.0F, 0}, Kind{0.0F, 1.0F, 1.5F, 0},
        Kind{0.7F, 0.8F, 0.0F, 20}, Kind{0.7F, 0.8F, 1.5F, 20},
        Kind{1.0F, 0.95F, 0.0F, 20}}) {
    SamplingConfig config;
    config.seed = 11;
    config.temperature = kind.temperature;
    config.top_p = kind.top_p;
    config.presence_penalty = kind.presence;
    config.top_k = kind.top_k;
    config.constraint = binding;
    SamplerState complete(config);
    for (const TokenId token : {0, 1, 2, 3})
      complete.Accept(token);  // {"a":" and on into the string
    auto split = complete;
    std::uint64_t random = 7;
    int decided = 0, refused_leads = 0;
    constexpr int kSteps = 300;
    for (int step = 0; step < kSteps; ++step) {
      std::vector<float> logits(kVocab);
      for (auto& value : logits)
        value = static_cast<float>(
            -2.5 * std::log(superroc::sampling::Uniform(&random) + 1e-9));
      // The string may not end here, and these two may not stand in one.
      logits[3] = -50.0F;
      const float allowed = *std::ranges::max_element(logits);
      for (const std::size_t refused : {4, 5, 6})
        logits[refused] =
            superroc::sampling::Uniform(&random) < 0.1 ? allowed + 1.0F : 0.0F;
      const float best = *std::ranges::max_element(logits);
      refused_leads += best > allowed;
      const auto slack = split.PartialLogitSlack();
      Expect(slack.has_value(), "a row in the text of an argument");
      const PartialRow part(logits, best - *slack);
      // A proposal is judged by the whole distribution.
      const auto expected_odds = complete.Distribution(logits);
      if (const auto odds = split.Distribution(part.row))
        for (std::size_t i = 0; i < kVocab; ++i)
          Expect(odds->probability(static_cast<TokenId>(i)) ==
                     expected_odds.probability(static_cast<TokenId>(i)),
                 "the odds of the complete row");
      auto token = split.Sample(part.row);
      decided += token.has_value();
      if (!token)
        token = split.Sample(logits);
      const auto expected = complete.Sample(logits);
      Expect(*token == expected && (*token < 3 || *token > 6) &&
                 split.rng_state() == complete.rng_state(),
             "the token of the complete row");
      split.Accept(*token);
      complete.Accept(expected);
    }
    Expect(refused_leads > 20 && refused_leads < kSteps / 2,
           "a refused token leads some rows");
    // Greedy asks about its best token only and leaves these to the complete
    // row; a draw finds the allowed tokens below.
    Expect(decided >= (kind.temperature == 0.0F ? kSteps - refused_leads - 5
                                                : kSteps * 9 / 10),
           "nearly every row is decided");
  }
}

// Every kind of request ends on one of two routes: no slack, and the complete
// row serves the step, or a slack, and each row is decided from its upper part
// or left to the complete row. Tokens, logprobs and random state stay those of
// the complete rows over a whole reply.
void TestEveryRequestKindHasOneRoute() {
  constexpr std::size_t kVocab = 512;
  const std::vector<TokenId> close{3};
  const auto budget = [&](std::size_t tokens) {
    auto b = std::make_shared<ReasoningBudget>();
    b->tokens = tokens;
    b->forced = {8, 3};
    b->ends = close;
    return b;
  };
  auto ban = std::make_shared<ReasoningWordBan>();
  ban->banned.resize(kVocab);
  for (std::size_t i = 0; i < kVocab; i += 3)
    ban->banned[i] = true;
  ban->ends = close;
  // Token i is a letter; 0 to 5 build an object. After "{" the grammar
  // restricts every row.
  const auto grammar = [&](bool reasoning) {
    const std::vector<std::string> json{"{",        "\"a\"", ":",
                                        "</think>", "1",     "}"};
    auto binding = std::make_shared<TokenConstraint>();
    binding->grammar =
        reasoning ? JsonConstraint::WithReasoning(JsonConstraint::Object())
                  : JsonConstraint::Object();
    binding->vocabulary =
        std::make_shared<ConstraintVocabulary>(kVocab, [&](std::uint32_t i) {
          return ConstraintVocabulary::Piece{
              i < json.size() ? json[i] : std::string(1, 'a' + i % 26), i == 6};
        });
    return binding;
  };
  enum class Route { kComplete, kPartial, kEither };
  struct Kind {
    std::string_view name;
    Route route;
    std::function<void(SamplingConfig&)> set;
  };
  const auto preset = [](SamplingConfig& c) {
    c.temperature = 0.7F;
    c.top_k = 20;
    c.top_p = 0.8F;
  };
  const Kind kinds[] = {
      {"greedy", Route::kPartial, [](auto&) {}},
      {"preset", Route::kPartial, preset},
      {"greedy logprobs", Route::kComplete, [](auto& c) { c.logprobs = true; }},
      {"top_logprobs", Route::kComplete,
       [&](auto& c) {
         preset(c);
         c.logprobs = true;
         c.logprobs_top_n = 5;
       }},
      {"top_k 0", Route::kComplete,
       [&](auto& c) {
         preset(c);
         c.top_k = 0;
       }},
      {"top_k 0, min_p", Route::kPartial,
       [](auto& c) {
         c.temperature = 0.8F;
         c.min_p = 0.05F;
       }},
      {"plain softmax", Route::kComplete,
       [](auto& c) { c.temperature = 1.0F; }},
      {"top_k alone", Route::kComplete,
       [](auto& c) {
         c.temperature = 0.7F;
         c.top_k = 20;
       }},
      {"temperature 1", Route::kPartial,
       [&](auto& c) {
         preset(c);
         c.temperature = 1.0F;
         c.top_p = 0.95F;
         c.presence_penalty = 2.0F;
       }},
      {"temperature 1.5", Route::kComplete,
       [&](auto& c) {
         preset(c);
         c.temperature = 1.5F;
         c.top_p = 0.95F;
       }},
      {"presence penalty", Route::kPartial,
       [&](auto& c) {
         preset(c);
         c.presence_penalty = 1.5F;
       }},
      {"negative presence penalty", Route::kComplete,
       [](auto& c) { c.presence_penalty = -0.5F; }},
      {"repeat penalty", Route::kComplete,
       [](auto& c) { c.repeat_penalty = 1.1F; }},
      {"frequency penalty", Route::kComplete,
       [&](auto& c) {
         preset(c);
         c.frequency_penalty = 0.5F;
       }},
      {"schema", Route::kEither,
       [&](auto& c) { c.constraint = grammar(false); }},
      // The mask starts to restrict once the reasoning is closed.
      {"schema after thinking", Route::kEither,
       [&](auto& c) {
         preset(c);
         c.constraint = grammar(true);
         c.reasoning_budget = budget(9);
       }},
      {"thinking budget", Route::kEither,
       [&](auto& c) { c.reasoning_budget = budget(12); }},
      {"thinking budget, sampled", Route::kEither,
       [&](auto& c) {
         preset(c);
         c.reasoning_budget = budget(12);
       }},
      {"loop guard", Route::kPartial,
       [&](auto& c) { c.reasoning_loop_guard = Guard(16, 512, 3); }},
      {"banned words", Route::kPartial,
       [&](auto& c) { c.reasoning_word_ban = ban; }},
      {"banned words, sampled", Route::kPartial,
       [&](auto& c) {
         preset(c);
         c.reasoning_word_ban = ban;
       }},
  };
  for (const auto& kind : kinds) {
    SamplingConfig config;
    config.seed = 5;
    kind.set(config);
    SamplerState complete(config), split(config);
    std::uint64_t random = 99;
    int partial = 0, undecided = 0;
    for (int step = 0; step < 60; ++step) {
      std::vector<float> logits(kVocab);
      for (auto& value : logits)
        value = static_cast<float>(
            -2.5 * std::log(superroc::sampling::Uniform(&random) + 1e-9));
      const auto slack = split.PartialLogitSlack();
      std::optional<TokenId> token;
      if (slack) {
        ++partial;
        const PartialRow part(logits,
                              *std::ranges::max_element(logits) - *slack);
        token = split.Sample(part.row);
        undecided += !token;
      }
      if (!token)
        token = split.Sample(logits);
      const auto expected = complete.Sample(logits);
      if (config.logprobs) {
        const auto a = split.CaptureLogprobs(logits, *token, 5);
        const auto b = complete.CaptureLogprobs(logits, expected, 5);
        Expect(a.logprob == b.logprob && a.top.size() == b.top.size(),
               kind.name);
      }
      Expect(*token == expected && split.rng_state() == complete.rng_state() &&
                 split.ForcedToken() == complete.ForcedToken(),
             kind.name);
      split.Accept(*token);
      complete.Accept(expected);
      if (*token == 6)
        break;  // the end of the schema's reply
    }
    Expect(kind.route == Route::kEither ||
               (partial != 0) == (kind.route == Route::kPartial),
           kind.name);
    // This schema leaves one or two tokens at a time, anywhere in the row.
    Expect(config.constraint || undecided <= partial / 3 + 1, kind.name);
  }
}

// A text to read: every kind of request returns its tokens, reports what the
// model gave them, and is itself again behind the last one.
void TestAGivenTextIsRead() {
  const auto given = std::make_shared<const std::vector<TokenId>>(
      std::vector<TokenId>{3, 0, 5});
  std::vector<float> logits(8, 0.0F);
  logits[1] = 4.0F;
  logits[3] = 1.0F;
  double sum = 0.0;
  for (const float logit : logits)
    sum += std::exp(logit);
  for (const float temperature : {0.0F, 0.8F}) {
    SamplingConfig config;
    config.temperature = temperature;
    config.top_k = temperature > 0.0F ? 1 : 0;
    config.repeat_penalty = 1.5F;
    config.seed = 9;
    config.given = given;
    SamplerState sampler(config, std::vector<TokenId>{1, 2});
    Expect(config.shapes_rows() && !config.can_use_unmodified_argmax() &&
               !sampler.CanUseUnmodifiedArgmax() &&
               sampler.NeedsConstraintMask() && sampler.FollowsReasoning(),
           "no device takes its own best token");
    for (std::size_t i = 0; i < given->size(); ++i) {
      const TokenId want = (*given)[i];
      SamplerState copy = sampler;
      Expect(copy.Reads() && copy.KnowsAhead() && copy.Sample(logits) == want &&
                 copy.CanSelectArgmax(want) && !copy.CanSelectArgmax(1),
             "the text's token is the reply");
      const auto report = copy.CaptureLogprobs(logits, want, 2);
      Expect(std::abs(report.logprob - (logits[want] - std::log(sum))) < 1e-5 &&
                 report.top.size() == 2 && report.top[0].token == 1 &&
                 std::abs(report.top[0].logprob - (4.0 - std::log(sum))) < 1e-5,
             "with the model's own number for it");
      const auto ahead = copy.GrammarDraft({}, 8);
      Expect(std::ranges::equal(ahead.tokens, std::span(*given).subspan(i)),
             "what follows is known");
      sampler.Accept(want);
    }
    Expect(!sampler.Reads() && !sampler.ForcedToken() &&
               sampler.Sample(logits) == 1,
           "then the model goes on");
    sampler.ResetHistory(std::vector<TokenId>{1});
    Expect(sampler.ForcedToken() == 3, "a new start reads it again");
    const std::vector<TokenId> right{3, 0};
    const std::vector<TokenId> wrong{3, 7, 5};
    Expect(sampler.GrammarDraft(right, 4).legal == 2 &&
               sampler.GrammarDraft(right, 4).tokens ==
                   std::vector<std::uint32_t>{5} &&
               sampler.GrammarDraft(wrong, 1).legal == 1 &&
               sampler.GrammarDraft(wrong, 1).tokens ==
                   std::vector<std::uint32_t>{0},
           "a draft counts as far as it follows the text");
  }
  // A drafter's shortlist without the next word of the text: the draft follows
  // the shortlist, and the check of the draft refuses it.
  SamplingConfig drafts;
  drafts.temperature = 0.8F;
  drafts.given = given;
  const std::vector<float> scores{1.0F, 2.0F};
  const std::vector<TokenId> shortlist{given->front() + 1, given->front() + 2};
  Expect(
      SamplerState(drafts).Distribution(scores, shortlist).entries().size() ==
          2,
      "a shortlist without the given word is drawn from as it is");
  bool refused = false;
  try {
    SamplingConfig empty;
    empty.given = std::make_shared<const std::vector<TokenId>>();
    empty.Validate();
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(refused, "an empty text is no text");
}

// A logit bias changes the row and nothing else: every kind of request writes
// what it would write from a row that holds the bias already.
void TestLogitBiasIsPartOfTheRow() {
  constexpr std::size_t kVocab = 96;
  auto binding = std::make_shared<TokenConstraint>();
  binding->grammar = JsonConstraint::Object();
  binding->vocabulary =
      std::make_shared<ConstraintVocabulary>(kVocab, [](std::uint32_t i) {
        constexpr std::string_view kPieces[] = {"{", "\"a\"", ":", "\"", "}"};
        return ConstraintVocabulary::Piece{
            i < 5 ? std::string(kPieces[i])
                  : std::string(1 + i % 3, static_cast<char>('a' + i % 26)),
            i == 5};
      });
  const auto bias = std::make_shared<LogitBias>(LogitBias{
      {{4, -100.0F}, {7, 3.0F}, {20, 1.5F}, {33, -2.0F}, {500, 9.0F}}});
  struct Kind {
    float temperature, top_p, frequency, repeat;
    std::int32_t top_k;
    bool grammar;
  };
  for (const Kind kind : {Kind{0.0F, 1.0F, 0.0F, 1.0F, 0, false},
                          Kind{0.0F, 1.0F, 0.7F, 1.2F, 0, false},
                          Kind{0.0F, 1.0F, 0.0F, 1.0F, 0, true},
                          Kind{0.9F, 1.0F, 0.0F, 1.0F, 0, false},
                          Kind{0.8F, 0.9F, 0.0F, 1.0F, 20, false},
                          Kind{0.8F, 0.9F, 0.4F, 1.1F, 20, false},
                          Kind{0.8F, 0.9F, 0.0F, 1.0F, 20, true}}) {
    SamplingConfig config;
    config.seed = 5;
    config.temperature = kind.temperature;
    config.top_p = kind.top_p;
    config.top_k = kind.top_k;
    config.frequency_penalty = kind.frequency;
    config.repeat_penalty = kind.repeat;
    if (kind.grammar)
      config.constraint = binding;
    SamplerState written(config);
    config.logit_bias = bias;
    SamplerState asked(config);
    Expect(!config.can_use_unmodified_argmax() && config.shapes_rows() &&
               !asked.CanUseUnmodifiedArgmax() && asked.NeedsConstraintMask() &&
               !asked.PartialLogitSlack(),
           "device samplers leave the request to the host");
    Expect(!asked.WithoutConstraint().config().logit_bias,
           "a draft needs no bias");
    if (kind.grammar) {
      for (const TokenId token : {0, 1, 2, 3}) {
        written.Accept(token);
        asked.Accept(token);
      }
    }
    std::uint64_t random = 9;
    int moved = 0;
    for (int step = 0; step < 200; ++step) {
      std::vector<float> logits(kVocab);
      for (auto& value : logits)
        value = static_cast<float>(
            -2.0 * std::log(superroc::sampling::Uniform(&random) + 1e-9));
      if (kind.grammar)
        logits[3] = -200.0F;  // The string goes on.
      auto moved_row = logits;
      for (const auto& [token, value] : bias->entries)
        if (token < kVocab)
          moved_row[token] += value;
      const auto best = static_cast<TokenId>(std::ranges::max_element(logits) -
                                             logits.begin());
      const auto greedy = written.Distribution(moved_row).best_token();
      if (kind.temperature == 0.0F && !written.ForcedToken() &&
          asked.CanSelectArgmax(best, true) && kind.frequency == 0.0F)
        Expect(best == greedy, "a device argmax stands only where it is right");
      const auto left = asked.CaptureLogprobs(logits, greedy, 4);
      const auto right = written.CaptureLogprobs(moved_row, greedy, 4);
      Expect(left.logprob == right.logprob &&
                 std::ranges::equal(left.top, right.top, {},
                                    &CapturedTokenLogprobs::Entry::token,
                                    &CapturedTokenLogprobs::Entry::token),
             "log probabilities are those of the moved row");
      std::vector<TokenId> ids;
      std::vector<float> few;
      std::vector<float> few_moved;
      for (TokenId id = 6; id < kVocab; id += 7) {
        ids.push_back(id);
        few.push_back(logits[id]);
        few_moved.push_back(moved_row[id]);
      }
      const auto shortlist = asked.Distribution(few, ids);
      const auto expected_shortlist = written.Distribution(few_moved, ids);
      for (TokenId i = 0; i < ids.size(); ++i)
        Expect(shortlist.probability(i) == expected_shortlist.probability(i),
               "a shortlist is moved by its tokens");
      const auto token = asked.Sample(logits);
      Expect(token == written.Sample(moved_row) &&
                 asked.rng_state() == written.rng_state(),
             "the token of the moved row");
      moved += token != best;
      asked.Accept(token);
      written.Accept(token);
    }
    Expect(moved > 10, "the bias decides some steps");
  }

  // Only words taken out: the best token of the row stays the best one.
  SamplingConfig config;
  config.logit_bias =
      std::make_shared<LogitBias>(LogitBias{{{2, -100.0F}, {6, -1.0F}}});
  const SamplerState bans(config);
  Expect(bans.CanSelectArgmax(5) && !bans.CanSelectArgmax(2) &&
             !bans.CanSelectArgmax(6),
         "a ban costs nothing until its token leads");
  config.logit_bias = std::make_shared<LogitBias>(LogitBias{{{2, 4.0F}}});
  const SamplerState pushes(config);
  Expect(pushes.CanSelectArgmax(2) && !pushes.CanSelectArgmax(5),
         "a token that gains most stays the best");
  config.reasoning_budget = Budget(0);
  Expect(SamplerState(config).Sample(Logits(1)) == 3,
         "a spent thought ends whatever the bias says");
}

int main() {
  TestAGivenTextIsRead();
  TestLogitBiasIsPartOfTheRow();
  TestThinkingLimitBesideALogitBias();
  TestEveryRequestKindHasOneRoute();
  TestPartialLogitsMatchTheCompleteRow();
  TestTopDecidesAFlatRow();
  TestPartialLogitsRefuseWhatTheyCannotDecide();
  TestPartialLogitsUnderAGrammar();
  TestWideNucleus();
  TestSparsePenaltiesWithMaskedTokens();
  TestMinPLargeVocabulary();
  TestReasoningBudgetForcesTheEnd();
  TestReasoningBudgetWaitsForTheModel();
  TestReasoningBudgetLeadingThoughtOnly();
  TestReasoningBudgetOpenerOfSeveralTokens();
  TestReasoningGuardAndBanWaitForTheModel();
  TestEarlyEndAndNoBudget();
  TestReasoningBudgetMatchesLlamaCpp();
  TestReasoningBudgetKeepsLiteralAnswer();
  TestReasoningBudgetWithGrammar();
  TestLoopGuardFiresOnThirdCopy();
  TestLoopGuardFiresAtLongPeriods();
  TestLoopGuardCopiesCarryState();
  TestLoopGuardIgnoresCorruptedCopy();
  TestLoopGuardHonoursMinPeriod();
  TestLoopGuardForcesEndThenAnswers();
  TestForcedEndSurvivesTheRestOfAStep();
  TestLoopGuardEndsNaturally();
  TestLoopGuardUnsetIsUnchanged();
  TestLoopGuardWithBudget();
  TestLoopGuardPeriodParsing();
  TestAnswerWatchEndsTheThought();
  TestWholeNumberWatchAcrossTokens();
  TestReasoningDecider();
  TestDeciderLoops();
  TestGreedyBlockGuard();
  TestOwnLoopGuard();
  TestDeciderPeriodSearch();
  TestDeciderLongHistory();
  TestDeciderSkipsJsonData();
  TestAnswerWatchBesideTheOthers();
  TestReasoningCloseMessageWithBudget();
  TestReasoningCloseMessageWithGuard();
  TestReasoningCloseMessageBehindWhiteSpace();
  TestReasoningWordBanGreedy();
  TestReasoningWordBanSampled();
  TestReasoningWordBanEndsAfterReasoning();
  TestReasoningWordBanEmptyMatchSet();
  TestReasoningWordBanDraftRejected();
  TestReasoningBudgetGuardMessageBanCombined();
  TestConstraintToleratesPaddedLogits();
  std::cout << "sampling_test passed\n";
  return 0;
}
