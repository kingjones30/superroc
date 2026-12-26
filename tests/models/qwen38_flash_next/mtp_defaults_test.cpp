#include "src/models/qwen38_flash_next/mtp_defaults.hpp"

#include "src/models/qwen38_flash_next/draft77.hpp"

static_assert([] {
  using namespace superroc::models::qwen38_flash_next;
  return Q4Draft77Mode(nullptr) == 0 && Q4Draft77Mode("0") == 0 &&
         Q4Draft77Mode("7") == 7 && Q4Draft77Mode("07") == 8 &&
         Q4Draft77Mode("8") == 8 &&
         Q4Draft77Shape(1, 7, 49152, 2048, false, true, false) &&
         !Q4Draft77Shape(1, 8, 49152, 2048, false, true, false) &&
         !Q4Draft77Shape(1, 7, 512, 2048, false, true, false) &&
         Q4Draft77Shape(2, 8, 6144, 2048, true, false, true) &&
         !Q4Draft77Shape(2, 8, 6144, 2048, true, false, false) &&
         !Q4Draft77Shape(2, 8, 6144, 2048, false, true, true) &&
         Q4Draft77Shape(4, 8, 2048, 6144, true, false, false) &&
         Q4Draft77Shape(4, 7, 2048, 6144, false, true, false) &&
         !Q4Draft77Shape(4, 7, 2048, 6144, false, false, false) &&
         !Q4Draft77Shape(4, 9, 2048, 6144, true, false, false) &&
         !Q4Draft77Shape(4, 0, 2048, 6144, true, false, false);
}());
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/models/qwen/hip/dflash/path_confidence.hpp"
#include "src/models/qwen38_flash_next/copy_width.hpp"
#include "src/models/qwen38_flash_next/exact72.hpp"
#include "src/models/qwen38_flash_next/mtp_policy.hpp"
#include "src/models/qwen38_flash_next/mtp_speed.hpp"
#include "src/models/qwen38_flash_next/prefix_price.hpp"

namespace qfn = superroc::models::qwen38_flash_next;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void CheckHnormDefaults() {
  // The 2560-wide profile keeps the per-stream norm; the 2048-wide profile
  // drafts better with the whole-row norm.
  Require(qfn::MtpHnormPerStream(nullptr, 2560),
          "unset hnorm on the 2560-wide profile left the per-stream norm");
  Require(!qfn::MtpHnormPerStream(nullptr, 2048),
          "unset hnorm on the 2048-wide profile kept the per-stream norm");
  Require(!qfn::MtpHnormPerStream("", 2048),
          "empty hnorm on the 2048-wide profile kept the per-stream norm");
  Require(qfn::MtpHnormPerStream("1", 2048),
          "hnorm=1 did not select the per-stream norm");
  Require(!qfn::MtpHnormPerStream("0", 2560),
          "hnorm=0 did not select the whole-row norm");
  Require(!qfn::MtpHnormPerStream("x", 2560),
          "hnorm text other than 1 did not select the whole-row norm");
}

void CheckProposalGateDefaults() {
  Require(qfn::MtpProposalGate(nullptr, 2560) < 0.F,
          "unset gate on the 2560-wide profile gated drafts");
  Require(qfn::MtpProposalGate(nullptr, 2048) == 0.5F,
          "unset gate on the 2048-wide profile is not 0.5");
  Require(qfn::MtpProposalGate("0.6", 2048) == 0.6F, "gate 0.6 did not parse");
  Require(qfn::MtpProposalGate("off", 2048) < 0.F,
          "gate text that is not a number did not turn the gate off");
  Require(qfn::MtpProposalGate("2", 2560) == 1.F, "gate 2 did not clamp to 1");
  Require(qfn::MtpProposalGate("-1", 2048) == 0.F,
          "gate -1 did not clamp to 0");
  Require(qfn::MtpProposalGate("", 2560) < 0.F,
          "empty gate text gated the 2560-wide profile");
}

void CheckBoundary() {
  using qfn::MtpPaidBoundary;
  Require(MtpPaidBoundary(0, .17F, 1, .17F, .6F, -1, 64), "first paid draft");
  Require(MtpPaidBoundary(1, .27F, 1.9F, .3F, .6F, -1, 64), "terminal draft");
  Require(!MtpPaidBoundary(1, .01F, 1.9F, .1F, .6F, -1, 64), "low survival");
  Require(!MtpPaidBoundary(1, .27F, 1.9F, .3F, .6F, .4F, 64), "chain floor");
  Require(!MtpPaidBoundary(0, .2F, 1, .2F, .6F, -1, 4097), "long context");
  Require(!MtpPaidBoundary(7, .5F, 1, .5F, .6F, -1, 32), "depth cap");
  Require(!MtpPaidBoundary(0, .9F, 1, .9F, .6F, -1, 32), "confident draft");
  using A = qfn::MtpGateAction;
  using qfn::MtpFirstVerify;
  using qfn::MtpGateDecision;
  Require(MtpFirstVerify(true, 1, .45F, .6F, .3F) &&
              !MtpFirstVerify(false, 1, .45F, .6F, .3F) &&
              !MtpFirstVerify(true, 2, .45F, .6F, .3F) &&
              !MtpFirstVerify(true, 1, .25F, .6F, .3F) &&
              !MtpFirstVerify(true, 1, 0.F, .6F, 0.F) &&
              !MtpFirstVerify(true, 1, .6F, .6F, 0.F),
          "only a valid first miss above the chain floor is verified");
  Require(qfn::MtpSharedDraftContext(nullptr, "2") == 0xffffffffU &&
              qfn::MtpSharedDraftContext("", "2") == 0xffffffffU &&
              qfn::MtpSharedDraftContext("8k", "2") == 0xffffffffU &&
              qfn::MtpSharedDraftContext("0", "2") == 0 &&
              qfn::MtpSharedDraftContext("4096", "2") == 4096 &&
              qfn::MtpSharedDraftContext("99999999999", "1") == 0xffffffffU,
          "the shared draft plan has a context limit only when one is set");
  Require(qfn::MtpSharedDraftContext(nullptr, "1") == 4096 &&
              qfn::MtpSharedDraftContext("8k", "1") == 4096 &&
              qfn::MtpSharedDraftContext(nullptr, "0") == 4096 &&
              qfn::MtpSharedDraftContext(nullptr, "") == 4096 &&
              qfn::MtpSharedDraftContext("9000", "1") == 9000,
          "without the plan of whole tiles the limit is 4,096 tokens");
  Require(qfn::MtpSharedDraftPlan(nullptr, true) == "2" &&
              qfn::MtpSharedDraftPlan(nullptr, false).empty() &&
              qfn::MtpSharedDraftPlan("0", true) == "0" &&
              qfn::MtpSharedDraftPlan("1", false) == "1",
          "the shared draft plan is on where experts are read once");
  Require(qfn::MtpSmallHeadWithPenalties(nullptr) &&
              qfn::MtpSmallHeadWithPenalties("") &&
              qfn::MtpSmallHeadWithPenalties("1") &&
              !qfn::MtpSmallHeadWithPenalties("0"),
          "greedy requests with penalties draft over the small head");
  Require(qfn::MtpPlansSampled(nullptr, "2") &&
              !qfn::MtpPlansSampled(nullptr, "") &&
              !qfn::MtpPlansSampled(nullptr, "0") &&
              !qfn::MtpPlansSampled(nullptr, "1") &&
              !qfn::MtpPlansSampled("0", "2") && qfn::MtpPlansSampled("1", "1"),
          "sampled requests share draft lengths where the plan is on");
  Require(qfn::MtpJoinsSharedPlan(false, 7, false) &&
              qfn::MtpJoinsSharedPlan(true, -1, true) &&
              !qfn::MtpJoinsSharedPlan(true, -1, false) &&
              !qfn::MtpJoinsSharedPlan(true, 0, true) &&
              !qfn::MtpJoinsSharedPlan(true, 7, true),
          "a request with a seed keeps its own draft lengths");
  Require(qfn::MtpDraftsGrammar(false, 7, 8) &&
              qfn::MtpDraftsGrammar(true, -1, 8) &&
              qfn::MtpDraftsGrammar(true, 7, 1) &&
              !qfn::MtpDraftsGrammar(true, 0, 2) &&
              !qfn::MtpDraftsGrammar(true, 7, 8),
          "a sampled reply with a seed is the same alone and beside others");
  for (const char* off : {"", "0", "3", "12"})
    Require(qfn::MtpSharedDrafts(off, 8, 7) == 0, "no shared draft plan");
  Require(qfn::MtpSharedDrafts("1", 3, 7) == 0 &&
              qfn::MtpSharedDrafts("1", 4, 7) == 1 &&
              qfn::MtpSharedDrafts("1", 8, 7) == 1,
          "one draft each from four requests up");
  const std::uint32_t filled[] = {0, 0, 3, 4, 3, 2, 1, 1, 1};
  for (std::uint32_t n = 0; n <= 8; ++n) {
    Require(qfn::MtpSharedDrafts("2", n, 7) == filled[n] &&
                n * (filled[n] + 1) <= 16,
            "shared drafts fill at most two eight-row tiles");
    for (std::uint32_t limit = 1; limit <= 7; ++limit)
      Require(qfn::MtpSharedDrafts("2", n, limit) == std::min(filled[n], limit),
              "the shared plan drafts past --draft-tokens");
  }
  Require(!qfn::MtpFlagEnabled(nullptr) && !qfn::MtpFlagEnabled("0") &&
              !qfn::MtpFlagEnabled("10") && qfn::MtpFlagEnabled("1"),
          "boundary flag must be explicitly enabled");
  // Lengths by the clock: greedy or drawn without a seed, and alone.
  static_assert(qfn::MtpPricedByClock(false, -1, 1) &&
                qfn::MtpPricedByClock(false, 7, 1) &&
                qfn::MtpPricedByClock(true, -1, 1));
  static_assert(!qfn::MtpPricedByClock(true, 7, 1) &&
                !qfn::MtpPricedByClock(true, 0, 1) &&
                !qfn::MtpPricedByClock(false, -1, 2) &&
                !qfn::MtpPricedByClock(true, -1, 0));
  Require(qfn::MtpSingleGreedy(true, true, 1) &&
              !qfn::MtpSingleGreedy(false, true, 1) &&
              !qfn::MtpSingleGreedy(true, false, 1) &&
              !qfn::MtpSingleGreedy(true, true, 2),
          "boundary must be single-user greedy only");
  Require(MtpGateDecision(.4F, .4F, .5F, 0.F, false) == A::kSkip &&
              MtpGateDecision(.4F, .4F, .5F, 0.F, true) == A::kVerifyLast,
          "top probability boundary failed");
  Require(MtpGateDecision(.8F, .4F, .5F, .5F, false) == A::kSkip &&
              MtpGateDecision(.8F, .4F, .5F, .5F, true) == A::kVerifyLast,
          "chain probability boundary failed");
  Require(MtpGateDecision(.5F, .3F, .5F, .3F, true) == A::kExtend &&
              MtpGateDecision(.5F, .3F, -1.F, .4F, true) == A::kExtend &&
              MtpGateDecision(0.F, 0.F, .5F, .4F, true) == A::kSkip,
          "equality, disabled gate or invalid proposal changed");
}

void CheckAdaptiveExtension() {
  qfn::MtpLengthController length(5);
  Require(length.WorthExtending(1, 0, .51F, 1.51F),
          "adaptive check cut the second neural draft");
  Require(!length.WorthExtending(2, 2112, .36F, 1.96F),
          "weak cumulative confidence paid for a third draft");
  Require(length.WorthExtending(2, 2112, .9F, 2.85F) &&
              length.WorthExtending(4, 9141, .95F, 4.9F) &&
              !length.WorthExtending(5, 9141, 1.F, 6.F),
          "strong chain failed to reach or respect the cap");
  for (int i = 0; i < 6; ++i)
    length.Observe(0, 2);
  Require(!length.WorthExtending(2, 2112, .9F, 2.85F),
          "recent rejections failed to narrow a marginal chain");
  for (int i = 0; i < 6; ++i)
    length.Observe(2, 2);
  Require(length.WorthExtending(2, 2112, .9F, 2.85F),
          "short successful cycles did not restore deep drafting");
}

void CheckSpeed() {
  qfn::MtpSpeedPolicy policy;
  Require(!policy.Extend(0, 0, 1.F, 1.F) && !policy.Extend(7, 0, 1.F, 8.F) &&
              !policy.Extend(2, 0, 0.F, 2.F),
          "invalid or exhausted neural depth");
  Require(policy.Extend(1, 2112, .6F, 1.6F), "unexpected cold backoff");
  for (unsigned i = 0; i < 6; ++i)
    policy.Observe(2, 1, 25.F);
  Require(!policy.Extend(1, 2112, .6F, 1.6F), "weak second row retained");
  policy.Observe(1, 1, 18.F);
  Require(policy.Extend(1, 2112, .6F, 1.6F), "missing recovery probe");
  for (unsigned i = 0; i < 6; ++i)
    policy.Observe(2, 2, 23.F);
  Require(policy.Extend(1, 2112, .6F, 1.6F), "failed to rebound");
  for (unsigned i = 1; i < 7; ++i)
    Require(policy.Extend(i, 804000, .98F, i + .98F),
            "strong long-context prefix cut early");
  qfn::MtpSpeedPolicy cheap, costly;
  for (int i = 0; i < 6; ++i) {
    cheap.Observe(1, 1, 20.F);
    costly.Observe(1, 1, 20.F);
    cheap.Observe(2, 2, 21.F);
    costly.Observe(2, 2, 34.F);
  }
  Require(cheap.Extend(1, 0, .35F, 1.35F) && !costly.Extend(1, 0, .35F, 1.35F),
          "online prices failed to separate equal acceptance histories");
  policy = {};
  for (int i = 0; i < 6; ++i)
    policy.Observe(5, 0, 18.F);
  Require(policy.Extend(1, 0, .65F, 1.65F),
          "unobserved second draft counted as a rejection");
}

void CheckDeepGuard() {
  using qfn::MtpDeepCut;
  using qfn::MtpDeepMinimum;
  Require(MtpDeepMinimum(nullptr) == 0.F && MtpDeepMinimum("") == 0.F &&
              MtpDeepMinimum("off") == 0.F && MtpDeepMinimum("0.8x") == 0.F &&
              MtpDeepMinimum("-1") == 0.F && MtpDeepMinimum("0") == 0.F &&
              MtpDeepMinimum("1.1") == 0.F && MtpDeepMinimum("nan") == 0.F &&
              MtpDeepMinimum("inf") == 0.F && MtpDeepMinimum("1") == 1.F &&
              MtpDeepMinimum(".90") == .9F,
          "invalid deep probability floor");
  for (std::size_t rows = 1; rows <= 5; ++rows)
    Require(!MtpDeepCut(rows, .1F, .9F), "first five proposals changed");
  Require(!MtpDeepCut(6, .1F, 0.F) && !MtpDeepCut(6, .9F, .9F) &&
              !MtpDeepCut(7, .97F, .9F) && MtpDeepCut(6, .89F, .9F) &&
              MtpDeepCut(7, .88F, .9F) &&
              MtpDeepCut(6, std::numeric_limits<float>::quiet_NaN(), .9F),
          "deep floor boundary, disabled gate or invalid product");
  // Positions 1..5 clear the ordinary gate. The sixth may be pruned
  // before paying for it, or after seeing its own probability.
  const auto simulate = [](float first, float sixth, float seventh) {
    float product = 1.F;
    unsigned forwards = 0, kept = 0;
    while (kept < 7 && !qfn::MtpDeepCut(kept + 1, product, .9F)) {
      ++forwards;
      product *= kept == 0   ? first
                 : kept == 5 ? sixth
                 : kept == 6 ? seventh
                             : 1.F;
      if (qfn::MtpDeepCut(kept + 1, product, .9F))
        break;
      ++kept;
    }
    return std::pair{forwards, kept};
  };
  Require(simulate(.89F, 1.F, 1.F) == std::pair{5U, 5U} &&
              simulate(.95F, .9F, 1.F) == std::pair{6U, 5U} &&
              simulate(.95F, .99F, .9F) == std::pair{7U, 6U} &&
              simulate(.99F, .99F, .99F) == std::pair{7U, 7U},
          "wrong attempted or retained neural depth");
}

void CheckHybridCopyCredit() {
  using qfn::MtpCopyTailCredit;
  Require(MtpCopyTailCredit(true, true, false, 1, 4, 3, 3),
          "complete hybrid copy did not earn credit");
  Require(!MtpCopyTailCredit(false, true, false, 1, 4, 3, 3) &&
              !MtpCopyTailCredit(true, false, false, 1, 4, 3, 3) &&
              !MtpCopyTailCredit(true, true, true, 1, 4, 3, 3) &&
              !MtpCopyTailCredit(true, true, false, 2, 4, 3, 3) &&
              !MtpCopyTailCredit(true, true, false, 0, 4, 3, 3),
          "hybrid credit leaked outside the single greedy path");
  Require(!MtpCopyTailCredit(true, true, false, 1, 0, 3, 3) &&
              !MtpCopyTailCredit(true, true, false, 1, 4, 0, 0) &&
              !MtpCopyTailCredit(true, true, false, 1, 4, 3, 0) &&
              !MtpCopyTailCredit(true, true, false, 1, 4, 3, 2),
          "pure, empty, unverified or rejected copies earned hybrid credit");
  // A fully accepted 4+3 round earns three copy hits, just like a pure
  // three-token copy. The following round is still priced by the old rule.
  const unsigned hits =
      MtpCopyTailCredit(true, true, false, 1, 4, 3, 3) ? 3 : 0;
  Require(qfn::CopyProposalLimit(26, 12, 0, 0, 0) == 7 &&
              qfn::CopyProposalLimit(26, 12, hits, hits, 0) == 26 &&
              qfn::CopyProposalLimit(26, 11, hits, hits, 0) == 7 &&
              qfn::CopyProposalLimit(26, 12, 2, 2, 0) == 7,
          "continuing-copy price or thresholds changed");
}

void CheckAdaptivePolicy() {
  Require(qfn::MtpAdaptiveEnabled("adaptive") &&
              !qfn::MtpAdaptiveEnabled(nullptr) &&
              !qfn::MtpAdaptiveEnabled("adaptive1") &&
              !qfn::MtpAdaptiveEnabled("fixed"),
          "policy selection requires an exact opt-in");
  qfn::MtpAdaptivePolicy policy;
  Require(!policy.VerifyFirst(.1F, .6F, -1.F, 0) &&
              !policy.VerifyFirst(.4F, .6F, .5F, 0) &&
              !policy.VerifyFirst(.6F, .6F, -1.F, 0) &&
              policy.VerifyFirst(.4F, .6F, -1.F, 0),
          "first proposal pricing or explicit gate failed");
  for (int i = 0; i < 4; ++i)
    policy.Observe(0, 1, true);
  Require(
      !policy.VerifyFirst(.4F, .6F, -1.F, 0) && policy.Extend(2, .35F, 2.F, 0),
      "failed first guesses must cool down independently");
  for (int i = 0; i < 3; ++i)
    policy.Observe(0, 0, false);
  Require(policy.VerifyFirst(.4F, .6F, -1.F, 0),
          "gated cycles must advance the recovery probe");
  policy = {};
  policy.Observe(0, 7, false);
  Require(policy.Extend(1, .60F, 1.6F, 0) && !policy.Extend(2, .40F, 2.F, 0),
          "censored tail counted as failures or marginal tail retained");
  for (int i = 0; i < 5; ++i)
    policy.Observe(0, 1, false);
  Require(!policy.Extend(1, .6F, 1.6F, 0),
          "unproductive first row failed to shorten the chain");
  for (unsigned d = 1; d < 7; ++d)
    Require(policy.Extend(d, .85F, d + .85F, 804000),
            "strong long prefix was shortened");
  Require(!policy.Extend(0, 1.F, 1.F, 0) && !policy.Extend(7, 1.F, 8.F, 0),
          "adaptive depth outside the graph");
  policy.Observe(0, 1, false);
  Require(policy.Extend(2, .35F, 2.F, 0), "eighth probe did not reopen");
  policy.Observe(7, 7, false);
  Require(policy.Extend(2, .35F, 2.F, 0), "successful run failed to recover");
  policy.Observe(0, 1, false);
  policy = {};
  Require(
      policy.Extend(2, .35F, 2.F, 0) && policy.VerifyFirst(.4F, .6F, -1.F, 0),
      "request reset retained history");
}

void CheckLocalPrice() {
  using Price = qfn::MtpLocalPrice;
  Require(Price::Mode(nullptr) == 0 && Price::Mode("") == 0 &&
              Price::Mode("1x") == 0 && Price::Mode("1") == 1 &&
              Price::Mode("2") == 2,
          "price mode needs exact opt-in");
  Price p;
  Require(!p.Pause() && p.Second(.8F) && !p.Second(.1F),
          "initial width prices");
  Require(!p.VerifyPaid(.15F, .6F, -1.F) && p.VerifyPaid(.20F, .6F, -1.F) &&
              !p.VerifyPaid(.20F, .6F, .25F),
          "paid first price");
  p.Observe(2, 1);
  p.Observe(0, 0);
  p.Observe(0, 2);
  p.Observe(0, 2);
  Require(!p.Pause(), "premature zero");
  p.Observe(0, 2);
  Require(p.Pause() && !p.Pause(), "zero must be followed by retry");
  Require(p.Second(.8F), "censored second counted");
  p.Observe(2, 2);
  Require(!p.Pause(), "recovery after accepted pair");
  for (int i = 0; i < 8; ++i)
    p.Observe(1, 2);
  Require(!p.Second(.8F), "expensive second");
  p = {};
  Require(p.Second(.8F), "reset");
}

void CheckQ4Chain66() {
  using P = qfn::Q4Chain66;
  static_assert(!P::Mode(nullptr) && !P::Mode("") && !P::Mode("0"));
  static_assert(!P::Mode("2x") && !P::Mode("4") && !P::Mode("-1"));
  static_assert(P::Mode("1") == 1 && P::Mode("2") == 2 && P::Mode("3") == 3);
  P p;
  Require(!p.Extend(3, 1, 5, 1.F), "unearned short trial");
  p.Observe(1, 1);
  Require(!p.Extend(3, 1, 5, 1.F), "single short observation");
  p.Observe(1, 1);
  Require(p.Extend(1, 1, 5, .75F) && !p.Extend(2, 1, 5, 1.F), "recovery mode");
  Require(!p.Extend(1, 1, 5, .749F) && !p.Extend(3, 1, 1, 1.F),
          "weak proposal or cap");
  Require(!p.Extend(3, 5, 7, 1.F), "tail without a verified five");
  p.Observe(5, 5);
  Require(p.Extend(2, 5, 7, .65F) && p.Extend(3, 6, 7, .66F),
          "strong long run");
  Require(!p.Extend(1, 5, 7, 1.F) && !p.Extend(2, 5, 5, 1.F) &&
              !p.Extend(3, 6, 7, .649F) && !p.Extend(3, 7, 8, 1.F),
          "long guard");
  for (const float invalid :
       {0.F, -1.F, 1.01F, std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity()})
    Require(!p.Extend(3, 5, 7, invalid), "invalid confidence");
  for (const unsigned mode : {0U, 4U})
    Require(!p.Extend(mode, 5, 7, 1.F), "unrecognized mode");
  p.Observe(7, 6);
  Require(!p.Extend(3, 5, 7, 1.F) && !p.Extend(3, 1, 5, 1.F),
          "partial acceptance earned credit");
  p.Observe(5, 5);
  p.Observe(0, 0);
  Require(!p.Extend(3, 5, 7, 1.F), "empty cycle retained credit");
  p.Observe(7, 7);
  p = {};
  Require(!p.Extend(3, 6, 7, 1.F), "request reset lost");
}

void CheckSpeed99() {
  constexpr float p[]{.96F, .94F, .95F, .99F, .98F, .97F, .98F};
  constexpr float low[]{.35F, .1F, .1F, .1F, .1F, .1F, .1F};
  constexpr float bad[]{.2F, .3F, .2F, .4F, .9F, .1F, 0.F};
  for (unsigned mode : {1U, 2U, 3U}) {
    qfn::Q4Price75 fit, plain;
    fit.speed99.mode = mode;
    for (unsigned i = 0; i < 8; ++i) {
      const auto a = plain.Select(p, 6), b = fit.Select(p, 6);
      Require(a == b && !fit.speed99.decisions, "SPEED99 cold fallback");
      plain.Observe(29.0, 1);
      fit.Observe(29.0, 1);
    }
    Require(fit.speed99.observed == 8 && fit.speed99.bands[0][3].mass > 0. &&
                fit.speed99.bands[1][3].mass == 0.,
            "SPEED99 first-miss censor");
    Require(fit.Select(bad, 6) == 7 && fit.count == 0,
            "SPEED99 invalid confidence");
    Require(fit.Select(low, 6) == 1 && fit.count == 1, "SPEED99 weak chain");
    fit.Observe(20., 2);
    Require(fit.speed99.bands[0][0].mass > 0., "SPEED99 probability bands");
    Require(fit.Select(p, 6) == 7 && fit.count == 7, "SPEED99 strong chain");
    const double before = fit.speed99.Cost(6);
    fit.Observe(60., 8);
    Require(fit.speed99.Cost(6) > before && fit.count == 0,
            "SPEED99 updates selected shape only");
    auto count = fit.speed99.observed;
    fit.Observe(0., 1);
    fit.Observe(155., 1);
    fit.Observe(20., 7);
    Require(fit.speed99.observed == count, "SPEED99 invalid observation");
    const unsigned d = fit.speed99.decisions;
    Require(fit.Select(std::span<const float>(p, 2), 6) <= 2 &&
                fit.speed99.decisions == d,
            "SPEED99 tail changed");
    fit = {};
    Require(
        !fit.speed99.mode && !fit.speed99.decisions && !fit.speed99.observed,
        "SPEED99 request reset");
  }
}

void CheckDfa70() {
  using superroc::hip::kernels::DFlashPathShare;
  float scores[16]{};
  Require(DFlashPathShare(scores, 16, 0) == .0625F, "equal scores");
  scores[7] = 10.F;
  Require(DFlashPathShare(scores, 16, 7) > .999F &&
              DFlashPathShare(scores, 16, 0) < 0.F,
          "corrected winner");
  Require(scores[7] == 10.F && scores[0] == 0.F, "selector mutated");
  scores[3] = std::numeric_limits<float>::quiet_NaN();
  Require(DFlashPathShare(scores, 16, 7) < 0.F &&
              DFlashPathShare(scores, 16, 16) < 0.F,
          "invalid selector");
  const float strong[]{1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F};
  const float weak[]{.999F, .07F, .9F, .9F, .9F, .9F, .9F};
  const float bad[]{.999F, .07F, std::numeric_limits<float>::quiet_NaN()};
  Require(qfn::Q4Dfa70Keep(strong) == 7 && qfn::Q4Dfa70Keep(weak) == 1 &&
              qfn::Q4Dfa70Keep(bad) == 3 && !qfn::Q4Dfa70Keep({}),
          "width");
  for (unsigned mode : {0U, 1U, 2U, 3U}) {
    Require(!qfn::Q4Dfa70Stop(mode, 3, 0) && !qfn::Q4Dfa70Stop(mode, 4, 12) &&
                qfn::Q4Dfa70Stop(mode, 4, 11) == (mode >= 2) &&
                !qfn::Q4Dfa70Stop(mode, 5, 11),
            "early stop boundary");
  }
}

void CheckExact72() {
  using qfn::exact72::Rank;
  using superroc::sampling::SamplingConfig;
  using superroc::sampling::TokenPenalty;
  const float raw[]{1.F, 3.F, 3.F, 2.F, 2.F, -1.F};
  const TokenPenalty hits[]{{1, 2, 1}, {2, 1, 0}, {5, 0, 1}};
  SamplingConfig cfg;
  auto r = Rank(raw, {}, cfg, 1);
  Require(r.raw.id == 1 && r.best[0].id == 1 && r.best[1].id == 2 &&
              r.best[2].id == 3 && r.best[3].id == 4,
          "trace tie order");
  cfg.presence_penalty = 1.5F;
  const auto p = Rank(raw, hits, cfg, 3);
  Require(p.raw.id == 1 && p.chosen.id == 3 && p.best[0].id == 3 &&
              p.best[1].id == 4 && p.raw.adjusted == 1.5 &&
              p.history != r.history && p.logits == r.logits,
          "presence replay");
  cfg.repeat_penalty = 2.F;
  cfg.frequency_penalty = .125F;
  auto q = Rank(raw, hits, cfg, 5);
  Require(q.chosen.adjusted == -2. && q.raw.adjusted == -.25 &&
              q.raw.generated == 2 && q.raw.repeated == 1,
          "penalty order");
  const float ties[]{9.F, 9.F, std::numeric_limits<float>::quiet_NaN()};
  const TokenPenalty one[]{{0, 1, 0}};
  cfg.presence_penalty = 1.e-8F;
  cfg.frequency_penalty = 0.F;
  auto close = Rank(ties, one, cfg, 1);
  Require(close.raw.id == 0 && close.best[0].id == 1 &&
              close.best[1].adjusted < 9. && close.best[1].adjusted > 8.9999999,
          "FP64 near tie");
}

void CheckCacheInPassGridDefaults() {
  // The 2048-wide profile takes its interior grid checkpoints as views of
  // one pass; the 2560-wide profile keeps every grid cut. "1" and "0"
  // override the profile's default in both directions.
  Require(qfn::CacheInPassGridOn(nullptr, 2048),
          "unset grid on the 2048-wide profile kept the cuts");
  Require(!qfn::CacheInPassGridOn(nullptr, 2560),
          "unset grid on the 2560-wide profile took the views");
  Require(qfn::CacheInPassGridOn("", 2048),
          "empty grid text on the 2048-wide profile kept the cuts");
  Require(qfn::CacheInPassGridOn("1", 2048),
          "grid=1 did not take the views on the 2048-wide profile");
  Require(!qfn::CacheInPassGridOn("0", 2048),
          "grid=0 did not keep the cuts on the 2048-wide profile");
  Require(qfn::CacheInPassGridOn("1", 2560),
          "grid=1 did not take the views on the 2560-wide profile");
  Require(!qfn::CacheInPassGridOn("0", 2560),
          "grid=0 did not keep the cuts on the 2560-wide profile");
  Require(!qfn::CacheInPassGridOn("x", 2048),
          "grid text other than 1 or 0 took the views");
}

int main() {
  try {
    CheckQ4Chain66();
    CheckDfa70();
    CheckSpeed99();
    CheckExact72();
    CheckLocalPrice();
    CheckAdaptivePolicy();
    CheckHybridCopyCredit();
    CheckDeepGuard();
    CheckSpeed();
    CheckAdaptiveExtension();
    CheckBoundary();
    CheckHnormDefaults();
    CheckProposalGateDefaults();
    CheckCacheInPassGridDefaults();
    std::cout << "MTP drafter defaults: per-profile hnorm norm and proposal "
                 "gate, adaptive extension, speed policy, deep guard, copy "
                 "credit and adaptive policy pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
