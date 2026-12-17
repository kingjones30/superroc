#include "src/core/speculative/spec_controller.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <string>

namespace {

int g_fails = 0;

void Report(bool ok, const char* name, const std::string& detail) {
  if (ok) {
    std::cout << "PASS " << name << std::endl;
  } else {
    std::cout << "FAIL " << name << ": " << detail << std::endl;
    g_fails += 1;
  }
}

struct Rng {
  std::uint64_t x = 1;
  double Next() {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<double>(x >> 11) * 0x1.0p-53;
  }
};

std::size_t BrutePrefix(std::span<const double> a, std::span<const double> V,
                        double lam) {
  double best = -lam * V[1];
  std::size_t best_k = 0;
  double survival = 1.0;
  double sum_s = 0.0;
  for (std::size_t k = 1; k <= a.size(); ++k) {
    survival *= a[k - 1];
    sum_s += survival;
    const double score = sum_s - lam * V[k + 1];
    if (score > best) {
      best = score;
      best_k = k;
    }
  }
  return best_k;
}

double BruteBlock(std::span<const double> a, std::span<const double> V,
                  double lam) {
  double best = 0.0;
  double survival = 1.0;
  double sum_s = 0.0;
  for (std::size_t k = 1; k <= a.size(); ++k) {
    survival *= a[k - 1];
    sum_s += survival;
    const double score = sum_s - lam * (V[k + 1] - V[1]);
    if (score > best) {
      best = score;
    }
  }
  return best;
}

using superroc::speculative::BlockValue;
using superroc::speculative::DinkelbachPrefix;
using superroc::speculative::kSpecBinCenters;
using superroc::speculative::kSpecBins;
using superroc::speculative::kSpecDFlash2Prior;
using superroc::speculative::kSpecMtpPrior;
using superroc::speculative::SeqDraftNext;
using superroc::speculative::SpecAcceptance;
using superroc::speculative::SpecAcceptPrior;
using superroc::speculative::SpecBin;
using superroc::speculative::SpecConfig;
using superroc::speculative::SpecController;
using superroc::speculative::SpecCostModel;
using superroc::speculative::SpecCostPrior;
using superroc::speculative::SpecRate;
using superroc::speculative::SpecSkipTable;

void CheckBins() {
  const float inputs[] = {0.f,
                          0.05f,
                          0.1f,
                          0.89f,
                          0.9f,
                          0.95f,
                          0.98f,
                          0.99f,
                          0.998f,
                          1.f,
                          std::numeric_limits<float>::quiet_NaN(),
                          -1.f};
  const std::size_t expect[] = {0, 0, 1, 8, 9, 10, 11, 12, 13, 13, 0, 0};
  std::string detail;
  bool ok = true;
  for (std::size_t i = 0; i < 12; ++i) {
    const std::size_t got = SpecBin(inputs[i]);
    if (got != expect[i]) {
      ok = false;
      detail = "i=" + std::to_string(i) + " got " + std::to_string(got) +
               " expected " + std::to_string(expect[i]);
      break;
    }
  }
  Report(ok, "bins", detail);
}

struct RandomCase {
  bool prefix_ok = true;
  bool block_ok = true;
  std::string prefix_detail;
  std::string block_detail;
};

RandomCase RunRandomCases(Rng& rng) {
  RandomCase out;
  for (int case_i = 0; case_i < 10000; ++case_i) {
    const std::size_t n = 1u + static_cast<std::size_t>(rng.Next() * 7.0);
    std::array<double, 8> a{};
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = rng.Next();
    }
    const double v1 = 15.0 + rng.Next() * 15.0;
    const double row = 2.0 + rng.Next() * 6.0;
    const double lam = 0.01 + rng.Next() * 0.14;
    std::array<double, 10> V{};
    V[0] = 0.0;
    for (std::size_t r = 1; r <= n + 1; ++r) {
      V[r] = v1 + row * (static_cast<double>(r) - 1.0);
    }
    const std::span<const double> a_span(a.data(), n);
    const std::span<const double> v_span(V.data(), n + 2);
    if (out.prefix_ok) {
      const std::size_t got = DinkelbachPrefix(a_span, v_span, lam);
      const std::size_t expect = BrutePrefix(a_span, v_span, lam);
      if (got != expect) {
        out.prefix_ok = false;
        out.prefix_detail = "case " + std::to_string(case_i) + " got " +
                            std::to_string(got) + " expected " +
                            std::to_string(expect);
      }
    }
    if (out.block_ok) {
      const double got = BlockValue(a_span, v_span, lam);
      const double expect = BruteBlock(a_span, v_span, lam);
      const double diff = std::fabs(got - expect);
      if (!(diff < 1e-12)) {
        out.block_ok = false;
        out.block_detail = "case " + std::to_string(case_i) + " got " +
                           std::to_string(got) + " expected " +
                           std::to_string(expect) + " diff " +
                           std::to_string(diff);
      }
    }
  }
  return out;
}

void CheckObjective() {
  const std::array<double, 4> a{{0.9, 0.9, 0.9, 0.5}};
  std::array<double, 6> V{};
  for (std::size_t r = 1; r <= 5; ++r) {
    V[r] = 20.0 + 5.0 * (static_cast<double>(r) - 1.0);
  }
  const std::size_t at_005 = DinkelbachPrefix(a, V, 0.05);
  const std::size_t at_01 = DinkelbachPrefix(a, V, 0.1);
  double survival = 1.0;
  double sum_s = 0.0;
  double best_ratio = 1.0 / V[1];
  std::size_t ratio_k = 0;
  for (std::size_t k = 1; k <= a.size(); ++k) {
    survival *= a[k - 1];
    sum_s += survival;
    const double ratio = (1.0 + sum_s) / V[k + 1];
    if (ratio > best_ratio) {
      best_ratio = ratio;
      ratio_k = k;
    }
  }
  const bool ok = at_005 == 4 && at_01 == 3 && ratio_k == 3;
  std::string detail;
  if (!ok) {
    detail = "lam0.05 got " + std::to_string(at_005) +
             " expected 4; lam0.1 got " + std::to_string(at_01) +
             " expected 3; ratio got " + std::to_string(ratio_k) +
             " expected 3";
  }
  Report(ok, "objective", detail);
}

void CheckSeqDraft(Rng& rng) {
  bool ok = true;
  std::string detail;
  for (int case_i = 0; case_i < 2000 && ok; ++case_i) {
    std::array<double, kSpecBins> prob{};
    std::array<double, kSpecBins> rate{};
    double mass = 0.0;
    for (std::size_t b = 0; b < kSpecBins; ++b) {
      prob[b] = rng.Next();
      mass += prob[b];
    }
    if (mass == 0.0) {
      for (std::size_t b = 0; b < kSpecBins; ++b) {
        prob[b] = 1.0 / static_cast<double>(kSpecBins);
      }
    } else {
      for (std::size_t b = 0; b < kSpecBins; ++b) {
        prob[b] /= mass;
      }
    }
    for (std::size_t b = 0; b < kSpecBins; ++b) {
      rate[b] = rng.Next();
    }
    const double survival = rng.Next();
    const double dV = rng.Next() * 30.0;
    const double per_draft = rng.Next() * 5.0;
    const double lam = 0.01 + rng.Next() * 0.2;
    double sum = 0.0;
    for (std::size_t b = 0; b < kSpecBins; ++b) {
      const double raw = survival * rate[b] - lam * dV;
      const double gain = raw > 0.0 ? raw : 0.0;
      sum += prob[b] * gain;
    }
    const bool expect = sum >= lam * per_draft;
    const bool got = SeqDraftNext(survival, prob, rate, dV, per_draft, lam);
    if (got != expect) {
      ok = false;
      detail = "case " + std::to_string(case_i) + " got " +
               std::to_string(got ? 1 : 0) + " expected " +
               std::to_string(expect ? 1 : 0);
    }
  }
  Report(ok, "seqdraft", detail);
}

void CheckCensoring() {
  SpecAcceptance model(kSpecBinCenters, 16.0);
  const float kept[] = {0.95f, 0.95f, 0.95f};
  model.Train(std::span<const float>(kept, 3), 1);
  const double center = kSpecBinCenters[10];
  const double rate0 = (16.0 * center + 1.0) / 17.0;
  const double rate1 = (16.0 * center) / 17.0;
  const double w0 = model.Weight(0, 10);
  const double w1 = model.Weight(1, 10);
  const double w2 = model.Weight(2, 10);
  const double r0 = model.Rate(0, 10);
  const double r1 = model.Rate(1, 10);
  const bool ok = w0 == 17.0 && w1 == 17.0 && w2 == 16.0 &&
                  std::fabs(r0 - rate0) < 1e-12 &&
                  std::fabs(r1 - rate1) < 1e-12;
  std::string detail;
  if (!ok) {
    detail = "W0 " + std::to_string(w0) + " W1 " + std::to_string(w1) + " W2 " +
             std::to_string(w2) + " R0 " + std::to_string(r0) + " expected " +
             std::to_string(rate0) + " R1 " + std::to_string(r1) +
             " expected " + std::to_string(rate1);
  }
  Report(ok, "censoring", detail);
}

SpecCostPrior TestPrior() {
  return SpecCostPrior{22.4f, 6.1f, 1.3f, 1.46f, 5.4f};
}

void CheckCost() {
  const SpecCostPrior prior{22.4f, 6.1f, 1.3f, 1.46f, 5.4f};
  SpecCostModel model(prior, false);
  const float before = model.Verify(3, 1000);
  bool ok = std::fabs(static_cast<double>(before) - 34.6) < 1e-3;
  std::string detail;
  if (!ok) {
    detail = "before got " + std::to_string(before) + " expected 34.6";
  }
  for (int i = 0; i < 40; ++i) {
    model.ObserveVerify(3, 1000, 30.f);
  }
  const float measured = model.Verify(3, 1000);
  if (ok && !(std::fabs(static_cast<double>(measured) - 30.0) < 0.05)) {
    ok = false;
    detail = "after40 got " + std::to_string(measured) + " expected 30";
  }
  const float before_outlier = model.Verify(3, 1000);
  model.ObserveVerify(3, 1000, 100.f);
  const float censored = model.Verify(3, 1000);
  if (ok && !(std::fabs(static_cast<double>(censored) -
                        static_cast<double>(before_outlier)) < 1e-6)) {
    ok = false;
    detail = "outlier got " + std::to_string(censored) + " expected " +
             std::to_string(before_outlier);
  }
  for (int i = 0; i < 40; ++i) {
    model.ObserveVerify(2, 1000, 25.f);
    model.ObserveVerify(4, 1000, 35.f);
  }
  double ratio_sum = 0.0;
  int ratio_n = 0;
  for (std::size_t r : {2u, 3u, 4u}) {
    ratio_sum +=
        static_cast<double>(model.Verify(r, 1000)) / model.PriorVerify(r);
    ++ratio_n;
  }
  const double scale = std::clamp(ratio_sum / ratio_n, 0.5, 2.0);
  const double expected6 = scale * model.PriorVerify(6);
  const float got6 = model.Verify(6, 1000);
  if (ok && !(std::fabs(static_cast<double>(got6) - expected6) < 1e-3)) {
    ok = false;
    detail = "width6 got " + std::to_string(got6) + " expected " +
             std::to_string(expected6);
  }
  const float other = model.Verify(6, 20000);
  const double other_expect = model.PriorVerify(6);
  if (ok && !(std::fabs(static_cast<double>(other) - other_expect) < 1e-3)) {
    ok = false;
    detail = "other ctx got " + std::to_string(other) + " expected " +
             std::to_string(other_expect);
  }
  SpecCostModel cold(prior, false);
  cold.ObserveVerify(2, 1000, 150.f);
  const float cold_got = cold.Verify(2, 1000);
  const double cold_expect = cold.PriorVerify(2);
  if (ok && !(std::fabs(static_cast<double>(cold_got) - cold_expect) < 1e-3)) {
    ok = false;
    detail = "cold got " + std::to_string(cold_got) + " expected " +
             std::to_string(cold_expect);
  }
  Report(ok, "cost", detail);
}

void CheckFrozen() {
  SpecCostModel model(TestPrior(), true);
  for (int i = 0; i < 3; ++i) {
    model.ObserveVerify(3, 1000, 30.f);
  }
  const float got = model.Verify(3, 1000);
  const double expect = 22.4 + 12.2;
  const bool ok = std::fabs(static_cast<double>(got) - expect) < 1e-3;
  std::string detail;
  if (!ok) {
    detail =
        "got " + std::to_string(got) + " expected " + std::to_string(expect);
  }
  Report(ok, "frozen", detail);
}

void CheckRate() {
  SpecRate rate(0.05);
  const double seed = rate.Lambda();
  for (int i = 0; i < 64; ++i) {
    rate.Observe(2.0, 40.0);
  }
  const double slow = rate.Lambda();
  for (int i = 0; i < 64; ++i) {
    rate.Observe(10.0, 10.0);
  }
  const double fast = rate.Lambda();
  const bool ok = std::fabs(seed - 0.05) < 1e-12 &&
                  std::fabs(slow - 0.05) < 1e-12 &&
                  std::fabs(fast - 0.1) < 1e-12;
  std::string detail;
  if (!ok) {
    detail = "seed " + std::to_string(seed) + " slow " + std::to_string(slow) +
             " fast " + std::to_string(fast) + " expected 0.05 0.05 0.1";
  }
  Report(ok, "rate", detail);
}

void CheckSkip() {
  SpecSkipTable first;
  SpecSkipTable second;
  for (int i = 0; i < 4; ++i) {
    first.Observe(0, -100.0);
    second.Observe(0, -100.0);
  }
  bool pattern_ok = true;
  bool same = true;
  std::string bits;
  for (int call = 1; call <= 16; ++call) {
    const bool a = first.ShouldCall(0, 0.05, 5.4);
    const bool b = second.ShouldCall(0, 0.05, 5.4);
    const bool expect = call == 8 || call == 16;
    if (a != expect) {
      pattern_ok = false;
    }
    if (a != b) {
      same = false;
    }
    bits.push_back(a ? '1' : '0');
  }
  const bool ok = pattern_ok && same;
  std::string detail;
  if (!ok) {
    detail = "bits " + bits + " expected 0000000100000001 same " +
             std::to_string(same ? 1 : 0);
  }
  Report(ok, "skip", detail);
}

void CheckController() {
  const SpecController controller(SpecConfig{
      7, SpecCostPrior{22.4f, 6.1f, 1.3f, 1.46f, 5.4f}, 0.054, false});
  const float p[] = {0.99f, 0.99f, 0.2f};
  const std::size_t prefix =
      controller.ChoosePrefix(std::span<const float>(p, 3), 1000u);
  const bool high = controller.VerifyDraft(0, 1.0, 0.99f, 1000u);
  const bool low = controller.VerifyDraft(0, 1.0, 0.05f, 1000u);
  const bool ok = prefix == 2 && high && !low;
  std::string detail;
  if (!ok) {
    detail = "prefix got " + std::to_string(prefix) + " expected 2; high " +
             std::to_string(high ? 1 : 0) + " expected 1; low " +
             std::to_string(low ? 1 : 0) + " expected 0";
  }
  Report(ok, "controller", detail);
}

void CheckExplore() {
  const SpecCostPrior prior{22.4f, 6.1f, 1.3f, 1.46f, 5.4f};
  SpecController controller(SpecConfig{7, prior, 0.054, false});
  int explore_n = 0;
  bool explore_at = true;
  std::string bits;
  for (int call = 1; call <= 32; ++call) {
    controller.BeginRound();
    const bool exploring = controller.Exploring();
    const bool expect = call == 16 || call == 32;
    if (exploring) {
      ++explore_n;
    }
    if (exploring != expect) {
      explore_at = false;
    }
    bits.push_back(exploring ? '1' : '0');
  }
  const bool at32 = controller.VerifyDraft(0, 1.0, 0.25f, 1000u);
  controller.BeginRound();
  const bool at33 = controller.VerifyDraft(0, 1.0, 0.25f, 1000u);
  SpecController frozen(SpecConfig{7, prior, 0.054, true});
  for (int call = 0; call < 16; ++call) {
    frozen.BeginRound();
  }
  const bool frozen_exploring = frozen.Exploring();
  const bool ok =
      explore_n == 2 && explore_at && at32 && !at33 && !frozen_exploring;
  std::string detail;
  if (!ok) {
    detail = "bits " + bits + " n " + std::to_string(explore_n) + " at32 " +
             std::to_string(at32 ? 1 : 0) + " at33 " +
             std::to_string(at33 ? 1 : 0) + " frozen " +
             std::to_string(frozen_exploring ? 1 : 0);
  }
  Report(ok, "explore", detail);
}

void CheckPrior() {
  const auto nil = SpecAcceptPrior(nullptr, kSpecMtpPrior);
  const auto parsed = SpecAcceptPrior(
      "0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.5", kSpecMtpPrior);
  const auto rejected = SpecAcceptPrior("0.1,2", kSpecMtpPrior);
  const SpecController controller(SpecConfig{
      7, {22.4f, 6.1f, 1.3f, 1.46f, 5.4f}, 0.054, false, kSpecDFlash2Prior});
  const double rate = controller.RateFor(0, 0.85f);
  const bool ok = nil[7] == 0.573 && parsed[13] == 0.5 &&
                  rejected[13] == 0.990 && std::fabs(rate - 0.534) < 1e-9;
  std::string detail;
  if (!ok) {
    detail = "nil7 " + std::to_string(nil[7]) + " expected 0.573; parsed13 " +
             std::to_string(parsed[13]) + " expected 0.5; rejected13 " +
             std::to_string(rejected[13]) + " expected 0.990; rate " +
             std::to_string(rate) + " expected 0.534";
  }
  Report(ok, "prior", detail);
}

}  // namespace

int main() {
  Rng rng;
  CheckBins();
  const RandomCase random_cases = RunRandomCases(rng);
  Report(random_cases.prefix_ok, "prefix", random_cases.prefix_detail);
  CheckObjective();
  Report(random_cases.block_ok, "blockvalue", random_cases.block_detail);
  CheckSeqDraft(rng);
  CheckCensoring();
  CheckCost();
  CheckFrozen();
  CheckRate();
  CheckSkip();
  CheckController();
  CheckExplore();
  CheckPrior();
  return g_fails == 0 ? 0 : 1;
}
