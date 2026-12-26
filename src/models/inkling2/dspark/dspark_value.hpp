#ifndef SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_VALUE_HPP_
#define SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_VALUE_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "src/core/speculative/round_cost.hpp"

namespace superroc::hip {

// Draft width by expected value. A round is worth its expected tokens minus
// the time it takes, counted in plain steps. The rule keeps the width with the
// best value from the links' own probabilities, and skips drafting while the
// recent rounds gained less than a threshold.
//
// Accept probabilities per link and probability bin for the Q8_0 drafter,
// fitted on a calibration prompt set (Laplace toward the link mean). Each
// request starts from them and learns from its own accepts.
inline constexpr double kValueProb[7][12] = {
    {0.7541010498687664, 0.06404886162485503, 0.23229858900616146,
     0.2635004953424939, 0.3275059079330951, 0.37631176833864627,
     0.4740695001568201, 0.5544293408513211, 0.5786559637412874,
     0.6816166699681409, 0.7315155639027264, 0.9435518510962041},
    {0.7276484663911247, 0.10650424189688927, 0.2217106986366441,
     0.16707870585399406, 0.3049873573461888, 0.2619633704666277,
     0.4419823108389883, 0.43003749248230944, 0.5312947159115132,
     0.5481873324737817, 0.6620566973419968, 0.9342024132364396},
    {0.3614349775784753, 0.10084703537618335, 0.16740618362048618,
     0.1372286995515695, 0.21799042334878774, 0.25912589518773843,
     0.3929136181260326, 0.38958304319973264, 0.4524459845087648,
     0.6045179372197309, 0.6183482810164425, 0.9218843889468173},
    {0.8674524400330852, 0.05653114462047464, 0.10985014353135795,
     0.13864928381057415, 0.20162536000079725, 0.1707643355108793,
     0.35664956194239, 0.4518677260612744, 0.44612060635575856,
     0.5629122163484015, 0.6086682135069231, 0.9299133450160784},
    {0.2509848058525605, 0.2504220596510974, 0.23764772087788408,
     0.19123440034426828, 0.19893078221722005, 0.30519050614055415,
     0.4506157490413684, 0.44052308599297907, 0.5192762218085797,
     0.6238593870799782, 0.5980236353404614, 0.9206547429717893},
    {0.3598654708520179, 0.1563391765185487, 0.18152811314246292,
     0.16342088404868674, 0.1513672733667458, 0.24940648905302032,
     0.3681310329102379, 0.4359276430797294, 0.3852115422109573,
     0.5167086430370416, 0.7097843717202557, 0.9118858018288304},
    {0.34215991692627207, 0.17107995846313603, 0.19173713098946746,
     0.12281066112841814, 0.16240913811007268, 0.16240913811007268,
     0.3428194549689877, 0.4083503419629749, 0.5443242061540143,
     0.5227610788358451, 0.5023331624538296, 0.9010269241368235},
};

// Starting costs in ms, measured on one Strix Halo box (depth buckets below
// 1K, 1K-8K, 8K-20K, above 20K); measured rounds replace them (ValuePrices).
inline constexpr double kValueInitPlain[4] = {
    20.576131687242796, 21.978021978021978, 24.096385542168676,
    26.31578947368421};
inline constexpr double kValueInitDraft[4][8] = {
    {0.0, 3.41796875, 3.7291666666666665, 4.0475, 4.3421875, 4.6046875,
     4.9328125, 5.0609375},
    {0.0, 4.220138888888889, 4.4828125, 4.807142857142857, 5.146428571428571,
     5.392857142857143, 5.700892857142857, 5.828571428571428},
    {0.0, 4.221875, 4.48046875, 4.81484375, 5.130357142857143,
     5.390178571428572, 5.715178571428572, 5.852678571428571},
    {0.0, 4.204375000000001, 4.49921875, 4.8374999999999995, 5.128571428571428,
     5.373214285714285, 5.715178571428572, 5.863392857142857}};
inline constexpr double kValueInitVerify[4][9] = {
    {0.0, 20.576131687242796, 29.6578125, 36.168749999999996, 41.84875,
     47.2796875, 53.15, 61.646875, 77.9203125},
    {0.0, 21.978021978021978, 32.05972222222223, 39.3421875, 45.574107142857144,
     51.99375, 58.221428571428575, 67.06607142857142, 83.81160714285714},
    {0.0, 24.096385542168676, 36.261874999999996, 45.74140625, 54.38125,
     63.089285714285715, 71.18035714285715, 82.63571428571429,
     102.17142857142858},
    {0.0, 26.31578947368421, 40.71625, 52.440625, 63.175000000000004,
     73.96517857142858, 84.73303571428572, 98.62232142857144,
     119.97500000000001}};

inline constexpr double kValueThr = 0.05;
inline constexpr int kValueProbe = 2;
inline constexpr double kValueAlpha = 0.35;
inline constexpr double kValuePrior = 40.0;

inline unsigned ValueBucketForDepth(std::uint32_t depth) noexcept {
  if (depth < 1000U) {
    return 0U;
  }
  if (depth < 8000U) {
    return 1U;
  }
  if (depth < 20000U) {
    return 2U;
  }
  return 3U;
}

inline unsigned ValueBin12(float p) noexcept {
  if (!(p > 0.0F)) {
    return 0U;
  }
  const unsigned b = static_cast<unsigned>(p * 12.0F);
  return b > 11U ? 11U : b;
}

/// What a plain step (index 1) and a check pass of 2 to 8 rows cost at one
/// depth: measured where there are rounds, else the tables above scaled by
/// what was measured.
inline std::array<double, 9> ValuePrices(
    const std::array<speculative::RoundCosts<8>, 4>& costs, unsigned bucket,
    std::uint64_t round) noexcept {
  static constexpr auto kPrior = [] {
    std::array<std::array<double, 9>, 4> prior{};
    for (std::size_t d = 0; d < prior.size(); ++d)
      std::copy_n(kValueInitVerify[d], 9, prior[d].begin());
    return prior;
  }();
  const double scale = speculative::NearestScale<8, 4>(costs, kPrior, bucket);
  std::array<double, 9> prices{};
  for (std::size_t rows = 1; rows < prices.size(); ++rows)
    prices[rows] = costs[bucket].Price(rows, kPrior[bucket], round, scale);
  return prices;
}

/// When the next draft is due while drafting does not pay. Every draft that
/// did not pay doubles the wait, up to kValueProbeMost plain steps; one that
/// paid ends it. A draft costs its time even when no width of it is kept.
inline constexpr int kValueProbeMost = 8;
struct ValueProbe {
  int since = 0;  ///< plain steps since the last draft
  int wait = 1;

  [[nodiscard]] bool Due(int least) const noexcept {
    return since >= std::max(least, wait);
  }
  void Drafted(double gain) noexcept {
    since = 0;
    wait = gain > 0.0 ? 1 : std::min(2 * wait, kValueProbeMost);
  }
};

struct ValueBest {
  std::uint32_t w = 0;
  double value = 0.0;
};

inline ValueBest ValueBestWidth(const float* pmax, std::uint32_t cnt,
                                double lam, double plain,
                                const double* verify_rows,
                                const double prob[7][12]) noexcept {
  double best_v = 1.0 - lam * plain;
  std::uint32_t best_w = 0;
  double run = 1.0;
  double exp_acc = 0.0;
  for (std::uint32_t w = 1; w <= cnt; ++w) {
    const std::uint32_t k = w - 1;
    if (k > 6) {
      break;
    }
    run *= prob[k][ValueBin12(pmax[k])];
    exp_acc += run;
    const double v = 1.0 + exp_acc - lam * verify_rows[w + 1];
    if (v > best_v) {
      best_v = v;
      best_w = w;
    }
  }
  return ValueBest{best_w, best_v};
}

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_INKLING2_DSPARK_DSPARK_VALUE_HPP_
