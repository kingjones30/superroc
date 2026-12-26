// The distance between two sets of logits for the same position.
#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace superroc::test {

/// Kullback-Leibler divergence, in nats, of the tokens that `other` predicts
/// from those that `reference` predicts.
inline double LogitDivergence(std::span<const float> reference,
                              std::span<const float> other) {
  if (reference.empty() || reference.size() != other.size())
    throw std::runtime_error("two sets of logits of one size are needed");
  for (const auto logits : {reference, other})
    for (const float value : logits)
      if (!std::isfinite(value))
        throw std::runtime_error("a logit is not finite");
  const double top_a = *std::ranges::max_element(reference);
  const double top_b = *std::ranges::max_element(other);
  double sum_a = 0;
  double sum_b = 0;
  double weighted = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double a = reference[i] - top_a;
    const double b = other[i] - top_b;
    const double p = std::exp(a);
    sum_a += p;
    sum_b += std::exp(b);
    weighted += p * (a - b);
  }
  return weighted / sum_a - std::log(sum_a) + std::log(sum_b);
}

inline double Median(std::vector<double> values) {
  if (values.empty())
    throw std::runtime_error("the median needs a value");
  std::ranges::sort(values);
  const std::size_t half = values.size() / 2;
  return values.size() % 2 ? values[half]
                           : (values[half - 1] + values[half]) / 2;
}

/// The most that the median over several prompts may be between two exact paths
/// of one file. Rounding can send a token of a mixture to another expert, so
/// two good paths part further there. Measured medians:
///
///                      good, worst file   one kernel broken, nearest
///   without experts         0.010                 1.08
///   mixture of experts      0.17                  1.59
constexpr double MaxPathDivergence(bool mixture) {
  return mixture ? 0.5 : 0.1;
}

}  // namespace superroc::test
