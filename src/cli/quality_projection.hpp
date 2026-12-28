#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace superroc::cli::capture {
struct Projection {
  int top;
  double target;
  std::vector<double> lp;
};

// Normalize over the full head. Sum the complement directly, since
// 1 - selected_mass loses the tail on confident predictions.
inline Projection Project(std::span<const float> logits,
                          std::span<const int> ids, int target) {
  const auto valid = [&](int i) {
    return i >= 0 && static_cast<size_t>(i) < logits.size();
  };
  if (!valid(target) || ids.empty() || ids.size() >= logits.size())
    throw std::invalid_argument("invalid target or support size");
  std::vector<uint8_t> selected(logits.size());
  for (int id : ids) {
    if (!valid(id) || selected[id])
      throw std::invalid_argument("invalid or duplicate teacher id");
    selected[id] = 1;
  }
  size_t top = 0;
  double other = -INFINITY;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i]))
      throw std::invalid_argument("nonfinite logit");
    if (logits[i] > logits[top])
      top = i;
    if (!selected[i])
      other = std::max(other, double(logits[i]));
  }
  double sum = 0;
  for (size_t i = 0; i < logits.size(); ++i)
    if (!selected[i])
      sum += std::exp(logits[i] - other);
  const double peak = logits[top];
  const double tail = (other - peak) + std::log(sum);
  double mass = std::exp(tail);
  for (int id : ids)
    mass += std::exp(logits[id] - peak);
  const double z = std::log(mass);
  Projection p{static_cast<int>(top), (logits[target] - peak) - z, {}};
  for (int id : ids)
    p.lp.push_back((logits[id] - peak) - z);
  p.lp.push_back(std::min(0.0, tail - z));
  return p;
}
}  // namespace superroc::cli::capture
