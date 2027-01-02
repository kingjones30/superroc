#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "src/models/minicpmo/speech/talker.hpp"

namespace superroc::models::minicpmo::speech {

inline constexpr Id kEos = 6561;
inline constexpr Id kTextEos = 248101;
inline constexpr Id kAudioBos = 248100;
inline constexpr Id kTextCount = 248144;
inline constexpr unsigned kCapacity = 4096;
inline constexpr unsigned kHidden = 2048;

inline std::vector<Id> Prompt(std::span<const Id> text, bool final) {
  if (text.size() > kCapacity - 1 - unsigned(final))
    throw std::runtime_error("Talker prompt exceeds the cache.");
  for (Id id : text)
    if (id < 0 || id >= kTextCount)
      throw std::runtime_error("Talker text id outside emb_text.");
  std::vector<Id> result(text.begin(), text.end());
  if (final)
    result.push_back(kTextEos);
  result.push_back(kAudioBos);
  return result;
}

inline unsigned Budget(Generation g, unsigned count) {
  if (g.mode == Mode::kSimplex)
    return std::min(g.draws ? g.draws : 500U, std::max(75U, 30U * count));
  if (g.draws)
    return g.draws;
  return g.mode == Mode::kDuplex ? 26U : 2048U;
}

// The first draw bypasses both warpers. Duplex never warps.
inline std::vector<float> Scores(std::span<const float> logits,
                                 std::span<const Id> prior, Mode mode,
                                 bool mask_eos) {
  if (logits.size() != kEos + 1)
    throw std::runtime_error("Talker score count mismatch.");
  std::vector<float> x(logits.begin(), logits.end());
  for (auto& v : x) {
    v /= 0.8F;
    if (!std::isfinite(v))
      throw std::runtime_error("Nonfinite talker score.");
  }
  auto past = prior.last(std::min<std::size_t>(16, prior.size()));
  for (auto it = past.begin(); it != past.end(); ++it) {
    if (*it < 0 || *it >= kEos)
      throw std::runtime_error("Invalid speech history.");
    if (std::find(past.begin(), it, *it) == it) {
      float scale = std::pow(1.05F, float(std::count(it, past.end(), *it)));
      float& v = x[*it];
      v = v < 0 ? v * scale : v / scale;
    }
  }
  std::vector<Id> order(x.size());
  std::iota(order.begin(), order.end(), 0);
  if (!prior.empty() && mode != Mode::kDuplex) {
    std::stable_sort(order.begin(), order.end(),
                     [&](Id a, Id b) { return x[a] > x[b]; });
    double mass = 0;
    for (Id i : order)
      mass += std::exp(double(x[i]) - x[order.front()]);
    double prefix = 0;
    std::size_t n = 0;
    while (n < order.size() && (n < 3 || prefix < 0.85 * mass)) {
      prefix += std::exp(double(x[order[n]]) - x[order.front()]);
      ++n;
    }
    if (n > 25) {
      auto end = n;
      n = 25;
      while (n < end && x[order[n]] == x[order[24]])
        ++n;
    }
    order.resize(n);
  }
  if (mask_eos)
    std::erase(order, kEos);
  float peak = x[order.front()];
  for (Id i : order)
    peak = std::max(peak, x[i]);
  std::vector<float> probs(x.size());
  double sum = 0;
  for (Id i : order) {
    probs[i] = std::exp(x[i] - peak);
    sum += probs[i];
  }
  for (auto& p : probs)
    p = static_cast<float>(p / sum);
  return probs;
}

}  // namespace superroc::models::minicpmo::speech
