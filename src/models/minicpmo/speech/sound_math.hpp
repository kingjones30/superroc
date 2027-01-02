#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace superroc::models::minicpmo::speech::sound {
using Vec = std::vector<float>;
using View = std::span<const float>;
constexpr int hop = 480, bins = 9, fft = 16, shift = 4, delay = 8, history = 31;
// Prompt capacity plus the longest whole causal reference.
constexpr int max_keys = 1000 + 2 * 600;
constexpr float pi = std::numbers::pi_v<float>;

inline Vec Times(int steps) {
  if (steps <= 0)
    throw std::runtime_error("Invalid flow step count.");
  Vec t(steps + 1);
  const float delta = 1.F / steps;
  for (int i = 0; i <= steps; ++i) {
    float fraction =
        i < (steps + 1) / 2 ? i * delta : 1.F - (steps - i) * delta;
    t[i] = 1.F - std::cos(fraction * .5F * pi);
  }
  return t;
}

// Each output row is ordered by input channel then tap, as in GGUF.
template<class T>
std::vector<T> Columns(std::span<const T> x, int in, int rows, int kernel,
                       int left, int dilation, int stride) {
  std::vector<T> cols(std::size_t(rows) * in * kernel);
  for (int t = 0; t < rows; ++t)
    for (int j = 0; j < kernel; ++j) {
      int r = t * stride + j * dilation - left;
      if (r < 0 || r >= int(x.size() / in))
        continue;
      for (int c = 0; c < in; ++c)
        cols[(t * in + c) * kernel + j] = x[r * in + c];
    }
  return cols;
}

struct Transform {
  std::array<float, fft> window;
  float cosine[fft][bins], sine[fft][bins];

  Transform() {
    for (int j = 0; j < fft; ++j) {
      double angle = 2 * std::numbers::pi * j / fft;
      window[j] = float(.5 - .5 * std::cos(angle));
      for (int k = 0; k < bins; ++k) {
        cosine[j][k] = float(std::cos(angle * k));
        sine[j][k] = float(std::sin(angle * k));
      }
    }
  }

  Vec Forward(View x) const {
    const int n = int(x.size());
    if (n <= fft / 2 || n % shift)
      throw std::runtime_error("Invalid STFT input.");
    Vec y((n / shift + 1) * 2 * bins);
    for (int t = 0; t <= n / shift; ++t) {
      auto p = y.data() + t * 2 * bins;
      for (int j = 0; j < fft; ++j) {
        int i = std::abs(t * shift + j - fft / 2);
        float a = window[j] * x[i < n ? i : 2 * n - i - 2];
        for (int k = 0; k < bins; ++k) {
          p[k] += a * cosine[j][k];
          p[k + bins] -= a * sine[j][k];
        }
      }
    }
    return y;
  }

  Vec Inverse(View x) const {
    if (x.size() < 4 * bins || x.size() % (2 * bins))
      throw std::runtime_error("Invalid inverse STFT input.");
    const int frames = int(x.size() / (2 * bins));
    Vec y((frames - 1) * shift), weight(y.size());
    for (int t = 0; t < frames; ++t) {
      auto p = x.data() + t * 2 * bins;
      for (int j = 0; j < fft; ++j) {
        int i = t * shift + j - fft / 2;
        if (i < 0 || i >= int(y.size()))
          continue;
        float a = p[0] + (j % 2 ? -p[bins - 1] : p[bins - 1]);
        for (int k = 1; k < bins - 1; ++k)
          a += 2 * (p[k] * cosine[j][k] - p[k + bins] * sine[j][k]);
        y[i] += a * window[j] / fft;
        weight[i] += window[j] * window[j];
      }
    }
    for (std::size_t i = 0; i < y.size(); ++i)
      y[i] /= weight[i];
    return y;
  }
};

inline void AppendFresh(Vec& pcm, View block, int previous, int count) {
  if (previous < 0 || count < 0 || int(block.size()) < (previous + count) * hop)
    throw std::runtime_error("Invalid decoder overlap.");
  auto begin = block.begin() + previous * hop;
  pcm.insert(pcm.end(), begin, begin + count * hop);
}
}  // namespace superroc::models::minicpmo::speech::sound
