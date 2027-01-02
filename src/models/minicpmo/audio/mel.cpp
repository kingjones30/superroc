#include "src/models/minicpmo/audio/mel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>

namespace superroc::models::minicpmo::audio {
namespace {

using Bank = std::array<float, kBands * kBins>;

Bank Slaney() {
  const double step = std::log(6.4) / 27;
  const double top = 15 + std::log(kRate / 2000.0) / step;
  std::array<double, kBands + 2> hz{};
  for (std::size_t i = 0; i < hz.size(); ++i) {
    const double m = top * i / (kBands + 1);
    hz[i] = m < 15 ? m * 200 / 3 : 1000 * std::exp(step * (m - 15));
  }
  Bank bank{};
  for (std::size_t b = 0; b < kBands; ++b) {
    const double lo = hz[b], mid = hz[b + 1], hi = hz[b + 2];
    for (std::size_t f = 0; f < kBins; ++f) {
      const double x = static_cast<double>(f * kRate) / kWindow;
      const double ramp =
          std::min((x - lo) / (mid - lo), (hi - x) / (hi - mid));
      bank[b * kBins + f] =
          static_cast<float>(2 * std::max(0.0, ramp) / (hi - lo));
    }
  }
  return bank;
}

void Validate(std::span<const float> pcm) {
  if (!std::all_of(pcm.begin(), pcm.end(),
                   [](float x) { return std::isfinite(x); })) {
    throw std::runtime_error("MiniCPM-o audio contains non-finite PCM");
  }
}

// Centered STFT. Offline reflection is around the padded 30-second
// waveform. Duplex reflection is around the current sliding buffer.
void AppendLog(std::vector<float>& log, std::span<const float> pcm,
               std::size_t length, std::size_t end) {
  static const auto roots = [] {
    std::array<std::complex<double>, kWindow> r{};
    for (std::size_t j = 0; j < kWindow; ++j) {
      r[j] = std::polar(1.0, -2 * std::numbers::pi * j / kWindow);
    }
    return r;
  }();
  const auto bank = Filters();
  for (std::size_t t = log.size() / kBands; t < end; ++t) {
    std::array<double, kWindow> x{};
    for (std::size_t j = 0; j < kWindow; ++j) {
      const auto offset = t * kHop + j;
      auto i =
          offset < kWindow / 2 ? kWindow / 2 - offset : offset - kWindow / 2;
      if (i >= length)
        i = 2 * length - i - 2;
      if (i < pcm.size())
        x[j] = pcm[i] * (1 - roots[j].real()) / 2;
    }
    std::array<float, kBins> power{};
    for (std::size_t f = 0; f < kBins; ++f) {
      std::complex<double> sum{};
      for (std::size_t j = 0; j < kWindow; ++j)
        sum += x[j] * roots[(f * j) % kWindow];
      power[f] = static_cast<float>(std::norm(sum));
    }
    for (std::size_t b = 0; b < kBands; ++b) {
      float energy = 0;
      for (std::size_t f = 0; f < kBins; ++f)
        energy += bank[b * kBins + f] * power[f];
      log.push_back(std::log10(std::max(1e-10F, energy)));
    }
  }
}

std::vector<float> Scale(std::span<const float> log, std::size_t begin,
                         std::size_t end, bool dynamic) {
  float floor = -10;
  if (dynamic)
    floor = *std::max_element(log.begin(), log.end()) - 8;
  std::vector<float> values;
  values.reserve((end - begin) * kBands);
  for (float x : log.subspan(begin * kBands, (end - begin) * kBands)) {
    values.push_back((std::max(x, floor) + 4) / 4);
  }
  return values;
}

}  // namespace

std::span<const float> Filters() {
  static const Bank bank = Slaney();
  return bank;
}

std::vector<float> Mel(std::span<const float> segment) {
  if (segment.empty() || segment.size() > kSegment) {
    throw std::runtime_error(
        "MiniCPM-o expects a nonempty audio segment of at most 30 seconds");
  }
  Validate(segment);
  std::vector<float> log;
  // Include the right skirt in the maximum before the attention-mask crop.
  AppendLog(log, segment, kSegment,
            std::min(kSegment / kHop, Frames(segment.size() + kWindow / 2)));
  return Scale(log, 0, Frames(segment.size()), true);
}

std::vector<float> StreamingMel::Push(std::span<const float> second) {
  if (second.size() != kRate)
    throw std::runtime_error(
        "MiniCPM-o duplex expects one second of mono 16 kHz PCM");
  Validate(second);
  // The first request is left padded to 1035 ms and consumed in whole
  // hops. The unconsumed samples lead the next request.
  constexpr auto pad = 1035 * kRate / 1000 - kRate;
  if (first())
    pcm_.resize(pad);
  pcm_.insert(pcm_.end(), second.begin(), second.end());
  const auto length = pcm_.size() / kHop * kHop;
  if (length >= kSegment) {
    constexpr auto drop = 10 * kRate;
    pcm_.erase(pcm_.begin(), pcm_.begin() + drop);
    emitted_ -= drop / kHop;
    stable_log_.clear();
  }
  const auto frames = pcm_.size() / kHop;
  const auto buffer = std::span<const float>(pcm_).first(frames * kHop);
  AppendLog(stable_log_, buffer, buffer.size(), frames);
  const auto begin = emitted_ ? emitted_ - kContext : 0;
  emitted_ += kRate / kHop;
  auto out = Scale(stable_log_, begin, emitted_ + kContext,
                   buffer.size() >= 5 * kRate);
  // The last reflected frame is used for normalization only. Recompute
  // it next time with real right context.
  const auto stable = (buffer.size() - kWindow / 2) / kHop + 1;
  stable_log_.resize(stable * kBands);
  return out;
}

}  // namespace superroc::models::minicpmo::audio
