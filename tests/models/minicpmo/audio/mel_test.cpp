#include "src/models/minicpmo/audio/mel.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace superroc::models::minicpmo::audio;

void Check(bool ok, const char* detail) {
  if (!ok)
    throw std::runtime_error(detail);
}

void TestLengths() {
  for (std::size_t n = kRate / 10; n <= 65 * kRate; ++n) {
    const auto frames =
        static_cast<std::size_t>(std::ceil(static_cast<double>(n) / 160));
    const auto conv = (frames - 1) / 2 + 1;
    Check(Frames(n) == frames && Rows(n) == (conv - 5) / 5 + 1,
          "placeholder length mismatch");
    Check(Rows(n) == n / kSegment * Rows(kSegment) + Rows(n % kSegment),
          "segment length mismatch");
  }
  Check(Rows(kRate) == 10, "one second must yield ten rows");
}

void TestWaves() {
  std::vector<float> wave(kRate);
  auto mel = Mel(wave);
  Check(mel.size() == 100 * kBands &&
            std::all_of(mel.begin(), mel.end(),
                        [](float x) { return x == (-10.F + 4) / 4; }),
        "silence");
  wave[0] = 1;
  mel = Mel(wave);
  auto bank = Filters();
  Check(bank[1] == 0.02486259490251541F, "GGUF first nonzero coefficient");
  for (std::size_t b = 0; b < kBands; ++b) {
    double energy = 0;
    for (float coeff : bank.subspan(b * kBins, kBins))
      energy += coeff;
    Check(std::abs(mel[b] - (std::log10(energy) + 4) / 4) < 1e-5,
          "centered click");
  }
  for (std::size_t i = 0; i < wave.size(); ++i)
    wave[i] =
        static_cast<float>(std::sin(2 * std::numbers::pi * 1000 * i / kRate));
  mel = Mel(wave);
  // A periodic Hann spreads this bin-centered tone over three bins.
  constexpr auto peak = 1000 * kWindow / kRate;
  const auto maximum = *std::max_element(mel.begin(), mel.end());
  for (std::size_t b = 0; b < kBands; ++b) {
    const auto f = b * kBins + peak;
    const auto energy = std::pow(kWindow / 4.0, 2) *
                        (bank[f] + (bank[f - 1] + bank[f + 1]) / 4);
    const double expect =
        std::max((std::log10(std::max(1e-10, energy)) + 4) / 4, maximum - 2.0);
    Check(std::abs(mel[50 * kBands + b] - expect) < 1e-5,
          "Hann sine or dynamic clipping");
  }
}

void TestStream() {
  StreamingMel stream;
  std::vector<float> unit(kRate);
  std::vector<float> prev;
  for (std::size_t sec = 0; sec < 65; ++sec) {
    unit.back() = 1;
    auto mel = stream.Push(unit);
    Check(mel.size() == (100 + (sec ? 2 : 1) * kContext) * kBands,
          "stream context");
    if (sec == 0)
      Check(mel.front() == (-10.F + 4) / 4, "stream fixed floor");
    if (sec >= 4)
      Check(mel.front() > (-10.F + 4) / 4, "stream dynamic floor");
    if (sec && sec != 4)
      Check(std::equal(prev.end() - 2 * kContext * kBands, prev.end(),
                       mel.begin()),
            "stream overlap");
    prev = std::move(mel);
  }
}
}  // namespace

int main() {
  try {
    TestLengths();
    TestWaves();
    TestStream();
    std::cout << "MiniCPM-o mel, stream and length tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
