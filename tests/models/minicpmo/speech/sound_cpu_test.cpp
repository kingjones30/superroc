#include <iostream>

#include "src/models/minicpmo/speech/sound_math.hpp"
#include "tests/testing/or_inf.hpp"

using namespace superroc::models::minicpmo::speech::sound;
int main() try {
  Vec x{1, 2, 3, 4};
  if (Columns<float>(x, 1, 4, 2, 2, 2, 1) != Vec{0, 1, 0, 2, 1, 3, 2, 4} ||
      Columns<float>(x, 1, 2, 3, 0, 1, 2) != Vec{1, 2, 3, 3, 4, 0})
    throw std::runtime_error("convolution padding");
  auto t = Times(10);
  auto short_grid = Times(5);
  for (int i = 0; i <= 5; ++i)
    if (std::abs(short_grid.at(i) - t.at(i * 2)) > 1e-6)
      throw std::runtime_error("five-step cosine time grid");
  if (t.front() != 0 || std::abs(t.back() - 1) > 1e-6 ||
      std::abs(t[5] - (1 - std::sqrt(.5))) > 1e-6 ||
      !std::is_sorted(t.begin(), t.end()))
    throw std::runtime_error("cosine time grid");
  Transform transform;
  Vec wave(hop * 3);
  for (int i = 0; i < int(wave.size()); ++i)
    wave[i] = std::sin(pi * i / bins);
  Vec back = transform.Inverse(transform.Forward(wave));
  if (back.size() != wave.size())
    throw std::runtime_error("center crop");
  float peak = 0;
  for (std::size_t i = 0; i < wave.size(); ++i)
    peak = std::max(peak, superroc::test::OrInf(std::abs(wave[i] - back[i])));
  if (peak > 1e-5F)
    throw std::runtime_error("inverse transform");
  Vec joined;
  AppendFresh(joined, wave, 0, 2);
  AppendFresh(joined, wave, 2, 1);
  if (joined != wave)
    throw std::runtime_error("stream overlap");
  std::cout << "padding, grid, overlap and STFT pass, peak " << peak << '\n';
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
