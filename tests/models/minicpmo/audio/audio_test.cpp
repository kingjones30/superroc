#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "src/models/minicpmo/audio/encoder.hpp"
#include "src/models/minicpmo/audio/mel.hpp"
#include "tests/testing/or_inf.hpp"

namespace {
namespace fs = std::filesystem;
using namespace superroc::models::minicpmo::audio;

// ref_hear writes little-endian float32, C order, one or two dimensions.
std::vector<float> Read(const fs::path& path, std::size_t width = 0) {
  std::ifstream in(path, std::ios::binary);
  auto invalid = [&] {
    throw std::runtime_error("Missing or invalid float32 NPY: " +
                             path.string());
  };
  char magic[6];
  if (!in.read(magic, sizeof(magic)) ||
      std::string_view(magic, sizeof(magic)) != "\x93NUMPY")
    invalid();
  const auto version = in.get();
  if (version < 1 || version > 3 || in.get() != 0)
    invalid();
  unsigned bytes = 0;
  for (int i = 0; i < (version == 1 ? 2 : 4); ++i) {
    const auto b = in.get();
    if (b < 0)
      invalid();
    bytes |= static_cast<unsigned>(b) << (8 * i);
  }
  if (bytes > fs::file_size(path))
    invalid();
  std::string header(bytes, '\0');
  if (!in.read(header.data(), bytes) ||
      header.find("'descr': '<f4'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos)
    invalid();
  constexpr std::string_view field = "'shape': (";
  auto pos = header.find(field);
  if (pos == std::string::npos)
    invalid();
  pos += field.size();
  std::size_t used = 0;
  const auto rows = std::stoull(header.substr(pos), &used);
  const auto suffix = width ? ", " + std::to_string(width) + ")" : ",)";
  if (header.compare(pos + used, suffix.size(), suffix) != 0)
    invalid();
  const auto stride = std::max<std::size_t>(width, 1);
  if (rows > std::numeric_limits<std::size_t>::max() / stride / sizeof(float))
    invalid();
  const auto n = static_cast<std::size_t>(rows) * stride;
  if (static_cast<std::uintmax_t>(in.tellg()) + n * sizeof(float) !=
      fs::file_size(path))
    invalid();
  std::vector<float> values(n);
  if (n && !in.read(reinterpret_cast<char*>(values.data()),
                    static_cast<std::streamsize>(n * sizeof(float))))
    invalid();
  return values;
}

struct Compare {
  fs::path root;
  bool passed = true;

  void Stage(const fs::path& path, std::span<const float> actual,
             std::size_t width, bool final = false) {
    auto ref = Read(root / path, width);
    if (ref.size() != actual.size() || ref.empty())
      throw std::runtime_error("Row count mismatch in " + path.string());
    double dot = 0, xx = 0, yy = 0, err = 0, peak = 0, worst = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double x = actual[i], y = ref[i], d = x - y;
      if (!std::isfinite(x) || !std::isfinite(y))
        throw std::runtime_error("Non-finite value in " + path.string());
      dot += x * y;
      xx += x * x;
      yy += y * y;
      err += d * d;
      peak = std::max(peak, std::abs(y));
      worst = std::max(worst, superroc::test::OrInf(std::abs(d)));
    }
    const double cosine =
        xx && yy ? dot / std::sqrt(xx * yy) : double(xx == yy);
    const double max_rel = peak ? worst / peak : (worst ? INFINITY : 0);
    const double rms_rel = yy ? std::sqrt(err / yy) : (err ? INFINITY : 0);
    std::cout << path.string() << " rows=" << ref.size() / width
              << " cosine=" << std::setprecision(10) << cosine
              << " max_abs=" << worst << " max_rel=" << max_rel
              << " rms_rel=" << rms_rel << std::endl;
    if (final && !(cosine > 0.9999 && max_rel < 1e-2 && rms_rel < 1e-2))
      passed = false;
  }

  Encoder::Observer Trace(fs::path dir) {
    return [this, dir](std::size_t index, std::string_view name,
                       std::span<const float> data, std::size_t width) {
      Stage(dir / std::to_string(index) / (std::string(name) + ".npy"), data,
            width);
    };
  }

  void Clip(Encoder& encoder, const fs::path& name) {
    auto pcm = Read(root / name / "input.npy");
    const auto whole = name / "whole";
    auto out = encoder.Encode(pcm, Trace(whole));
    Stage(whole / "output.npy", out, Encoder::kWidth, true);
    encoder.Reset();
    for (std::size_t start = 0; start < pcm.size(); start += kRate) {
      const auto dir = name / "stream" / std::to_string(start / kRate);
      auto unit = Read(root / dir / "input.npy");
      const auto count = std::min(kRate, pcm.size() - start);
      if (unit.size() != kRate ||
          !std::equal(unit.begin(), unit.begin() + count, pcm.data() + start) ||
          !std::all_of(unit.begin() + count, unit.end(),
                       [](float x) { return x == 0; }))
        throw std::runtime_error("Invalid PCM unit in " + dir.string());
      auto rows = encoder.Push(unit, Trace(dir));
      Stage(dir / "output.npy", rows, Encoder::kWidth, true);
    }
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: minicpmo_audio_test AUDIO.gguf REF_DIR\n";
    return 2;
  }
  try {
    Encoder encoder(argv[1]);
    Compare check{argv[2]};
    for (const auto* name : {"user_audio", "ref_audio_en", "audio_16k"})
      check.Clip(encoder, name);
    return check.passed ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
