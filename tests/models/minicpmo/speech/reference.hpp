#pragma once
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "tests/testing/or_inf.hpp"

namespace reference {
using Path = std::filesystem::path;
// Speech references emit little-endian, C-order NPY v1 arrays.
template<class T>
std::vector<T> Read(const Path& file) {
  std::ifstream f(file, std::ios::binary);
  char prefix[10];
  if (!f.read(prefix, sizeof(prefix)) ||
      std::string_view(prefix, 8) != std::string_view("\x93NUMPY\x01\x00", 8))
    throw std::runtime_error("Missing or invalid NPY file " + file.string());
  auto length = static_cast<unsigned char>(prefix[8]) +
                256 * static_cast<unsigned char>(prefix[9]);
  std::string header(length, ' ');
  const char* dtype = std::is_same_v<T, float> ? "'<f4'" : "'<i4'";
  if (!f.read(header.data(), length) ||
      header.find(dtype) == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos)
    throw std::runtime_error("Invalid NPY dtype or order in " + file.string());
  auto start = f.tellg();
  f.seekg(0, std::ios::end);
  auto bytes = f.tellg() - start;
  if (bytes < 0 || bytes % sizeof(T))
    throw std::runtime_error("Invalid NPY payload in " + file.string());
  std::vector<T> result(bytes / sizeof(T));
  f.seekg(start);
  if (bytes && !f.read(reinterpret_cast<char*>(result.data()), bytes))
    throw std::runtime_error("Truncated NPY file " + file.string());
  return result;
}

inline bool Passes(std::string_view name, double cosine, double maximum,
                   double rms) {
  // Harmonic phase integrates pitch differences of order 1e-6. The RMS
  // sample error on these two traces is at least 40 dB below the signal.
  if (name == "piece2_samples" || name == "stream_samples")
    return cosine > .9999 && maximum < 2e-2 && rms < 1.5e-2;
  return cosine > .9999 && maximum < .01 && rms < .01;
}

// Relative infinity and L2 errors use the reference peak and RMS respectively.
inline bool Compare(const Path& dir, std::string name,
                    std::span<const float> actual, bool print = true) {
  auto ref = Read<float>(dir / (name + ".npy"));
  if (ref.size() != actual.size() || ref.empty())
    throw std::runtime_error(name + " tensor length mismatch.");
  double rr = 0, aa = 0, ar = 0, dd = 0, peak = 0, worst = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    double r = ref[i], a = actual[i], d = r - a;
    if (!std::isfinite(d))
      throw std::runtime_error(name + " nonfinite result.");
    rr += r * r;
    aa += a * a;
    ar += a * r;
    dd += d * d;
    peak = std::max(peak, std::abs(r));
    worst = std::max(worst, superroc::test::OrInf(std::abs(d)));
  }
  double cosine = aa && rr ? ar / std::sqrt(aa * rr) : double(dd == 0);
  double rms = rr ? std::sqrt(dd / rr) : std::sqrt(dd);
  double maximum = peak ? worst / peak : worst;
  if (print)
    std::cout << name << " cosine=" << cosine << " max_rel=" << maximum
              << " rms_rel=" << rms << '\n';
  return Passes(name, cosine, maximum, rms);
}

}  // namespace reference
