#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "src/models/minicpmo/speech/token2wav.hpp"

namespace superroc::models::minicpmo::speech {
namespace detail {

inline std::string Family(std::string_view key) {
  std::string result;
  bool digits = false;
  for (char c : key) {
    bool digit = c >= '0' && c <= '9';
    if (!digit || !digits)
      result += digit ? 'N' : c;
    digits = digit;
  }
  return result;
}

inline void CheckCodes(std::span<const Id> codes) {
  for (Id id : codes)
    if (id < 0 || id >= 6561)
      throw std::runtime_error("Token2wav expects speech codes without EOS.");
}

inline std::vector<float> Gather(std::span<const float> table,
                                 std::span<const Id> ids) {
  CheckCodes(ids);
  if (table.size() != 512 * 6561 ||
      ids.size() > std::numeric_limits<std::size_t>::max() / 512)
    throw std::runtime_error("Invalid speech embedding shape.");
  std::vector<float> out(ids.size() * 512);
  for (std::size_t i = 0; i < ids.size(); ++i)
    std::copy_n(table.data() + 512 * ids[i], 512, out.data() + i * 512);
  return out;
}

inline std::vector<float> Affine(std::span<const float> x,
                                 std::span<const float> w,
                                 std::span<const float> bias, std::size_t in,
                                 std::size_t out) {
  if (!in || !out || x.size() % in || w.size() % in || w.size() / in != out ||
      (!bias.empty() && bias.size() != out) ||
      x.size() / in > std::numeric_limits<std::size_t>::max() / out)
    throw std::runtime_error("Invalid speech affine shape.");
  std::vector<float> y(x.size() / in * out);
  for (std::size_t r = 0; r < x.size() / in; ++r) {
    for (std::size_t o = 0; o < out; ++o) {
      float sum = bias.empty() ? 0.F : bias[o];
      for (std::size_t i = 0; i < in; ++i)
        sum += w[o * in + i] * x[r * in + i];
      y[r * out + o] = sum;
    }
  }
  return y;
}

}  // namespace detail
}  // namespace superroc::models::minicpmo::speech
