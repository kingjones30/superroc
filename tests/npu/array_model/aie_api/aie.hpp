// The few vector instructions of an NPU core that its weight decoder uses,
// written for the processor, so that the core's own source can be tested
// without an NPU. Numbers follow the core: 16-bit floats round to nearest even,
// eight values of a block share the exponent of the largest.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

using uint8 = std::uint8_t;
using int8 = std::int8_t;

struct bfloat16 {
  std::uint16_t bits = 0;
  bfloat16() = default;
  bfloat16(float x) {
    const auto u = std::bit_cast<std::uint32_t>(x);
    const std::uint32_t half = u & 0xFFFFU;
    std::uint32_t top = u >> 16;
    if (half > 0x8000U || (half == 0x8000U && (top & 1U) != 0))
      ++top;
    bits = static_cast<std::uint16_t>(top);
  }
  operator float() const {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
  }
};

using bf16 = bfloat16;
#define AIE_LOOP_RANGE(low, high)

// Two values per byte in memory; one per element in a vector here.
struct uint4 {
  std::uint8_t value = 0;
};
struct bfp16ebs8 {
  std::uint8_t byte;
};
struct accfloat {};

namespace aie {

template<typename T, unsigned N>
struct vector {
  std::array<T, N> v{};
  template<unsigned M>
  [[nodiscard]] vector<T, M> extract(unsigned index) const {
    vector<T, M> r;
    std::copy_n(v.begin() + index * M, M, r.v.begin());
    return r;
  }
};

template<typename Tag, unsigned N>
struct accum {
  std::array<float, N> v{};
  accum() = default;
  template<typename T>
  explicit accum(const vector<T, N>& x) {
    from_vector(x);
  }
  template<typename T>
  void from_vector(const vector<T, N>& x) {
    for (unsigned i = 0; i < N; ++i)
      v[i] = static_cast<float>(x.v[i]);
  }
  template<typename T>
  [[nodiscard]] vector<T, N> to_vector() const {
    vector<T, N> r;
    for (unsigned i = 0; i < N; ++i)
      r.v[i] = T(v[i]);
    return r;
  }
};

template<unsigned N, typename T>
vector<std::remove_cv_t<T>, N> load_v(const T* p) {
  vector<std::remove_cv_t<T>, N> r;
  if constexpr (std::is_same_v<std::remove_cv_t<T>, uint4>) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(p);
    for (unsigned i = 0; i < N; ++i)
      r.v[i].value = (bytes[i / 2] >> (4 * (i % 2))) & 15U;
  } else {
    std::copy_n(p, N, r.v.begin());
  }
  return r;
}

template<typename T, unsigned N>
void store_v(T* p, const vector<T, N>& x) {
  std::copy_n(x.v.begin(), N, p);
}

template<typename T, unsigned N>
vector<T, N> broadcast(T x) {
  vector<T, N> r;
  r.v.fill(x);
  return r;
}

template<typename T, unsigned N>
std::pair<vector<T, N>, vector<T, N>> interleave_zip(const vector<T, N>& a,
                                                     const vector<T, N>& b,
                                                     unsigned step) {
  std::array<T, 2 * N> all;
  for (unsigned i = 0; i < N; ++i) {
    const unsigned at = i / step * 2 * step + i % step;
    all[at] = a.v[i];
    all[at + step] = b.v[i];
  }
  std::pair<vector<T, N>, vector<T, N>> r;
  std::copy_n(all.begin(), N, r.first.v.begin());
  std::copy_n(all.begin() + N, N, r.second.v.begin());
  return r;
}

template<typename T, unsigned N>
std::pair<vector<T, N>, vector<T, N>> interleave_unzip(const vector<T, N>& a,
                                                       const vector<T, N>& b,
                                                       unsigned step) {
  std::array<T, 2 * N> all;
  std::copy_n(a.v.begin(), N, all.begin());
  std::copy_n(b.v.begin(), N, all.begin() + N);
  std::pair<vector<T, N>, vector<T, N>> r;
  for (unsigned i = 0; i < N; ++i) {
    const unsigned at = i / step * 2 * step + i % step;
    r.first.v[i] = all[at];
    r.second.v[i] = all[at + step];
  }
  return r;
}

template<typename T, unsigned N>
vector<T, 2 * N> concat(const vector<T, N>& a, const vector<T, N>& b) {
  vector<T, 2 * N> r;
  std::copy_n(a.v.begin(), N, r.v.begin());
  std::copy_n(b.v.begin(), N, r.v.begin() + N);
  return r;
}
template<typename T, unsigned N>
vector<T, 2 * N> concat(const std::pair<vector<T, N>, vector<T, N>>& x) {
  return concat(x.first, x.second);
}

template<typename To, unsigned N>
auto vector_cast(const vector<uint8, N>& x) {
  if constexpr (std::is_same_v<To, uint4>) {
    vector<uint4, 2 * N> r;
    for (unsigned i = 0; i < 2 * N; ++i)
      r.v[i].value = (x.v[i / 2] >> (4 * (i % 2))) & 15U;
    return r;
  } else {
    static_assert(std::is_same_v<To, bfloat16>);
    vector<bfloat16, N / 2> r;
    for (unsigned i = 0; i < N / 2; ++i)
      r.v[i].bits =
          static_cast<std::uint16_t>(x.v[2 * i] | (x.v[2 * i + 1] << 8));
    return r;
  }
}
template<typename To, unsigned N>
vector<uint8, N / 2> vector_cast(const vector<uint4, N>& x) {
  static_assert(std::is_same_v<To, uint8>);
  vector<uint8, N / 2> r;
  for (unsigned i = 0; i < N / 2; ++i)
    r.v[i] = static_cast<uint8>(x.v[2 * i].value | (x.v[2 * i + 1].value << 4));
  return r;
}

template<unsigned N>
vector<uint8, N> unpack(const vector<uint4, N>& x) {
  vector<uint8, N> r;
  for (unsigned i = 0; i < N; ++i)
    r.v[i] = x.v[i].value;
  return r;
}

template<typename T, unsigned N>
vector<T, N> transpose(const vector<T, N>& x, unsigned rows, unsigned columns) {
  vector<T, N> r;
  for (unsigned i = 0; i < rows; ++i)
    for (unsigned j = 0; j < columns; ++j)
      r.v[j * rows + i] = x.v[i * columns + j];
  return r;
}

template<typename T, unsigned N, typename F>
vector<T, N> Each(const vector<T, N>& a, const vector<T, N>& b, F f) {
  vector<T, N> r;
  for (unsigned i = 0; i < N; ++i)
    r.v[i] = static_cast<T>(f(a.v[i], b.v[i]));
  return r;
}
template<typename T, unsigned N>
vector<T, N> add(const vector<T, N>& a, const vector<T, N>& b) {
  return Each(a, b, [](int x, int y) { return x + y; });
}
template<typename T, unsigned N>
vector<T, N> sub(const vector<T, N>& a, const vector<T, N>& b) {
  return Each(a, b, [](int x, int y) { return x - y; });
}
template<typename T, unsigned N>
vector<T, N> min(const vector<T, N>& a, const vector<T, N>& b) {
  return Each(a, b, [](int x, int y) { return std::min(x, y); });
}
template<typename T, unsigned N>
vector<T, N> maxdiff(const vector<T, N>& a, const vector<T, N>& b) {
  return Each(a, b, [](int x, int y) { return std::max(x - y, 0); });
}

template<unsigned N>
vector<float, N> to_float(const vector<uint8, N>& x, int /*shift*/) {
  vector<float, N> r;
  for (unsigned i = 0; i < N; ++i)
    r.v[i] = x.v[i];
  return r;
}

template<typename T>
float At(const T& x, unsigned i) {
  if constexpr (requires { x.v[i]; })
    return static_cast<float>(x.v[i]);
  else
    return static_cast<float>(x);
}
template<unsigned N, typename B>
accum<accfloat, N> mul(const vector<bfloat16, N>& a, const B& b) {
  accum<accfloat, N> r;
  for (unsigned i = 0; i < N; ++i)
    r.v[i] = float{a.v[i]} * At(b, i);
  return r;
}
template<unsigned N, typename B>
accum<accfloat, N> mac(accum<accfloat, N> r, const vector<bfloat16, N>& a,
                       const B& b) {
  for (unsigned i = 0; i < N; ++i)
    r.v[i] += float{a.v[i]} * At(b, i);
  return r;
}
template<unsigned N, typename B>
accum<accfloat, N> msc(accum<accfloat, N> r, const vector<bfloat16, N>& a,
                       const B& b) {
  for (unsigned i = 0; i < N; ++i)
    r.v[i] -= float{a.v[i]} * At(b, i);
  return r;
}

template<typename T, unsigned N>
struct block_vector_output_buffer_stream {
  std::uint8_t* at;
  explicit block_vector_output_buffer_stream(bfp16ebs8* p)
      : at(reinterpret_cast<std::uint8_t*>(p)) {}
  block_vector_output_buffer_stream& operator<<(
      const std::array<std::uint8_t, 72>& tile) {
    std::memcpy(at, tile.data(), tile.size());
    at += tile.size();
    return *this;
  }
};

}  // namespace aie

inline std::array<std::uint8_t, 72> to_v64bfp16ebs8(
    const aie::accum<accfloat, 64>& x) {
  std::array<std::uint8_t, 72> tile{};
  for (unsigned g = 0; g < 8; ++g) {
    std::uint32_t e = 0;
    for (unsigned i = 0; i < 8; ++i)
      e = std::max(
          e, (std::bit_cast<std::uint32_t>(x.v[8 * g + i]) >> 23) & 0xFFU);
    if (e < 6)
      continue;
    tile[9 * g] = static_cast<std::uint8_t>(e);
    const float scale = std::ldexp(1.0F, 133 - static_cast<int>(e));
    for (unsigned i = 0; i < 8; ++i)
      tile[9 * g + 1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
          std::clamp(std::nearbyint(x.v[8 * g + i] * scale), -128.0F, 127.0F)));
  }
  return tile;
}

// The core's address counters: num1 steps of inc1, then one of inc2; after num2
// of those one of inc3.
struct dims_3d_t {
  unsigned num1;
  int inc1;
  unsigned num2;
  int inc2;
  int inc3;
  unsigned count1 = 0;
  unsigned count2 = 0;
};
inline dims_3d_t dims_3d_from_steps(int size1, int step1, int size2, int step2,
                                    int step3) {
  return {static_cast<unsigned>(size1 - 1), step1,
          static_cast<unsigned>(size2 - 1), step2 - (size1 - 1) * step1,
          step3 - (size2 - 1) * step2 - (size1 - 1) * step1};
}
template<typename T>
T* add_3d_ptr(T* p, dims_3d_t& w) {
  if (w.count1 < w.num1) {
    ++w.count1;
    return p + w.inc1;
  }
  w.count1 = 0;
  if (w.count2 < w.num2) {
    ++w.count2;
    return p + w.inc2;
  }
  w.count2 = 0;
  return p + w.inc3;
}
