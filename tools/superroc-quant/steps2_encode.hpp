// superroc-quant encoder of step sets 2, 3 and 4 (file types 130/131, 132/133,
// 134/135).
//
// Step set 2: nibbles name 1 3 5 7 10 12 16 20 and their negatives, set 3:
// 0 1 2 3 4 5 6 8, set 4: 0 1 2 3 4 6 8 12. A scale byte means a quarter of
// what it means in set 1 (set 4: a sixteenth). Layout and sizes
// match set 1 exactly: dual-scale blocks hold 16 nibble bytes + 2 scale
// bytes (18 per 32 weights), single-scale blocks 16 nibble bytes + 1 scale
// byte (17 per 32 weights).
//
// The scale choice is a search over the grid: the scale byte with the
// smallest weighted squared error, weights qw[i] + 1e-30 when qw is given
// and 1 otherwise; scale byte 0 when a block of zeros is cheapest. Nibble
// bit 3 is the sign bit of the (signed) value; nibble 8 (sign plus a zero
// magnitude) decodes to 0, so a negative value below half a step writes it.

#ifndef SUPERROC_QUANT_STEPS2_ENCODE_HPP_
#define SUPERROC_QUANT_STEPS2_ENCODE_HPP_

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace superroc::quant_tool {

namespace steps2_detail {

// Codebook levels, nibbles 0-7 (nibble bit 3 negates). Set 4's are the E2M1
// steps of the engine's set 4: its largest step is 12, not 8.
inline const float* Levels(int set) {
  static const float kLevels[3][8] = {
      {1.0f, 3.0f, 5.0f, 7.0f, 10.0f, 12.0f, 16.0f, 20.0f},
      {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 8.0f},
      {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f}};
  return kLevels[set - 2];
}

// Level midpoints (upper edge of each quantum) and level gaps, from the
// levels above: M[k] = (L[k] + L[k + 1]) / 2, D[k] = L[k + 1] - L[k].
struct Edges {
  float mid[7];
  float gap[7];
};
inline const Edges& EdgesOf(int set) {
  static const std::array<Edges, 3> kEdges = [] {
    std::array<Edges, 3> all{};
    for (int i = 0; i < 3; ++i) {
      const float* l = Levels(i + 2);
      for (int k = 0; k < 7; ++k) {
        all[i].mid[k] = (l[k] + l[k + 1]) / 2.0f;
        all[i].gap[k] = l[k + 1] - l[k];
      }
    }
    return all;
  }();
  return kEdges[set - 2];
}

// Scale bytes: a quarter of the set-1 grid (set 4: a sixteenth, so byte 1
// stands for 1/16384 and byte 7 for 7/16384). Sets 2 and 3 keep the exact
// expression they always had, so their scales do not move a bit.
inline const float* Scales(int set) {
  static const std::array<std::array<float, 127>, 3> kScales = [] {
    std::array<std::array<float, 127>, 3> all{};
    for (int i = 0; i < 3; ++i) {
      const float unit = i == 2 ? 16.0f : 4.0f;
      for (int e = 0; e < 127; ++e)
        all[i][e] = (e < 8 ? e / 1024.0f
                           : std::ldexp(1.0f + (e & 7) / 8.0f, (e >> 3) - 8)) /
                    unit;
    }
    return all;
  }();
  return kScales[set - 2].data();
}

}  // namespace steps2_detail

// A scale byte's value for step set `set`: the encoder's own grid, so the
// decode of a block is the arithmetic the encode searched over.
inline float Steps2ScaleByte(std::uint8_t e, int set) noexcept {
  // A byte above 126 is no scale; the engine reads it as zero.
  return e <= 0x7e ? steps2_detail::Scales(set)[e] : 0.0f;
}

// Weighted squared error of one N-element block under scale byte e: each
// magnitude to its nearest level, times the scale, against the value.
template<int N>
inline float Steps2Cost(const float* a, const float* w, float s,
                        int set = 2) noexcept {
  const float* mid = steps2_detail::EdgesOf(set).mid;
  const float* gap = steps2_detail::EdgesOf(set).gap;
  const float least = steps2_detail::Levels(set)[0];
  const float inv = 1.0f / s;
  float e = 0.0f;
  for (int i = 0; i < N; ++i) {
    const float q = a[i] * inv;
    float y = least;
    for (int k = 0; k < 7; ++k)
      y += q > mid[k] ? gap[k] : 0.0f;
    const float d = a[i] - y * s;
    e += w[i] * d * d;
  }
  return e;
}

// Scale byte with the smallest weighted error. Candidates run from e0 + 3
// (set 3: e0 + 9, set 4: e0 + 12; at most 126) down to e0 - 14 (at least 1);
// the first (highest) smallest wins. Returns 0 when a block of zeros is
// cheapest.
template<int N>
inline int Steps2Best(const float* a, const float* w, int set = 2) noexcept {
  // How far above the smallest scale that fits the search reaches: sets 3 and
  // 4 have a wide gap below their top level (8 over 6, 12 over 8), so the
  // largest weight of a block is often better off a step or two lower, with a
  // scale well above the smallest that fits. Set 4's gap is the wider of the
  // two, so it reaches furthest.
  static constexpr int kUp[3] = {3, 9, 12};
  const float* levels = steps2_detail::Levels(set);
  const float* s = steps2_detail::Scales(set);
  float mx = 0.0f, b = 0.0f;
  for (int i = 0; i < N; ++i) {
    mx = a[i] > mx ? a[i] : mx;
    b += w[i] * a[i] * a[i];
  }
  int e0 = 1;
  while (e0 < 126 && s[e0] * levels[7] < mx)
    ++e0;
  int be = 0;
  const int up = e0 + kUp[set - 2];
  const int hi = up > 126 ? 126 : up;
  for (int e = hi; e >= 1 && e >= e0 - 14; --e) {
    const float c = Steps2Cost<N>(a, w, s[e], set);
    if (c < b) {
      b = c;
      be = e;
    }
  }
  return be;
}

// Quantize one row of k (a multiple of 32) values. Dual-scale blocks (two
// scales per 32, 18 bytes) when two_scales is true, one scale per 32
// (17 bytes) otherwise. qw holds k per-value weights, or is null for
// unweighted (weight 1); given weights gain 1e-30 each.
inline void QuantizeRowSteps2(const float* x, std::uint8_t* out, std::int64_t k,
                              const float* qw, bool two_scales,
                              int set = 2) noexcept {
  const float* mid = steps2_detail::EdgesOf(set).mid;
  const float* s = steps2_detail::Scales(set);
  const std::int64_t nb = k / 32;
  for (std::int64_t b = 0; b < nb; ++b) {
    const float* xb = x + b * 32;
    const float* qb = qw ? qw + b * 32 : nullptr;
    float a[32];
    float w[32];
    for (int i = 0; i < 32; ++i) {
      a[i] = std::fabs(xb[i]);
      w[i] = qb ? qb[i] + 1e-30f : 1.0f;
    }
    int s0, s1;
    if (two_scales) {
      s0 = Steps2Best<16>(a, w, set);
      s1 = Steps2Best<16>(a + 16, w + 16, set);
    } else {
      s0 = s1 = Steps2Best<32>(a, w, set);
    }
    std::uint8_t* o = out + b * (two_scales ? 18 : 17);
    for (int j = 0; j < 16; ++j)
      o[j] = 0;
    for (int i = 0; i < 32; ++i) {
      const float sc = s[i < 16 ? s0 : s1];
      const float t = sc > 0.0f ? a[i] / sc : 0.0f;
      int c4 = 0;
      for (int j = 0; j < 7; ++j)
        c4 += t > mid[j];
      std::uint32_t u = 0;
      std::memcpy(&u, &xb[i], 4);
      c4 |= (int)((u >> 31) << 3);  // bit 3 is the sign bit of the value
      o[i & 15] |= (std::uint8_t)(i < 16 ? c4 : c4 << 4);
    }
    o[16] = (std::uint8_t)s0;
    if (two_scales)
      o[17] = (std::uint8_t)s1;
  }
}

}  // namespace superroc::quant_tool

#endif  // SUPERROC_QUANT_STEPS2_ENCODE_HPP_
