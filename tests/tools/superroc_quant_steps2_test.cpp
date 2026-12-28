// superroc_quant_steps2_test — step sets 2, 3 and 4 (types 130/131, 132/133,
// 134/135) encoder and option.
//
// Part A (in-process): 4,096 random rows of 64 values, with and without
//   weights, sizes 1e-6 to 1e+2, sets 2, 3 and 4: QuantizeRowSteps2 writes
//   the same bytes as a plain reference search, in dual and single mode.
// Part B (in-process): a row of zeros writes scale byte 0 and decodes
//   (with kFp4StepSets[1..3]) to zeros.
// Part C (in-process): on 100 random blocks, the steps-2/3/4 decode error
//   (with kFp4StepSets[1..3]) is at most the type-100/101 decode error on 95
//   blocks.
// Part E (in-process): set 3 on weights trained as -8..7 times a scale; a
//   row built as step x scale of set 4 round-trips through type 134 exactly.
// Part D (binary): --steps 2/3/4 turns 100 to 130/132/134 and 101 to
//   131/133/135 and leaves Q8_0, F16 and Q6_K alone; the fp4_steps metadata
//   key is written only then; the recipe-file `steps` key does the same;
//   mixed sets exit 2.
//
// Usage: superroc_quant_steps2_test <path-to-superroc-quant> [workdir]

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "g4_encode.hpp"  // DecodeRowRocmFp4, for the type-134 round trip
#include "gguf.hpp"
#include "rocmfp4_encode.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"
#include "steps2_encode.hpp"

namespace gqt = superroc::quant_tool;

namespace {

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

std::string ReadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  Expect(!!f, "cannot open " + path);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

void WriteFile(const std::string& path, const std::string& s) {
  std::ofstream f(path, std::ios::binary);
  Expect(!!f, "cannot write " + path);
  f << s;
}

int Run(const std::string& cmd) {
  return std::system(cmd.c_str());
}

// Decoded exit code (-1 when killed by a signal).
int ExitCode(const std::string& cmd) {
  const int st = std::system(cmd.c_str());
  if (WIFEXITED(st))
    return WEXITSTATUS(st);
  return -1;
}

std::uint64_t SplitMix64(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

double NextU01(std::uint64_t& s) {
  return (SplitMix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

// ---- The reference search ---------------------------------------------------
// Same levels, same scales, same candidate walk, written the plain way, for
// each of the sets 2, 3 and 4.
namespace ref {
// Levels of sets 2, 3 and 4, as in steps2_encode.hpp (set 4's largest step is
// 12), each set's scale grid -- a quarter of set 1's, set 4 a sixteenth -- and
// how far above the smallest scale that fits each set's search reaches.
const float kL[3][8] = {{1, 3, 5, 7, 10, 12, 16, 20},
                        {0, 1, 2, 3, 4, 5, 6, 8},
                        {0, 1, 2, 3, 4, 6, 8, 12}};
const int kUp[3] = {3, 9, 12};
float kM[3][7], kD[3][7], kS[3][127];
struct Init {
  Init() {
    for (int set = 0; set < 3; ++set) {
      for (int k = 0; k < 7; ++k) {
        kM[set][k] = (kL[set][k] + kL[set][k + 1]) / 2;
        kD[set][k] = kL[set][k + 1] - kL[set][k];
      }
      for (int e = 0; e < 127; ++e)
        kS[set][e] = (e < 8 ? e / 1024.f
                            : std::ldexp(1.f + (e & 7) / 8.f, (e >> 3) - 8)) /
                     (set == 2 ? 16.f : 4.f);
    }
  }
};
Init kInit;
template<int N>
float cost(const float* a, const float* w, float s, int set) {
  float inv = 1 / s, e = 0;
  for (int i = 0; i < N; ++i) {
    float q = a[i] * inv, y = kL[set][0];
    for (int k = 0; k < 7; ++k)
      y += q > kM[set][k] ? kD[set][k] : 0.f;
    float d = a[i] - y * s;
    e += w[i] * d * d;
  }
  return e;
}
template<int N>
int best(const float* a, const float* w, int set) {
  float mx = 0, b = 0;
  for (int i = 0; i < N; ++i)
    mx = a[i] > mx ? a[i] : mx, b += w[i] * a[i] * a[i];
  int e0 = 1, be = 0;
  while (e0 < 126 && kS[set][e0] * kL[set][7] < mx)
    ++e0;
  for (int e = e0 + kUp[set] > 126 ? 126 : e0 + kUp[set];
       e >= 1 && e >= e0 - 14; --e) {
    float c = cost<N>(a, w, kS[set][e], set);
    if (c < b)
      b = c, be = e;
  }
  return be;
}
// Writer for one 64-value row: two blocks, dual (18 B) or single (17 B) scale
// layout.
void row64(const float* g, const float* q, bool two_scales, int set,
           std::uint8_t* out) {
  float a[64];
  for (int i = 0; i < 64; ++i)
    a[i] = std::fabs(g[i]);
  for (int blk = 0; blk < 2; ++blk) {
    int s0, s1;
    if (two_scales)
      s0 = best<16>(a + blk * 32, q + blk * 32, set),
      s1 = best<16>(a + blk * 32 + 16, q + blk * 32 + 16, set);
    else
      s0 = s1 = best<32>(a + blk * 32, q + blk * 32, set);
    std::uint8_t* o = out + blk * (two_scales ? 18 : 17);
    std::memset(o, 0, 16);
    for (int i = 0; i < 32; ++i) {
      const float s = kS[set][i < 16 ? s0 : s1],
                  t = s > 0 ? a[blk * 32 + i] / s : 0;
      int c4 = 0;
      for (int j = 0; j < 7; ++j)
        c4 += t > kM[set][j];
      if (std::signbit(g[blk * 32 + i]))
        c4 |= 8;
      o[i & 15] |= (std::uint8_t)(i < 16 ? c4 : c4 << 4);
    }
    o[16] = (std::uint8_t)s0;
    if (two_scales)
      o[17] = (std::uint8_t)s1;
  }
}
}  // namespace ref

// ---- Part A: bytes equal the reference ----------------------------------
void PartA() {
  std::uint64_t rng = 0x51E97Du;
  float ones[64];
  for (int i = 0; i < 64; ++i)
    ones[i] = 1.0f;
  int bad = 0;
  for (int r = 0; r < 4096; ++r) {
    const double u = NextU01(rng);
    const float mag = (float)std::pow(10.0, -6.0 + 8.0 * u);
    float x[64], wb[64], q[64];
    for (int i = 0; i < 64; ++i) {
      x[i] = (float)((NextU01(rng) * 2.0 - 1.0) * mag);
      wb[i] = (float)(NextU01(rng) * 2.0);
      q[i] = wb[i] + 1e-30f;
    }
    if (r % 64 == 0) {
      x[0] = 0.0f;
      x[33] = -0.0f;
    }
    for (int mode = 0; mode < 2; ++mode) {
      const bool two_scales = mode == 0;
      for (int wtd = 0; wtd < 2; ++wtd) {
        for (int set = 2; set <= 4; ++set) {
          std::uint8_t got[36], want[36];
          std::memset(got, 0xAA, sizeof got);
          std::memset(want, 0xAA, sizeof want);
          gqt::QuantizeRowSteps2(x, got, 64, wtd ? wb : nullptr, two_scales,
                                 set);
          ref::row64(x, wtd ? q : ones, two_scales, set - 2, want);
          const int nb = two_scales ? 36 : 34;
          if (std::memcmp(got, want, nb) != 0) {
            if (bad < 2) {
              std::cerr << "FAIL: A: row " << r << " mode " << mode << " wtd "
                        << wtd << " set " << set << " mag " << mag << "\n got:";
              for (int i = 0; i < nb; ++i)
                std::fprintf(stderr, " %02x", got[i]);
              std::cerr << "\nwant:";
              for (int i = 0; i < nb; ++i)
                std::fprintf(stderr, " %02x", want[i]);
              std::cerr << "\n";
            }
            ++bad;
          }
        }
      }
    }
  }
  Expect(bad == 0,
         "A: " + std::to_string(bad) + " rows differ from the reference");
  std::cout << "Part A byte equality PASS\n";
}

// ---- Part B: zeros row
// -------------------------------------------------------
void PartB() {
  for (int mode = 0; mode < 2; ++mode) {
    const bool two_scales = mode == 0;
    const int nb = two_scales ? 36 : 34;
    float x[64] = {0};
    float w[64];
    for (int i = 0; i < 64; ++i)
      w[i] = 0.5f;
    for (int wtd = 0; wtd < 2; ++wtd) {
      for (int set = 2; set <= 4; ++set) {
        std::uint8_t o[36];
        std::memset(o, 0xAA, sizeof o);
        gqt::QuantizeRowSteps2(x, o, 64, wtd ? w : nullptr, two_scales, set);
        for (int i = 0; i < nb; ++i)
          Expect(o[i] == 0, "B: zero row writes nonzero byte");
      }
    }
    // Decodes (with the engine's step sets 2, 3 and 4) to zeros.
    for (int set = 2; set <= 4; ++set) {
      std::uint8_t o[36] = {0};
      gqt::QuantizeRowSteps2(x, o, 64, nullptr, two_scales, set);
      const superroc::core::Fp4Steps& steps =
          superroc::core::kFp4StepSets[set - 1];
      for (int blk = 0; blk < 2; ++blk) {
        const std::uint8_t* b = o + blk * (two_scales ? 18 : 17);
        const std::uint8_t e0 = b[16];
        const std::uint8_t e1 = two_scales ? b[17] : b[16];
        Expect(e0 == 0 && e1 == 0, "B: zero row scale byte is not 0");
        for (int j = 0; j < 16; ++j) {
          const int n0 = b[j] & 15, n1 = b[j] >> 4;
          const float s0 = gqt::Steps2ScaleByte(e0, set);
          const float s1 = gqt::Steps2ScaleByte(e1, set);
          const float v0 =
              (float)superroc::core::Fp4StepOf(steps, (std::uint32_t)n0) * s0;
          const float v1 =
              (float)superroc::core::Fp4StepOf(steps, (std::uint32_t)n1) * s1;
          Expect(v0 == 0.0f && v1 == 0.0f, "B: zero row does not decode to 0");
        }
      }
    }
  }
  std::cout << "Part B zeros row PASS\n";
}

// ---- Part C: steps-2/3/4 error at most the 100/101 error ------------------
void PartC() {
  const superroc::core::Fp4Steps& set1 = superroc::core::kFp4StepSets[0];
  std::uint64_t rng = 0xC2B10Cu;
  int wins[3][2] = {};  // [set - 2][0 = two scales, 1 = one scale]
  for (int b = 0; b < 100; ++b) {
    float a[32];
    for (int i = 0; i < 32; ++i)
      a[i] = (float)((NextU01(rng) * 2.0 - 1.0) * 1e-3);
    // Type-100/101 encode, decoded with the engine's step set 1.
    gqt::block_rocmfp4 d1;
    gqt::block_rocmfp4_fast s1;
    gqt::QuantizeRowRocmFp4Ex(a, &d1, 32, nullptr, false);
    gqt::QuantizeRowRocmFp4FastEx(a, &s1, 32, nullptr, false);
    double e1d = 0, e1s = 0;
    for (int j = 0; j < 16; ++j) {
      const float sc0 = gqt::ScaleFromByte(d1.e[0]);
      const float sc1 = gqt::ScaleFromByte(d1.e[1]);
      const int n0 = d1.qs[j] & 15, n1 = d1.qs[j] >> 4;
      const float v0 =
          (float)superroc::core::Fp4StepOf(set1, (std::uint32_t)n0) * sc0;
      const float v1 =
          (float)superroc::core::Fp4StepOf(set1, (std::uint32_t)n1) * sc1;
      e1d += (double)(a[j] - v0) * (a[j] - v0) +
             (double)(a[j + 16] - v1) * (a[j + 16] - v1);
      const float sc = gqt::ScaleFromByte(s1.e);
      const int m0 = s1.qs[j] & 15, m1 = s1.qs[j] >> 4;
      const float w0 =
          (float)superroc::core::Fp4StepOf(set1, (std::uint32_t)m0) * sc;
      const float w1 =
          (float)superroc::core::Fp4StepOf(set1, (std::uint32_t)m1) * sc;
      e1s += (double)(a[j] - w0) * (a[j] - w0) +
             (double)(a[j + 16] - w1) * (a[j + 16] - w1);
    }
    // Steps-2/3/4 encode (dual + single), decoded with the engine's own set.
    for (int set = 2; set <= 4; ++set) {
      const superroc::core::Fp4Steps& steps =
          superroc::core::kFp4StepSets[set - 1];
      for (int two = 0; two < 2; ++two) {
        std::uint8_t o[18] = {0};
        gqt::QuantizeRowSteps2(a, o, 32, nullptr, /*two_scales=*/two == 1, set);
        double e = 0;
        for (int half = 0; half < 2; ++half) {
          const float sc =
              gqt::Steps2ScaleByte(o[16 + (two == 1 ? half : 0)], set);
          for (int j = 0; j < 16; ++j) {
            const std::uint32_t n = o[j] >> (4 * half) & 15;
            const double t = a[16 * half + j] -
                             (double)superroc::core::Fp4StepOf(steps, n) * sc;
            e += t * t;
          }
        }
        if (e <= (two == 1 ? e1d : e1s))
          ++wins[set - 2][two];
      }
    }
  }
  for (int set = 2; set <= 4; ++set) {
    std::cout << "Part C steps" << set << " wins: dual " << wins[set - 2][0]
              << "/100 single " << wins[set - 2][1] << "/100\n";
    Expect(wins[set - 2][0] >= 95, "C: dual wins below 95");
    Expect(wins[set - 2][1] >= 95, "C: single wins below 95");
  }
  std::cout << "Part C decode error PASS\n";
}

// ---- Part E: step set 3 on weights trained as -8..7 times a scale -----------
void PartE() {
  std::uint64_t rng = 0xE3A11u;
  double power = 0, error[2][4] = {};
  // How often the magnitudes 0 to 7 occur in the expert weights of such a file.
  constexpr double kShare[8] = {14.9, 23.3, 13.3, 19.4, 7.5, 10.4, 3.7, 3.6};
  constexpr double kShareSum = 96.1;
  for (int b = 0; b < 400; ++b) {
    // A scale of either sign, between 2^-11 and 2^-5.4, and an -8 per block.
    const double d = std::pow(2.0, -11.0 + 5.6 * NextU01(rng)) *
                     (NextU01(rng) < 0.5 ? -1 : 1);
    float x[32];
    for (int i = 0; i < 32; ++i) {
      double left = NextU01(rng) * kShareSum;
      int q = 0;
      while (q < 7 && left >= kShare[q])
        left -= kShare[q++];
      x[i] = (float)(d * (NextU01(rng) < 0.5 ? -q : q));
    }
    x[(int)(NextU01(rng) * 32)] = (float)(d * -8.0);
    for (int i = 0; i < 32; ++i)
      power += (double)x[i] * x[i];
    for (int two = 0; two < 2; ++two) {
      for (int set = 1; set <= 4; ++set) {
        std::uint8_t o[18] = {0};
        if (set == 1 && two == 1)
          gqt::QuantizeRowRocmFp4Ex(x, (gqt::block_rocmfp4*)o, 32, nullptr,
                                    false);
        else if (set == 1)
          gqt::QuantizeRowRocmFp4FastEx(x, (gqt::block_rocmfp4_fast*)o, 32,
                                        nullptr, false);
        else
          gqt::QuantizeRowSteps2(x, o, 32, nullptr, two == 1, set);
        const superroc::core::Fp4Steps& steps =
            superroc::core::kFp4StepSets[set - 1];
        double own = 0;
        for (int half = 0; half < 2; ++half) {
          const std::uint8_t e = o[16 + (two == 1 ? half : 0)];
          const float s = gqt::ScaleFromByte(e) * steps.low * 1024.0f;
          for (int j = 0; j < 16; ++j) {
            const std::uint32_t n = o[j] >> (4 * half) & 15;
            const double t = x[16 * half + j] -
                             (double)superroc::core::Fp4StepOf(steps, n) * s;
            own += t * t;
          }
        }
        error[two][set - 1] += own;
        // Sets 3 and 4: no scale byte and no choice of steps does better.
        if (set != 3 && set != 4)
          continue;
        double least = 0;
        for (int part = 0; part < (two == 1 ? 2 : 1); ++part) {
          double best = 1e30;
          for (int e = 0; e < 127; ++e) {
            const float s = gqt::Steps2ScaleByte((std::uint8_t)e, set);
            double sum = 0;
            for (int i = part * 16; i < (two == 1 ? part * 16 + 16 : 32); ++i) {
              double near = 1e30;
              for (std::uint32_t n = 0; n < 16; ++n) {
                const double t =
                    x[i] - (double)superroc::core::Fp4StepOf(steps, n) * s;
                near = std::min(near, t * t);
              }
              sum += near;
            }
            best = std::min(best, sum);
          }
          least += best;
        }
        Expect(own <= least * 1.0001 + 1e-18,
               "E: a better set " + std::to_string(set) + " block exists");
      }
    }
  }
  for (int two = 0; two < 2; ++two) {
    std::cout << "Part E error of the weights, sets 1 2 3 4, "
              << (two == 1 ? "two scales:" : "one scale: ");
    for (int s = 0; s < 4; ++s)
      std::cout << ' ' << error[two][s] / power;
    std::cout << '\n';
    Expect(error[two][2] < 0.7 * error[two][0] &&
               error[two][2] < 0.7 * error[two][1],
           "E: set 3 is not the closest");
  }
  std::cout << "Part E step set 3 PASS\n";
}

// ---- Part F: a row of exact set-4 steps round-trips through type 134 --------
// Every one of the 16 codes, the halves at two different scales (one from
// each end of the grid): the encoder must find those scale bytes and codes
// again with no error, and the decode must give the same floats. Nibble 8 is
// a negative zero, so the code-8 value is built as -0.0 and comes back as one.
void PartF() {
  const superroc::core::Fp4Steps& set4 = superroc::core::kFp4StepSets[3];
  const std::uint8_t scale_byte[2] = {5, 12};  // 5/16384 and 1.5/16
  float x[32];
  for (int half = 0; half < 2; ++half) {
    const float s = gqt::Steps2ScaleByte(scale_byte[half], 4);
    for (int j = 0; j < 16; ++j) {
      const std::uint32_t code = (std::uint32_t)j;
      const float mag =
          (float)superroc::core::Fp4StepOf(set4, code < 8U ? code : code - 8U);
      x[16 * half + j] = (code < 8U ? mag : -mag) * s;
    }
  }
  // Type 134: the dual-scale layout, 18 bytes for the 32 values.
  std::uint8_t o[18];
  std::memset(o, 0xAA, sizeof o);
  gqt::QuantizeRowSteps2(x, o, 32, nullptr, /*two_scales=*/true, /*set=*/4);
  Expect(o[16] == scale_byte[0] && o[17] == scale_byte[1],
         "F: scale bytes are " + std::to_string(o[16]) + ", " +
             std::to_string(o[17]) + ", not 5, 12");
  for (int j = 0; j < 16; ++j)
    Expect((o[j] & 15) == j && (o[j] >> 4) == j,
           "F: nibbles of qs[" + std::to_string(j) + "] are not the codes");
  float back[32];
  gqt::DecodeRowRocmFp4(o, (gqt::Type)134, 32, back);
  for (int i = 0; i < 32; ++i)
    Expect(back[i] == x[i], "F: value " + std::to_string(i) + " changed");
  // The engine's own set 4 decodes the same bytes to the same floats.
  for (int half = 0; half < 2; ++half) {
    const float s = gqt::Steps2ScaleByte(o[16 + half], 4);
    for (int j = 0; j < 16; ++j) {
      const float v = (float)superroc::core::Fp4StepOf(
                          set4, (std::uint32_t)(o[j] >> (4 * half) & 15)) *
                      s;
      Expect(v == x[16 * half + j], "F: engine decode of a value changed");
    }
  }
  // Every scale byte of every set, against the engine's constants: the first
  // seven are multiples of the smallest step, the rest are floats built from
  // the byte's exponent and mantissa bits, and a byte above 126 is zero.
  for (int set = 2; set <= 4; ++set) {
    const superroc::core::Fp4Steps& steps =
        superroc::core::kFp4StepSets[set - 1];
    for (std::uint32_t e = 0; e < 256; ++e) {
      const std::uint32_t exponent = e >> 3 & 15;
      float want = static_cast<float>(e & 7) * steps.low;
      if (e > 126) {
        want = 0.0F;
      } else if (exponent != 0) {
        const std::uint32_t bits =
            (exponent + steps.float_exponent) << 23 | (e & 7) << 20;
        std::memcpy(&want, &bits, 4);
      }
      Expect(gqt::Steps2ScaleByte(static_cast<std::uint8_t>(e), set) == want,
             "F: scale byte " + std::to_string(e) + " of set " +
                 std::to_string(set) + " is not the engine's");
    }
  }
  std::cout << "Part F set 4 exact round trip PASS\n";
}

// ---- Part D: the binary
// ------------------------------------------------------
gqt::KvValue KvStr(const std::string& s) {
  gqt::KvValue v;
  v.type = gqt::ValType::kString;
  v.str = s;
  return v;
}
gqt::KvValue KvU32(std::uint32_t x) {
  gqt::KvValue v;
  v.type = gqt::ValType::kUint32;
  v.scalar_bytes.assign((std::uint8_t*)&x, (std::uint8_t*)&x + 4);
  return v;
}

// Tiny BF16 source. blk.0.odd.weight has ne0=20 so the recipe ladder leaves
// it at F16 through the shape fallback; token_embd has ne0=256 for Q6_K.
std::string MakeSynth(const std::filesystem::path& dir, const std::string& leaf,
                      bool with_q100) {
  gqt::GgufFile src;
  src.alignment = 32;
  src.kv.emplace_back("general.architecture", KvStr("qwen35"));
  src.kv.emplace_back("qwen35.block_count", KvU32(2));
  auto add_bf16 = [&](const std::string& name,
                      std::vector<std::uint64_t> dims) {
    gqt::GgufTensor t;
    t.name = name;
    t.dims = std::move(dims);
    t.type = 30;  // BF16 source
    std::uint64_t nelem = 1;
    for (auto d : t.dims)
      nelem *= d;
    for (std::uint64_t k = 0; k < nelem; ++k) {
      float v = (float)((k * 2654435761u) % 2000) / 1000.0f - 1.0f + 0.0005f;
      std::uint32_t u;
      std::memcpy(&u, &v, 4);
      std::uint16_t h = (std::uint16_t)(u >> 16);
      t.raw.push_back((std::uint8_t)(h & 0xFF));
      t.raw.push_back((std::uint8_t)(h >> 8));
    }
    t.size_bytes = t.raw.size();
    src.tensors.push_back(std::move(t));
  };
  add_bf16("blk.0.attn_q.weight", {32, 32});
  add_bf16("blk.1.attn_q.weight", {32, 32});
  add_bf16("blk.0.ffn_up.weight", {32, 8});
  add_bf16("token_embd.weight", {256, 8});
  add_bf16("blk.0.odd.weight", {20, 8});
  add_bf16("output_norm.weight", {32});  // 1-D: kept
  if (with_q100) {
    // A kept type-100 tensor: quantized sources stay verbatim.
    gqt::GgufTensor t;
    t.name = "blk.0.attn_output.weight";
    t.dims = {32, 8};
    t.type = 100;
    t.raw.assign(8 * 18, 0);
    t.size_bytes = t.raw.size();
    src.tensors.push_back(std::move(t));
  }
  std::vector<gqt::Type> types;
  std::vector<std::vector<std::uint8_t>> payloads;
  for (auto& t : src.tensors) {
    types.push_back(t.type);
    payloads.push_back(t.raw);
  }
  const std::string p = (dir / leaf).string();
  gqt::WriteGguf(p, src, types, payloads, /*ftype=*/0, {});
  return p;
}

std::map<std::string, gqt::Type> OutTypes(const std::string& path) {
  std::map<std::string, gqt::Type> m;
  gqt::GgufFile f = gqt::LoadGgufHeaderOnly(path);
  for (auto& t : f.tensors)
    m[t.name] = t.type;
  return m;
}

bool HasFp4StepsKv(const std::string& path, std::uint32_t* value) {
  gqt::GgufFile f = gqt::LoadGgufHeaderOnly(path);
  for (auto& [k, v] : f.kv) {
    if (k == "superroc.quant.fp4_steps") {
      if (v.type != gqt::ValType::kUint32 || v.scalar_bytes.size() < 4)
        return false;
      std::uint32_t x = 0;
      std::memcpy(&x, v.scalar_bytes.data(), 4);
      if (value)
        *value = x;
      return true;
    }
  }
  return false;
}

// Run cmd; on a nonzero exit fail with the log content. The log is read in
// a later statement than the run (never as another call argument), so the
// read cannot run before the command that writes the file.
void RunOk(const std::string& cmd, const std::string& log,
           const std::string& what) {
  int rc = Run(cmd);
  if (rc == 0)
    return;
  std::string lg;
  {
    std::ifstream f(log, std::ios::binary);
    if (f)
      lg.assign(std::istreambuf_iterator<char>(f),
                std::istreambuf_iterator<char>());
  }
  Expect(false, "D: " + what + " rc=" + std::to_string(rc) + " log: " + lg);
}

void PartD(const std::string& superroc_quant,
           const std::filesystem::path& dir) {
  const std::string Q = "\"" + superroc_quant + "\"";
  const std::string src = MakeSynth(dir, "s2-bf16.gguf", false);
  const std::string log = (dir / "s2.log").string();
  const std::string rules =
      "--tensor-type blk.0.attn_q.weight=Q4_0_ROCMFP4 "
      "--tensor-type blk.1.attn_q.weight=Q4_0_ROCMFP4_FAST "
      "--tensor-type blk.0.ffn_up.weight=Q8_0 "
      "--tensor-type token_embd.weight=Q6_K ";
  auto q = [&](const std::string& out, const std::string& opts) {
    return Q + " " + opts + " --no-manifest \"" + src + "\" \"" + out +
           "\" STRIX 1 > \"" + log + "\" 2>&1";
  };
  // Default: 100/101 stay, F16/Q8_0/Q6_K untouched, no fp4_steps key.
  {
    const std::string out = (dir / "s2-d1.gguf").string();
    RunOk(q(out, rules), log, "default run");
    auto t = OutTypes(out);
    Expect(t["blk.0.attn_q.weight"] == (gqt::Type)100, "D: default 100");
    Expect(t["blk.1.attn_q.weight"] == (gqt::Type)101, "D: default 101");
    Expect(t["blk.0.ffn_up.weight"] == (gqt::Type)8, "D: default Q8_0");
    Expect(t["token_embd.weight"] == (gqt::Type)14, "D: default Q6_K");
    Expect(t["blk.0.odd.weight"] == (gqt::Type)1, "D: default F16");
    Expect(!HasFp4StepsKv(out, nullptr), "D: default writes no fp4_steps key");
  }
  // --steps 2: 100->130, 101->131; the rest untouched; key written as 2.
  {
    const std::string out = (dir / "s2-d2.gguf").string();
    RunOk(q(out, "--steps 2 " + rules), log, "steps 2 run");
    auto t = OutTypes(out);
    Expect(t["blk.0.attn_q.weight"] == (gqt::Type)130, "D: steps2 130");
    Expect(t["blk.1.attn_q.weight"] == (gqt::Type)131, "D: steps2 131");
    Expect(t["blk.0.ffn_up.weight"] == (gqt::Type)8, "D: steps2 Q8_0");
    Expect(t["token_embd.weight"] == (gqt::Type)14, "D: steps2 Q6_K");
    Expect(t["blk.0.odd.weight"] == (gqt::Type)1, "D: steps2 F16");
    std::uint32_t v = 0;
    Expect(HasFp4StepsKv(out, &v) && v == 2, "D: steps2 fp4_steps key is 2");
  }
  // --steps 3: 132 and 133, key written as 3.
  {
    const std::string out = (dir / "s2-d4.gguf").string();
    RunOk(q(out, "--steps 3 " + rules), log, "steps 3 run");
    auto t = OutTypes(out);
    Expect(t["blk.0.attn_q.weight"] == (gqt::Type)132, "D: steps3 132");
    Expect(t["blk.1.attn_q.weight"] == (gqt::Type)133, "D: steps3 133");
    Expect(t["blk.0.ffn_up.weight"] == (gqt::Type)8, "D: steps3 Q8_0");
    std::uint32_t v = 0;
    Expect(HasFp4StepsKv(out, &v) && v == 3, "D: steps3 fp4_steps key is 3");
  }
  // --steps 4: 134 and 135, key written as 4.
  {
    const std::string out = (dir / "s2-d5.gguf").string();
    RunOk(q(out, "--steps 4 " + rules), log, "steps 4 run");
    auto t = OutTypes(out);
    Expect(t["blk.0.attn_q.weight"] == (gqt::Type)134, "D: steps4 134");
    Expect(t["blk.1.attn_q.weight"] == (gqt::Type)135, "D: steps4 135");
    Expect(t["blk.0.ffn_up.weight"] == (gqt::Type)8, "D: steps4 Q8_0");
    Expect(t["token_embd.weight"] == (gqt::Type)14, "D: steps4 Q6_K");
    Expect(t["blk.0.odd.weight"] == (gqt::Type)1, "D: steps4 F16");
    std::uint32_t v = 0;
    Expect(HasFp4StepsKv(out, &v) && v == 4, "D: steps4 fp4_steps key is 4");
  }
  // Recipe-file `steps` key: same result without the CLI flag, sets 2 and 4.
  for (int set = 2; set <= 4; set += 2) {
    const std::string toml =
        (dir / ("s2-steps" + std::to_string(set) + ".toml")).string();
    WriteFile(toml, "steps = " + std::to_string(set) + "\n");
    const std::string out =
        (dir / ("s2-d3-" + std::to_string(set) + ".gguf")).string();
    RunOk(q(out, "--recipe-file \"" + toml + "\" " + rules), log,
          "recipe steps run");
    auto t = OutTypes(out);
    Expect(t["blk.0.attn_q.weight"] == (gqt::Type)(126 + 2 * set),
           "D: recipe steps " + std::to_string(set) + " dual type");
    Expect(t["blk.1.attn_q.weight"] == (gqt::Type)(127 + 2 * set),
           "D: recipe steps " + std::to_string(set) + " fast type");
    std::uint32_t v = 0;
    Expect(HasFp4StepsKv(out, &v) && v == (std::uint32_t)set,
           "D: recipe steps key is " + std::to_string(set));
  }
  // Bad values exit 2.
  Expect(ExitCode(q((dir / "s2-bad.gguf").string(), "--steps 5 " + rules)) == 2,
         "D: --steps 5 exits 2");
  {
    const std::string toml = (dir / "s2-bad.toml").string();
    WriteFile(toml, "steps = 5\n");
    Expect(ExitCode(q((dir / "s2-bad2.gguf").string(),
                      "--recipe-file \"" + toml + "\" " + rules)) == 2,
           "D: recipe steps 5 exits 2");
  }
  // A rule naming another set under default steps exits 2 with one line.
  for (int set = 2; set <= 4; ++set) {
    const std::string name = "Q4_0_ROCMFP4_STEPS" + std::to_string(set);
    const std::string out = (dir / "s2-mix.gguf").string();
    const std::string cmd = q(out, "--tensor-type blk.0.attn_q.weight=" + name);
    Expect(ExitCode(cmd) == 2, "D: mixed sets exit 2 for " + name);
    std::string err = ReadFile(log);
    Expect(err.find("a file holds one set only") != std::string::npos,
           "D: mixed sets line for " + name + ": " + err);
  }
  // A kept type-100 tensor under --steps 2 exits 2 the same way.
  {
    const std::string src2 = MakeSynth(dir, "s2-q100.gguf", true);
    const std::string out = (dir / "s2-mix2.gguf").string();
    const std::string cmd =
        Q + " --steps 2 --allow-requantize --no-manifest \"" + src2 + "\" \"" +
        out + "\" STRIX 1 > \"" + log + "\" 2>&1";
    Expect(ExitCode(cmd) == 2, "D: kept 100 under steps 2 exits 2");
    std::string err = ReadFile(log);
    Expect(err.find("a file holds one set only") != std::string::npos,
           "D: kept 100 line: " + err);
  }
  // --steps 2 or 4 with an explicit --post-pass says it is skipped, and
  // succeeds.
  for (int set = 2; set <= 4; set += 2) {
    const std::string out =
        (dir / ("s2-pp" + std::to_string(set) + ".gguf")).string();
    RunOk(q(out, "--steps " + std::to_string(set) + " --post-pass " + rules),
          log, "post-pass run");
    std::string err = ReadFile(log);
    const std::string want = "post-pass: skipped for steps-" +
                             std::to_string(set) + " types (" +
                             std::to_string(126 + 2 * set) + "/" +
                             std::to_string(127 + 2 * set) + ")";
    Expect(err.find(want) != std::string::npos,
           "D: post-pass line for set " + std::to_string(set) + ": " + err);
    auto t = OutTypes(out);
    Expect(t["blk.0.attn_q.weight"] == (gqt::Type)(126 + 2 * set),
           "D: post-pass type for set " + std::to_string(set));
  }
  std::cout << "Part D binary option PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: superroc_quant_steps2_test <path-to-superroc-quant> "
                 "[workdir]\n";
    return 2;
  }
  const std::string superroc_quant = argv[1];
  std::filesystem::path dir;
  if (argc > 2) {
    dir = argv[2];
  } else {
    dir = std::filesystem::temp_directory_path() /
          ("superroc-quant-steps2-test-" + std::to_string((long)getpid()));
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  Expect(!ec, "cannot create workdir " + dir.string());

  PartA();
  PartB();
  PartC();
  PartE();
  PartF();
  PartD(superroc_quant, dir);

  std::filesystem::remove_all(dir, ec);
  std::cout << "superroc_quant_steps2_test PASS\n";
  return 0;
}
