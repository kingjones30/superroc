// Q8_0-block KV format CPU test (label cpu). No GPU, no
// model files. Covers the block quantize/dequant round trip of
// src/models/qwen/hip/detail/kv_q8_store.hpp against an independent host
// reference in this file, on random + edge rows (all zero, one outlier,
// +-65504, infinities, NaN), plus the kInt8 policy selection.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "src/models/qwen/hip/detail/kv_q8_store.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"

namespace {

// Independent host reference: two-pass structure (absmax pass, then quantize
// pass) with its own half conversion, written against the SPEC text, not the
// header implementation.
float RefClamp(float x) {
  if (x != x) {
    return x;
  }
  if (x > 65504.0F) {
    return 65504.0F;
  }
  if (x < -65504.0F) {
    return -65504.0F;
  }
  return x;
}

std::uint16_t RefFloatToHalf(float x) {
  std::uint32_t b = 0;
  std::memcpy(&b, &x, sizeof(b));
  const std::uint32_t sign = (b >> 16) & 0x8000U;
  const std::uint32_t exp = (b >> 23) & 0xFFU;
  const std::uint32_t mant = b & 0x7FFFFFU;
  if (exp == 0xFFU) {
    return static_cast<std::uint16_t>(sign | (mant == 0 ? 0x7C00U : 0x7E00U));
  }
  const int e = static_cast<int>(exp) - 112;
  if (e >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (e <= 0) {
    if (e < -10) {
      return static_cast<std::uint16_t>(sign);
    }
    std::uint32_t m = mant | 0x800000U;
    const int shift = 14 - e;
    const std::uint32_t low = m & ((1U << shift) - 1U);
    std::uint32_t half = m >> shift;
    const std::uint32_t halfway = 1U << (shift - 1);
    if (low > halfway || (low == halfway && (half & 1U) != 0U)) {
      ++half;
    }
    if (half >= 0x400U) {
      return static_cast<std::uint16_t>(sign | 0x0400U);
    }
    return static_cast<std::uint16_t>(sign | half);
  }
  std::uint32_t hm = mant >> 13;
  const std::uint32_t low = mant & 0x1FFFU;
  int ee = e;
  if (low > 0x1000U || (low == 0x1000U && (hm & 1U) != 0U)) {
    if (++hm >= 0x400U) {
      hm = 0;
      ++ee;
    }
  }
  if (ee >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  return static_cast<std::uint16_t>(
      sign | (static_cast<std::uint32_t>(ee) << 10) | hm);
}

float RefHalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16;
  const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1FU;
  const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x3FFU;
  std::uint32_t b = 0;
  if (exp == 0) {
    if (mant == 0) {
      b = sign;
    } else {
      int e = -14;
      std::uint32_t m = mant;
      while ((m & 0x400U) == 0) {
        m <<= 1;
        --e;
      }
      b = sign | ((static_cast<std::uint32_t>(e + 127) << 23)) |
          ((m & 0x3FFU) << 13);
    }
  } else if (exp == 0x1F) {
    b = sign | 0x7F800000U | (mant << 13);
  } else {
    b = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float x = 0.0F;
  std::memcpy(&x, &b, sizeof(x));
  return x;
}

void RefQuantizeBlock(const float* x, std::int8_t* q, std::uint16_t* d_bits) {
  float amax = 0.0F;
  bool nan = false;
  for (std::size_t i = 0; i < 32; ++i) {
    const float c = RefClamp(x[i]);
    if (c != c) {
      nan = true;
    } else if (std::fabs(c) > amax) {
      amax = std::fabs(c);
    }
  }
  float d = nan ? std::numeric_limits<float>::quiet_NaN() : amax / 127.0F;
  *d_bits = RefFloatToHalf(d);
  for (std::size_t i = 0; i < 32; ++i) {
    const float c = RefClamp(x[i]);
    int qi = 0;
    if (c == c && !nan && d != 0.0F) {
      float r = std::round(c / d);
      if (r > 127.0F) {
        r = 127.0F;
      } else if (r < -127.0F) {
        r = -127.0F;
      }
      qi = static_cast<int>(r);
    }
    q[i] = static_cast<std::int8_t>(qi);
  }
}

}  // namespace

int main() {
  using namespace superroc::hip;

  // Half conversion: exhaustive round trip over all 65536 bit patterns.
  for (std::uint32_t b = 0; b < 65536; ++b) {
    const auto h = static_cast<std::uint16_t>(b);
    const float f = QwenQ8HalfBitsToFloat(h);
    const std::uint16_t rt = QwenQ8FloatToHalfBits(f);
    const bool is_nan = ((b >> 10) & 0x1F) == 0x1F && (b & 0x3FF) != 0;
    if (is_nan) {
      assert(rt == 0x7E00U || rt == 0xFE00U);
      assert(f != f);
    } else {
      assert(rt == h);
    }
    // Header and reference agree on every pattern.
    assert(RefFloatToHalf(f) == rt);
  }
  std::cout << "half conversion exhaustive round trip passed.\n";

  // Rows: random magnitudes (incl. tiny/large), all zero, one outlier,
  // +-65504 edges, infinities, NaN mixes, all-NaN.
  std::mt19937 rng(42);
  std::vector<std::vector<float>> rows;
  for (int r = 0; r < 64; ++r) {
    std::vector<float> row(256);
    const float scale = std::pow(10.0F, -6.0F + 12.0F * (r / 63.0F));
    std::normal_distribution<float> dist(0.0F, scale);
    for (auto& v : row) {
      v = dist(rng);
    }
    rows.push_back(row);
  }
  rows.push_back(std::vector<float>(256, 0.0F));
  {
    std::vector<float> row(256, 0.0F);
    row[7] = 3.25F;
    rows.push_back(row);
  }
  rows.push_back(std::vector<float>(256, 65504.0F));
  rows.push_back(std::vector<float>(256, -65504.0F));
  {
    std::vector<float> row(256, 0.5F);
    row[0] = 65504.0F;
    row[255] = -65504.0F;
    rows.push_back(row);
  }
  rows.push_back(
      std::vector<float>(256, std::numeric_limits<float>::infinity()));
  rows.push_back(
      std::vector<float>(256, -std::numeric_limits<float>::infinity()));
  {
    std::vector<float> row(256, 1.0F);
    row[3] = std::numeric_limits<float>::quiet_NaN();
    row[100] = std::numeric_limits<float>::quiet_NaN();
    rows.push_back(row);
  }
  rows.push_back(
      std::vector<float>(256, std::numeric_limits<float>::quiet_NaN()));

  for (const auto& row : rows) {
    std::int8_t q[256];
    std::uint16_t d[8];
    QwenQuantizeQ8Row256(row.data(), q, d);
    std::int8_t rq[256];
    std::uint16_t rd[8];
    for (std::size_t b = 0; b < 8; ++b) {
      RefQuantizeBlock(row.data() + b * 32, rq + b * 32, rd + b);
    }
    // Header matches the independent reference bitwise.
    assert(std::memcmp(q, rq, sizeof(q)) == 0);
    assert(std::memcmp(d, rd, sizeof(d)) == 0);

    for (std::size_t b = 0; b < 8; ++b) {
      const float* blk = row.data() + b * 32;
      float amax = 0.0F;
      bool nan = false;
      for (std::size_t i = 0; i < 32; ++i) {
        const float c = blk[i] != blk[i]     ? blk[i]
                        : blk[i] > 65504.0F  ? 65504.0F
                        : blk[i] < -65504.0F ? -65504.0F
                                             : blk[i];
        if (c != c) {
          nan = true;
        } else if (std::fabs(c) > amax) {
          amax = std::fabs(c);
        }
      }
      const float d_true = amax / 127.0F;
      const float d_stored = QwenQ8HalfBitsToFloat(d[b]);
      if (nan) {
        // NaN stays NaN via d; q values are 0.
        assert(d_stored != d_stored);
        for (std::size_t i = 0; i < 32; ++i) {
          assert(q[b * 32 + i] == 0);
          assert(QwenDequantizeQ8Elem(q[b * 32 + i], d[b]) !=
                 QwenDequantizeQ8Elem(q[b * 32 + i], d[b]));
        }
        continue;
      }
      for (std::size_t i = 0; i < 32; ++i) {
        const float c = blk[i] > 65504.0F    ? 65504.0F
                        : blk[i] < -65504.0F ? -65504.0F
                                             : blk[i];
        const std::int8_t qi = q[b * 32 + i];
        // Rounding is half-ULP in units of the true scale.
        if (d_true > 0.0F) {
          const float t = c / d_true;
          assert(std::fabs(t - static_cast<float>(qi)) <= 0.5F);
        } else {
          assert(qi == 0);
        }
        // Dequant matches the q*d formula bitwise.
        const float x_ref = static_cast<float>(qi) * RefHalfToFloat(d[b]);
        const float x_got = QwenDequantizeQ8Elem(qi, d[b]);
        assert(std::memcmp(&x_ref, &x_got, sizeof(float)) == 0);
        // SPEC round-trip bound: error <= d/2 up to the fp16 scale storage.
        const float err = std::fabs(x_got - c);
        const float slack = 127.0F * std::fabs(d_stored - d_true) + 1e-6F;
        assert(err <= d_true / 2 + slack);
      }
    }
  }
  std::cout << "Q8 block quantize/dequant round trip passed on " << rows.size()
            << " rows.\n";

  // Policy: default stays f16; fingerprint separates int8.
  {
    const auto production = QwenExecutionPolicy::Production();
    assert(production.UsesFp16AttentionKv());
    assert(!production.UsesInt8AttentionKv());
    auto int8 = production;
    int8.kv_cache_storage = QwenKvCacheStorage::kInt8;
    assert(int8.UsesInt8AttentionKv());
    assert(!int8.UsesFp16AttentionKv());
    assert(int8.Fingerprint() != production.Fingerprint());
    auto fp32 = production;
    fp32.kv_cache_storage = QwenKvCacheStorage::kFp32;
    assert(int8.Fingerprint() != fp32.Fingerprint());
  }
  // SUPERROC_KV8 selection: shape + one-session gates.
  {
    superroc::core::ModelConfig seat;
    seat.num_attention_heads = 24;
    seat.num_key_value_heads = 4;
    seat.head_dim = 256;
#if defined(_WIN32)
    _putenv_s("SUPERROC_KV8", "1");
#else
    ::setenv("SUPERROC_KV8", "1", 1);
#endif
    assert(ResolveKv8CacheStorage(seat, 1) == QwenKvCacheStorage::kInt8);
    assert(ResolveKv8CacheStorage(seat, 2) == QwenKvCacheStorage::kFp16);
    superroc::core::ModelConfig other = seat;
    other.num_attention_heads = 16;
    assert(ResolveKv8CacheStorage(other, 1) == QwenKvCacheStorage::kFp16);
#if defined(_WIN32)
    _putenv_s("SUPERROC_KV8", "");
#else
    ::unsetenv("SUPERROC_KV8");
#endif
    assert(ResolveKv8CacheStorage(seat, 1) == QwenKvCacheStorage::kFp16);
  }
  std::cout << "kInt8 policy and SUPERROC_KV8 selection checks passed.\n";

  // Packed magic-number dequant: emulate the device pair math
  // (0x6400 | (byte ^ 0x80), minus 1152.0, times scale, all in f16) with
  // exact-lemma checks, and require bitwise equality with q * d rounded to
  // f16 for every q in [-127, 127] across 5 finite scales, plus zero/NaN.
  {
    const float scale_values[5] = {0.01F, 0.25F, 1.0F, 37.0F, 515.625F};
    for (int qi = -127; qi <= 127; ++qi) {
      for (float sv : scale_values) {
        const std::uint16_t d_bits = RefFloatToHalf(sv);
        const float d = RefHalfToFloat(d_bits);
        const std::uint32_t biased =
            0x6400U | (static_cast<std::uint8_t>(qi) ^ 0x80U);
        const float biased_f =
            RefHalfToFloat(static_cast<std::uint16_t>(biased));
        // Exactness lemmas the device trick relies on: the biased code is
        // 1024 + (q + 128), and minus 1152.0 recovers q exactly.
        assert(biased_f == 1024.0F + static_cast<float>(qi + 128));
        assert(biased_f - 1152.0F == static_cast<float>(qi));
        const double exact = static_cast<double>(qi) * static_cast<double>(d);
        const std::uint16_t got = RefFloatToHalf(static_cast<float>(exact));
        const float ref_prod = static_cast<float>(qi) * d;
        assert(got == RefFloatToHalf(ref_prod));
        // Header dequant agrees too (float path, same single rounding).
        const float x_header =
            QwenDequantizeQ8Elem(static_cast<std::int8_t>(qi), d_bits);
        assert(std::memcmp(&ref_prod, &x_header, sizeof(float)) == 0);
      }
    }
    // Zero scale: every q dequantizes to signed zero (negative q gives -0.0,
    // matching the device packed multiply). NaN scale: NaN out (q is 0).
    for (int qi = -127; qi <= 127; ++qi) {
      const std::uint32_t biased =
          0x6400U | (static_cast<std::uint8_t>(qi) ^ 0x80U);
      const float q_exact =
          RefHalfToFloat(static_cast<std::uint16_t>(biased)) - 1152.0F;
      assert(q_exact == static_cast<float>(qi));
      const std::uint16_t zero_bits =
          RefFloatToHalf(static_cast<float>(q_exact * 0.0));
      assert(zero_bits == 0x0000U || zero_bits == 0x8000U);
      assert(zero_bits == (qi < 0 ? 0x8000U : 0x0000U));
    }
    const std::uint16_t nan_bits =
        RefFloatToHalf(std::numeric_limits<float>::quiet_NaN());
    assert(nan_bits == 0x7E00U);
    const float nan_out =
        RefHalfToFloat(RefFloatToHalf(0.0F * RefHalfToFloat(nan_bits)));
    assert(nan_out != nan_out);
  }
  std::cout << "packed magic dequant bitwise checks passed (255 q x 5 "
               "scales + zero/NaN).\n";
  return 0;
}
