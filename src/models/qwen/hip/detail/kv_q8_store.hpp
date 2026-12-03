#ifndef SUPERROC_MODELS_QWEN_HIP_DETAIL_KV_Q8_STORE_HPP_
#define SUPERROC_MODELS_QWEN_HIP_DETAIL_KV_Q8_STORE_HPP_

// Q8_0-block KV format for the Qwen chassis. Every 32
// consecutive elements of a (layer, pos, kv_h) row (head_dim 256 = 8 blocks)
// store 32 int8 values q and one fp16 scale d with d = absmax/127
// (d = 0 when absmax = 0), q = round-half-away(x / d) clamped to [-127, 127],
// and dequant x' = q * d. Values are clamped to +-65504 exactly as QwenKvF16
// does before quantizing; a block containing NaN stores d = NaN (its q values
// are 0, so dequant stays NaN via 0 * NaN).
//
// The scalar block routines below compile for host and device (plain arithmetic
// only; the fp16 scale travels as uint16_t bits), so the CPU test and the
// kernels share one implementation. QwenStoreQ8RowShared is the device-side
// parallel store: one 256-thread wave holds the full row in shared memory and
// writes 8 int8 blocks + 8 scales.

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIP__) || defined(__CUDACC__)
#define SUPERROC_QWEN_Q8_HD __host__ __device__
#else
#define SUPERROC_QWEN_Q8_HD
#endif

namespace superroc::hip {

constexpr std::size_t kQwenQ8BlockSize = 32;
constexpr std::size_t kQwenQ8BlocksPerRow = 8;  // head_dim 256 / 32
constexpr float kQwenQ8Clamp = 65504.0F;

SUPERROC_QWEN_Q8_HD inline float QwenQ8Clamp(float x) {
  if (x != x) {
    return x;
  }
  if (x > kQwenQ8Clamp) {
    return kQwenQ8Clamp;
  }
  if (x < -kQwenQ8Clamp) {
    return -kQwenQ8Clamp;
  }
  return x;
}

SUPERROC_QWEN_Q8_HD inline float QwenQ8Nan() {
  return __builtin_bit_cast(float, 0x7FC00000U);
}

// Round-to-nearest-even float -> fp16 bits. NaN maps to the canonical
// 0x7E00; infinities saturate (the Q8 scale never overflows: d <= 516).
SUPERROC_QWEN_Q8_HD inline std::uint16_t QwenQ8FloatToHalfBits(float x) {
  std::uint32_t b = __builtin_bit_cast(std::uint32_t, x);
  const std::uint32_t sign = (b >> 16) & 0x8000U;
  const std::uint32_t exp = (b >> 23) & 0xFFU;
  const std::uint32_t mant = b & 0x7FFFFFU;
  if (exp == 0xFFU) {
    return static_cast<std::uint16_t>(sign | (mant == 0 ? 0x7C00U : 0x7E00U));
  }
  int e = static_cast<int>(exp) - 112;  // f32 bias 127 -> f16 bias 15
  if (e >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (e <= 0) {
    if (e < -10) {
      return static_cast<std::uint16_t>(sign);
    }
    std::uint32_t m = mant | 0x800000U;
    const int shift = 14 - e;
    const std::uint32_t low_mask = shift >= 32 ? ~0U : ((1U << shift) - 1U);
    const std::uint32_t low = m & low_mask;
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
  std::uint32_t half_mant = mant >> 13;
  const std::uint32_t low = mant & 0x1FFFU;
  if (low > 0x1000U || (low == 0x1000U && (half_mant & 1U) != 0U)) {
    ++half_mant;
    if (half_mant >= 0x400U) {
      half_mant = 0;
      ++e;
    }
  }
  if (e >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  return static_cast<std::uint16_t>(
      sign | (static_cast<std::uint32_t>(e) << 10) | half_mant);
}

SUPERROC_QWEN_Q8_HD inline float QwenQ8HalfBitsToFloat(std::uint16_t h) {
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
      m &= 0x3FFU;
      b = sign | ((static_cast<std::uint32_t>(e + 127) << 23)) | (m << 13);
    }
  } else if (exp == 0x1F) {
    b = sign | 0x7F800000U | (mant << 13);
  } else {
    b = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  return __builtin_bit_cast(float, b);
}

// One block of 32 floats -> 32 int8 + fp16 scale bits.
SUPERROC_QWEN_Q8_HD inline void QwenQuantizeQ8Block(const float* x,
                                                    std::int8_t* q,
                                                    std::uint16_t* d_bits) {
  float amax = 0.0F;
  bool has_nan = false;
  for (std::size_t i = 0; i < kQwenQ8BlockSize; ++i) {
    const float c = QwenQ8Clamp(x[i]);
    if (c != c) {
      has_nan = true;
    } else {
      const float a = c < 0.0F ? -c : c;
      if (a > amax) {
        amax = a;
      }
    }
  }
  const float d = has_nan ? QwenQ8Nan() : amax * (1.0F / 127.0F);
  *d_bits = QwenQ8FloatToHalfBits(d);
  for (std::size_t i = 0; i < kQwenQ8BlockSize; ++i) {
    const float c = QwenQ8Clamp(x[i]);
    int qi = 0;
    if (c == c && !has_nan && d != 0.0F) {
      const float r = roundf(c / d);
      const float cl = r > 127.0F ? 127.0F : (r < -127.0F ? -127.0F : r);
      qi = static_cast<int>(cl);
    }
    q[i] = static_cast<std::int8_t>(qi);
  }
}

// One full 256-element row -> 256 int8 + 8 scale values.
SUPERROC_QWEN_Q8_HD inline void QwenQuantizeQ8Row256(const float* x,
                                                     std::int8_t* q,
                                                     std::uint16_t* d) {
  for (std::size_t b = 0; b < kQwenQ8BlocksPerRow; ++b) {
    QwenQuantizeQ8Block(x + b * kQwenQ8BlockSize, q + b * kQwenQ8BlockSize,
                        d + b);
  }
}

SUPERROC_QWEN_Q8_HD inline float QwenDequantizeQ8Elem(std::int8_t q,
                                                      std::uint16_t d_bits) {
  return static_cast<float>(q) * QwenQ8HalfBitsToFloat(d_bits);
}

#if defined(__HIP__) || defined(__CUDACC__)
// Dequantize one pair of int8 values to f16 with the magic-number trick: the
// two raw value bytes (q mod 256) in the low 16 bits of `w` become two biased
// f16 codes via one byte permute, one packed f16 subtract of 1152.0
// (f16 0x6480) recovers q, and one packed multiply by the block scale gives
// q * d. No int->float convert. Operand order matters: the permute selects
// control bytes 0-3 from its SECOND operand and 4-7 from its FIRST (the
// production fp4 interleave and a direct device probe both confirm this), so
// the 0x64 bytes come second and the flipped raw bytes first; the raw bytes
// are xor'd with 0x80 first because raw ^ 0x80 is exactly q + 128 over the
// int8 range, and the permute then builds 0x6400 | (q + 128) directly.
// Exact: 0x6400 | (q + 128) is 1024 + (q + 128) with f16 ULP 1 (exact for
// every value 1..255); minus 1152.0 is q exactly (Sterbenz: 1025..1279 vs
// 1152 are within 2x, and |q| <= 127 is exact); the single f16 multiply then
// rounds exactly like q * d rounded to f16. A NaN scale gives NaN (0 * NaN),
// matching the format's NaN-via-d rule (q is 0 there).
__device__ __forceinline__ __half2 QwenDequantQ8Pair(std::uint32_t w,
                                                     __half2 scale2) {
  const std::uint32_t biased =
      __builtin_amdgcn_perm(0x64646464U, w ^ 0x80808080U, 0x04010400U);
  const __half2 q = __hsub2(
      __builtin_bit_cast(__half2, biased),
      __builtin_bit_cast(__half2, 0x64806480U));  // 1152.0 in both halves
  return __hmul2(q, scale2);
}

struct QwenHalf16Pair {
  uint4 lo;
  uint4 hi;
};

// Dequantize 16 raw int8 bytes (one uint4) with one block scale to 16 fp16
// values. Pure ALU on registers: the caller issues the value/scale loads.
__device__ __forceinline__ QwenHalf16Pair QwenDequantRaw16(uint4 raw,
                                                           __half2 scale2) {
  const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(&raw);
  QwenHalf16Pair out;
  __half2* h = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[2 * i] = QwenDequantQ8Pair(w[i], scale2);
    h[2 * i + 1] = QwenDequantQ8Pair(w[i] >> 16, scale2);
  }
  return out;
}

// Dequantize 16 consecutive Q8_0 elements at 16-aligned plane element offset
// `elem` to 16 fp16 values (two uint4 of bits). The 16 elements sit inside one
// 32-element block, so exactly one scale is read; the value bytes arrive in a
// single 16-byte load. Out-of-range elements must be guarded by the caller;
// NaN scales propagate (q is 0 there, 0 * NaN stays NaN).
__device__ __forceinline__ QwenHalf16Pair
QwenLoadQ8AsHalf16(const std::int8_t* q, const __half* d, std::size_t elem) {
  const uint4 v = *reinterpret_cast<const uint4*>(q + elem);
  return QwenDequantRaw16(v, __half2half2(d[elem >> 5]));
}

// Dequantize 8 consecutive Q8_0 elements at plane element offset `elem` to 8
// fp16 values returned as uint4 bits. The 8 elements span at most two
// 32-element blocks, so at most two scales are read; each pair of elements
// uses its own block's scale. The value bytes arrive in two 4-byte loads
// (the offset is 8-aligned but not always 16-aligned). Out-of-range elements
// must be guarded by the caller (the same ternary as the f16 path); NaN
// scales propagate (q is 0 there, 0 * NaN stays NaN).
__device__ __forceinline__ uint4 QwenLoadQ8AsHalf8(const std::int8_t* q,
                                                   const __half* d,
                                                   std::size_t elem) {
  const std::uint32_t w0 = *reinterpret_cast<const std::uint32_t*>(q + elem);
  const std::uint32_t w1 =
      *reinterpret_cast<const std::uint32_t*>(q + elem + 4);
  const std::size_t b0 = elem >> 5;
  const std::size_t b1 = (elem + 8 - 1) >> 5;
  const __half2 s0 = __half2half2(d[b0]);
  const __half2 s1 = __half2half2(d[b1]);
  uint4 out;
  __half2* h = reinterpret_cast<__half2*>(&out);
  // Pair p covers elems elem + 2p, elem + 2p + 1.
  h[0] = QwenDequantQ8Pair(w0, (elem >> 5) == b0 ? s0 : s1);
  h[1] = QwenDequantQ8Pair(w0 >> 16, ((elem + 2) >> 5) == b0 ? s0 : s1);
  h[2] = QwenDequantQ8Pair(w1, ((elem + 4) >> 5) == b0 ? s0 : s1);
  h[3] = QwenDequantQ8Pair(w1 >> 16, ((elem + 6) >> 5) == b0 ? s0 : s1);
  return out;
}

// Device parallel store of one 256-element row. The calling wave (exactly 256
// threads) holds the row in shared `vals`; `tmp` (256 shared floats) and
// `tmp_nan` (256 shared ints) are reduction scratch. Writes 8 int8 blocks at
// q_row and 8 fp16 scales at d_row.
__device__ __forceinline__ void QwenStoreQ8RowShared(const float* vals,
                                                     float* tmp, int* tmp_nan,
                                                     std::int8_t* q_row,
                                                     __half* d_row) {
  const std::size_t tid = threadIdx.x;
  const std::size_t blk = tid >> 5;
  const std::size_t lane = tid & 31;
  const float v = vals[tid];
  const float c = QwenQ8Clamp(v);
  tmp[tid] = (v != v) ? 0.0F : (c < 0.0F ? -c : c);
  tmp_nan[tid] = (v != v) ? 1 : 0;
  for (std::size_t stride = 16; stride > 0; stride >>= 1) {
    __syncthreads();
    if (lane < stride) {
      const float b = tmp[blk * 32 + lane + stride];
      if (b > tmp[blk * 32 + lane]) {
        tmp[blk * 32 + lane] = b;
      }
      tmp_nan[blk * 32 + lane] |= tmp_nan[blk * 32 + lane + stride];
    }
  }
  __syncthreads();
  const float amax = tmp[blk * 32];
  const bool has_nan = tmp_nan[blk * 32] != 0;
  const float d = has_nan ? QwenQ8Nan() : amax * (1.0F / 127.0F);
  if (lane == 0) {
    d_row[blk] = __float2half_rn(d);
  }
  int qi = 0;
  if (v == v && !has_nan && d != 0.0F) {
    const float r = roundf(c / d);
    const float cl = r > 127.0F ? 127.0F : (r < -127.0F ? -127.0F : r);
    qi = static_cast<int>(cl);
  }
  q_row[tid] = static_cast<std::int8_t>(qi);
}
#endif

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_QWEN_HIP_DETAIL_KV_Q8_STORE_HPP_
