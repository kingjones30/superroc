#include "src/models/qwen38_flash_next/kernels/rocm/kq_routed.hpp"

#include <hip/hip_runtime.h>

#include <cstring>

namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

constexpr int kQ4K = 12;
constexpr int kQ6K = 14;
constexpr int kBM = 128;     // weight rows per block (eight waves of 16)
constexpr int kStep = 32;    // K values per stage
constexpr int kPad = 8;      // halves of padding per LDS row (16 bytes)
constexpr int kThreads = 256;

__host__ __device__ inline float HalfBitsToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
  std::uint32_t exp = (h >> 10) & 0x1FU;
  std::uint32_t man = h & 0x3FFU;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      // Subnormal: normalize.
      exp = 127 - 15 + 1;
      while ((man & 0x400U) == 0) {
        man <<= 1;
        --exp;
      }
      man &= 0x3FFU;
      bits = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000U | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
}

__host__ __device__ inline float MulRn(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

__host__ __device__ inline float SubRn(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}

__host__ __device__ inline std::uint16_t Load16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

/// Sixteen values l = part*16 .. part*16+15 of the 32-value sub-block `j`
/// (0..7) of one 256-value superblock, decoded as the reference does.
template<int kQ>
__host__ __device__ inline void DecodeSixteen(const std::uint8_t* blk, int j,
                                              int part, float* v) {
  if constexpr (kQ == kQ4K) {
    const float d = HalfBitsToFloat(Load16(blk));
    const float dmin = HalfBitsToFloat(Load16(blk + 2));
    const std::uint8_t* sc = blk + 4;
    int s = 0;
    int mn = 0;
    if (j < 4) {
      s = sc[j] & 63;
      mn = sc[j + 4] & 63;
    } else {
      s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
      mn = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const float d1 = MulRn(d, static_cast<float>(s));
    const float m1 = MulRn(dmin, static_cast<float>(mn));
    const std::uint8_t* qs = blk + 16 + (j / 2) * 32 + part * 16;
    const int shift = (j % 2) * 4;
    for (int i = 0; i < 16; ++i) {
      const int q = (qs[i] >> shift) & 0xF;
      v[i] = SubRn(MulRn(d1, static_cast<float>(q)), m1);
    }
  } else {
    const std::uint8_t* ql = blk;
    const std::uint8_t* qh = blk + 128;
    const auto* scales = reinterpret_cast<const std::int8_t*>(blk + 192);
    const float d = HalfBitsToFloat(Load16(blk + 208));
    const int n = j / 4;
    const int quad = j % 4;
    const float ds =
        MulRn(d, static_cast<float>(scales[n * 8 + part + 2 * quad]));
    for (int i = 0; i < 16; ++i) {
      const int l = part * 16 + i;
      const std::uint8_t b = ql[n * 64 + l + ((quad & 1) ? 32 : 0)];
      const int nib = quad >= 2 ? (b >> 4) : (b & 0xF);
      const int hi = (qh[n * 32 + l] >> (2 * quad)) & 3;
      const int q = (nib | (hi << 4)) - 32;
      v[i] = MulRn(ds, static_cast<float>(q));
    }
  }
}

/// The bytes one thread's sixteen values need, loaded one stage ahead.
struct Raw {
  uint4 a;           // Q4_K: block header; Q6_K: 16 ql bytes
  uint4 b;           // Q4_K: 16 code bytes; Q6_K: 16 qh bytes
  std::uint32_t c;   // Q6_K: scale byte | d bits << 16
};

template<int kQ>
__device__ inline Raw FetchRaw(const std::uint8_t* blk, int j, int part) {
  Raw r;
  if constexpr (kQ == kQ4K) {
    r.a = *reinterpret_cast<const uint4*>(blk);
    r.b = *reinterpret_cast<const uint4*>(blk + 16 + (j / 2) * 32 + part * 16);
    r.c = 0;
  } else {
    const int n = j / 4;
    const int quad = j % 4;
    __builtin_memcpy(&r.a, blk + n * 64 + ((quad & 1) ? 32 : 0) + part * 16,
                     16);
    __builtin_memcpy(&r.b, blk + 128 + n * 32 + part * 16, 16);
    const std::uint32_t sc = blk[192 + n * 8 + part + 2 * quad];
    r.c = sc | (static_cast<std::uint32_t>(Load16(blk + 208)) << 16);
  }
  return r;
}

/// DecodeSixteen on bytes fetched by FetchRaw: the same arithmetic.
template<int kQ>
__device__ inline void DecodeRaw(const Raw& r, int j, float* v) {
  if constexpr (kQ == kQ4K) {
    // Header bytes are taken out of the four words with shifts and selects:
    // a byte array indexed by the run-time sub-block j would live in scratch.
    const float d = HalfBitsToFloat(static_cast<std::uint16_t>(r.a.x));
    const float dmin =
        HalfBitsToFloat(static_cast<std::uint16_t>(r.a.x >> 16));
    // Scale bytes 4..15 of the header: sc[i] is header byte 4 + i.
    const int lo = j & 3;
    const std::uint32_t w4 = r.a.y;   // bytes 4..7
    const std::uint32_t w8 = r.a.z;   // bytes 8..11
    const std::uint32_t w12 = r.a.w;  // bytes 12..15
    const int b4 = static_cast<int>((w4 >> (8 * lo)) & 0xFF);    // sc[lo]
    const int b8 = static_cast<int>((w8 >> (8 * lo)) & 0xFF);    // sc[lo + 4]
    const int b12 = static_cast<int>((w12 >> (8 * lo)) & 0xFF);  // sc[lo + 8]
    int s = 0;
    int mn = 0;
    if (j < 4) {
      s = b4 & 63;
      mn = b8 & 63;
    } else {
      s = (b12 & 0xF) | ((b4 >> 6) << 4);
      mn = (b12 >> 4) | ((b8 >> 6) << 4);
    }
    const float d1 = MulRn(d, static_cast<float>(s));
    const float m1 = MulRn(dmin, static_cast<float>(mn));
    const int shift = (j % 2) * 4;
    const std::uint32_t qw[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int q =
          static_cast<int>((qw[i / 4] >> (8 * (i % 4) + shift)) & 0xF);
      v[i] = SubRn(MulRn(d1, static_cast<float>(q)), m1);
    }
  } else {
    std::uint8_t ql[16];
    __builtin_memcpy(ql, &r.a, 16);
    std::uint8_t qh[16];
    __builtin_memcpy(qh, &r.b, 16);
    const int quad = j % 4;
    const float d = HalfBitsToFloat(static_cast<std::uint16_t>(r.c >> 16));
    const auto scale = static_cast<std::int8_t>(r.c & 0xFF);
    const float ds = MulRn(d, static_cast<float>(scale));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int nib = quad >= 2 ? (ql[i] >> 4) : (ql[i] & 0xF);
      const int hi = (qh[i] >> (2 * quad)) & 3;
      const int q = (nib | (hi << 4)) - 32;
      v[i] = MulRn(ds, static_cast<float>(q));
      // The F16 rounding comes after the F32 product (see DecodeRawJ).
      asm volatile("" : "+v"(v[i]));
    }
  }
}

/// FetchRaw for a compile-time sub-block J of the superblock: the Q4_K header
/// is loaded with the first sub-blocks only (the decode keeps d and dmin of
/// the superblock), the Q6_K scale byte without the superblock's d.
template<int kQ, int J, int kPD = 1>
__device__ inline void FetchRawJ(const std::uint8_t* blk, int part, Raw& r) {
  if constexpr (kQ == kQ4K) {
    // With kPD stages in flight each of the kPD register sets carries the
    // header: sub-blocks 0 .. kPD-1 load it.
    if constexpr (J < kPD) {
      r.a = *reinterpret_cast<const uint4*>(blk);
    }
    r.b = *reinterpret_cast<const uint4*>(blk + 16 + (J / 2) * 32 + part * 16);
  } else {
    constexpr int n = J / 4;
    constexpr int quad = J % 4;
    __builtin_memcpy(&r.a, blk + n * 64 + ((quad & 1) ? 32 : 0) + part * 16,
                     16);
    __builtin_memcpy(&r.b, blk + 128 + n * 32 + part * 16, 16);
    const std::uint32_t sc = blk[192 + n * 8 + part + 2 * quad];
    if constexpr (J == 0) {
      r.c = sc | (static_cast<std::uint32_t>(Load16(blk + 208)) << 16);
    } else {
      r.c = sc;
    }
  }
}

/// DecodeRaw for a compile-time sub-block J: the same arithmetic. Sub-block
/// 0 converts the superblock's d (and Q4_K's dmin) into `hd` / `hm`; the
/// later sub-blocks reuse them.
template<int kQ, int J>
__device__ inline void DecodeRawJ(const Raw& r, float& hd, float& hm,
                                  float* v) {
  if constexpr (kQ == kQ4K) {
    if constexpr (J == 0) {
      hd = HalfBitsToFloat(static_cast<std::uint16_t>(r.a.x));
      hm = HalfBitsToFloat(static_cast<std::uint16_t>(r.a.x >> 16));
    }
    constexpr int lo = J & 3;
    const int b4 = static_cast<int>((r.a.y >> (8 * lo)) & 0xFF);   // sc[lo]
    const int b8 = static_cast<int>((r.a.z >> (8 * lo)) & 0xFF);   // sc[lo+4]
    const int b12 = static_cast<int>((r.a.w >> (8 * lo)) & 0xFF);  // sc[lo+8]
    int sv = 0;
    int mn = 0;
    if constexpr (J < 4) {
      sv = b4 & 63;
      mn = b8 & 63;
    } else {
      sv = (b12 & 0xF) | ((b4 >> 6) << 4);
      mn = (b12 >> 4) | ((b8 >> 6) << 4);
    }
    const float d1 = MulRn(hd, static_cast<float>(sv));
    const float m1 = MulRn(hm, static_cast<float>(mn));
    constexpr int shift = (J % 2) * 4;
    const std::uint32_t qw[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int q =
          static_cast<int>((qw[i / 4] >> (8 * (i % 4) + shift)) & 0xF);
      v[i] = SubRn(MulRn(d1, static_cast<float>(q)), m1);
    }
  } else {
    if constexpr (J == 0) {
      hd = HalfBitsToFloat(static_cast<std::uint16_t>(r.c >> 16));
    }
    constexpr int quad = J % 4;
    const std::uint32_t ql[4] = {r.a.x, r.a.y, r.a.z, r.a.w};
    const std::uint32_t qh[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
    const auto scale = static_cast<std::int8_t>(r.c & 0xFF);
    const float ds = MulRn(hd, static_cast<float>(scale));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const std::uint32_t lb = (ql[i / 4] >> (8 * (i % 4))) & 0xFF;
      const int nib = static_cast<int>(quad >= 2 ? (lb >> 4) : (lb & 0xF));
      const int hi =
          static_cast<int>((qh[i / 4] >> (8 * (i % 4) + 2 * quad)) & 3);
      const int q = (nib | (hi << 4)) - 32;
      v[i] = MulRn(ds, static_cast<float>(q));
      // Keep the F32 product: the F16 rounding must come after it, as in
      // DecodeRaw (a fused multiply-convert would round once).
      asm volatile("" : "+v"(v[i]));
    }
  }
}

/// A superblock's bytes for one thread, each loaded once: Q4_K keeps the
/// header and the 16 code bytes two sub-blocks share; Q6_K the 16 low-bit
/// bytes of the even and of the odd sub-blocks of a half superblock, its
/// 16 high-bit bytes, the 16 scale bytes and d.
struct RawC {
  uint4 a;  // Q4_K: header; Q6_K: low bits of the even sub-blocks
  uint4 b;  // Q4_K: codes; Q6_K: low bits of the odd sub-blocks
  uint4 h;  // Q6_K: high bits
  uint4 s;  // Q6_K: scales
  std::uint32_t d;  // Q6_K: d bits
};

/// Loads what sub-block J needs and the earlier sub-blocks did not: Q4_K
/// sub-block 0 the header and codes, 2, 4, 6 the next codes; Q6_K sub-block
/// 0 (and 4) the even low bits and the high bits (0 also scales and d),
/// 1 and 5 the odd low bits.
template<int kQ, int J>
__device__ inline void FetchC(const std::uint8_t* blk, int part, RawC& r) {
  if constexpr (kQ == kQ4K) {
    if constexpr (J == 0) {
      r.a = *reinterpret_cast<const uint4*>(blk);
    }
    if constexpr (J % 2 == 0) {
      r.b =
          *reinterpret_cast<const uint4*>(blk + 16 + (J / 2) * 32 + part * 16);
    }
  } else {
    constexpr int n = J / 4;
    if constexpr (J % 4 == 0) {
      __builtin_memcpy(&r.a, blk + n * 64 + part * 16, 16);
      __builtin_memcpy(&r.h, blk + 128 + n * 32 + part * 16, 16);
    }
    if constexpr (J % 4 == 1) {
      __builtin_memcpy(&r.b, blk + n * 64 + 32 + part * 16, 16);
    }
    if constexpr (J == 0) {
      __builtin_memcpy(&r.s, blk + 192, 16);
      r.d = Load16(blk + 208);
    }
  }
}

/// DecodeRawJ on the bytes FetchC keeps: the same arithmetic.
template<int kQ, int J>
__device__ inline void DecodeC(const RawC& c, int part, float& hd, float& hm,
                               float* v) {
  if constexpr (kQ == kQ4K) {
    const Raw r{c.a, c.b, 0u};
    DecodeRawJ<kQ, J>(r, hd, hm, v);
  } else {
    constexpr int n = J / 4;
    constexpr int quad = J % 4;
    // Scale byte n * 8 + 2 * quad + part of the 16 (word and byte in it).
    constexpr int kIdx = n * 8 + 2 * quad;
    const std::uint32_t sw = kIdx / 4 == 0   ? c.s.x
                             : kIdx / 4 == 1 ? c.s.y
                             : kIdx / 4 == 2 ? c.s.z
                                             : c.s.w;
    const std::uint32_t sc = (sw >> (8 * ((kIdx % 4) + part))) & 0xFF;
    const Raw r{(J % 2) == 0 ? c.a : c.b, c.h,
                sc | (J == 0 ? (c.d << 16) : 0u)};
    DecodeRawJ<kQ, J>(r, hd, hm, v);
  }
}

/// FetchC with the sub-block index at run time (j is the same in the
/// whole block, so the branches are uniform).
template<int kQ>
__device__ inline void FetchCR(const std::uint8_t* blk, int j, int part,
                               RawC& r) {
  if constexpr (kQ == kQ4K) {
    if (j == 0) {
      r.a = *reinterpret_cast<const uint4*>(blk);
    }
    if ((j & 1) == 0) {
      r.b = *reinterpret_cast<const uint4*>(blk + 16 + (j / 2) * 32 +
                                            part * 16);
    }
  } else {
    const int n = j / 4;
    if ((j & 3) == 0) {
      __builtin_memcpy(&r.a, blk + n * 64 + part * 16, 16);
      __builtin_memcpy(&r.h, blk + 128 + n * 32 + part * 16, 16);
    }
    if ((j & 3) == 1) {
      __builtin_memcpy(&r.b, blk + n * 64 + 32 + part * 16, 16);
    }
    if (j == 0) {
      __builtin_memcpy(&r.s, blk + 192, 16);
      r.d = Load16(blk + 208);
    }
  }
}

/// The Raw that FetchRaw would have loaded for sub-block j, from RawC.
template<int kQ>
__device__ inline Raw RawFromC(const RawC& c, int j, int part) {
  if constexpr (kQ == kQ4K) {
    return Raw{c.a, c.b, 0u};
  } else {
    const int idx = (j / 4) * 8 + 2 * (j % 4) + part;
    const std::uint32_t w4 = idx < 8 ? (idx < 4 ? c.s.x : c.s.y)
                                     : (idx < 12 ? c.s.z : c.s.w);
    const std::uint32_t sc = (w4 >> (8 * (idx & 3))) & 0xFF;
    return Raw{(j & 1) == 0 ? c.a : c.b, c.h, sc | (c.d << 16)};
  }
}

template<int kQ>
constexpr std::size_t BlockBytes() {
  return kQ == kQ4K ? 144 : 210;
}

/// How the eight waves of a block split its kBM x BN output: WR row groups
/// times WT token groups. Every output element takes the same matrix-core
/// steps in the same K order in every layout, so the layout changes no
/// result bit; it sets how many fragment bytes each wave reads from LDS per
/// stage (16 x 256 waves read 17 KB, 64 x 64 waves 8 KB).
constexpr int LayoutRows(int bn) {
  return bn == 256 ? 2 : (bn == 128 || bn == 64) ? 4 : 8;
}

/// Tests compare the eight-row-group layout with separate LDS buffers (the
/// first version of this kernel) bit for bit against the default.
bool g_reference_layout = false;
/// Tests and benches: the dense token tile (64, 128 or 256); 0 = automatic.
int g_dense_tile = 0;
/// Tests and benches: 0 runs the default layout without the dead-token skip
/// (every fragment of the tile multiplied, as before the skip existed).
bool g_skip_dead = true;
/// Tests and benches: 0 runs the default layout with the K loop per stage
/// (the sub-block index at run time), 1 the superblock-unrolled loop.
bool g_superblock = true;
/// Tests and benches: how the superblock loop fetches weight bytes: 1 one
/// stage ahead, 2 two stages ahead, 3 one stage ahead with each byte of a
/// superblock loaded once (the default).
int g_fetch_mode = 3;


/// kSkip: token fragments past the tile's live rows take no matrix-core step
/// and no fragment read. The live rows' outputs keep the same steps in the
/// same K order, so no stored value changes; the dead rows are never stored.
template<int kQ, int BN, bool kDense, int WR, bool kUnion, bool kSkip,
         bool kSB = false, int kPD = 1>
__launch_bounds__(kThreads) __global__
    void KqRoutedF16Kernel(const std::uint8_t* __restrict__ w,
                           const __half* __restrict__ x,
                           const std::int32_t* __restrict__ tiles,
                           const std::int32_t* __restrict__ pad_bounds,
                           const std::int32_t* __restrict__ rows_in,
                           const std::int32_t* __restrict__ rows_out,
                           __half* __restrict__ out, std::size_t m,
                           std::size_t k, float* __restrict__ out_f32 = nullptr,
                           int n_dense = 0) {
  constexpr int kWT = 8 / WR;
  constexpr int kRowsW = kBM / WR;  // weight rows per wave
  constexpr int kTokW = BN / kWT;   // tokens per wave
  constexpr int kRF = kRowsW / 16;
  constexpr int kTF = kTokW / 16;
  static_assert(kRowsW % 16 == 0 && kTokW % 16 == 0, "wave tile");
  constexpr int kStride = kStep + kPad;
  constexpr int kOutStride = kBM + kPad;
  constexpr int kOutStrideF = kBM + 4;
  // Epilogue tokens per pass. With the stage buffers and the epilogue in
  // one LDS region (kUnion) a pass must fit in the stage bytes, which leaves
  // room for more resident blocks.
  constexpr int kOutTok =
      kDense ? (kUnion ? 32 : 64) : (kUnion && BN > 64 ? 64 : BN);
  constexpr int kStageBytes = (kBM + BN) * kStride * 2;
  constexpr int kEpiBytes =
      kDense ? kOutTok * kOutStrideF * 4 : kOutTok * kOutStride * 2;
  constexpr int kLdsBytes =
      kUnion ? (kStageBytes > kEpiBytes ? kStageBytes : kEpiBytes)
             : kStageBytes + kEpiBytes;
  __shared__ __attribute__((aligned(16))) unsigned char s_lds[kLdsBytes];
  auto* const s_w = reinterpret_cast<_Float16*>(s_lds);
  auto* const s_x = s_w + kBM * kStride;
  unsigned char* const s_epi = kUnion ? s_lds : s_lds + kStageBytes;
  auto* const s_o = reinterpret_cast<_Float16*>(s_epi);
  auto* const s_of = reinterpret_cast<float*>(s_epi);

  // Dense mode: one "expert", token tile blockIdx.y, identity rows.
  const std::int32_t tile = kDense ? 0 : tiles[blockIdx.y];
  const int expert = kDense ? 0 : tile & 0xFFFF;
  const int t_local =
      kDense ? static_cast<int>(blockIdx.y) * BN : (tile >> 16) * BN;
  const int bucket_begin = kDense ? 0 : pad_bounds[expert];
  const int bucket_rows =
      kDense ? n_dense : pad_bounds[expert + 1] - bucket_begin;
  // Rows of this tile that hold a token (block-uniform).
  const int live_rows = bucket_rows - t_local;
  const int row0 = static_cast<int>(blockIdx.x) * kBM;
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = (k / 256) * BlockBytes<kQ>();
  const std::uint8_t* w_expert =
      w + static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int wr = tid >> 1;
  const int part = tid & 1;
  const int w_row = row0 + wr;
  const int wave_row = (wave / kWT) * kRowsW;  // first weight row of the wave
  const int wave_tok = (wave % kWT) * kTokW;   // first token of the wave

  v8f acc[kRF][kTF];
#pragma unroll
  for (int i = 0; i < kRF; ++i) {
#pragma unroll
    for (int j = 0; j < kTF; ++j) {
      acc[i][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  const int num_steps = static_cast<int>(k / kStep);
  constexpr int kActPer = (BN * 4 + kThreads - 1) / kThreads;
  // Each stage's raw weight bytes and activation chunks are loaded while the
  // previous stage multiplies.
  const auto fetch_w = [&](int kb) {
    if (w_row < m_i) {
      const std::uint8_t* blk = w_expert +
                                static_cast<std::size_t>(w_row) * row_bytes +
                                static_cast<std::size_t>(kb / 8) *
                                    BlockBytes<kQ>();
      return FetchRaw<kQ>(blk, kb % 8, part);
    }
    return Raw{make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), 0u};
  };
  const std::uint16_t* act_src[kActPer];
#pragma unroll
  for (int i = 0; i < kActPer; ++i) {
    const int c = tid + i * kThreads;
    const int t = c >> 2;
    const int q = c & 3;
    const int c_row = t_local + t;
    const std::int32_t src =
        (c < BN * 4 && c_row < bucket_rows)
            ? (kDense ? c_row : rows_in[bucket_begin + c_row])
            : -1;
    act_src[i] = src >= 0 ? reinterpret_cast<const std::uint16_t*>(x) +
                                static_cast<std::size_t>(src) * k + q * 8
                          : nullptr;
  }
  const auto fetch_x = [&](int kb, uint4* a) {
#pragma unroll
    for (int i = 0; i < kActPer; ++i) {
      a[i] = act_src[i] != nullptr
                 ? *reinterpret_cast<const uint4*>(
                       act_src[i] + static_cast<std::size_t>(kb) * kStep)
                 : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  if constexpr (kSB) {
    // The K loop unrolled over each superblock's eight sub-blocks: the
    // sub-block index is a constant, the Q4_K header is loaded once per
    // superblock and d (and dmin) converted once. kPD stages of weight
    // bytes and activations are in flight (register set J % kPD). Same
    // decode, same steps.
    // kPD 3: one stage ahead, each byte of a superblock loaded once (RawC).
    static_assert(kPD >= 1 && kPD <= 3, "one or two stages ahead, or 3");
    constexpr int kSets = kPD == 2 ? 2 : 1;
    constexpr int kAhead = kPD == 2 ? 2 : 1;
    RawC rc{};
    const std::uint8_t* row_base =
        w_row < m_i ? w_expert + static_cast<std::size_t>(w_row) * row_bytes
                    : nullptr;
    Raw raw[kSets];
    uint4 act[kSets][kActPer];
#pragma unroll
    for (int s0 = 0; s0 < kSets; ++s0) {
      raw[s0] = Raw{make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u),
                    0u};
    }
    if (row_base != nullptr) {
      if constexpr (kPD == 3) {
        FetchC<kQ, 0>(row_base, part, rc);
      } else {
        FetchRawJ<kQ, 0, kPD>(row_base, part, raw[0]);
      }
      if constexpr (kPD == 2) {
        FetchRawJ<kQ, 1, kPD>(row_base, part, raw[1]);
      }
    }
    fetch_x(0, act[0]);
    if constexpr (kPD == 2) {
      fetch_x(1, act[1]);
    }
    float hd = 0.0F;
    float hm = 0.0F;
    const auto stage = [&]<int J>(int sb) {
      constexpr int kSet = J % kSets;
      const int kb = sb * 8 + J;
      {
        float v[16];
        if (row_base != nullptr) {
          if constexpr (kPD == 3) {
            DecodeC<kQ, J>(rc, part, hd, hm, v);
          } else {
            DecodeRawJ<kQ, J>(raw[kSet], hd, hm, v);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) v[i] = 0.0F;
        }
        v16h h;
#pragma unroll
        for (int i = 0; i < 16; ++i) h[i] = static_cast<_Float16>(v[i]);
        *reinterpret_cast<v16h*>(&s_w[wr * kStride + part * 16]) = h;
      }
#pragma unroll
      for (int i = 0; i < kActPer; ++i) {
        const int c = tid + i * kThreads;
        if (c < BN * 4) {
          *reinterpret_cast<uint4*>(&s_x[(c >> 2) * kStride + (c & 3) * 8]) =
              act[kSet][i];
        }
      }
      __syncthreads();
      if (kb + kAhead < num_steps) {
        constexpr int kNext = (J + kAhead) % 8;
        constexpr int kSbAdd = (J + kAhead) / 8;
        if (row_base != nullptr) {
          const std::uint8_t* nb =
              row_base +
              static_cast<std::size_t>(sb + kSbAdd) * BlockBytes<kQ>();
          if constexpr (kPD == 3) {
            FetchC<kQ, kNext>(nb, part, rc);
          } else {
            FetchRawJ<kQ, kNext, kPD>(nb, part, raw[kSet]);
          }
        }
        fetch_x(kb + kAhead, act[kSet]);
      }
#pragma unroll
      for (int hk = 0; hk < 2; ++hk) {
        if (kSkip && wave_tok >= live_rows) {
          break;
        }
        v16h a[kRF];
#pragma unroll
        for (int i = 0; i < kRF; ++i) {
          a[i] = *reinterpret_cast<const v16h*>(
              &s_w[(wave_row + i * 16 + sub) * kStride + hk * 16]);
        }
#pragma unroll
        for (int j = 0; j < kTF; ++j) {
          if (kSkip && wave_tok + j * 16 >= live_rows) {
            continue;
          }
          const v16h b = *reinterpret_cast<const v16h*>(
              &s_x[(wave_tok + j * 16 + sub) * kStride + hk * 16]);
#pragma unroll
          for (int i = 0; i < kRF; ++i) {
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b,
                                                                  acc[i][j]);
          }
        }
      }
      __syncthreads();
      // No scheduling across stages: keeps each stage's registers its own.
      __builtin_amdgcn_sched_barrier(0);
    };
    const int num_sb = num_steps / 8;
    for (int sb = 0; sb < num_sb; ++sb) {
      stage.template operator()<0>(sb);
      stage.template operator()<1>(sb);
      stage.template operator()<2>(sb);
      stage.template operator()<3>(sb);
      stage.template operator()<4>(sb);
      stage.template operator()<5>(sb);
      stage.template operator()<6>(sb);
      stage.template operator()<7>(sb);
    }
  } else {
  // kPD 3 here: each byte of a superblock loaded once (RawC), the sub-block
  // index at run time.
  RawC rcr{};
  const std::uint8_t* row_c =
      w_expert + static_cast<std::size_t>(w_row) * row_bytes;
  Raw raw{make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u), 0u};
  if constexpr (kPD == 3) {
    if (w_row < m_i) {
      FetchCR<kQ>(row_c, 0, part, rcr);
    }
  } else {
    raw = fetch_w(0);
  }
  uint4 act[kActPer];
  fetch_x(0, act);
  for (int kb = 0; kb < num_steps; ++kb) {
    {
      float v[16];
      if (w_row < m_i) {
        if constexpr (kPD == 3) {
          raw = RawFromC<kQ>(rcr, kb % 8, part);
        }
        DecodeRaw<kQ>(raw, kb % 8, v);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0F;
      }
      v16h h;
#pragma unroll
      for (int i = 0; i < 16; ++i) h[i] = static_cast<_Float16>(v[i]);
      *reinterpret_cast<v16h*>(&s_w[wr * kStride + part * 16]) = h;
    }
#pragma unroll
    for (int i = 0; i < kActPer; ++i) {
      const int c = tid + i * kThreads;
      if (c < BN * 4) {
        *reinterpret_cast<uint4*>(&s_x[(c >> 2) * kStride + (c & 3) * 8]) =
            act[i];
      }
    }
    __syncthreads();
    if (kb + 1 < num_steps) {
      if constexpr (kPD == 3) {
        if (w_row < m_i) {
          FetchCR<kQ>(row_c + static_cast<std::size_t>((kb + 1) / 8) *
                                  BlockBytes<kQ>(),
                      (kb + 1) % 8, part, rcr);
        }
      } else {
        raw = fetch_w(kb + 1);
      }
      fetch_x(kb + 1, act);
    }
    // K values 0..15 of the stage for every output of the wave, then
    // 16..31: each output's chain is the same two steps in the same order.
    // A wave whose tokens are all past the live rows only decodes.
#pragma unroll
    for (int hk = 0; hk < 2; ++hk) {
      if (kSkip && wave_tok >= live_rows) {
        break;
      }
      v16h a[kRF];
#pragma unroll
      for (int i = 0; i < kRF; ++i) {
        a[i] = *reinterpret_cast<const v16h*>(
            &s_w[(wave_row + i * 16 + sub) * kStride + hk * 16]);
      }
#pragma unroll
      for (int j = 0; j < kTF; ++j) {
        if (kSkip && wave_tok + j * 16 >= live_rows) {
          continue;
        }
        const v16h b = *reinterpret_cast<const v16h*>(
            &s_x[(wave_tok + j * 16 + sub) * kStride + hk * 16]);
#pragma unroll
        for (int i = 0; i < kRF; ++i) {
          acc[i][j] =
              __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b, acc[i][j]);
        }
      }
    }
    __syncthreads();
  }
  }

  // Lane (sub, half) holds rows 2l + half of each 16-row fragment i, token
  // j*16 + sub. Outputs go through LDS so each token's 128 outputs leave as
  // 16-byte chunks, kOutTok tokens per pass.
#pragma unroll
  for (int p0 = 0; p0 < BN; p0 += kOutTok) {
#pragma unroll
    for (int j = 0; j < kTF; ++j) {
      const int tok = wave_tok + j * 16;
      if (tok < p0 || tok >= p0 + kOutTok) continue;
#pragma unroll
      for (int i = 0; i < kRF; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int r = wave_row + i * 16 + 2 * l + half;
          if constexpr (kDense) {
            s_of[(tok - p0 + sub) * kOutStrideF + r] = acc[i][j][l];
          } else {
            s_o[(tok - p0 + sub) * kOutStride + r] =
                static_cast<_Float16>(acc[i][j][l]);
          }
        }
      }
    }
    __syncthreads();
    if constexpr (kDense) {
      for (int c = tid; c < kOutTok * (kBM / 4); c += kThreads) {
        const int t = c / (kBM / 4);
        const int q = c % (kBM / 4);
        const int tok = t_local + p0 + t;
        if (tok >= bucket_rows || row0 + q * 4 >= m_i) continue;
        *reinterpret_cast<float4*>(out_f32 + static_cast<std::size_t>(tok) * m +
                                   row0 + q * 4) =
            *reinterpret_cast<const float4*>(&s_of[t * kOutStrideF + q * 4]);
      }
    } else {
      for (int c = tid; c < kOutTok * (kBM / 8); c += kThreads) {
        const int t = c / (kBM / 8);
        const int q = c % (kBM / 8);
        const int c_row = t_local + p0 + t;
        if (c_row >= bucket_rows) continue;
        const std::int32_t dst = rows_out[bucket_begin + c_row];
        if (dst < 0 || row0 + q * 8 >= m_i) continue;
        *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(dst) * m +
                                  row0 + q * 8) =
            *reinterpret_cast<const uint4*>(&s_o[t * kOutStride + q * 8]);
      }
    }
    if (p0 + kOutTok < BN) {
      __syncthreads();
    }
  }
}

/// All bytes of one superblock a lane needs for its half of every
/// sub-block: Q4_K the header (s) and the four code chunks (q); Q6_K the
/// low bits (q: half superblock 0 even, 0 odd, 1 even, 1 odd sub-blocks),
/// the high bits of both half superblocks (h), the scales (s) and d.
struct RawSB {
  uint4 q[4];
  uint4 h[2];
  uint4 s;
  std::uint32_t d;
};

template<int kQ>
__device__ inline void FetchSB(const std::uint8_t* blk, int part,
                               RawSB& r) {
  if constexpr (kQ == kQ4K) {
    r.s = *reinterpret_cast<const uint4*>(blk);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r.q[i] = *reinterpret_cast<const uint4*>(blk + 16 + i * 32 + part * 16);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __builtin_memcpy(&r.q[i], blk + (i / 2) * 64 + (i % 2) * 32 + part * 16,
                       16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      __builtin_memcpy(&r.h[i], blk + 128 + i * 32 + part * 16, 16);
    }
    __builtin_memcpy(&r.s, blk + 192, 16);
    r.d = Load16(blk + 208);
  }
}

/// DecodeRawJ on the bytes FetchSB keeps: the same arithmetic.
template<int kQ, int J>
__device__ inline void DecodeSB(const RawSB& c, int part, float& hd,
                                float& hm, float* v) {
  if constexpr (kQ == kQ4K) {
    const Raw r{c.s, c.q[J / 2], 0u};
    DecodeRawJ<kQ, J>(r, hd, hm, v);
  } else {
    constexpr int n = J / 4;
    constexpr int quad = J % 4;
    constexpr int kIdx = n * 8 + 2 * quad;
    const std::uint32_t sw = kIdx / 4 == 0   ? c.s.x
                             : kIdx / 4 == 1 ? c.s.y
                             : kIdx / 4 == 2 ? c.s.z
                                             : c.s.w;
    const std::uint32_t sc = (sw >> (8 * ((kIdx % 4) + part))) & 0xFF;
    const Raw r{c.q[n * 2 + (quad & 1)], c.h[n],
                sc | (J == 0 ? (c.d << 16) : 0u)};
    DecodeRawJ<kQ, J>(r, hd, hm, v);
  }
}

/// Routed down projection with the weights in registers: each wave owns 16
/// weight rows, lane half h decodes K16 fragment h of every sub-block of
/// its row and the two halves swap fragments across the wave, so no weight
/// passes through LDS. The tile's activations are staged one superblock
/// (256 K values) at a time. Each output takes the same matrix-core steps
/// in the same K order as KqRoutedF16Kernel, and rows past the tile's live
/// tokens take none.
template<int kQ, int BN>
__launch_bounds__(kThreads) __global__
    void KqDownRegKernel(const std::uint8_t* __restrict__ w,
                         const __half* __restrict__ x,
                         const std::int32_t* __restrict__ tiles,
                         const std::int32_t* __restrict__ pad_bounds,
                         const std::int32_t* __restrict__ rows_in,
                         const std::int32_t* __restrict__ rows_out,
                         __half* __restrict__ out, std::size_t m,
                         std::size_t k) {
  constexpr int kTF = BN / 16;
  constexpr int kAS = 256 + kPad;  // halves per token row of a stage
  constexpr int kActPer = BN * 32 / kThreads;
  constexpr int kOutStride = kBM + kPad;
  static_assert(BN % 16 == 0 && kActPer >= 1, "tile");
  static_assert(BN * kOutStride <= BN * kAS, "epilogue fits the stage");
  __shared__ __attribute__((aligned(16))) _Float16 s_act[BN * kAS];

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_rows = bucket_rows - t_local;
  const int row0 = static_cast<int>(blockIdx.x) * kBM;
  const std::size_t row_bytes = (k / 256) * BlockBytes<kQ>();
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const std::uint8_t* row_base =
      w + static_cast<std::size_t>(expert) * m * row_bytes +
      static_cast<std::size_t>(row0 + wave * 16 + sub) * row_bytes;

  // Activation stage: BN tokens x 256 halves in 16-byte chunks, 32 per
  // token; chunk c is token c / 32, piece c % 32.
  const std::uint16_t* act_src[kActPer];
#pragma unroll
  for (int i = 0; i < kActPer; ++i) {
    const int c = tid + i * kThreads;
    const int t = c >> 5;
    const std::int32_t src =
        t < live_rows ? rows_in[bucket_begin + t_local + t] : -1;
    act_src[i] = src >= 0 ? reinterpret_cast<const std::uint16_t*>(x) +
                                static_cast<std::size_t>(src) * k +
                                (c & 31) * 8
                          : nullptr;
  }
  const auto fetch_x = [&](int sb, uint4* a) {
#pragma unroll
    for (int i = 0; i < kActPer; ++i) {
      a[i] = act_src[i] != nullptr
                 ? *reinterpret_cast<const uint4*>(
                       act_src[i] + static_cast<std::size_t>(sb) * 256)
                 : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  v8f acc[kTF];
#pragma unroll
  for (int j = 0; j < kTF; ++j) {
    acc[j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  }
  const int num_sb = static_cast<int>(k / 256);
  RawSB cur{};
  RawSB nxt{};
  FetchSB<kQ>(row_base, half, cur);
  uint4 act[kActPer];
  fetch_x(0, act);
  float hd = 0.0F;
  float hm = 0.0F;
  const auto step = [&]<int J>() {
    float v[16];
    DecodeSB<kQ, J>(cur, half, hd, hm, v);
    v16h own;
#pragma unroll
    for (int i = 0; i < 16; ++i) own[i] = static_cast<_Float16>(v[i]);
    // Fragment 0 of the sub-block is half 0's, fragment 1 half 1's; each
    // half takes the other's from across the wave.
    using v8u = __attribute__((__vector_size__(8 * sizeof(std::uint32_t))))
    std::uint32_t;
    const v8u ou = __builtin_bit_cast(v8u, own);
    v8u xu;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xu[i] = static_cast<std::uint32_t>(__builtin_amdgcn_permlanex16(
          static_cast<int>(ou[i]), static_cast<int>(ou[i]), 0x76543210,
          static_cast<int>(0xFEDCBA98U), false, false));
    }
    const v16h other = __builtin_bit_cast(v16h, xu);
#pragma unroll
    for (int hk = 0; hk < 2; ++hk) {
      const v16h a = (hk == half) ? own : other;
#pragma unroll
      for (int j = 0; j < kTF; ++j) {
        if (j * 16 >= live_rows) {
          continue;
        }
        const v16h b = *reinterpret_cast<const v16h*>(
            &s_act[(j * 16 + sub) * kAS + J * 32 + hk * 16]);
        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[j]);
      }
    }
  };
  for (int sb = 0; sb < num_sb; ++sb) {
#pragma unroll
    for (int i = 0; i < kActPer; ++i) {
      const int c = tid + i * kThreads;
      *reinterpret_cast<uint4*>(&s_act[(c >> 5) * kAS + (c & 31) * 8]) =
          act[i];
    }
    __syncthreads();
    if (sb + 1 < num_sb) {
      FetchSB<kQ>(row_base + static_cast<std::size_t>(sb + 1) *
                                 BlockBytes<kQ>(),
                  half, nxt);
      fetch_x(sb + 1, act);
    }
    step.template operator()<0>();
    step.template operator()<1>();
    step.template operator()<2>();
    step.template operator()<3>();
    step.template operator()<4>();
    step.template operator()<5>();
    step.template operator()<6>();
    step.template operator()<7>();
    __syncthreads();
    if (sb + 1 < num_sb) {
      cur = nxt;
    }
  }

  // Lane (sub, half) holds rows 2l + half of the wave's 16 rows for token
  // j * 16 + sub; the block's outputs go through LDS so each token's 128
  // values leave as 16-byte chunks.
  auto* const s_o = s_act;
#pragma unroll
  for (int j = 0; j < kTF; ++j) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      s_o[(j * 16 + sub) * kOutStride + wave * 16 + 2 * l + half] =
          static_cast<_Float16>(acc[j][l]);
    }
  }
  __syncthreads();
  for (int c = tid; c < BN * (kBM / 8); c += kThreads) {
    const int t = c / (kBM / 8);
    const int q = c % (kBM / 8);
    if (t >= live_rows) continue;
    const std::int32_t dst = rows_out[bucket_begin + t_local + t];
    if (dst < 0) continue;
    *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(dst) * m + row0 +
                              q * 8) =
        *reinterpret_cast<const uint4*>(&s_o[t * kOutStride + q * 8]);
  }
}

template<int kQ, int BN>
void LaunchTile(dim3 grid, const std::uint8_t* wb, const __half* x,
                const std::int32_t* tiles, const std::int32_t* pad_bounds,
                const std::int32_t* rows_in, const std::int32_t* rows_out,
                __half* out, std::size_t m, std::size_t k, hipStream_t stream) {
  if (g_reference_layout) {
    hipLaunchKernelGGL((KqRoutedF16Kernel<kQ, BN, false, 8, false, false>),
                       grid, dim3(kThreads), 0, stream, wb, x, tiles,
                       pad_bounds, rows_in, rows_out, out, m, k);
  } else if (!g_skip_dead) {
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, false, LayoutRows(BN), true, false>), grid,
        dim3(kThreads), 0, stream, wb, x, tiles, pad_bounds, rows_in,
        rows_out, out, m, k);
  } else if (g_superblock && g_fetch_mode == 3) {
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, false, LayoutRows(BN), true, true, true,
                           3>),
        grid, dim3(kThreads), 0, stream, wb, x, tiles, pad_bounds, rows_in,
        rows_out, out, m, k);
  } else if (g_superblock && g_fetch_mode == 2) {
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, false, LayoutRows(BN), true, true, true,
                           2>),
        grid, dim3(kThreads), 0, stream, wb, x, tiles, pad_bounds, rows_in,
        rows_out, out, m, k);
  } else if (g_superblock) {
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, false, LayoutRows(BN), true, true, true>),
        grid, dim3(kThreads), 0, stream, wb, x, tiles, pad_bounds, rows_in,
        rows_out, out, m, k);
  } else {
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, false, LayoutRows(BN), true, true>), grid,
        dim3(kThreads), 0, stream, wb, x, tiles, pad_bounds, rows_in,
        rows_out, out, m, k);
  }
}

template<int kQ>
bool Launch(const void* w, const __half* x, const std::int32_t* tiles,
            std::uint32_t n_tiles, std::uint32_t tile_rows,
            const std::int32_t* pad_bounds, const std::int32_t* rows_in,
            const std::int32_t* rows_out, __half* out, std::size_t m,
            std::size_t k, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  const auto* wb = static_cast<const std::uint8_t*>(w);
  switch (tile_rows) {
    case 16:
      LaunchTile<kQ, 16>(grid, wb, x, tiles, pad_bounds, rows_in, rows_out,
                         out, m, k, stream);
      return hipGetLastError() == hipSuccess;
    case 48:
      LaunchTile<kQ, 48>(grid, wb, x, tiles, pad_bounds, rows_in, rows_out,
                         out, m, k, stream);
      return hipGetLastError() == hipSuccess;
    case 64:
      LaunchTile<kQ, 64>(grid, wb, x, tiles, pad_bounds, rows_in, rows_out,
                         out, m, k, stream);
      return hipGetLastError() == hipSuccess;
    case 128:
      LaunchTile<kQ, 128>(grid, wb, x, tiles, pad_bounds, rows_in, rows_out,
                          out, m, k, stream);
      return hipGetLastError() == hipSuccess;
    default:
      return false;
  }
}

template<int kQ, int BN>
void LaunchDenseTile(const std::uint8_t* wb, const __half* x, float* out,
                     std::size_t n, std::size_t m, std::size_t k,
                     hipStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(m / kBM),
                  static_cast<unsigned int>((n + BN - 1) / BN));
  // The superblock loop with each byte loaded once fits the registers of
  // the 128-token tile and of Q4_K's 64-token tile.
  constexpr bool kSbBytes = BN == 128 || (BN == 64 && kQ == kQ4K);
  if constexpr (kSbBytes) {
    if (!g_reference_layout && g_superblock && g_fetch_mode == 3) {
      hipLaunchKernelGGL(
          (KqRoutedF16Kernel<kQ, BN, true, LayoutRows(BN), true, false, true,
                             3>),
          grid, dim3(kThreads), 0, stream, wb, x, nullptr, nullptr, nullptr,
          nullptr, nullptr, m, k, out, static_cast<int>(n));
      return;
    }
  }
  // Q4_K's 256-token tile runs out of registers with the loop unrolled: it
  // takes the per-stage loop that still loads each byte once. (Q6_K's
  // per-stage loop would need scratch for it; its 256-token tile keeps the
  // loads per stage.)
  if constexpr (!kSbBytes && kQ == kQ4K) {
    if (!g_reference_layout && g_superblock && g_fetch_mode == 3) {
      hipLaunchKernelGGL(
          (KqRoutedF16Kernel<kQ, BN, true, LayoutRows(BN), true, false,
                             false, 3>),
          grid, dim3(kThreads), 0, stream, wb, x, nullptr, nullptr, nullptr,
          nullptr, nullptr, m, k, out, static_cast<int>(n));
      return;
    }
  }
  if (g_reference_layout) {
    hipLaunchKernelGGL((KqRoutedF16Kernel<kQ, BN, true, 8, false, false>),
                       grid, dim3(kThreads), 0, stream, wb, x, nullptr,
                       nullptr, nullptr, nullptr, nullptr, m, k, out,
                       static_cast<int>(n));
  } else if (g_superblock && g_fetch_mode == 2 && BN <= 128) {
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, true, LayoutRows(BN), true, false,
                           BN <= 128, 2>),
        grid, dim3(kThreads), 0, stream, wb, x, nullptr, nullptr, nullptr,
        nullptr, nullptr, m, k, out, static_cast<int>(n));
  } else if (g_superblock && BN <= 128) {
    // The 256-token tile keeps the per-stage loop: unrolled over a
    // superblock it runs out of registers.
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, true, LayoutRows(BN), true, false,
                           BN <= 128>),
        grid, dim3(kThreads), 0, stream, wb, x, nullptr, nullptr, nullptr,
        nullptr, nullptr, m, k, out, static_cast<int>(n));
  } else {
    // Dense tiles are full but for the last one: no dead-row skip (its
    // branches slow the full tiles down).
    hipLaunchKernelGGL(
        (KqRoutedF16Kernel<kQ, BN, true, LayoutRows(BN), true, false>), grid,
        dim3(kThreads), 0, stream, wb, x, nullptr, nullptr, nullptr, nullptr,
        nullptr, m, k, out, static_cast<int>(n));
  }
}

/// Token tile of a dense launch. Every tile gives the same bits (each
/// output's K order is fixed); smaller tiles decode each weight more often
/// but fill the GPU when a projection has few row blocks or few tokens.
/// The tile comes from the sweep of the model's dense launch shapes (two
/// timed rounds per tile and token count, 64- and 128-token tiles on the
/// superblock loop): the fastest tile per row
/// blocks, K columns, quantization and token band, the larger tile when
/// two are within 2 % of each other. Bands of one shape go from the
/// smallest token count up; 0 as quantization means both. A launch shape
/// the sweep did not measure keeps the fill rule below.
int DenseTile(std::size_t n, std::size_t m, std::size_t k, int qtype) {
  if (g_dense_tile != 0) {
    return g_dense_tile;
  }
  struct Band {
    std::size_t row_blocks, k, n_hi;
    int qtype, tile;
  };
  constexpr Band kBands[] = {
      // 12288 x 2048 gate/up: Q4_K 256; Q6_K 128 past 256 tokens.
      {96, 2048, 256, 0, 256},
      {96, 2048, SIZE_MAX, kQ4K, 256},
      {96, 2048, SIZE_MAX, kQ6K, 128},
      // 8192 x 2048 q: Q4_K 128 up to 256 tokens, then 256; Q6_K 128.
      {64, 2048, 256, kQ4K, 128},
      {64, 2048, SIZE_MAX, kQ4K, 256},
      {64, 2048, SIZE_MAX, kQ6K, 128},
      // 2048 x 4096 out: Q4_K 256 up to 2048 tokens, then 128; Q6_K 128
      // but 256 at 512 tokens.
      {16, 4096, 2048, kQ4K, 256},
      {16, 4096, SIZE_MAX, kQ4K, 128},
      {16, 4096, 256, kQ6K, 128},
      {16, 4096, 512, kQ6K, 256},
      {16, 4096, SIZE_MAX, kQ6K, 128},
      // 512 x 2048 kv and shared gate/up: 64, the wide tile at 2048, then
      // 64 (Q4_K) or 128 (Q6_K).
      {4, 2048, 960, 0, 64},
      {4, 2048, 2048, 0, 256},
      {4, 2048, SIZE_MAX, kQ4K, 64},
      {4, 2048, SIZE_MAX, kQ6K, 128},
      // 2048 x 512 shared down: 256 / 64 / 256 (Q4_K), 64 / 256 / 64 / 128
      // (Q6_K) over the token bands.
      {16, 512, 512, kQ4K, 256},
      {16, 512, 960, kQ4K, 64},
      {16, 512, SIZE_MAX, kQ4K, 256},
      {16, 512, 256, kQ6K, 64},
      {16, 512, 512, kQ6K, 256},
      {16, 512, 960, kQ6K, 64},
      {16, 512, SIZE_MAX, kQ6K, 128},
  };
  const std::size_t row_blocks = m / kBM;
  for (const Band& b : kBands) {
    if (b.row_blocks == row_blocks && b.k == k &&
        (b.qtype == 0 || b.qtype == qtype) && n <= b.n_hi) {
      return b.tile;
    }
  }
  constexpr std::size_t kFill = 160;  // blocks for four per compute unit
  if (row_blocks * ((n + 255) / 256) >= kFill) {
    return 256;
  }
  if (row_blocks * ((n + 127) / 128) >= kFill) {
    return 128;
  }
  return 64;
}

template<int kQ>
void LaunchDense(const std::uint8_t* wb, const __half* x, float* out,
                 std::size_t n, std::size_t m, std::size_t k,
                 hipStream_t stream) {
  switch (DenseTile(n, m, k, kQ)) {
    case 64:
      LaunchDenseTile<kQ, 64>(wb, x, out, n, m, k, stream);
      break;
    case 128:
      LaunchDenseTile<kQ, 128>(wb, x, out, n, m, k, stream);
      break;
    default:
      LaunchDenseTile<kQ, 256>(wb, x, out, n, m, k, stream);
      break;
  }
}

}  // namespace

extern "C" int superroc_kq_routed_supported(int qtype, std::uint32_t tile_rows,
                                            std::size_t m, std::size_t k) {
  const bool type_ok = qtype == kQ4K || qtype == kQ6K;
  const bool tile_ok = tile_rows == 16 || tile_rows == 48 || tile_rows == 64 ||
                       tile_rows == 128;
  return type_ok && tile_ok && m != 0 && m % kBM == 0 && k != 0 &&
                 k % 256 == 0
             ? 1
             : 0;
}

extern "C" int superroc_kq_routed_f16(int qtype, const void* w,
                                      const __half* x,
                                      const std::int32_t* tiles,
                                      std::uint32_t n_tiles,
                                      std::uint32_t tile_rows,
                                      const std::int32_t* pad_bounds,
                                      const std::int32_t* rows_in,
                                      const std::int32_t* rows_out,
                                      __half* out, std::size_t m,
                                      std::size_t k, hipStream_t stream) {
  if (superroc_kq_routed_supported(qtype, tile_rows, m, k) == 0) {
    return 1;
  }
  if (n_tiles == 0) {
    return 0;
  }
  const bool ok =
      qtype == kQ4K
          ? Launch<kQ4K>(w, x, tiles, n_tiles, tile_rows, pad_bounds, rows_in,
                         rows_out, out, m, k, stream)
          : Launch<kQ6K>(w, x, tiles, n_tiles, tile_rows, pad_bounds, rows_in,
                         rows_out, out, m, k, stream);
  return ok ? 0 : 1;
}

extern "C" int superroc_kq_routed_reg_f16(int qtype, const void* w,
                                          const __half* x,
                                          const std::int32_t* tiles,
                                          std::uint32_t n_tiles,
                                          std::uint32_t tile_rows,
                                          const std::int32_t* pad_bounds,
                                          const std::int32_t* rows_in,
                                          const std::int32_t* rows_out,
                                          __half* out, std::size_t m,
                                          std::size_t k, hipStream_t stream) {
  if (n_tiles == 0) {
    return 0;
  }
  // Whole 128-row blocks and superblocks: the kernel has no row or K tail.
  if ((qtype != kQ4K && qtype != kQ6K) ||
      (tile_rows != 32 && tile_rows != 64) || m == 0 || m % kBM != 0 ||
      k == 0 || k % 256 != 0) {
    return 1;
  }
  const dim3 grid(static_cast<unsigned int>(m / kBM), n_tiles);
  const auto* wb = static_cast<const std::uint8_t*>(w);
#define KQ_REG_LAUNCH(Q, B)                                                  \
  hipLaunchKernelGGL((KqDownRegKernel<Q, B>), grid, dim3(kThreads), 0,       \
                     stream, wb, x, tiles, pad_bounds, rows_in, rows_out, out, \
                     m, k)
  if (qtype == kQ4K) {
    if (tile_rows == 32) {
      KQ_REG_LAUNCH(kQ4K, 32);
    } else {
      KQ_REG_LAUNCH(kQ4K, 64);
    }
  } else {
    if (tile_rows == 32) {
      KQ_REG_LAUNCH(kQ6K, 32);
    } else {
      KQ_REG_LAUNCH(kQ6K, 64);
    }
  }
#undef KQ_REG_LAUNCH
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" int superroc_kq_dense_f16(int qtype, const void* w,
                                     const __half* x, float* out,
                                     std::size_t n, std::size_t m,
                                     std::size_t k, hipStream_t stream) {
  if (superroc_kq_routed_supported(qtype, 64, m, k) == 0 || n == 0) {
    return 1;
  }
  const auto* wb = static_cast<const std::uint8_t*>(w);
  if (qtype == kQ4K) {
    LaunchDense<kQ4K>(wb, x, out, n, m, k, stream);
  } else {
    LaunchDense<kQ6K>(wb, x, out, n, m, k, stream);
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" void superroc_kq_decode_row_host(int qtype, const void* row,
                                            std::size_t k, float* out) {
  const auto* p = static_cast<const std::uint8_t*>(row);
  for (std::size_t b = 0; b < k / 256; ++b) {
    for (int j = 0; j < 8; ++j) {
      for (int part = 0; part < 2; ++part) {
        float* v = out + b * 256 + j * 32 + part * 16;
        if (qtype == kQ4K) {
          DecodeSixteen<kQ4K>(p + b * 144, j, part, v);
        } else {
          DecodeSixteen<kQ6K>(p + b * 210, j, part, v);
        }
        for (int i = 0; i < 16; ++i) {
          v[i] = static_cast<float>(static_cast<_Float16>(v[i]));
        }
      }
    }
  }
}

extern "C" void superroc_kq_reference_layout(int on) {
  g_reference_layout = on != 0;
}

extern "C" void superroc_kq_skip_dead(int on) { g_skip_dead = on != 0; }

extern "C" void superroc_kq_superblock(int on) { g_superblock = on != 0; }

extern "C" void superroc_kq_fetch_mode(int mode) {
  g_fetch_mode = mode >= 1 && mode <= 3 ? mode : 3;
}

extern "C" void superroc_kq_dense_tile(int tile) {
  g_dense_tile = tile == 64 || tile == 128 || tile == 256 ? tile : 0;
}

extern "C" int superroc_kq_dense_tile_pick(int qtype, std::size_t n,
                                           std::size_t m, std::size_t k) {
  return DenseTile(n, m, k, qtype);
}
