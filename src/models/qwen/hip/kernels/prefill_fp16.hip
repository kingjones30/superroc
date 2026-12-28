#if defined(ENGINE_ENABLE_HIP)
#include "src/core/amd/wmma.hpp"
#include "src/models/qwen/hip/kernels/fp4_decode.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"

#include "src/models/qwen/hip/kernels/prefill_quant_gemm.hpp"
#include "src/models/qwen/hip/kernels/q8_lane_gemm.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/core/hip_launch_check.hpp"

// These kernels exchange data between waves through LDS only. Global inputs are read-only and
// output stores follow the final exchange, so a barrier needs no global read cache invalidate,
// which would also drop the L0 lines of every other group on the compute unit.
__device__ __forceinline__ __attribute__((convergent)) void LfnLdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}
#define __syncthreads LfnLdsBarrier

namespace superroc::hip {
namespace {
__device__ __forceinline__ __half
RoundActivation(float value) {  // Keep the FP32 rounding boundary before the
                                // FP16 conversion. Without this
  // register dependency, combining the producer with conversion changes rare
  // halfway values relative to the standalone FP32 producer. No instruction
  // or scratch memory is emitted by this compiler barrier.
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}
using v16bf = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f WmmaHalf(v16bf a, v16bf b, v8f c) {
  return SR_WMMA_F16(a, b, c);
}

// Permute 16-byte halves and the LDS row to avoid repeated bank conflicts.
__device__ __forceinline__ v16bf LoadSwizzled(const short* p) {
  union {
    v16bf f;
    uint4 q[2];
  } bits;
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  bits.q[0] = reinterpret_cast<const uint4*>(p)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1];
  return bits.f;
}
// WMMA reads A only in lanes whose half equals the row's parity (mask 0xAAAA5555), so the other
// lanes need not load it. Exec is restored before anything else runs.
__device__ __forceinline__ v16bf LoadSwizzledA(const short* p) {
#if defined(__gfx1151__)
  union {
    v16bf f;
    uint4 q[2];
  } bits;
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  const std::uint32_t a0 = static_cast<std::uint32_t>(
      reinterpret_cast<std::uintptr_t>(reinterpret_cast<const uint4*>(p) + shift));
  const std::uint32_t a1 = static_cast<std::uint32_t>(
      reinterpret_cast<std::uintptr_t>(reinterpret_cast<const uint4*>(p) + (shift ^ 1)));
  asm volatile(
      "s_mov_b32 exec_lo, 0xAAAA5555\n"
      "ds_load_b128 %0, %2\n"
      "ds_load_b128 %1, %3\n"
      "s_mov_b32 exec_lo, -1\n"
      "s_waitcnt lgkmcnt(0)\n"
      : "=&v"(bits.q[0]), "=&v"(bits.q[1])
      : "v"(a0), "v"(a1));
  return bits.f;
#else
  return LoadSwizzled(p);
#endif
}
__device__ __forceinline__ void StoreSwizzled(short* p, uint4 lo, uint4 hi,
                                              unsigned row) {
  const unsigned shift = (row ^ (row >> 2)) & 1;
  reinterpret_cast<uint4*>(p)[shift] = lo;
  reinterpret_cast<uint4*>(p)[shift ^ 1] = hi;
}

struct HalfWeights {
  uint4 low, high;
};

struct RawIqWeights {
  unsigned data[4], shift;
  float scale;
};

template<superroc::core::GgmlType Type>
__device__ __forceinline__ RawIqWeights LoadIqRaw(
    const void* row, unsigned sub, const uint2* header = nullptr) {
  static_assert(Type == superroc::core::GgmlType::kIQ4_XS ||
                Type == superroc::core::GgmlType::kIQ4_NL);
  RawIqWeights weights;
  weights.shift = (sub & 1) * 4;
  if constexpr (Type == superroc::core::GgmlType::kIQ4_XS) {
    const auto& block = static_cast<const IQ4XSBlock*>(row)[sub / 16];
    const unsigned sb = (sub / 2) & 7;
    LoadQuantWords16(block.qs + sb * 16, weights.data);
    const unsigned low =
        header ? header->y >> (8 * (sb / 2)) : block.scales_l[sb / 2];
    const unsigned high = header ? header->x >> 16 : block.scales_h;
    const __half d = header ? __ushort_as_half(header->x & 65535) : block.d;
    const int code = static_cast<int>(
                         ((low >> (4 * (sb & 1))) & 15) |
                         (((high >> (2 * sb)) & 3) << 4)) -
                     32;
    weights.scale = __half2float(d) * static_cast<float>(code);
  } else {
    const auto& block = static_cast<const IQ4NLBlock*>(row)[sub / 2];
    LoadQuantWords16(block.qs, weights.data);
    weights.scale = __half2float(block.d);
  }
  return weights;
}

// All 16 IQ4 codebook entries are integers represented exactly in FP16.
// Look up their half bits directly, avoiding signed-byte extraction and
// conversion for each weight. Scaling still uses the original FP32 product.
__device__ __forceinline__ HalfWeights DecodeIqRaw(const RawIqWeights& weights) {
  union {
    v16bf f;
    uint4 u[2];
  } result;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned n = (weights.data[i] >> weights.shift) & 0x0f0f0f0fU;
    const unsigned index = n & 0x07070707U;
    const unsigned select = ((n & 0x08080808U) >> 3) * 255;
    // Low and high bytes of FP16 {-127, -104, -83, -65, -49, -35,
    // -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}, four entries per word.
    const unsigned lo0 =
        __builtin_amdgcn_perm(0x00806020U, 0x103080f0U, index);
    const unsigned lo1 =
        __builtin_amdgcn_perm(0x109050a0U, 0xc0408000U, index);
    const unsigned hi0 =
        __builtin_amdgcn_perm(0xc9cdd0d2U, 0xd4d5d6d7U, index);
    const unsigned hi1 =
        __builtin_amdgcn_perm(0x57555452U, 0x504e4a3cU, index);
    const unsigned lo = (lo0 & ~select) | (lo1 & select);
    const unsigned hi = (hi0 & ~select) | (hi1 & select);
    const unsigned c0 = __builtin_amdgcn_perm(hi, lo, 0x05010400U);
    const unsigned c1 = __builtin_amdgcn_perm(hi, lo, 0x07030602U);
    result.f[4 * i] = static_cast<_Float16>(__fmul_rn(
        weights.scale, __half2float(__ushort_as_half(c0 & 65535))));
    result.f[4 * i + 1] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c0 >> 16))));
    result.f[4 * i + 2] = static_cast<_Float16>(__fmul_rn(
        weights.scale, __half2float(__ushort_as_half(c1 & 65535))));
    result.f[4 * i + 3] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c1 >> 16))));
  }
  return {result.u[0], result.u[1]};
}

template<superroc::core::GgmlType Type>
__device__ __forceinline__ HalfWeights LoadIqHalf(const void* row,
                                                  unsigned sub) {
  return DecodeIqRaw(LoadIqRaw<Type>(row, sub));
}

// Vectorized FP4 sub16 fetch for the F16 kernel. Four dword
// loads (LoadQuantWords16 goes through memcpy: safe on the 17-byte FAST
// stride) + perm-LUT codes + the shared Ue4m3 scale. Bit-identical to the
// generic DecodeQuantSub16 path: same codes, same scale, same
// fmul(scale, code) - 0.0 order (FP4 offset is 0).
// FAST goes back to byte loads (bench4: round-2 dword loads
// on the odd 17-byte stride scale 1.43-1.45x T3072->T4096 on d6144/d1024
// vs 1.33x for the round-1 scalar pattern and every other row).
// Type 100 joins byte loads (bench5: 100/dwords misses the
// m=1024 cell at T3072/T4096, 1.111-1.128, while 101/bytes passes the same
// cells at 1.037-1.101 — on few-CTA grids the 16 parallel byte loads hide
// latency better than 4 dword transactions). One load pattern for both
// types now; the LUT below keeps the branchless decode in both rounds.
template<superroc::core::GgmlType Type>
__device__ __forceinline__ HalfWeights LoadFp4Half(const void* row,
                                                   unsigned sub) {
  static_assert(Type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
                Type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST);
  constexpr bool fast = Type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
  constexpr std::size_t block_bytes = fast ? 17 : 18;
  const auto* base = static_cast<const std::uint8_t*>(row);
  const std::uint8_t* blk = base + (sub / 2) * block_bytes;
  const unsigned shift = (sub & 1) << 2;
  std::uint32_t packed[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    packed[i] = static_cast<std::uint32_t>(blk[4 * i]) |
                (static_cast<std::uint32_t>(blk[4 * i + 1]) << 8) |
                (static_cast<std::uint32_t>(blk[4 * i + 2]) << 16) |
                (static_cast<std::uint32_t>(blk[4 * i + 3]) << 24);
  }
  const std::size_t eoff = fast ? 16 : 16 + (sub & 1);
  const float scale = RocmFp4Ue4m3Select(blk[eoff]);
  union {
    v16bf f;
    uint4 u[2];
  } out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t codes =
        RocmFp4Lookup4((packed[i] >> shift) & 0x0F0F0F0FU);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int code =
          static_cast<std::int8_t>((codes >> (8 * b)) & 0xFFU);
      out.f[4 * i + b] = static_cast<_Float16>(
          __fsub_rn(__fmul_rn(scale, static_cast<float>(code)), 0.0F));
    }
  }
  return {out.u[0], out.u[1]};
}

// FP4 weights held raw from the fetch to the LDS commit: the wave runs its matrix work while the
// loads are outstanding. One 16-byte load and one scale byte; the decode uses packed halves and is
// bit-identical to LoadFp4Half (every product is exact in F16, and -0.0 is the bias of a - 0.0).
struct RawFp4Weights {
  std::uint32_t packed[4];
  std::uint32_t scale;
};

template<superroc::core::GgmlType Type>
__device__ __forceinline__ RawFp4Weights LoadFp4Raw(const void* row,
                                                    unsigned sub) {
  constexpr bool fast = Type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
  constexpr std::size_t block_bytes = fast ? 17 : 18;
  const auto* blk =
      static_cast<const std::uint8_t*>(row) + (sub / 2) * block_bytes;
  RawFp4Weights raw;
  __builtin_memcpy(raw.packed, blk, 16);
  raw.scale = blk[fast ? 16 : 16 + (sub & 1)];
  return raw;
}

__device__ __forceinline__ HalfWeights DecodeFp4Raw(const RawFp4Weights& raw,
                                                    unsigned shift) {
  constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes
  const __half scale = __float2half_rn(
      RocmFp4Ue4m3Select(static_cast<std::uint8_t>(raw.scale)));
  const __half2 scale2 = __halves2half2(scale, scale);
  const __half2 magic2 = __halves2half2(__float2half_rn(-1152.0F),
                                        __float2half_rn(-1152.0F));
  const __half2 bias2 =
      __halves2half2(__float2half_rn(-0.0F), __float2half_rn(-0.0F));
  union {
    __half2 h[8];
    uint4 u[2];
  } out;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // Signed codes carried as q + 128 over 1024: the halves are 1152 + code.
    const std::uint32_t codes =
        RocmFp4Lookup4((raw.packed[i] >> shift) & 0x0F0F0F0FU) ^ 0x80808080U;
    const std::uint32_t p0 =
        __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
    const std::uint32_t p1 =
        __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
    out.h[2 * i] = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic2),
                           scale2, bias2);
    out.h[2 * i + 1] = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic2),
                               scale2, bias2);
  }
  return {out.u[0], out.u[1]};
}

template<superroc::core::GgmlType Type>
struct RawWeights {
  static_assert(Type == superroc::core::GgmlType::kQ4_K ||
                Type == superroc::core::GgmlType::kQ5_K ||
                Type == superroc::core::GgmlType::kQ6_K ||
                Type == superroc::core::GgmlType::kQ8_0);
  std::uint32_t low[4], high[Type == superroc::core::GgmlType::kQ5_K ||
                                     Type == superroc::core::GgmlType::kQ6_K
                                 ? 4
                                 : 1];
  __half d, dmin;
  unsigned sc0, sc1, sc2, sub;
  int signed_scale;
};
template<superroc::core::GgmlType Type>
__device__ __forceinline__ RawWeights<Type> LoadRaw(const void* row,
                                                    unsigned sub,
                                                    const uint4* header = nullptr) {
  using namespace superroc::hip;
  using superroc::core::GgmlType;
  RawWeights<Type> r{};
  r.sub = sub;
  const unsigned sb = (sub / 2) % 8, lane = (sub % 2) * 16;
  if constexpr (Type == GgmlType::kQ8_0) {
    const auto& b = static_cast<const Q8_0Block*>(row)[sub / 2];
    r.d = b.d;
    __builtin_memcpy(r.low, b.qs + lane, 16);
  } else if constexpr (Type == GgmlType::kQ4_K || Type == GgmlType::kQ5_K) {
    using Block =
        std::conditional_t<Type == GgmlType::kQ5_K, Q5KBlock, Q4KBlock>;
    const auto& b = static_cast<const Block*>(row)[sub / 16];
    if (header) {
      r.d = __ushort_as_half(header->x & 65535);
      r.dmin = __ushort_as_half(header->x >> 16);
      const unsigned shift = (sb & 3) * 8;
      r.sc0 = (header->y >> shift) & 255;
      r.sc1 = (header->z >> shift) & 255;
      r.sc2 = (header->w >> shift) & 255;
    } else {
      r.d = b.d;
      r.dmin = b.dmin;
      r.sc0 = b.scales[sb & 3];
      r.sc1 = b.scales[(sb & 3) + 4];
      r.sc2 = b.scales[(sb & 3) + 8];
    }
    LoadQuantWords16(b.qs + (sb / 2) * 32 + lane, r.low);
    if constexpr (Type == GgmlType::kQ5_K)
      LoadQuantWords16(b.qh + lane, r.high);
  } else if constexpr (Type == GgmlType::kQ6_K) {
    const auto& b = static_cast<const Q6KBlock*>(row)[sub / 16];
    unsigned half = sb / 4, segment = sb % 4;
    r.d = b.d;
    r.signed_scale = b.scales[half * 8 + segment * 2 + (sub % 2)];
    LoadQuantWords16(b.ql + half * 64 + (segment % 2) * 32 + lane, r.low);
    LoadQuantWords16(b.qh + half * 32 + lane, r.high);
  }
  return r;
}
template<superroc::core::GgmlType Type>
__device__ __forceinline__ superroc::hip::QuantSub16 DecodeRaw(
    const RawWeights<Type>& r) {
  using namespace superroc::hip;
  using superroc::core::GgmlType;
  QuantSub16 q;
  q.offset = 0;
  unsigned sb = (r.sub / 2) % 8;
  if constexpr (Type == GgmlType::kQ8_0) {
    __builtin_memcpy(q.w, r.low, 16);
    q.scale = __half2float(r.d);
  } else if constexpr (Type == GgmlType::kQ4_K || Type == GgmlType::kQ5_K) {
    unsigned mask = 0u - (sb >> 2), lo = r.sc0 & 63,
             up = (r.sc2 & 15) | ((r.sc0 >> 6) << 4), lm = r.sc1 & 63,
             um = (r.sc2 >> 4) | ((r.sc1 >> 6) << 4);
    q.scale = __half2float(r.d) * static_cast<float>(lo ^ ((lo ^ up) & mask));
    q.offset =
        __half2float(r.dmin) * static_cast<float>(lm ^ ((lm ^ um) & mask));
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      q.w[i] = (r.low[i] >> (4 * (sb & 1))) & 0x0f0f0f0f;
      if constexpr (Type == GgmlType::kQ5_K)
        q.w[i] |= ((r.high[i] >> sb) & 0x01010101) << 4;
    }
  } else if constexpr (Type == GgmlType::kQ6_K) {
    q.scale = __half2float(r.d) * static_cast<float>(r.signed_scale);
    unsigned seg = sb % 4;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      q.w[i] = SubBytes(((r.low[i] >> (seg >= 2 ? 4 : 0)) & 0x0f0f0f0f) |
                            (((r.high[i] >> (2 * seg)) & 0x03030303) << 4),
                        0x20202020);
  }
  return q;
}

enum class HalfEpilogue { kStore, kSwiGLU, kGateUp, kResidual, kSquaredRelu };

// Fully scaled FP16 weights and activations; FP32 accumulation in K16 order.
// HalfStore rounds only the final kStore store to FP16; accumulation is FP32.
template<int BM, int BN, int WM, int WN, superroc::core::GgmlType Type,
         HalfEpilogue Epilogue, bool Complete = false,
         superroc::core::GgmlType UpType, bool Panel, bool Pad,
         int LocalShift = -1, bool HalfStore = false>
__device__ __forceinline__ void HalfPrefillBody(
    const void* __restrict__ w, const short* __restrict__ x,
    float* __restrict__ y, int batch, int m, int k,
    const float* __restrict__ gate, const void* __restrict__ up = nullptr,
    float limit = 0.0F) {
  constexpr bool Paired = Epilogue == HalfEpilogue::kGateUp;
  constexpr bool Mixed = Paired && Type != UpType;
  constexpr bool UpRaw = UpType == superroc::core::GgmlType::kQ4_K ||
                         UpType == superroc::core::GgmlType::kQ5_K;
  constexpr int BK = 4, WaveSize = 32;
  // A 256-weight Q5 block spans four K64 iterations. Keep its header in
  // registers for the Q5 and Q4/Q5 kernels that benefit from this reuse.
  constexpr bool CacheQ5Header =
      BM == 256 && BN == 256 &&
      (Type == superroc::core::GgmlType::kQ5_K ||
       (Type == superroc::core::GgmlType::kQ4_K &&
        UpType == superroc::core::GgmlType::kQ5_K));
  // These IQ4_XS projections benefit from keeping packed weights until
  // LDS commit and reusing the block header. Q3/IQ4_NL mixed pairs retain
  // immediate decoding.
  constexpr bool CacheIqHeader =
      BM == 256 && BN == 256 &&
      ((Type == superroc::core::GgmlType::kIQ4_XS &&
        (!Mixed || UpType == superroc::core::GgmlType::kQ4_K ||
         UpType == superroc::core::GgmlType::kQ5_K)) ||
       (Type == superroc::core::GgmlType::kQ4_K &&
        UpType == superroc::core::GgmlType::kIQ4_XS));
  // The mixed Q6 gate is qualified with the fetch-stage decoder; deferring
  // its decode changes dot-product rounding in this kernel specialization.
  constexpr int DecodeStage = (Type == superroc::core::GgmlType::kQ4_K ||
                               Type == superroc::core::GgmlType::kQ5_K ||
                               (Type == superroc::core::GgmlType::kQ6_K && !Mixed) ||
                               Type == superroc::core::GgmlType::kQ8_0)
                                  ? 2
                                  : 0;
  constexpr bool Fp4Raw = !Mixed &&
                          (Type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
                           Type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST);
  constexpr int kThreads = WM * WN * WaveSize;
  constexpr int RS = BM / 16;
  constexpr int TS = BN / 16;
  constexpr int WRS = RS / WM;
  constexpr int WTS = TS / WN;
  constexpr int KS = 16;
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);

  constexpr int PFA = (BM * BK + kThreads - 1) / kThreads;
  constexpr int PFB = (BN * BK + kThreads - 1) / kThreads;

  __shared__ short s_a[BK][RS][16][KS];
  __shared__ short s_b[BK][TS][16][KS];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / WaveSize;
  const int lane = tid % WaveSize;
  const int sl = lane & 15;
  // Waves with neighbouring numbers go to different SIMDs. In the large tile
  // those that hold the same tokens are neighbours, so that a tile only partly
  // filled with tokens spreads the waves that have work over all SIMDs. The
  // small tiles hold too few tokens for that and would need more registers.
  constexpr bool kSpread = BN == 256;
  const int wr = kSpread ? wave % WM : wave / WN;
  const int wt = kSpread ? wave / WM : wave % WN;

  unsigned row_tile = blockIdx.y, token_tile = blockIdx.x;
  {
    // Wider row groups improve input reuse for these large projections.
    // Long Q5 reductions and mixed gate/up decoders retain smaller groups.
    unsigned group_shift = 3;
    if constexpr (BM == 256 && BN == 256 && !Mixed) {
      if constexpr (Type == superroc::core::GgmlType::kIQ4_XS)
        group_shift = 5;
      else if constexpr (Type == superroc::core::GgmlType::kQ5_K)
        group_shift = k <= 8192 ? 5 : 3;
    }
    if constexpr (LocalShift >= 0) group_shift = LocalShift;
    const unsigned group = 1U << group_shift;
    unsigned first = (blockIdx.y >> group_shift) << group_shift,
             within = (blockIdx.y & (group - 1)) * gridDim.x + blockIdx.x,
             rows = min(group, gridDim.y - first);
    row_tile = first + within % rows;
    token_tile = within / rows;
  }
  const int r_block = row_tile * (Paired ? BM / 2 : BM),
            t_block = token_tile * BN;
  const int ksteps = k / 16;

  v8f acc[WRS][WTS] = {};

  // Hoisted 64-bit row bases, clamped so an out-of-range row reads row m-1 and
  // is masked out at the store instead of branching in the K loop.
  const std::uint8_t* w_row[PFA];
  const std::size_t row_bytes = superroc::hip::QuantRowBytes(Type, k);
  const std::size_t up_row_bytes = superroc::hip::QuantRowBytes(UpType, k);
#pragma unroll
  for (int p = 0; p < PFA; ++p) {
    const int physical_row = ((p * kThreads) + tid) / BK;
    const int r =
        r_block +
        (Paired ? (physical_row / 32) * 16 + physical_row % 16 : physical_row);
    const void* source = Paired && physical_row % 32 >= 16 ? up : w;
    w_row[p] = static_cast<const std::uint8_t*>(source) +
               (static_cast<std::size_t>((Complete || r < m) ? r : (m - 1)) *
                (Mixed && physical_row % 32 >= 16 ? up_row_bytes : row_bytes));
  }
  const short* x_row[PFB];
#pragma unroll
  for (int p = 0; p < PFB; ++p) {
    const int t = t_block + (((p * kThreads) + tid) / BK);
    x_row[p] =
        x +
        (static_cast<std::size_t>((Complete || t < batch) ? t : (batch - 1)) *
         (k + (Pad ? 64 : 0)));
  }

  uint4 ra[PFA][2], rb[PFB][2], headers[PFA];
  uint2 iq_headers[PFA];
  RawIqWeights raw_iq[PFA];
  struct NoRaw {};
  std::conditional_t<DecodeStage == 2, RawWeights<Type>, NoRaw> raw[PFA];
  std::conditional_t<Fp4Raw, RawFp4Weights, NoRaw> raw_fp4[PFA];
  std::conditional_t<Mixed && UpRaw, RawWeights<UpType>, NoRaw> raw_up[PFA];
  const auto fetch_iq = [&](int p, int kk) {
    if ((kk & 12) == 0)
      __builtin_memcpy(
          &iq_headers[p],
          reinterpret_cast<const IQ4XSBlock*>(w_row[p]) + unsigned(kk) / 16,
          8);
    raw_iq[p] = LoadIqRaw<superroc::core::GgmlType::kIQ4_XS>(
        w_row[p], unsigned(kk), &iq_headers[p]);
  };
  const auto fetch_up = [&](int p, int kk) {
    if constexpr (Mixed) {
      if constexpr (UpRaw) {
        if constexpr (CacheQ5Header &&
                      UpType == superroc::core::GgmlType::kQ5_K) {
          if ((kk & 12) == 0)
            __builtin_memcpy(
                &headers[p],
                reinterpret_cast<const Q5KBlock*>(w_row[p]) + unsigned(kk) / 16,
                16);
          raw_up[p] = LoadRaw<UpType>(w_row[p], kk, &headers[p]);
        } else {
          raw_up[p] = LoadRaw<UpType>(w_row[p], kk);
        }
      } else if constexpr (CacheIqHeader &&
                           UpType == superroc::core::GgmlType::kIQ4_XS) {
        fetch_iq(p, kk);
      } else if constexpr (UpType == superroc::core::GgmlType::kIQ4_XS ||
                           UpType == superroc::core::GgmlType::kIQ4_NL) {
        const auto packed = LoadIqHalf<UpType>(w_row[p], unsigned(kk));
        ra[p][0] = packed.low;
        ra[p][1] = packed.high;
      } else {
        superroc::hip::QuantSub16 q;
        superroc::hip::DecodeQuantSub16<true>(UpType, w_row[p], kk, q);
        union { v16bf f; uint4 u[2]; } packed;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          packed.f[j] = static_cast<_Float16>(__fsub_rn(
              __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
        ra[p][0] = packed.u[0];
        ra[p][1] = packed.u[1];
      }
    }
  };
  const auto fetch = [&](int ks0) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, kk = ks0 + idx % BK;
      if (idx < BM * BK && (Complete || kk < ksteps)) {
        if constexpr (Panel) {
          const size_t r = r_block + idx / BK;
          const size_t i = (r / 256 * ksteps + ks0) * 256 + idx;
          const auto* src = static_cast<const uint4*>(w) + i * 2;
          ra[p][0] = src[0];
          ra[p][1] = src[1];
        } else if (Mixed && (idx / BK) % 32 >= 16)
          fetch_up(p, kk);
        else if constexpr (CacheQ5Header &&
                           Type == superroc::core::GgmlType::kQ5_K) {
          if ((ks0 & 15) == 0)
            __builtin_memcpy(
                &headers[p],
                reinterpret_cast<const Q5KBlock*>(w_row[p]) + unsigned(kk) / 16,
                16);
          raw[p] = LoadRaw<Type>(w_row[p], kk, &headers[p]);
        } else if constexpr (DecodeStage == 2) {
          raw[p] = LoadRaw<Type>(w_row[p], kk);
          if constexpr (Type == superroc::core::GgmlType::kQ8_0 && !Mixed) {
            // Decode at fetch: Q8_0's DecodeRaw is register moves only, and
            // the per-element math below is the same sequence the commit-side
            // decode runs, so the stored halves are bit-identical.
            superroc::hip::QuantSub16 q = DecodeRaw<Type>(raw[p]);
            union {
              v16bf f;
              uint4 u[2];
            } packed;
#pragma unroll
            for (int j = 0; j < 16; ++j)
              packed.f[j] = static_cast<_Float16>(__fsub_rn(
                  __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
            ra[p][0] = packed.u[0];
            ra[p][1] = packed.u[1];
          }
        } else if constexpr (CacheIqHeader &&
                           Type == superroc::core::GgmlType::kIQ4_XS) {
          fetch_iq(p, kk);
        } else if constexpr (Type == superroc::core::GgmlType::kIQ4_XS ||
                           Type == superroc::core::GgmlType::kIQ4_NL) {
          const auto packed = LoadIqHalf<Type>(w_row[p], unsigned(kk));
          ra[p][0] = packed.low;
          ra[p][1] = packed.high;
        } else if constexpr (Type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
                             Type ==
                             superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST) {
          // Vectorized FP4 fetch (LoadFp4Half); the generic
          // DecodeQuantSub16 path below stays for the remaining formats.
          if constexpr (Fp4Raw) {
            raw_fp4[p] = LoadFp4Raw<Type>(w_row[p], unsigned(kk));
          } else {
            const auto packed = LoadFp4Half<Type>(w_row[p], unsigned(kk));
            ra[p][0] = packed.low;
            ra[p][1] = packed.high;
          }
        }
        else {
          superroc::hip::QuantSub16 q;
          superroc::hip::DecodeQuantSub16<true>(Type, w_row[p], kk, q);
          union {
            v16bf f;
            uint4 u[2];
          } packed;
#pragma unroll
          for (int j = 0; j < 16; ++j)
            packed.f[j] = static_cast<_Float16>(__fsub_rn(
                __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
          ra[p][0] = packed.u[0];
          ra[p][1] = packed.u[1];
        }
      } else {
        if constexpr (CacheIqHeader)
          raw_iq[p] = {};
        if constexpr (Fp4Raw)
          raw_fp4[p] = {};
        ra[p][0] = make_uint4(0, 0, 0, 0);
        ra[p][1] = make_uint4(0, 0, 0, 0);
        if (Mixed && (idx / BK) % 32 >= 16)
          fetch_up(p, kk);
        else if constexpr (DecodeStage == 2)
          raw[p] = {};
        if constexpr (Mixed && UpRaw)
          raw_up[p] = {};
      }
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, kk = ks0 + idx % BK;
      if (idx < BN * BK && (Complete || kk < ksteps)) {
        const short* src = x_row[p] + static_cast<std::size_t>(kk) * 16;
        rb[p][0] = *reinterpret_cast<const uint4*>(src);
        rb[p][1] = *reinterpret_cast<const uint4*>(src + 8);
      } else {
        rb[p][0] = make_uint4(0, 0, 0, 0);
        rb[p][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  const auto commit_up = [&](int p, short* dst, int row) {
    if constexpr (Mixed) {
      if constexpr (UpRaw) {
        superroc::hip::QuantSub16 q = DecodeRaw<UpType>(raw_up[p]);
        union { v16bf f; uint4 u[2]; } packed;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          packed.f[j] = static_cast<_Float16>(__fsub_rn(
              __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
        StoreSwizzled(dst, packed.u[0], packed.u[1], row);
      } else if constexpr (CacheIqHeader &&
                           UpType == superroc::core::GgmlType::kIQ4_XS) {
        const auto packed = DecodeIqRaw(raw_iq[p]);
        StoreSwizzled(dst, packed.low, packed.high, row);
      } else {
        StoreSwizzled(dst, ra[p][0], ra[p][1], row);
      }
    }
  };
  const auto commit = [&]() {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BM * BK) {
        const int placed = (row ^ (ks & 3));
        short* dst = &s_a[ks][placed / 16][placed % 16][0];
        if constexpr (Panel) {
          StoreSwizzled(dst, ra[p][0], ra[p][1], row);
        } else if (Mixed && row % 32 >= 16) {
          commit_up(p, dst, row);
        } else if constexpr (Type == superroc::core::GgmlType::kQ8_0 && !Mixed) {
          // Q8_0 decoded at fetch (bit-identical per-element math); the
          // commit is a pure LDS store.
          StoreSwizzled(dst, ra[p][0], ra[p][1], row);
        } else if constexpr (DecodeStage != 0) {
          superroc::hip::QuantSub16 q = DecodeRaw<Type>(raw[p]);
          union {
            v16bf f;
            uint4 u[2];
          } packed;
#pragma unroll
          for (int j = 0; j < 16; ++j)
            packed.f[j] = static_cast<_Float16>(__fsub_rn(
                __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
          StoreSwizzled(dst, packed.u[0], packed.u[1], row);
        } else if constexpr (CacheIqHeader &&
                             Type == superroc::core::GgmlType::kIQ4_XS) {
          const auto packed = DecodeIqRaw(raw_iq[p]);
          StoreSwizzled(dst, packed.low, packed.high, row);
        } else if constexpr (Fp4Raw) {
          const auto packed =
              DecodeFp4Raw(raw_fp4[p], (static_cast<unsigned>(ks) & 1U) << 2U);
          StoreSwizzled(dst, packed.low, packed.high, row);
        } else
          StoreSwizzled(dst, ra[p][0], ra[p][1], row);
      }
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BN * BK) {
        const int placed = (row ^ (ks & 3));
        short* dst = &s_b[ks][placed / 16][placed % 16][0];
        StoreSwizzled(dst, rb[p][0], rb[p][1], row);
      }
    }
  };
  // The same columns of all rows lie a power of two apart, in one channel of
  // the memory. Every tile of the weights starts at columns of its own, so
  // that the groups at work read from all channels together. The start depends
  // on the weights alone: a token's sums do not change with its place in the
  // pass, which SUPERROC_CANONICAL_CACHE promises.
  // The place within sixteen steps stays, which the block formats count on.
  // Only the large tiles of our 4-bit types have the registers for it.
  constexpr bool kOwnStart = Fp4Raw && BM == 256 && BN == 256;
  const int step_blocks = kOwnStart && ksteps % 16 == 0 ? ksteps / 16 : 0;
  const int first_block =
      step_blocks > 0
          ? static_cast<int>(row_tile % step_blocks)
          : 0;
  const auto step_of = [&](int step) {
    const int block = (step >> 4) + first_block;
    return ((step_blocks > 0 && block >= step_blocks ? block - step_blocks
                                                     : block)
            << 4) |
           (step & 15);
  };
  fetch(step_of(0));
  // A wave with all its token tiles past the batch has nothing to store: a
  // short chunk's last tile runs its stages without that matrix work.
  const bool matrix_live = Complete || t_block + wt * WTS * 16 < batch;
  for (int ks0 = 0; ks0 < ksteps; ks0 += BK) {
    commit();
    __syncthreads();
    if (ks0 + BK < ksteps)
      fetch(step_of(ks0 + BK));
    // Keeps the next stage's loads ahead of the matrix work.
    if constexpr (Fp4Raw)
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int ks = 0; ks < BK && matrix_live; ++ks) {
      v16bf a[WRS];
#pragma unroll
      for (int i = 0; i < WRS; ++i) {
        a[i] = LoadSwizzled(&s_a[ks][(wr * WRS) + i][sl ^ (ks & 3)][0]);
      }
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const short* const b_src = &s_b[ks][(wt * WTS) + j][sl ^ (ks & 3)][0];
        v16bf b;
        if constexpr (Fp4Raw)
          b = LoadSwizzledA(b_src);
        else
          b = LoadSwizzled(b_src);
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
          if constexpr (Type == superroc::core::GgmlType::kIQ3_S)
            acc[i][j] = WmmaHalf(a[i], b, acc[i][j]);
          else
            acc[i][j] = WmmaHalf(b, a[i], acc[i][j]);
        }
        // The next operands load while this matrix work runs, so the waves of
        // a workgroup do not queue on the LDS at the same moment.
        if constexpr (Fp4Raw)
          __builtin_amdgcn_sched_barrier(0);
      }
    }
    if constexpr (BM == 256 && BN == 256 &&
                  ((Type == superroc::core::GgmlType::kIQ4_XS &&
                    (!Mixed || UpType != superroc::core::GgmlType::kQ5_K)) ||
                   (Type == superroc::core::GgmlType::kIQ4_NL &&
                    UpType == superroc::core::GgmlType::kIQ4_XS) ||
                   (Type == superroc::core::GgmlType::kQ8_0 && !Mixed))) {
      // Interleave LDS reads with WMMA after IQ4 decoding. Mixed Q5
      // decoders retain the compiler's default instruction schedule.
      __builtin_amdgcn_iglp_opt(0);
    }
    __syncthreads();
  }

  // Orient WMMA output as [token][row] for coalesced direct stores. IQ3_S
  // keeps the original orientation and LDS transpose, which is faster for
  // its decoder's register schedule.
  const auto store = [&](std::size_t index, float value) {
    if constexpr (Epilogue == HalfEpilogue::kSwiGLU) {
      const float g = gate[index];
      const float sig = 1.0F / (1.0F + expf(-g));
      reinterpret_cast<__half*>(y)[index] =
          RoundActivation(__fmul_rn(g * sig, value));
    } else if constexpr (Epilogue == HalfEpilogue::kResidual) {
      // Add only after the dot product, preserving the FP32 residual link.
      y[index] = __fadd_rn(y[index], value);
    } else if constexpr (Epilogue == HalfEpilogue::kSquaredRelu) {
      const float clamped = fmaxf(0.0F, limit * tanhf(value / limit));
      reinterpret_cast<__half*>(y)[index] = __float2half_rn(clamped * clamped);
    } else if constexpr (HalfStore) {
      // RoundActivation pins the float before the cast, as the other half
      // stores do: a fused multiply-and-cast would round once and move bits.
      reinterpret_cast<__half*>(y)[index] = RoundActivation(value);
    } else
      y[index] = value;
  };
  const int hi = lane / 16;
  if constexpr (Paired) {
    static_assert(WRS % 2 == 0 && Type != superroc::core::GgmlType::kIQ3_S);
    // Adjacent 16-row fragments hold gate and up for the same logical rows.
    // One wave owns both accumulators, so no intermediate store or exchange
    // between waves is needed.
#pragma unroll
    for (int i = 0; i < WRS; i += 2) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int row = r_block + (wr * (WRS / 2) + i / 2) * 16 + sl;
        const int t0 = t_block + (wt * WTS + j) * 16;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int token = t0 + 2 * l + hi;
          if (Complete || (row < m && token < batch)) {
            const float g = acc[i][j][l], u = acc[i + 1][j][l];
            const float sig = 1.0F / (1.0F + expf(-g));
            reinterpret_cast<__half*>(y)[std::size_t(token) * m + row] =
                RoundActivation(__fmul_rn(g * sig, u));
          }
        }
      }
    }
  } else if constexpr (Type != superroc::core::GgmlType::kIQ3_S) {
#pragma unroll
    for (int i = 0; i < WRS; ++i) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int row = r_block + ((wr * WRS + i) * 16) + sl;
        const int t0 = t_block + ((wt * WTS + j) * 16);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int token = t0 + 2 * l + hi;
          if (Complete || (row < m && token < batch))
            store(std::size_t(token) * m + row, acc[i][j][l]);
        }
      }
    }
  } else {
    __syncthreads();
    constexpr int Slots =
        (sizeof(s_a) >= sizeof(s_b) ? sizeof(s_a) : sizeof(s_b)) / (256 * 4);
    static_assert(Slots >= WM * WN);
    float* scratch = (sizeof(s_a) >= sizeof(s_b)
                          ? reinterpret_cast<float*>(&s_a[0][0][0][0])
                          : reinterpret_cast<float*>(&s_b[0][0][0][0])) +
                     (wave * 256);

#pragma unroll
    for (int i = 0; i < WRS; ++i) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
#pragma unroll
        for (int l = 0; l < 256 / WaveSize; ++l) {
          scratch[(sl * 16) + ((WaveSize / 16) * l) + hi] = acc[i][j][l];
        }
        __builtin_amdgcn_wave_barrier();
        const int r0 = r_block + (((wr * WRS) + i) * 16);
        const int t0 = t_block + (((wt * WTS) + j) * 16);
        if (t0 + 16 <= batch && r0 + 16 <= m) {
          const std::size_t base =
              (static_cast<std::size_t>(t0) * m) + static_cast<std::size_t>(r0);
#pragma unroll
          for (int s = 0; s < 256 / WaveSize; ++s) {
            const int flat = (s * WaveSize) + lane;
            store(
                base + (static_cast<std::size_t>(flat >> 4) * m) + (flat & 15),
                scratch[flat]);
          }
        } else {
#pragma unroll
          for (int s = 0; s < 256 / WaveSize; ++s) {
            const int flat = (s * WaveSize) + lane;
            const int tok = t0 + (flat >> 4);
            const int r = r0 + (flat & 15);
            if (tok < batch && r < m) {
              store((static_cast<std::size_t>(tok) * m) + r, scratch[flat]);
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
  }
}

template<int BM, int BN, int WM, int WN, superroc::core::GgmlType Type,
         HalfEpilogue Epilogue, bool Complete = false,
         superroc::core::GgmlType UpType = Type, bool HalfStore = false>
__launch_bounds__(WM * WN * 32) __global__
    void HalfPrefillGemmKernel(const void* __restrict__ w,
                               const short* __restrict__ x,
                               float* __restrict__ y, int batch, int m, int k,
                               const float* __restrict__ gate,
                               const void* __restrict__ up = nullptr) {
  HalfPrefillBody<BM, BN, WM, WN, Type, Epilogue, Complete, UpType, false,
                  false, -1, HalfStore>(w, x, y, batch, m, k, gate, up);
}

// Pair each 256-row slab with 64 successive columns in load order.
__global__ void PackDensePanelKernel(const unsigned char* w, uint4* panel,
                                     unsigned k) {
  constexpr auto type = core::GgmlType::kQ4_0_ROCMFP4_FAST;
  const unsigned i = blockIdx.x * 256 + threadIdx.x;
  const unsigned r = i / (k / 16);
  const unsigned step = i % (k / 16);
  const auto* row = w + static_cast<size_t>(r) * (k / 32) * 17;
  const auto raw = LoadFp4Raw<type>(row, step);
  const auto v = DecodeFp4Raw(raw, (step & 1) * 4);
  const size_t at = (static_cast<size_t>(r / 256) * (k / 64) + step / 4) * 1024 +
                    (r % 256) * 4 + step % 4;
  panel[2 * at] = v.low;
  panel[2 * at + 1] = v.high;
}

// The same order for weights that are halves already.
__global__ void PackHalfPanelKernel(const uint4* w, uint4* panel, unsigned k) {
  const unsigned i = blockIdx.x * 256 + threadIdx.x;
  const unsigned r = i / (k / 16), step = i % (k / 16);
  const size_t from = 2 * static_cast<size_t>(i);
  const size_t at =
      (static_cast<size_t>(r / 256) * (k / 64) + step / 4) * 1024 +
      (r % 256) * 4 + step % 4;
  panel[2 * at] = w[from];
  panel[2 * at + 1] = w[from + 1];
}

__global__ void PadDenseRowsKernel(const uint4* src, uint4* dst, unsigned cols) {
  for (unsigned i = threadIdx.x; i < cols; i += blockDim.x)
    dst[blockIdx.x * (cols + 8) + i] = src[blockIdx.x * cols + i];
}

template<bool Panel, bool HalfStore = false>
__launch_bounds__(1024) __global__
    void DensePanelGemmKernel(const void* w, const short* x, float* out,
                              int batch, int m, int k) {
  constexpr auto type = core::GgmlType::kQ4_0_ROCMFP4_FAST;
  HalfPrefillBody<256, 256, 8, 4, type, HalfEpilogue::kStore, true, type, Panel,
                  true, -1, HalfStore>(w, x, out, batch, m, k, nullptr);
}

__global__ void HalfNorm(const float* x, const float* residual,
                         const float* weight, float* sum_out, __half* out,
                         std::size_t dim, float eps) {
  const std::size_t row = blockIdx.x, tid = threadIdx.x, base = row * dim;
  float sum_sq = 0;
  for (std::size_t i = tid; i < dim; i += 256) {
    const float v =
        residual ? __fadd_rn(x[base + i], residual[base + i]) : x[base + i];
    sum_sq += v * v;
  }
  __shared__ float sums[256];
  sums[tid] = sum_sq;
  __syncthreads();
  for (unsigned stride = 128; stride; stride /= 2) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += 256) {
    const float v =
        residual ? __fadd_rn(x[base + i], residual[base + i]) : x[base + i];
    if (sum_out)
      sum_out[base + i] = v;
    out[base + i] = RoundActivation(__fmul_rn(v * inv, weight[i]));
  }
}
__global__ void HalfNorm5120(const float* __restrict__ x,
                              const float* __restrict__ weight,
                              __half* __restrict__ out, float eps) {
  constexpr unsigned Dim = 5120, Elements = Dim / 256;
  const unsigned row = blockIdx.x, tid = threadIdx.x;
  const std::size_t base = std::size_t(row) * Dim;
  float sum_sq = 0;
#pragma unroll
  for (unsigned j = 0; j < Elements; ++j) {
    const float v = x[base + j * 256 + tid];
    // Explicit FMAs preserve which square rounds first when LLVM unrolls
    // the loop; contracting two ordinary products can swap that boundary.
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  __shared__ float sums[256];
  sums[tid] = sum_sq;
  __syncthreads();
  for (unsigned stride = 128; stride; stride /= 2) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(Dim) + eps);
#pragma unroll
  for (unsigned j = 0; j < Elements; ++j) {
    const unsigned i = j * 256 + tid;
    out[base + i] = RoundActivation(__fmul_rn(x[base + i] * inv, weight[i]));
  }
}

__global__ void HalfCast(const float* x, __half* y, std::size_t n) {
  auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  // A value past the range of a half becomes the largest half, not infinity,
  // which would spoil its whole row in the next product.
  const float v = x[i];
  y[i] = __float2half_rn(v > 65504.0F ? 65504.0F
                                      : (v < -65504.0F ? -65504.0F : v));
}
}  // namespace
bool PackDensePanel(const void* w, void* out, unsigned rows, unsigned cols) {
  if (!w || !out || rows % 256 || cols % 64) return false;
  PackDensePanelKernel<<<rows / 256 * (cols / 16), 256>>>(
      static_cast<const unsigned char*>(w), static_cast<uint4*>(out), cols);
  return hipGetLastError() == hipSuccess;
}

bool PackHalfPanel(const void* w, void* out, unsigned rows, unsigned cols) {
  if (!w || !out || rows % 256 || cols % 64)
    return false;
  PackHalfPanelKernel<<<rows / 256 * (cols / 16), 256>>>(
      static_cast<const uint4*>(w), static_cast<uint4*>(out), cols);
  return hipGetLastError() == hipSuccess;
}

// NemoChonk's dense projections on unpacked panels: 256 weight rows by 128
// prompt rows, eight waves by two. The rows of a prompt are rarely a multiple
// of a tile, so the last token tile reads clamped rows and stores its own rows
// only. Knowing that a tile is whole saved nothing (4,096 rows, eleven shapes),
// so there is one form.
template<int BN, int K, ShortRowsEpilogue E, bool Fast, bool Q8 = false>
__global__ __launch_bounds__(128) void ShortRowsKernel(
    const unsigned char* __restrict__ raw, const __half* __restrict__ x,
    float* __restrict__ y, unsigned batch, unsigned m, const float* gate, __half* act, unsigned tile_rows) {
  constexpr int Rows = 32;
  static_assert((Rows == 16 || Rows == 32) && K % 256 == 0);
  constexpr int BK = 2;
  constexpr int Tiles = Rows / 16;
  constexpr int Blocks = K / 32;
  constexpr int Scratch = 4 * 16 * (Rows + 4) / 4;
  constexpr int Chunks = BK * BN * 4;
  __shared__ uint4 lds[Chunks > Scratch ? Chunks : Scratch];
  auto* b = reinterpret_cast<uint4(*)[BN][4]>(lds);
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int sub = lane % 16, half = lane / 16;
  const unsigned row = (blockIdx.x * 4 + wave) * Rows;
  constexpr int Span = 256 / Rows;
  // Adjacent lanes read consecutive weight blocks.
  // LDS belongs to this wave alone. The last Gemma group has eight blocks.
  __shared__ uint4 wc[4][Span][Rows][Q8 ? 2 : 1];
  __shared__ unsigned short ws[4][Span][Rows];
  const int token = tid / 2;
  const int offset = tid % 2;
  const auto sw = [](int t, int j) { return j ^ ((t >> 1) & 3); };
  uint4 codes[Tiles][Q8 ? 2 : 1], xb[BN > 64 ? 8 : 4];
  unsigned short sc[Tiles];
  // Match the original tile (256 rows direct, 128 paired) and rotation in groups of 16 K16 steps.
  const int first = Q8 ? 0 : ((row / tile_rows) % (Blocks / 8)) * 8;
  const auto fetch = [&](int step) {
    const int kb = (step + first) % Blocks;
    if ((kb & (Span - 1))==0) {
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for(int i=0;i<8;i++){
        const unsigned r = (32 / Span) * i + lane / Span;
        const unsigned c = lane % Span;
        const unsigned slot = r ^ (Rows == 32 ? c : c / 2);
        if(kb+c<Blocks){
          auto src=raw+((row+r)*Blocks+kb+c)*(Q8 ? 34 : Fast ? 17 : 18);
          uint4 v;
          __builtin_memcpy(&v, src + (Q8 ? 2 : 0), 16);
          wc[wave][c][slot][0] = v;
          if constexpr (Q8) {
            __builtin_memcpy(&v, src + 18, 16);
            wc[wave][c][slot][1] = v;
            ws[wave][c][slot] = src[0] | (src[1] << 8);
          } else {
            ws[wave][c][slot] = src[16] | ((Fast ? src[16] : src[17]) << 8);
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
    // Both halves use the same XOR as the stores, so the transpose
    // keeps lane parity and WMMA accumulation order.
    const int col=(kb & (Span - 1))+((sub&1)^half);
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      const unsigned slot = 16 * i + (sub ^ (Rows == 32 ? col : col / 2));
      codes[i][0] = wc[wave][col][slot][0];
      if constexpr (Q8) codes[i][1] = wc[wave][col][slot][1];
      sc[i] = ws[wave][col][slot];
    }
#pragma unroll
    for (int t = 0; t < BN; t += 64) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        xb[t / 16 + j] = token + t < BN && token + t < batch
            ? reinterpret_cast<const uint4*>(x + (token + t) * K + (kb + offset) * 32)[j]
            : make_uint4(0, 0, 0, 0);
      }
    }
  };
  v8f acc[Tiles][BN / 16] = {};
  fetch(0);
  for (int kb = 0; kb < Blocks; kb += 2) {
    v16bf lo[Tiles], hi[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
      if constexpr (Q8) {
        const float scale = __half2float(__ushort_as_half(sc[i]));
        signed char bytes[32];
        __builtin_memcpy(bytes, codes[i], 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          lo[i][j] = static_cast<_Float16>(__fmul_rn(scale, float(bytes[j])));
          hi[i][j] = static_cast<_Float16>(__fmul_rn(scale, float(bytes[j + 16])));
        }
      } else {
        RawFp4Weights raw_block;
        __builtin_memcpy(raw_block.packed, &codes[i][0], 16);
        raw_block.scale = sc[i] & 255;
        auto a0 = DecodeFp4Raw(raw_block, 0);
        raw_block.scale = sc[i] >> 8;
        auto a1 = DecodeFp4Raw(raw_block, 4);
        __builtin_memcpy(&lo[i], &a0, 32);
        __builtin_memcpy(&hi[i], &a1, 32);
      }
    }
#pragma unroll
    for (int t = 0; t < BN; t += 64) {
      if (token + t < BN) {
#pragma unroll
        for (int j = 0; j < 4; j++)
          b[offset][token+t][sw(token+t, j)] = xb[t / 16 + j];
      }
    }
    __syncthreads();
    if (kb + 2 < Blocks) fetch(kb + 2);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int z = 0; z < 2; z++) {
      if (z) {
        const auto peer = [](v16bf v) {
          unsigned tmp[8];
          __builtin_memcpy(tmp, &v, 32);
#pragma unroll
          for (int i = 0; i < 8; i++) {
            tmp[i] = __builtin_amdgcn_permlanex16(
                tmp[i], tmp[i], 0x76543210u, 0xfedcba98u, false, false);
          }
          __builtin_memcpy(&v, tmp, 32);
          return v;
        };
#pragma unroll
        for (int i = 0; i < Tiles; i++) {
          lo[i] = peer(lo[i]);
          hi[i] = peer(hi[i]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < BN / 16; j++) {
        const int t = j * 16 + sub;
        uint4 c[4];
#pragma unroll
        for (int h = 0; h < 4; h++) c[h] = b[z][t][sw(t, h)];
        v16bf u, v;
        __builtin_memcpy(&u, c, 32);
        __builtin_memcpy(&v, c + 2, 32);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < Tiles; i++) {
          acc[i][j] = WmmaHalf(lo[i], u, acc[i][j]);
          acc[i][j] = WmmaHalf(hi[i], v, acc[i][j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }
  constexpr int Stride = Rows + 4;
  float* tmp = reinterpret_cast<float*>(lds) + wave * 16 * Stride;
#pragma unroll
  for (int j = 0; j < BN / 16; j++) {
#pragma unroll
    for (int i = 0; i < Tiles; i++) {
#pragma unroll
      for (int l = 0; l < 8; l++)
        tmp[sub * Stride + 16 * i + 2 * l + half] = acc[i][j][l];
    }
    __builtin_amdgcn_wave_barrier();
    const int t = 16 * j + lane / 2, r = (lane % 2) * (Rows / 2);
    if (t < batch) {
      if constexpr (E == ShortRowsEpilogue::SwiGLU) {
        const unsigned base = t * m + row + r;
        __half h[Rows / 2];
#pragma unroll
        for (int q = 0; q < Rows / 2; ++q) {
          const float g = gate[base + q];
          const float sig = 1.0F / (1.0F + expf(-g));
          h[q] = RoundActivation(__fmul_rn(g * sig, tmp[(lane / 2) * Stride + r + q]));
        }
        __builtin_memcpy(act + base, h, sizeof(h));
      } else if constexpr (E == ShortRowsEpilogue::Residual) {
#pragma unroll
        for (int q = 0; q < Rows / 2; ++q) {
          const unsigned ix = t * m + row + r + q;
          y[ix] = __fadd_rn(y[ix], tmp[(lane / 2) * Stride + r + q]);
        }
      } else {
#pragma unroll
      for (int l = 0; l < Rows / 8; l++)
        reinterpret_cast<float4*>(y + t * m + row + r)[l] =
            reinterpret_cast<float4*>(tmp + (lane / 2) * Stride + r)[l];
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}


template<int K, ShortRowsEpilogue E, bool Fast, bool Q8 = false>
void LaunchShortRows(const void* w, const void* x, float* y, unsigned n,
                     unsigned m, const float* gate, hipStream_t stream,
                     unsigned tile_rows = 256) {
  constexpr bool Swi = E == ShortRowsEpilogue::SwiGLU;
  const auto launch = [&]<int BN>() {
    ShortRowsKernel<BN, K, E, Fast, Q8><<<m / 128, 128, 0, stream>>>(
        static_cast<const unsigned char*>(w), static_cast<const __half*>(x),
        Swi ? nullptr : y, n, m, gate, Swi ? reinterpret_cast<__half*>(y) : nullptr, tile_rows);
    SUPERROC_CHECK_LAUNCH("ShortRowsKernel");
  };
  if (n <= 16) launch.template operator()<16>();
  else if (n <= 32) launch.template operator()<32>();
  else if (n <= 48) launch.template operator()<48>();
  else if (n <= 64) launch.template operator()<64>();
  else if constexpr (!Q8) {
    if (n <= 80) launch.template operator()<80>();
    else if constexpr (K == 5120) launch.template operator()<96>();
  }
}

using ShortLaunch = void (*)(const void*, const void*, const void*, float*, float*,
                             unsigned, unsigned, hipStream_t);
struct QwenRow {
  ShortRowsEntry rule;
  ShortLaunch launch;
};

template<unsigned M, unsigned K, ShortRowsEpilogue E, core::GgmlType Type>
static constexpr QwenRow Row(unsigned from, unsigned to) {
  return {{M, K, E, Type, from, to},
          [](const void* w, const void* up, const void* x, float* y, float* aux,
             unsigned n, unsigned m, hipStream_t stream) {
            constexpr bool fast = Type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
            constexpr bool q8 = Type == core::GgmlType::kQ8_0;
            if constexpr (E == ShortRowsEpilogue::Pair) {
              LaunchShortRows<K, ShortRowsEpilogue::Store, fast>(
                  w, x, aux, n, m, nullptr, stream, 128);
              LaunchShortRows<K, ShortRowsEpilogue::SwiGLU, fast>(
                  up, x, y, n, m, aux, stream, 128);
            } else {
              LaunchShortRows<K, E, fast, q8>(w, x, y, n, m, aux, stream);
            }
          }};
}

namespace {
using Epi = ShortRowsEpilogue;
constexpr auto Fast = core::GgmlType::kQ4_0_ROCMFP4_FAST;
constexpr auto Regular = core::GgmlType::kQ4_0_ROCMFP4;
constexpr auto Q8 = core::GgmlType::kQ8_0;
constexpr QwenRow kQwenRows[] = {
    Row<12288, 5120, Epi::Store, Fast>(2, 48),
    Row<6144, 5120, Epi::Store, Fast>(2, 64),
    Row<10240, 5120, Epi::Store, Regular>(2, 48),
    Row<1024, 5120, Epi::Store, Regular>(2, 64),
    Row<5120, 6144, Epi::Residual, Fast>(2, 48),
    Row<5120, 6144, Epi::Residual, Fast>(65, 80),
    Row<5120, 17408, Epi::Residual, Fast>(17, 32),
    Row<5120, 17408, Epi::Residual, Fast>(65, 80),
    Row<5120, 17408, Epi::Residual, Regular>(17, 48),
    Row<5120, 17408, Epi::Residual, Regular>(65, 80),
    Row<17408, 5120, Epi::Store, Fast>(2, 96),
    Row<17408, 5120, Epi::SwiGLU, Fast>(2, 96),
    Row<17408, 5120, Epi::Store, Regular>(2, 80),
    Row<17408, 5120, Epi::SwiGLU, Regular>(2, 80),
    Row<17408, 5120, Epi::Pair, Fast>(2, 48),
    Row<17408, 5120, Epi::Pair, Fast>(65, 80),
    Row<17408, 5120, Epi::Pair, Regular>(2, 48),
    Row<17408, 5120, Epi::Pair, Regular>(65, 80),
    Row<1024, 2048, Epi::Store, Q8>(2, 16),
    Row<1536, 3072, Epi::Store, Fast>(2, 64),
    Row<2048, 1024, Epi::Store, Q8>(2, 64),
    Row<2048, 4096, Epi::Store, Q8>(2, 64),
    Row<2048, 6144, Epi::Store, Q8>(2, 64),
    Row<3072, 768, Epi::Store, Fast>(2, 48),
    Row<3072, 1536, Epi::Store, Fast>(2, 48),
    Row<3072, 3072, Epi::Store, Fast>(2, 48),
    Row<3072, 4096, Epi::Store, Fast>(2, 48),
    Row<3072, 12288, Epi::Store, Fast>(2, 32),
    Row<3072, 12288, Epi::Store, Fast>(42, 48),
    Row<4096, 2048, Epi::Store, Q8>(2, 32),
    Row<4096, 3072, Epi::Store, Fast>(2, 48),
    Row<4608, 3072, Epi::Store, Fast>(2, 48),
    Row<6144, 2048, Epi::Store, Q8>(2, 35),
    Row<6144, 2048, Epi::Store, Q8>(37, 39),
    Row<9216, 3072, Epi::Store, Fast>(2, 48),
    Row<12288, 3072, Epi::Store, Fast>(2, 48),
};
}  // namespace

std::vector<ShortRowsEntry> QwenShortRowsRules() {
  std::vector<ShortRowsEntry> rules;
  for (const auto& row : kQwenRows) rules.push_back(row.rule);
  return rules;
}

static bool TryQwenShortRows(ShortRowsEpilogue epi, core::GgmlType type,
                             const void* w, const void* up, const void* x,
                             float* y, std::size_t batch, std::size_t m,
                             std::size_t k, float* aux, hipStream_t stream) {
  const bool pair = epi == ShortRowsEpilogue::Pair;
  if (!w || !x || !y || batch < 2 || batch > 96 ||
      (pair && (!up || !aux || (reinterpret_cast<std::uintptr_t>(aux) & 15))) ||
      (epi == ShortRowsEpilogue::SwiGLU && !aux) ||
      ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(y)) & 15) ||
      !superroc::models::qwen38_flash_next::rocm::Fp4ShortRowsOn())
    return false;
  for (const auto& [rule, launch] : kQwenRows) {
    if (rule.m == m && rule.k == k && rule.type == type && rule.epi == epi &&
        batch >= rule.from && batch <= rule.to) {
      launch(w, up, x, y, aux, batch, m, stream);
      return true;
    }
  }
  return false;
}

template<HalfEpilogue Epilogue, bool HalfStore = false>
__launch_bounds__(512) __global__
    void NcPanelTile(const void* w, const short* x, float* out, int batch,
                     int m, int k, float limit) {
  constexpr auto type = core::GgmlType::kQ4_0_ROCMFP4_FAST;
  HalfPrefillBody<256, 128, 8, 2, type, Epilogue, false, type, true, false, 3,
                  HalfStore>(w, x, out, batch, m, k, nullptr, nullptr, limit);
}

template<bool HalfStore>
bool DensePanelGemmImpl(const void* w, const void* input, float* out,
                        unsigned batch, unsigned rows, unsigned cols,
                        void* padded, bool panel, float relu_limit,
                        unsigned first_rows = 0) {
  if (!w || !input || !out || !batch || rows % 256 || cols % 64 ||
      first_rows % 256 || first_rows > rows || (first_rows && padded))
    return false;
  if (!padded) {
    if (!panel)
      return false;
    const dim3 tiles((batch + 127) / 128,
                     (first_rows ? first_rows : rows) / 256);
    const auto* half = static_cast<const short*>(input);
    if (relu_limit > 0.0F)
      NcPanelTile<HalfEpilogue::kSquaredRelu>
          <<<tiles, 512>>>(w, half, out, batch, rows, cols, relu_limit);
    else
      NcPanelTile<HalfEpilogue::kStore, HalfStore>
          <<<tiles, 512>>>(w, half, out, batch, rows, cols, 0.0F);
    return hipGetLastError() == hipSuccess;
  }
  if (batch % 256 || relu_limit > 0.0F)
    return false;
  PadDenseRowsKernel<<<batch, 256>>>(static_cast<const uint4*>(input),
                                     static_cast<uint4*>(padded), cols / 8);
  if (hipGetLastError() != hipSuccess)
    return false;
  const auto* x = static_cast<const short*>(padded);
  const dim3 grid(batch / 256, rows / 256);
  if (panel)
    DensePanelGemmKernel<true, HalfStore>
        <<<grid, 1024>>>(w, x, out, batch, rows, cols);
  else
    DensePanelGemmKernel<false, HalfStore>
        <<<grid, 1024>>>(w, x, out, batch, rows, cols);
  return hipGetLastError() == hipSuccess;
}

bool DensePanelGemm(const void* w, const void* input, float* out,
                    unsigned batch, unsigned rows, unsigned cols, void* padded,
                    bool panel, float relu_limit, unsigned first_rows) {
  return DensePanelGemmImpl<false>(w, input, out, batch, rows, cols, padded,
                                   panel, relu_limit, first_rows);
}

bool DensePanelGemmHalf(const void* w, const void* input, __half* out,
                        unsigned batch, unsigned rows, unsigned cols,
                        void* padded, bool panel, unsigned first_rows) {
  return DensePanelGemmImpl<true>(w, input, reinterpret_cast<float*>(out),
                                  batch, rows, cols, padded, panel, 0.0F,
                                  first_rows);
}

void LaunchBatchedRMSNormFp16(const float* x, const float* residual,
                              const float* weight, float* sum_out, void* out,
                              std::size_t batch, std::size_t dim, float eps,
                              hipStream_t stream) {
  if (dim == 5120 && residual == nullptr && sum_out == nullptr) {
    HalfNorm5120<<<batch, 256, 0, stream>>>(
        x, weight, static_cast<__half*>(out), eps);
    SUPERROC_CHECK_LAUNCH("HalfNorm5120");
    return;
  }
  HalfNorm<<<batch, 256, 0, stream>>>(x, residual, weight, sum_out,
                                      static_cast<__half*>(out), dim, eps);
  SUPERROC_CHECK_LAUNCH("HalfNorm");
}
void LaunchFloatToFp16(const float* x, void* y, std::size_t n,
                       hipStream_t stream) {
  HalfCast<<<(n + 255) / 256, 256, 0, stream>>>(x, static_cast<__half*>(y), n);
  SUPERROC_CHECK_LAUNCH("HalfCast");
}
// Route Flint's dense (type, m, k) shapes to their fastest
// memcmp-identical tile (microbench work/flintcand/NOTES-g4.md: every tile
// is bit-identical for these shapes). Opt-in with
// SUPERROC_FLINT_DENSE_TILE=1 (read once; default off). Conditions stay
// narrow to Flint's pairs; everything else falls through to today's chain.
bool FlintDenseTileOn() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_FLINT_DENSE_TILE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

template<HalfEpilogue Epilogue, bool HalfStore = false>
void DirectGemm(superroc::core::GgmlType type, const void* w, const void* x,
                float* y, std::size_t batch, std::size_t m, std::size_t k,
                const float* gate, hipStream_t stream, bool allow_short = true) {
  static_assert(!HalfStore || Epilogue == HalfEpilogue::kStore,
                "the half store is only for the plain store epilogue");
  if constexpr (!HalfStore) {
    constexpr auto epi = Epilogue == HalfEpilogue::kSwiGLU ? Epi::SwiGLU
                       : Epilogue == HalfEpilogue::kResidual ? Epi::Residual
                       : Epi::Store;
    if (allow_short && TryQwenShortRows(epi, type, w, nullptr, x, y, batch,
                                        m, k, const_cast<float*>(gate), stream))
      return;
  }
  // The register-resident Q8_0 lane kernel takes the plain store (both
  // widths) and the residual epilogue when its tile fits; every other
  // epilogue and shape keeps the staged kernels below.
  if constexpr (Epilogue == HalfEpilogue::kStore) {
    if (TryQ8LaneGemm(type, w, x, y, HalfStore, batch, m, k, stream)) return;
  } else if constexpr (Epilogue == HalfEpilogue::kResidual) {
    if (TryQ8LaneGemmResidual(type, w, x, y, batch, m, k, stream)) return;
  }
  const auto launch = [&]<superroc::core::GgmlType Type>() {
    // The lane tile for the 27B long prompts: same bits as the large
    // tile below, after the short-rows route above.
    if constexpr (Epilogue == HalfEpilogue::kStore ||
                  Epilogue == HalfEpilogue::kResidual) {
      if constexpr (Type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
                    Type ==
                        superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST) {
        namespace qlane = superroc::models::qwen38_flash_next::rocm;
        const bool fast =
            Type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
        const auto* hx = static_cast<const __half*>(x);
        bool took = false;
        if constexpr (Epilogue == HalfEpilogue::kResidual) {
          took = qlane::QwenFp4LaneResidualGemm(w, hx, y, batch, m, k,
                                                fast, stream);
        } else if constexpr (HalfStore) {
          took = qlane::QwenFp4LaneHalfGemm(
              w, hx, reinterpret_cast<__half*>(y), batch, m, k, fast,
              stream);
        } else {
          took = qlane::QwenFp4LaneStoreGemm(w, hx, y, batch, m, k,
                                             fast, stream);
        }
        if (took) {
          return;
        }
      }
    }
    if constexpr (Epilogue == HalfEpilogue::kStore) {
      // Flint attn k/v (Q8_0/Q5_K, m=512, k=2048=H): today's chain
      // picks the small tile (m<1024); the large tile is 34% faster at
      // batch 2370 and bit-identical. Batch>=1024 keeps today's small tile
      // for short prefills; batch>=8192 takes the medium tile (measured
      // fastest at 11169; in-server batch never exceeds kPromptBatch).
      if (FlintDenseTileOn() && k == 2048 && m == 512 && batch >= 1024 &&
          (Type == superroc::core::GgmlType::kQ8_0 ||
           Type == superroc::core::GgmlType::kQ5_K)) {
        if (batch < 8192) {
          HalfPrefillGemmKernel<256, 256, 8, 4, Type, Epilogue, false, Type,
                                HalfStore>
              <<<dim3((batch + 255) / 256, (m + 255) / 256), 1024, 0,
                 stream>>>(w, static_cast<const short*>(x), y, batch, m, k,
                           nullptr);
          SUPERROC_CHECK_LAUNCH(
              "HalfPrefillGemmKernel<256, 256, 8, 4> G4 flint512");
          return;
        }
        HalfPrefillGemmKernel<64, 128, 2, 4, Type, Epilogue, false, Type,
                              HalfStore>
            <<<dim3((batch + 127) / 128, (m + 63) / 64), 256, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, nullptr);
        SUPERROC_CHECK_LAUNCH(
            "HalfPrefillGemmKernel<64, 128, 2, 4> G4 flint512");
        return;
      }
    }
    // FP4 takes the large KV tile like Q4/Q5/Q6/Q8_0 (bench3:
    // the m=1024 cell misses even for IQ4_XS on the small tile, 1.13-1.27x).
    constexpr bool LargeKvTile = Type == superroc::core::GgmlType::kQ4_K ||
                                 Type == superroc::core::GgmlType::kQ5_K ||
                                 Type == superroc::core::GgmlType::kQ6_K ||
                                 Type == superroc::core::GgmlType::kQ8_0 ||
                                 Type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
                                 Type ==
                                 superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
    const auto large = [&]<bool Full>() {
      HalfPrefillGemmKernel<256, 256, 8, 4, Type, Epilogue, Full, Type,
                            HalfStore>
          <<<dim3((batch + 255) / 256, (m + 255) / 256), 1024, 0, stream>>>(
              w, static_cast<const short*>(x), y, batch, m, k, gate);
      SUPERROC_CHECK_LAUNCH("HalfPrefillGemmKernel<256, 256, 8, 4, Type, Epilogue, Full>");
    };
    if (Epilogue == HalfEpilogue::kSwiGLU || m >= 4096 ||
        // The sums of our 4-bit types start at columns of their own on it
        // (kOwnStart), so where a prompt was cut must not decide for or
        // against it. It costs short passes nothing.
        (LargeKvTile && m >= 1024 &&
         (batch >= 1024 || Type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
          Type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST))) {
      // Only Q4/Q5 benefit from removing the tail checks on complete tiles.
      // Other formats retain the general kernel's better register schedule.
      // FP4 joins the Complete specialization (same full-tile
      // guarantee; FP4-only constexpr, other formats unaffected).
      // It reads four steps of 16 columns at a time without looking for the
      // end of a row.
      if constexpr (Type == superroc::core::GgmlType::kQ4_K ||
                    Type == superroc::core::GgmlType::kQ5_K ||
                    Type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
                    Type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST) {
        if (m % 256 == 0 && batch % 256 == 0 && k % 64 == 0) {
          large.template operator()<true>();
          return;
        }
      }
      large.template operator()<false>();
    } else if constexpr (Epilogue != HalfEpilogue::kSwiGLU) {
      if (m >= 1024) {
        HalfPrefillGemmKernel<64, 128, 2, 4, Type, Epilogue, false, Type,
                              HalfStore>
            <<<dim3((batch + 127) / 128, (m + 63) / 64), 256, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, nullptr);
        SUPERROC_CHECK_LAUNCH("HalfPrefillGemmKernel<64, 128, 2, 4, Type, Epilogue>");
      } else {
        HalfPrefillGemmKernel<32, 64, 2, 2, Type, Epilogue, false, Type,
                              HalfStore>
            <<<dim3((batch + 63) / 64, (m + 31) / 32), 128, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, nullptr);
        SUPERROC_CHECK_LAUNCH("HalfPrefillGemmKernel<32, 64, 2, 2, Type, Epilogue>");
      }
    }
  };
  using superroc::core::GgmlType;
  switch (type) {
    case GgmlType::kQ4_K:
      launch.template operator()<GgmlType::kQ4_K>();
      break;
    case GgmlType::kQ5_K:
      launch.template operator()<GgmlType::kQ5_K>();
      break;
    case GgmlType::kQ6_K:
      launch.template operator()<GgmlType::kQ6_K>();
      break;
    case GgmlType::kIQ4_XS:
      launch.template operator()<GgmlType::kIQ4_XS>();
      break;
    case GgmlType::kIQ4_NL:
      launch.template operator()<GgmlType::kIQ4_NL>();
      break;
    case GgmlType::kQ8_0:
      launch.template operator()<GgmlType::kQ8_0>();
      break;
    case GgmlType::kQ3_K:
      launch.template operator()<GgmlType::kQ3_K>();
      break;
    case GgmlType::kIQ3_S:
      launch.template operator()<GgmlType::kIQ3_S>();
      break;
    // FP4 on the stock F16 route. Round 1 ran the generic
    // DecodeQuantSub16 path and missed the bar (bench3: 1.12-1.29x mix);
    // round 2 vectorizes the FP4 fetch (LoadFp4Half: dword loads + perm-LUT
    // codes, bit-identical to DecodeQuantSub16) and qualifies FP4 for the
    // large KV tile and the Complete specialization. Same LDS/WMMA body and
    // epilogues every other type runs; all FP4-only constexpr branches.
    case GgmlType::kQ4_0_ROCMFP4:
      launch.template operator()<GgmlType::kQ4_0_ROCMFP4>();
      break;
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      launch.template operator()<GgmlType::kQ4_0_ROCMFP4_FAST>();
      break;
    default:
      throw std::runtime_error("unexpected half prefill weight format");
  }
}
void LaunchBatchedQuantGEMMFp16(superroc::core::GgmlType type, const void* w,
                                const void* x, float* y, std::size_t batch,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  DirectGemm<HalfEpilogue::kStore>(type, w, x, y, batch, m, k, nullptr, stream);
}
void LaunchBatchedQuantGEMMFp16Half(superroc::core::GgmlType type,
                                    const void* w, const void* x, __half* y,
                                    std::size_t batch, std::size_t m,
                                    std::size_t k, hipStream_t stream) {
  DirectGemm<HalfEpilogue::kStore, true>(type, w, x,
                                         reinterpret_cast<float*>(y), batch, m,
                                         k, nullptr, stream);
}
void LaunchBatchedQuantGEMMSwiGLUFp16(superroc::core::GgmlType type, const void* w,
                                      const void* x, const float* gate, void* y,
                                      std::size_t batch, std::size_t m,
                                      std::size_t k, hipStream_t stream) {
  DirectGemm<HalfEpilogue::kSwiGLU>(type, w, x, static_cast<float*>(y), batch,
                                    m, k, gate, stream);
}

void LaunchBatchedQuantGEMMResidualFp16(superroc::core::GgmlType type,
                                        const void* w, const void* x,
                                        float* residual, std::size_t batch,
                                        std::size_t m, std::size_t k,
                                        hipStream_t stream) {
  DirectGemm<HalfEpilogue::kResidual>(type, w, x, residual, batch, m, k,
                                      nullptr, stream);
}

bool TryLaunchShortRowsPair(core::GgmlType gate_type, core::GgmlType up_type,
                       const void* w, const void* up, const void* x, void* y,
                       float* scratch, std::size_t batch, std::size_t m,
                       std::size_t k, hipStream_t stream) {
  return gate_type == up_type &&
         TryQwenShortRows(Epi::Pair, gate_type, w, up, x, static_cast<float*>(y),
                          batch, m, k, scratch, stream);
}

bool TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
    superroc::core::GgmlType gate_type, superroc::core::GgmlType up_type,
    const void* gate_weights, const void* up_weights, const void* x, void* y,
    std::size_t batch, std::size_t m, std::size_t k, hipStream_t stream,
    std::size_t cols_limit) {
  // Optional column limit: compute only output columns [0, cols_limit)
  // (a multiple of 128, at most m); the rest of y is not written.
  if (cols_limit != 0 && (cols_limit % 128 != 0 || cols_limit > m)) {
    return false;
  }
  // The lane pair for the 27B gate/up at long prompts: same bits as
  // the pair tile below, after the short-rows pair of the caller.
  if (cols_limit == 0 && gate_type == up_type &&
      (gate_type == superroc::core::GgmlType::kQ4_0_ROCMFP4 ||
       gate_type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST)) {
    namespace qlane = superroc::models::qwen38_flash_next::rocm;
    const bool fast =
        gate_type == superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
    if (qlane::QwenFp4LanePairGemm(
            gate_weights, up_weights, static_cast<const __half*>(x),
            static_cast<__half*>(y), batch, m, k, fast, stream)) {
      return true;
    }
  }
  const auto launch = [&]<superroc::core::GgmlType Type,
                          superroc::core::GgmlType UpType = Type>() {
    const auto tile = [&]<bool Full>() {
      HalfPrefillGemmKernel<256, 256, 8, 4, Type, HalfEpilogue::kGateUp, Full,
                            UpType>
          <<<dim3((batch + 255) / 256,
                  (cols_limit != 0 ? cols_limit : m + 127) / 128),
             1024, 0, stream>>>(
              gate_weights, static_cast<const short*>(x),
              static_cast<float*>(y), batch, m, k, nullptr, up_weights);
      SUPERROC_CHECK_LAUNCH("HalfPrefillGemmKernel");
      return true;
    };
    if constexpr ((Type == superroc::core::GgmlType::kQ4_K ||
                   Type == superroc::core::GgmlType::kQ5_K) &&
                  (UpType == superroc::core::GgmlType::kQ4_K ||
                   UpType == superroc::core::GgmlType::kQ5_K)) {
      if (m % 128 == 0 && batch % 256 == 0 && k % 64 == 0) {
        return tile.template operator()<true>();
      }
    }
    return tile.template operator()<false>();
  };
  using superroc::core::GgmlType;
  // Mixed pairs keep independent row strides and decoders. Qualify each
  // pairing: a shared input alone does not guarantee a faster kernel.
  if (gate_type != up_type) {
    if (gate_type == GgmlType::kQ4_K && up_type == GgmlType::kQ5_K) {
      return launch.template operator()<GgmlType::kQ4_K, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kIQ4_XS &&
               up_type == GgmlType::kQ5_K) {
      return launch.template operator()<GgmlType::kIQ4_XS, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kQ4_K &&
               up_type == GgmlType::kIQ4_XS) {
      return launch.template operator()<GgmlType::kQ4_K, GgmlType::kIQ4_XS>();
    } else if (gate_type == GgmlType::kIQ4_XS &&
               up_type == GgmlType::kQ4_K) {
      return launch.template operator()<GgmlType::kIQ4_XS, GgmlType::kQ4_K>();
    } else if (gate_type == GgmlType::kQ6_K &&
               up_type == GgmlType::kQ5_K) {
      return launch.template operator()<GgmlType::kQ6_K, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kIQ4_XS &&
               up_type == GgmlType::kQ3_K) {
      return launch.template operator()<GgmlType::kIQ4_XS, GgmlType::kQ3_K>();
    } else if (gate_type == GgmlType::kQ3_K &&
               up_type == GgmlType::kIQ4_XS) {
      return launch.template operator()<GgmlType::kQ3_K, GgmlType::kIQ4_XS>();
    } else if (gate_type == GgmlType::kIQ4_NL &&
               up_type == GgmlType::kIQ4_XS) {
      return launch.template operator()<GgmlType::kIQ4_NL, GgmlType::kIQ4_XS>();
    } else if (gate_type == GgmlType::kIQ4_NL &&
               up_type == GgmlType::kQ5_K) {
      return launch.template operator()<GgmlType::kIQ4_NL, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kQ5_K &&
               up_type == GgmlType::kIQ4_NL) {
      return launch.template operator()<GgmlType::kQ5_K, GgmlType::kIQ4_NL>();
    } else {
      return false;
    }
  }
  switch (gate_type) {
    case GgmlType::kQ4_K:
      return launch.template operator()<GgmlType::kQ4_K>();
    case GgmlType::kQ5_K:
      return launch.template operator()<GgmlType::kQ5_K>();
    case GgmlType::kQ6_K:
      return launch.template operator()<GgmlType::kQ6_K>();
    case GgmlType::kIQ4_XS:
      return launch.template operator()<GgmlType::kIQ4_XS>();
    case GgmlType::kQ4_0_ROCMFP4:
      return launch.template operator()<GgmlType::kQ4_0_ROCMFP4>();
    case GgmlType::kQ4_0_ROCMFP4_FAST:
      return launch.template operator()<GgmlType::kQ4_0_ROCMFP4_FAST>();
    default:
      return false;
  }
}

bool RunShortRowsCheck(const ShortRowsEntry& r, const void* w, const void* up,
                       const void* x, float* y, float* scratch, std::size_t n,
                       bool reference, hipStream_t stream) {
  if (!reference)
    return TryQwenShortRows(r.epi, r.type, w, up, x, y, n, r.m, r.k, scratch, stream);
  if (r.epi == Epi::Pair)
    return TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
        r.type, r.type, w, up, x, y, n, r.m, r.k, stream);
  if (r.epi == Epi::Store)
    DirectGemm<HalfEpilogue::kStore>(r.type, w, x, y, n, r.m, r.k, nullptr, stream, false);
  else if (r.epi == Epi::Residual)
    DirectGemm<HalfEpilogue::kResidual>(r.type, w, x, y, n, r.m, r.k, nullptr, stream, false);
  else
    DirectGemm<HalfEpilogue::kSwiGLU>(r.type, w, x, y, n, r.m, r.k, scratch, stream, false);
  return true;
}

}  // namespace superroc::hip
#endif
