#ifndef SUPERROC_CORE_ROCM_FP4_FP4_F16_PREFILL_HPP_
#define SUPERROC_CORE_ROCM_FP4_FP4_F16_PREFILL_HPP_

// The Flash-Next
// FP4->F16 prefill kernels, promoted from
// src/models/qwen38_flash_next/kernels/rocm/{kernels.hpp,fp4_f16.hpp}
// at 1194fea. The kernel and launcher symbol names are UNCHANGED (same
// namespaces) so the HIP fat-binary symdiff shows a pure move; the
// qwen family (src/models/qwen/hip/prefill_chunk.cpp) calls the same
// launchers. (The Flash-Next namespace inside src/core is deliberate
// for symbol stability; the op-registry rename is a follow-up.)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/core/rocm_fp4/grid_tile.hpp"

// FP4 weight decode to F16 for the Flash-Next F16 WMMA GEMMs.
// Shared by the dense FP4 kernel and the routed FP4 kernel.
//
// Types 100 (ROCMFP4, 18-byte blocks, one ue4m3 scale per 16-value half) and
// 101 (ROCMFP4_FAST, 17-byte blocks, one scale per 32-value block). Layout:
// blk[0..15] code bytes, byte i holding element i (low nibble) and element
// i+16 (high nibble); scale at blk[16] (elements 0..15) and, for type 100,
// blk[17] (elements 16..31). Decode (code x ue4m3_half, code 8 = +0,
// e > 0x7e -> 0) matches src/core/rocm_fp4/superroc_fp4_quant.hpp, the CPU
// oracle the exactness test compares against bit-exactly.
//
// Exactness: a code of any step set (fp4_steps.hpp) is at most 20 with at
// most 4 significant bits, the ue4m3 scale has 4: the product has at most 8,
// exactly representable in F16, and its range ([2^-14, 2400]) sits inside
// F16's normal numbers.
//
// The F16 codes of every nibble have a zero low byte, so a code is one table
// byte shifted to the F16 high position; the magic-number trick used for Q8_0
// (CodesToHalves) does NOT apply here (1024 * scale overflows F16). Code 8's
// -0 is normalized to +0 by scaling with hfma(-0, s, +0) = +0 (IEEE RN),
// at the same cost as a multiply.

#include <cstdint>

#include "src/core/rocm_fp4/fp4_steps.hpp"

// Unification: the routed kernel's scalar twins live here
// so this header is the single FP4->F16 decode source. The device-only
// parts are gated for non-HIP translation units (the routed unit test
// compiles as CXX and needs only the scalars).
#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__) || \
    defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define FP4_F16_HAVE_HIP 1
#define FP4_F16_HD __host__ __device__
#include <hip/hip_fp16.h>
#else
#define FP4_F16_HAVE_HIP 0
#define FP4_F16_HD
#endif

namespace superroc::models::qwen38_flash_next::rocm::fp4_f16 {

// ue4m3 scale byte -> F16 bits. Value-identical to superroc_fp4_ue4m3_half:
// e > 0x7e -> +0; exp == 0 -> man * 2^-10 (normal in F16: 2^-10 >> 2^-14);
// else 2^(exp-8) * (1 + man/8).
constexpr std::uint16_t Fp4ScaleByteToHalf(std::uint8_t e,
                                           std::uint32_t half_exponent = 7U) {
  if (e > 0x7e) {
    return 0;
  }
  const unsigned exp = (e >> 3) & 0xF;
  const unsigned man = e & 0x7;
  if (exp == 0) {
    if (man == 0) {
      return 0;
    }
    if (man >= 4) {
      return static_cast<std::uint16_t>((half_exponent << 10) |
                                        ((man & 3u) << 8));
    }
    if (man >= 2) {
      return static_cast<std::uint16_t>(((half_exponent - 1U) << 10) |
                                        ((man & 1u) << 9));
    }
    return static_cast<std::uint16_t>((half_exponent - 2U) << 10);
  }
  return static_cast<std::uint16_t>(((exp + half_exponent) << 10) | (man << 7));
}

// Scalar twins of the device decode (moved here verbatim from the retired
// fp4_f16_routed.hpp, unification; the routed unit test checks them
// against the superroc_fp4 CPU oracle). Callable from host and device.

// Unsigned E4M3 scale byte -> F16 bits. Exact everywhere: normal scales need
// 4 significand bits, subnormals at most 3 after normalizing (F16's exponent
// range covers man*2^-10 as a normal), and 0x7F+ matches the oracle's 0.
FP4_F16_HD inline std::uint16_t Fp4Ue4m3ToHalfU16(std::uint8_t e) {
  if (e > 0x7EU) {
    return 0;
  }
  const std::uint32_t exp = (e >> 3) & 0xFU;
  const std::uint32_t man = e & 7U;
  if (exp == 0) {
    if (man == 0) {
      return 0;
    }
    // man*2^-10 = (1 + f/8) * 2^(l-10), l = floor(log2(man)).
    const std::uint32_t l = man >= 4U ? 2U : (man >= 2U ? 1U : 0U);
    const std::uint32_t man3 = (man - (1U << l)) << (3U - l);
    return static_cast<std::uint16_t>(
        ((l + SUPERROC_FP4_STEPS.half_exponent - 2U) << 10) | (man3 << 7));
  }
  return static_cast<std::uint16_t>(
      ((exp + SUPERROC_FP4_STEPS.half_exponent) << 10) | (man << 7));
}

// One FP4 nibble (low 4 bits) -> signed code biased by +32, scalar twin of
// Fp4NibblesToBiased below. Nibble 8 is +0, like the oracle.
FP4_F16_HD inline std::uint8_t Fp4CodeBiased(std::uint32_t nib) {
  nib &= 0xFU;
  return static_cast<std::uint8_t>(SUPERROC_FP4_STEPS.biased[nib >> 2U] >>
                                   (8U * (nib & 3U)));
}

// Fine scale byte -> F16 bits. Exact against the host fine formula for all
// 256 bytes: byte 1 is 2^-16, the largest 63 * 2^-10, every byte valid.
// Branch-free selects, constant shifts only.
FP4_F16_HD inline std::uint32_t Fp4FineScaleHalfBits(std::uint32_t e) {
  const std::uint32_t x = (e >> 5) & 7U;
  const std::uint32_t f = e & 31U;
  const std::uint32_t normal = ((x + 3U) << 10) | (f << 5);
  const std::uint32_t sub = f << 8;
  const std::uint32_t n47 = 0x0400U | ((f - 4U) << 8);
  const std::uint32_t n815 = 0x0800U | ((f - 8U) << 7);
  const std::uint32_t n1631 = 0x0C00U | ((f - 16U) << 6);
  const std::uint32_t tiny = f == 0U   ? 0U
                             : f < 4U  ? sub
                             : f < 8U  ? n47
                             : f < 16U ? n815
                                       : n1631;
  return x == 0U ? tiny : normal;
}

#if FP4_F16_HAVE_HIP
// One scale byte -> F16 bits, the same values as Fp4ScaleByteToHalf with no
// load and no branch. For exp == 0 the F16 low byte is zero, so the high byte
// comes from an eight-entry byte lookup. Device only.
__device__ __forceinline__ std::uint32_t Fp4ScaleHalfBits(std::uint32_t e) {
  const std::uint32_t exp = (e >> 3) & 0xFU;
  const std::uint32_t man = e & 7U;
  const std::uint32_t tiny =
      __builtin_amdgcn_perm(SUPERROC_FP4_STEPS.half_low[1],
                            SUPERROC_FP4_STEPS.half_low[0], man)
      << 8;
  const std::uint32_t normal =
      ((exp + SUPERROC_FP4_STEPS.half_exponent) << 10) | (man << 7);
  const std::uint32_t bits = exp == 0 ? tiny : normal;
  return e > 0x7EU ? 0U : bits;
}

// One scale byte for both halves of a half2. Device only.
__device__ __forceinline__ __half2 Fp4Scale1(std::uint8_t e) {
  const std::uint32_t bits = Fp4ScaleHalfBits(e);
  return __builtin_bit_cast(__half2, bits | (bits << 16));
}

// Four nibbles (bits [3:0] of each byte of `nib`; upper bits ignored, so the
// caller passes the packed dword for the low half and packed >> 4 for the
// high half) -> the F16 codes of four elements as two half2 bit patterns.
// Pure ALU (3 perms); mirrors the fork's Codebook10 selector order
// (superroc_fp4_wmma.hip fp4_sub16): the mag perm's selector bit 2 picks the
// dword, bits [1:0] the byte, so MAG0 covers mag3 0..3 and MAG1 mag3 4..7.
// The sign (bit 3 of each nibble) shifts to the F16 sign bit and is OR-ed in
// (the dword shift leaves no residue: every byte is 0x00 or 0x08).
// Device only.
__device__ __forceinline__ void Fp4NibblesToCodes(std::uint32_t nib,
                                                  std::uint32_t& c0,
                                                  std::uint32_t& c1) {
  // F16 high bytes of the magnitudes mag3 0..3 and 4..7.
  const std::uint32_t kMag0 = SUPERROC_FP4_STEPS.half[0];
  const std::uint32_t kMag1 = SUPERROC_FP4_STEPS.half[1];
  const std::uint32_t mh =
      __builtin_amdgcn_perm(kMag1, kMag0, nib & 0x07070707u);
  const std::uint32_t hi = mh | ((nib & 0x08080808u) << 4);
  // F16 codes have a zero low byte; interleave with zeros.
  c0 = __builtin_amdgcn_perm(hi, 0u, 0x05010400u);
  c1 = __builtin_amdgcn_perm(hi, 0u, 0x07030602u);
}

// code * scale + 0 for two elements, as one fixed instruction. Every product
// is exact. The added +0 turns a negative zero (code 8, or a negative code
// under a zero scale) into +0, and the matrix instruction returns other low
// bits for the two zeros, so the choice is part of the result. Written as
// __hfma2 it was the compiler's: under fast math some releases drop the +0
// and keep the sign. Host packers of decoded weights follow this rule too
// (q4_ssm86.hpp). Device only.
__device__ __forceinline__ __half2 Fp4ScaleCodes(std::uint32_t codes,
                                                 __half2 scale) {
  __half2 h;
  __asm__("v_pk_fma_f16 %0, %1, %2, 0" : "=v"(h) : "v"(codes), "v"(scale));
  return h;
}

// One full 32-element block: code4 = the 16 code bytes as 4 dwords, s0/s1 =
// the scale bytes (type 101 passes the same byte twice). h[16] comes out in K
// order. Device only.
__device__ __forceinline__ void Fp4DecodeBlock(const std::uint32_t code4[4],
                                               std::uint8_t s0, std::uint8_t s1,
                                               __half2 h[16]) {
  const __half2 sc_lo = Fp4Scale1(s0);
  const __half2 sc_hi = Fp4Scale1(s1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint32_t c0 = 0;
    std::uint32_t c1 = 0;
    Fp4NibblesToCodes(code4[i], c0, c1);
    h[2 * i] = Fp4ScaleCodes(c0, sc_lo);
    h[2 * i + 1] = Fp4ScaleCodes(c1, sc_lo);
    Fp4NibblesToCodes(code4[i] >> 4, c0, c1);
    h[8 + 2 * i] = Fp4ScaleCodes(c0, sc_hi);
    h[8 + 2 * i + 1] = Fp4ScaleCodes(c1, sc_hi);
  }
}

// The same block from its 16 code bytes and the four bytes it ends with (the
// scale bytes are the last two, or the last one for type 101): lo[8] are
// elements 0-15 and hi[8] elements 16-31, two halves a word in K order. Every
// output bit equals Fp4DecodeBlock's. The code table is scaled by 2^7 and the
// scale byte, moved into place, reads as its value times 2^-7, so no exponent
// is rebuilt; scale bytes above 0x7E are zero there and here. Device only.
template<bool kFast>
__device__ __forceinline__ void Fp4DecodeBlockTail(const std::uint32_t code4[4],
                                                   std::uint32_t tail,
                                                   std::uint32_t lo[8],
                                                   std::uint32_t hi[8]) {
  using Short2 = __attribute__((__vector_size__(4))) unsigned short;
  const Short2 y =
      __builtin_bit_cast(
          Short2,
          __builtin_amdgcn_perm(0U, tail, kFast ? 0x030C030CU : 0x030C020CU)) >>
      1;
  std::uint32_t over = 0;  // all ones in the half of a scale above 0x7E
  __asm__("v_pk_ashrrev_i16 %0, 15, %1 op_sel_hi:[0,1]"
          : "=v"(over)
          : "v"(__builtin_bit_cast(std::uint32_t, y + Short2{0x40FF, 0x40FF})));
  std::uint32_t both = __builtin_bit_cast(std::uint32_t, y) & ~over;
  __asm__("" : "+v"(both));
  const __half2 scales = __builtin_bit_cast(__half2, both);
  const __half2 s_lo{scales.x, scales.x};
  const __half2 s_hi{scales.y, scales.y};
  const auto codes = [](std::uint32_t sign, std::uint32_t nib, __half2 scale,
                        std::uint32_t* out) {
    // High bytes of the magnitudes times 2^7 and the set's scale unit.
    const std::uint32_t mag = __builtin_amdgcn_perm(
        SUPERROC_FP4_STEPS.half_tail[1], SUPERROC_FP4_STEPS.half_tail[0],
        nib & 0x07070707U);
    const std::uint32_t high = (sign & 0x80808080U) | (mag & 0x7F7F7F7FU);
    out[0] = __builtin_bit_cast(
        std::uint32_t,
        Fp4ScaleCodes(__builtin_amdgcn_perm(high, 0U, 0x05010400U), scale));
    out[1] = __builtin_bit_cast(
        std::uint32_t,
        Fp4ScaleCodes(__builtin_amdgcn_perm(high, 0U, 0x07030602U), scale));
  };
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    codes(code4[i] << 4, code4[i], s_lo, lo + 2 * i);
    codes(code4[i], code4[i] >> 4, s_hi, hi + 2 * i);
  }
}

// Four nibbles (low 4 bits of each byte of nib) -> four biased code bytes
// (code + 32, matching Fp4CodeBiased). Moved here verbatim from the retired
// fp4_f16_routed.hpp. The fork's Codebook10 shape: two
// 8-entry perm LUTs (sign 0 / sign 1) plus a perm blend on bit 3. The caller
// feeds the bytes to the 1056 magic (0x6400 | q = 1024 + q, minus 1056),
// so the FMA computes code * scale with a zero offset. Device only.
__device__ __forceinline__ std::uint32_t Fp4NibblesToBiased(std::uint32_t nib) {
  // Bytes (little-endian): entries 0-3 then 4-7 of each sign table.
  const std::uint32_t kBias0 = SUPERROC_FP4_STEPS.biased[0];
  const std::uint32_t kBias1 = SUPERROC_FP4_STEPS.biased[1];
  const std::uint32_t kBias2 = SUPERROC_FP4_STEPS.biased[2];
  const std::uint32_t kBias3 = SUPERROC_FP4_STEPS.biased[3];
  const std::uint32_t idx = nib & 0x07070707U;
  const std::uint32_t v_low = __builtin_amdgcn_perm(kBias1, kBias0, idx);
  const std::uint32_t v_high = __builtin_amdgcn_perm(kBias3, kBias2, idx);
  const std::uint32_t mask = 0x03020100U | ((nib & 0x08080808U) >> 1);
  return __builtin_amdgcn_perm(v_high, v_low, mask);
}

// Contracts this header keeps:
// 1. Every decode entry point returns the EXACT value: max_abs against the
//    F32 oracle (superroc_fp4_quant.hpp) is 0 over all 256 scales x 16 codes x
//    both types. The product has <= 8 significant bits (F16 has 11).
// 2. The only permitted difference from the oracle is the sign of zero (+0
//    vs -0), and only for code = +/-0. Tests assert max_abs == 0 AND no
//    non-sign-zero diffs, never bitwise equality.
// 3. fast == true never reads byte 17 (a FAST block's last byte may be the
//    tensor's last byte).
// 4. No table larger than 512 B; no __constant__; perm-based constants only.
// 5. Determinism: no atomics, no cross-lane reductions; K-order staging.

// ue4m3 scale byte -> F32 scale. Value-identical to superroc_fp4_ue4m3_half for
// the int8 route's per-block float scale: e > 0x7e -> +0;
// exp == 0 -> man / 1024; else 2^(exp-8) * (1 + man/8). Host + device.
FP4_F16_HD inline float Fp4ScaleByteToFloat(std::uint8_t e) {
  if (e > 0x7e) {
    return 0.0F;
  }
  const unsigned exp = (e >> 3) & 0xF;
  const unsigned man = e & 0x7;
  if (exp == 0) {
    return static_cast<float>(man) * SUPERROC_FP4_STEPS.low;
  }
  // 2^(exp-8): exp in 1..14 -> -7..6, exact; (8+man)/8 exact.
  unsigned bits =
      ((exp + SUPERROC_FP4_STEPS.float_exponent) << 23) | (man << 20);
  return __builtin_bit_cast(float, bits);
}

// Four nibbles (bits [3:0] of each byte of `nib`; upper bits ignored) ->
// four signed int8 FP4 codes packed little-endian in `out`. Pure ALU
// (3 perms): a magnitude gather, a negated-magnitude gather, and a select
// by the sign bits. Matches superroc_fp4_rocmfp4_code on all 16 nibbles.
// Device only.
__device__ __forceinline__ void Fp4NibblesToInt8(std::uint32_t nib,
                                                 std::uint32_t& out) {
  const std::uint32_t kPos0 = SUPERROC_FP4_STEPS.code[0];  // magnitudes 0..3
  const std::uint32_t kPos1 = SUPERROC_FP4_STEPS.code[1];  // magnitudes 4..7
  const std::uint32_t kNeg0 = SUPERROC_FP4_STEPS.code[2];  // the same, negative
  const std::uint32_t kNeg1 = SUPERROC_FP4_STEPS.code[3];
  const std::uint32_t pos =
      __builtin_amdgcn_perm(kPos1, kPos0, nib & 0x07070707u);
  const std::uint32_t neg =
      __builtin_amdgcn_perm(kNeg1, kNeg0, nib & 0x07070707u);
  // Selector byte i: i for a clear sign bit (second operand = pos),
  // 4+i for a set one (first operand = neg).
  const std::uint32_t sel = 0x03020100u | ((nib & 0x08080808u) >> 1);
  out = __builtin_amdgcn_perm(neg, pos, sel);
}

#endif

}  // namespace superroc::models::qwen38_flash_next::rocm::fp4_f16

namespace superroc::models::qwen38_flash_next::rocm {

// Private full tiles only. HC accepts precisely the four-block PACK63 view.
bool Q4Down91(const void* packed, const void* x, void* y, std::uint32_t batch,
              bool hc, hipStream_t stream);

/// `order` of the launchers below is the launch order (grid_tile.hpp:
/// kTokGroupDefault = the launcher's measured order, 0 = the grid order,
/// n [| kTokGroupUpward] = groups of n token tiles that walk every row tile).
/// Every order gives the same bits.
///
/// W8A8 WMMA GEMM over FP4 FAST weights: the same
/// tiled-Q8 activation side as W8A8Gemm; weights decode to int8 codes plus
/// the ue4m3 block scale. FAST only (fast == false returns false).
bool Fp4Int8Gemm(const void* w, const void* x_tiled, float* out,
                 std::size_t batch, std::size_t m, std::size_t k, bool fast,
                 hipStream_t stream, std::uint32_t order = kTokGroupDefault);

/// The mixer down projection [rows,cols] over FP4 FAST weights with the
/// epilogue of HcDownF16Gemm: SiLU(x / 4), then F16 output. Takes the two
/// mixer shapes, [320,10240] and [256,8192], and at least 96 tokens;
/// anything else launches nothing and returns false.
bool Fp4HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                      std::uint32_t n_tokens, hipStream_t stream,
                      std::uint32_t rows, std::uint32_t cols,
                      std::uint32_t order = kTokGroupDefault);

/// F16 activation rows [batch][k], ROCmFP4 weights (type 100 when fast is
/// false, 101 when true) dequantized to F16 in LDS, F32 accumulation.
/// out is [batch][m]. Same tile plan as DenseF16Gemm, plain row mapping.
/// x_stride: halves from one activation row to the next, a multiple of 8 and
/// at least k; 0 = k. Rows off a 4 or 5 KiB pitch spread over more cache
/// channels. The bits are the same at any stride.
/// Unsupported shapes launch nothing.
bool Fp4DenseF16Gemm(const void* w, const __half* x, float* out,
                     std::size_t batch, std::size_t m, std::size_t k, bool fast,
                     hipStream_t stream, std::uint32_t order = kTokGroupDefault,
                     std::size_t x_stride = 0);

/// The same products as Fp4DenseF16Gemm, rounded to F16 on the way out: a
/// reader of the result takes half the bytes. Only for the shapes of the
/// register-weight tile; false without a launch for all others.
bool Fp4DenseHalfGemm(const void* w, const __half* x, __half* out,
                      std::size_t batch, std::size_t m, std::size_t k,
                      bool fast, hipStream_t stream);

/// Up to this many tokens (128, one block) a pass of Fp4DenseF16Gemm takes the
/// 64-row tile, whatever the shape. The wide tiles make too few groups of one
/// block of tokens: 5,376 rows are 21 groups of 256, and the chip has 40 units.
/// Every tile gives the same bits. SUPERROC_FP4_DENSE_SHORT sets the number, 0
/// leaves the choice to the shape.
std::size_t Fp4DenseShortTokens();

/// True when Fp4DenseF16Gemm launches the register-weight tile
/// (fp4_lane_gemm.inc) for this shape on the current device.
bool Fp4DenseLaneGemmTakes(std::size_t batch, std::size_t m, std::size_t k);

/// The Qwen 27B long-prompt lane route: the 256x128 register-weight
/// tile with the large tile's K order (kOwnStart), bit-identical to
/// the Qwen large tile. It takes products of up to 6,144 columns, and wider
/// ones where the GPU has no IOMMU (gpu_iommu.hpp); SUPERROC_QWEN_FP4_LANE "1"
/// gives it every width, "0" none, a larger number the products of up to that
/// many columns. It takes only shapes the large tile takes today at batch >=
/// 512, m a multiple of 256 (128 for the pair), k a multiple of 256, gfx1151.
/// Types 130/131 arrive as 100/101 (the reader remaps them and selects
/// the step set the decode tables read), so they route the same way.
std::size_t QwenFp4LaneMostColumns();
bool QwenFp4LaneStoreGemm(const void* w, const __half* x, float* y,
                          std::size_t batch, std::size_t m, std::size_t k,
                          bool fast, hipStream_t stream);
bool QwenFp4LaneHalfGemm(const void* w, const __half* x, __half* y,
                         std::size_t batch, std::size_t m, std::size_t k,
                         bool fast, hipStream_t stream);
bool QwenFp4LaneResidualGemm(const void* w, const __half* x, float* y,
                             std::size_t batch, std::size_t m, std::size_t k,
                             bool fast, hipStream_t stream);
bool QwenFp4LanePairGemm(const void* gate, const void* up, const __half* x,
                         __half* y, std::size_t batch, std::size_t m,
                         std::size_t k, bool fast, hipStream_t stream);

/// One product that a pass of few rows takes through the kernels of
/// fp4_short_rows.inc: they read neighbouring blocks of a weight row together,
/// give the bits of the other kernels and need less time.
struct ShortRowsRule {
  /// The function it comes through: Fp4RegWF16Gemm, Fp4RegWUpSwiGLUGemm or
  /// Fp4DenseF16Gemm.
  enum class Entry : std::uint8_t { kRegister, kSwiGlu, kDense, kPacked };
  std::uint32_t m, k;
  Entry entry;
  bool fast;               ///< FAST blocks, else Q8 for packed or regular FP4
  std::uint16_t from, to;  ///< rows of a pass, both included
};

/// Every such product, for the test.
std::vector<ShortRowsRule> Fp4ShortRowsRules();

/// On unless SUPERROC_FP4_SHORT_ROWS is 0. Read once.
bool Fp4ShortRowsOn();

bool TryPackedShortRows(const void* w, const void* x, float* y, std::size_t n,
                        std::size_t m, std::size_t k, bool fast,
                        hipStream_t stream);
void PackedShortReference(const void* w, const void* x, float* y, std::size_t n,
                          std::size_t m, std::size_t k, bool fast,
                          hipStream_t stream);
void W8A8ShortReference(const void* w, const void* x, float* y, std::size_t n,
                        std::size_t m, std::size_t k, hipStream_t stream);

/// Register-weight variant of Fp4DenseF16Gemm on the <256,128,2,8,1>
/// tile (weights decode into registers, activations stage through LDS).
/// Bit-identical to Fp4DenseF16Gemm. Unsupported shapes launch nothing.
bool Fp4RegWF16Gemm(const void* w, const __half* x, float* out,
                    std::size_t batch, std::size_t m, std::size_t k, bool fast,
                    hipStream_t stream, std::uint32_t order = kTokGroupDefault);
/// The launch order it takes for a shape by itself. SUPERROC_FP4_DOWN_PAIRS=1
/// adds kRowTilePairs to that of the 6656 x 19968 product.
std::uint32_t Fp4RegWLaunchOrder(std::size_t batch, std::size_t m,
                                 std::size_t k);

/// The same product with `k` neighbouring input values only, whose first weight
/// `w` points to in a matrix of `row_k` values a row: a part of the sum over
/// all of them. `x` holds the `k` values of every row close together.
bool Fp4RegWF16GemmPart(const void* w, std::size_t row_k, const __half* x,
                        float* out, std::size_t batch, std::size_t m,
                        std::size_t k, bool fast, hipStream_t stream,
                        std::uint32_t order = kTokGroupDefault);

/// Register-weight up projection whose epilogue reads the finished F32
/// gate rows and stores silu(gate) * up as F16 rows [batch][m].
bool Fp4RegWUpSwiGLUGemm(const void* w, const __half* x, const float* gate,
                         __half* out, std::size_t batch, std::size_t m,
                         std::size_t k, bool fast, hipStream_t stream,
                         std::uint32_t order = kTokGroupDefault);

/// microbench hook: run one Fp4DenseF16 tile directly (0 = <256,128,2,8,1>,
/// 1 = <256,128,1,4,2>, 2 = <64,128,2,2,4>, 3 = <128,64,4,4,2>). Returns false
/// for any other tile. Additive; Fp4DenseF16Gemm routing is unchanged.
bool Fp4DenseF16GemmTile(int tile, const void* w, const __half* x, float* out,
                         std::size_t batch, std::size_t m, std::size_t k,
                         bool fast, hipStream_t stream);

/// Fused FP4 SSM projection over split qkv|gate tensors (raw rows to
/// `qkvz`, convolved qkv to `convolved`, tile edges via
/// SsmConvBoundaryKernel). Geometries: (16384,2560,10240) gate type 101,
/// or (12288,2048,8192) both type 100. Wide batches only; else false.
/// fast_qkv/fast_gate: type 101 (17 B) vs type 100 (18 B) per tensor.
/// Split-output FP4 GEMM: rows [h*512, h*512+256)
/// to `q`, rows [h*512+256, h*512+512) to `gate` (the 24-head x d256
/// interleave); q/gate are [batch][m/2]. Exact geometry (m == 12288,
/// k == 2560) and wide batches only; anything else returns false.
bool Fp4SplitF16Gemm(const void* w, const __half* x, float* q, float* gate,
                     std::size_t batch, std::size_t m, std::size_t k, bool fast,
                     hipStream_t stream, std::uint32_t order = kTokGroupDefault,
                     std::size_t x_stride = 0);

/// Register-weight FP4 GEMM with one plain F32 output (no q|gate split):
/// the same tile as Fp4SplitF16Gemm launched with the plain epilogue.
/// Shapes: a positive multiple of 128 tokens, m and k multiples of 256.
/// plain=false selects the kernel's split-store epilogue, which is not a
/// dense output; only plain=true is a valid dense GEMM.
/// order is the GridTile launch order the kernel's trailing argument takes
/// (every order returns the same bits); 1 = the order this launcher passed
/// before the parameter existed.
/// half_out: `out` points to F16 rows, the F32 results rounded once; false is
/// returned where only the F32 kernel takes the shape.
bool Fp4DenseRegF16Gemm(const void* w, const __half* x, float* out,
                        std::uint32_t n_tokens, std::uint32_t m,
                        std::uint32_t k, bool fast, hipStream_t stream,
                        bool plain = true, std::uint32_t order = 1u,
                        std::uint32_t x_stride = 0, bool half_out = false);

bool Fp4SsmF16Gemm(const void* w0, const void* w1, const __half* x,
                   const float* conv_w, const float* history, float* qkvz,
                   float* convolved, std::uint32_t n_tokens, std::uint32_t m,
                   std::uint32_t k, std::uint32_t channels,
                   std::uint32_t kernel, hipStream_t stream,
                   bool fast_qkv = false, bool fast_gate = true,
                   std::uint32_t checkpoint_tokens = 0,
                   std::uint32_t checkpoint2_tokens = 0,
                   std::uint32_t order = kTokGroupDefault);

// Optional SSM projection view. Keep the original launcher ABI.
/// channels_only leaves the columns of `w1` out: `qkvz` keeps its row pitch and
/// somebody else writes them.
bool Fp4SsmF16Gemm78(const void* packed78, const void* w0, const void* w1,
                     const __half* x, const float* conv_w, const float* history,
                     float* qkvz, float* convolved, std::uint32_t n_tokens,
                     std::uint32_t m, std::uint32_t k, std::uint32_t channels,
                     std::uint32_t kernel, hipStream_t stream,
                     bool fast_qkv = false, bool fast_gate = true,
                     std::uint32_t checkpoint_tokens = 0,
                     std::uint32_t checkpoint2_tokens = 0,
                     std::uint32_t order = kTokGroupDefault,
                     std::uint32_t x_stride = 0, bool channels_only = false);

// Occupancy proof hook: every ported
// instantiation must hold >= 2 waves/SIMD. Returns the minimum
// waves/SIMD x100 over all 15 instantiations, or -1 when a HIP query
// fails; writes one line per instantiation into report (truncated to
// report_bytes, always NUL-terminated when report_bytes > 0).
int Fp4F16PrefillMinWavesPerSimd(char* report, std::size_t report_bytes);

}  // namespace superroc::models::qwen38_flash_next::rocm

#endif  // SUPERROC_CORE_ROCM_FP4_FP4_F16_PREFILL_HPP_
