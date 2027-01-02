#ifndef SUPERROC_CORE_QUANT_GGML_DEQUANT_HPP_
#define SUPERROC_CORE_QUANT_GGML_DEQUANT_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace superroc::quant {

// Canonical quantized block layouts. These are the authoritative field
// layouts for the dequant/dot paths. Relocated verbatim from the internal
// definitions in ggml_dequant.cpp so the header is the single source of
// truth; field order and byte sizes match the HIP path
// (src/models/qwen/hip/quant_ops.hpp) and the historical per-file copies
// (models/qwen/state.hpp, tests/). Do NOT redefine block_* locally. Sizes are
// static_asserted; this is the layout contract (see the parity test that
// proves field order against the byte-level spec).
#pragma pack(push, 1)
struct block_q4_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};

struct block_q5_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};

struct block_q6_K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};

struct block_q3_K {
  std::uint8_t hmask[32];
  std::uint8_t qs[64];
  std::uint8_t scales[12];
  std::uint16_t d;
};

struct block_q8_K {
  float d;
  std::int8_t qs[256];
  std::int16_t bsums[16];
};

// Q8_0: fp16 scale + 32 int8 quantized values (QK=32).
struct block_q8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};

// MXFP4: one shared E8M0 exponent byte followed by 16 bytes of packed 4-bit
// E2M1 codes (QK=32, 17 bytes). The low nibble of qs[j] is element j and the
// high nibble is element j + 16; codes index kValuesMxfp4, and the block
// value is code * 2^(e - 128) (the codebook is doubled E2M1, hence the half
// step). This is ggml's block_mxfp4 layout.
struct block_mxfp4 {
  std::uint8_t e;
  std::uint8_t qs[16];
};

// NVFP4: four scale bytes (one per group of 16 elements) followed by 32
// bytes of packed 4-bit E2M1 codes (QK=64, 36 bytes). Group s uses scale
// byte d[s]; for j in 0..7, qs[s * 8 + j] holds element s * 16 + j in its
// low nibble and element s * 16 + 8 + j in its high nibble. Codes index
// kValuesMxfp4 and the scale carries a factor of one half (see
// Nvfp4ScaleToFloat). This is the K1 NVFP4 layout.
struct block_nvfp4 {
  std::uint8_t d[4];
  std::uint8_t qs[32];
};

// Q8_0_ROCMFPX: 32 int8 values + UE4M3 exponent scale (QK=32, 33 bytes).
// Load-time repacked to Q8_0; the scale mapping is exact in fp16.
struct block_q8_0_rocmfpx {
  std::int8_t qs[32];
  std::uint8_t e;
};

// Q4_0: fp16 scale + 32 signed 4-bit values packed as 16 bytes (QK=32). The
// low nibble of qs[j] is element j and the high nibble is element j + 16; both
// are unsigned codes biased by 8. This is the standard ggml block_q4_0 layout,
// and it matches the 18-byte row stride QuantizedRowBytes already reports.
struct block_q4_0 {
  std::uint16_t d;
  std::uint8_t qs[16];
};

// Q4_1: fp16 scale + fp16 minimum + 32 unsigned 4-bit codes packed as 16 bytes
// (QK=32). Value = d * code + m; nibble order as Q4_0. ggml block_q4_1, 20
// bytes.
struct block_q4_1 {
  std::uint16_t d;
  std::uint16_t m;
  std::uint8_t qs[16];
};

// Q5_0: fp16 scale + 32 high bits (4 bytes) + 16 bytes of low nibbles (QK=32).
// Element i = nibble_i | (qh bit i << 4), value = d * (code - 16): element j
// (< 16) takes qh bit j, element 16 + j takes qh bit 16 + j -- the layout
// ggml's quantize_row_q5_0_ref writes and dequantize_row_q5_0 reads.
struct block_q5_0 {
  std::uint16_t d;
  std::uint8_t qh[4];
  std::uint8_t qs[16];
};

// Q5_1: fp16 scale + fp16 minimum + 32 high bits (4 bytes) + 16 bytes of
// low nibbles (QK=32, 24 bytes). Element i = nibble_i | (qh bit i << 4),
// value = d * code + m; the qh bit order matches Q5_0. This is ggml's
// block_q5_1 layout (quantize_row_q5_1_ref / dequantize_row_q5_1).
struct block_q5_1 {
  std::uint16_t d;
  std::uint16_t m;
  std::uint8_t qh[4];
  std::uint8_t qs[16];
};

// IQ4_NL: fp16 scale + 32 non-linear 4-bit codebook indices (QK=32). The
// codebook is kValuesIq4Nl; the index nibble order matches Q4_0 (low nibbles
// give the first 16 elements, high nibbles the second 16).
struct block_iq4_nl {
  std::uint16_t d;
  std::uint8_t qs[16];
};

// IQ4_XS: super-block of 256 with eight 6-bit sub-block scales split across
// scales_h (2 high bits each) and scales_l (4 low bits each), plus 128 bytes
// of packed non-linear 4-bit codebook indices.
struct block_iq4_xs {
  std::uint16_t d;
  std::uint16_t scales_h;
  std::uint8_t scales_l[4];
  std::uint8_t qs[128];
};

// IQ3_S: super-block of 256. Each group of 8 elements indexes the 512-entry
// kIq3sGrid table (8 low bits in qs, 1 high bit in qh) and carries a per-group
// sign byte; scales holds two 4-bit sub-block scales per byte.
struct block_iq3_s {
  std::uint16_t d;
  std::uint8_t qs[64];
  std::uint8_t qh[8];
  std::uint8_t signs[32];
  std::uint8_t scales[4];
};

// IQ3_XXS: super-block of 256. The first 64 qs bytes index the 256-entry
// IQ3_XXS grid (four magnitudes each); the last 32 bytes pack eight 32-bit
// scale-and-sign words, one per group of 32 elements.
struct block_iq3_xxs {
  std::uint16_t d;
  std::uint8_t qs[96];
};

// Q2_K: super-block of 256 in sixteen groups of sixteen. Each group carries
// one scale byte (a 4-bit scale and a 4-bit minimum) and sixteen two-bit
// codes; a byte of qs holds four codes, one per two-bit field, and the two
// halves of qs[0..31] and qs[32..63] are the two groups of each quarter.
// Value = d * scale * code - dmin * min. ggml block_q2_K, 84 bytes.
struct block_q2_K {
  std::uint8_t scales[16];
  std::uint8_t qs[64];
  std::uint16_t d;
  std::uint16_t dmin;
};

// IQ2_XXS: super-block of 256. Every group of eight elements is one uint16
// code: the low byte indexes the 256-entry IQ2_XXS grid and the high bits
// hold a seven-bit index into the IQ2 sign table. The fp16 scale d and the
// four top bits of the second code word give the block scale. ggml
// block_iq2_xxs, 66 bytes.
struct block_iq2_xxs {
  std::uint16_t d;
  std::uint16_t qs[32];
};

// IQ2_XS: super-block of 256. Every group of eight elements is one uint16
// code: nine bits index the 512-entry IQ2_XS grid and seven bits index the
// IQ2 sign table. scales holds two four-bit sub-block scales per byte. ggml
// block_iq2_xs, 74 bytes.
struct block_iq2_xs {
  std::uint16_t d;
  std::uint16_t qs[32];
  std::uint8_t scales[8];
};

// IQ2_S: super-block of 256. The first 32 qs bytes index the 1024-entry
// IQ2_S grid (two more bits come from qh), the next 32 qs bytes hold the
// sign bytes, qh holds the high bits of the grid index and scales holds two
// four-bit sub-block scales per byte. ggml block_iq2_s, 82 bytes.
struct block_iq2_s {
  std::uint16_t d;
  std::uint8_t qs[64];
  std::uint8_t qh[8];
  std::uint8_t scales[8];
};

// IQ1_S: super-block of 256. Every group of eight elements is one byte of
// qs plus three bits of the uint16 word qh[ib], together an index into the
// 2048-entry IQ1 grid; the same word carries the block scale (bits 12..14),
// the sign of the delta (bit 15) and the grid high bits. ggml block_iq1_s,
// 50 bytes.
struct block_iq1_s {
  std::uint16_t d;
  std::uint8_t qs[32];
  std::uint16_t qh[8];
};

// IQ1_M: super-block of 256. The fp16 scale is split over the four uint16
// words of scales; the same words carry the eight three-bit sub-block
// scales. Every group of eight elements is one byte of qs plus three bits of
// the byte pair qh[2 * ib], qh[2 * ib + 1], together an index into the
// 2048-entry IQ1 grid and the sign of the delta. ggml block_iq1_m, 56 bytes.
struct block_iq1_m {
  std::uint8_t qs[32];
  std::uint8_t qh[16];
  std::uint8_t scales[8];
};

// Q2_0: fp16 scale + 16 bytes of two-bit codes for 64 weights (QK=64, 18
// bytes). The code of element j is the two bits of qs[j / 4] at the offset
// (j % 4) * 2, and the value is (code - 1) * d. ggml block_q2_0.
struct block_q2_0 {
  std::uint16_t d;
  std::uint8_t qs[16];
};
#pragma pack(pop)

static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 bytes");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");
static_assert(sizeof(block_q3_K) == 110, "block_q3_K must be 110 bytes");
static_assert(sizeof(block_q8_K) == 292, "block_q8_K must be 292 bytes");
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");
static_assert(sizeof(block_mxfp4) == 17, "block_mxfp4 must be 17 bytes");
static_assert(sizeof(block_nvfp4) == 36, "block_nvfp4 must be 36 bytes");
static_assert(sizeof(block_q8_0_rocmfpx) == 33,
              "block_q8_0_rocmfpx must be 33 bytes");
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");
static_assert(sizeof(block_q4_1) == 20, "block_q4_1 must be 20 bytes");
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 must be 22 bytes");
static_assert(sizeof(block_q5_1) == 24, "block_q5_1 must be 24 bytes");
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl must be 18 bytes");
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be 136 bytes");
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s must be 110 bytes");
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs must be 98 bytes");
static_assert(sizeof(block_q2_K) == 84, "block_q2_K must be 84 bytes");
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs must be 66 bytes");
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs must be 74 bytes");
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s must be 82 bytes");
static_assert(sizeof(block_iq1_s) == 50, "block_iq1_s must be 50 bytes");
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m must be 56 bytes");
static_assert(sizeof(block_q2_0) == 18, "block_q2_0 must be 18 bytes");

/// Non-linear 4-bit codebook shared by IQ4_NL and IQ4_XS.
inline constexpr std::int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// E2M1 codebook shared by MXFP4: the sixteen code values, doubled (the
/// block scale carries the remaining factor of one half).
inline constexpr std::int8_t kValuesMxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/// Returns the logical elements represented by one supported quant block, or
/// zero for dense and unsupported storage types.
[[nodiscard]] constexpr std::size_t QuantizedBlockElements(
    core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ4_0:
    case core::GgmlType::kQ4_1:
    case core::GgmlType::kQ5_0:
    case core::GgmlType::kQ5_1:
    case core::GgmlType::kQ8_1:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kQ4_0_ROCMFP4:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS2:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2:
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS3:
    case core::GgmlType::kQ4_0_ROCMFP4_STEPS4:
    case core::GgmlType::kQ4_0_ROCMFP4_FINE:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3:
    case core::GgmlType::kQ4_0_ROCMFP4_FAST_STEPS4:
    case core::GgmlType::kQ5_0_ROCMFP5:
    case core::GgmlType::kMXFP4:
    case core::GgmlType::kQ8_0_ROCMFPX:
      return 32;
    case core::GgmlType::kNVFP4:
    case core::GgmlType::kQ2_0:
      return 64;
    case core::GgmlType::kQ2_K:
    case core::GgmlType::kIQ2_XXS:
    case core::GgmlType::kIQ2_XS:
    case core::GgmlType::kIQ1_S:
    case core::GgmlType::kIQ2_S:
    case core::GgmlType::kIQ1_M:
    case core::GgmlType::kIQ3_XXS:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ3_S:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ8_K:
      return 256;
    default:
      return 0;
  }
}

/// Returns the encoded byte count for one logical quantized row, or zero when
/// the type is not quantized or the element count is not block aligned.
[[nodiscard]] std::size_t QuantizedRowBytes(core::GgmlType type,
                                            std::size_t elements) noexcept;

/// Returns the physical byte count for a tensor with `elements` logical
/// elements, or zero when the format is unsupported/misaligned.
[[nodiscard]] std::size_t EncodedSizeBytes(core::GgmlType type,
                                           std::size_t elements) noexcept;

// Standard 16-bit float helper
float Fp16ToFloat(std::uint16_t h) noexcept;

/// float -> IEEE half, round to nearest even (overflow gives infinity).
[[nodiscard]] std::uint16_t FloatToFp16(float f) noexcept;

/// Quantizes k floats (a multiple of 32) to ggml Q8_0 blocks: a half scale
/// d = max|x| / 127 and 32 signed bytes round(x / d). A value that is not
/// finite is treated as zero.
void QuantizeQ8_0(const float* src, void* dst, std::size_t k) noexcept;

/// Quantizes k floats (a multiple of 32) to ggml Q4_0 blocks: a half scale d
/// and 32 four-bit codes, value = d * (code - 8). The scale is the block's
/// largest-magnitude value over -8, as in ggml's reference quantizer, so that
/// value is stored exactly (to half precision). A value that is not finite
/// is treated as zero.
void QuantizeQ4_0(const float* src, void* dst, std::size_t k) noexcept;

// Dequantize row of Q4_K to float
void DequantizeQ4_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q5_K to float
void DequantizeQ5_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q6_K to float
void DequantizeQ6_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q3_K to float
void DequantizeQ3_K(const void* src, float* dst, std::size_t k);

// Dequantize row of Q8_K to float
void DequantizeQ8_K(const void* src, float* dst, std::size_t k);

// Compute dot product of quantized row with FP32 vector
float DotProductQ4_K(const void* row_data, std::span<const float> vec,
                     std::size_t k);
// Compute dot product of Q5_K quantized row with FP32 vector
float DotProductQ5_K(const void* row_data, std::span<const float> vec,
                     std::size_t k);
float DotProductQ6_K(const void* row_data, std::span<const float> vec,
                     std::size_t k);
float DotProductQ3_K(const void* row_data, std::span<const float> vec,
                     std::size_t k);
float DotProductQ8_K(const void* row_data, std::span<const float> vec,
                     std::size_t k);

// Dequantize row of Q8_0 to float
void DequantizeQ8_0(const void* src, float* dst, std::size_t k);

// Block scale of MXFP4: one E8M0 exponent byte, value 2^(e - 128) with the
// codebook's factor of one half folded in.
float Mxfp4ScaleToFloat(std::uint8_t e) noexcept;

// Dequantize row of MXFP4 to float (k a multiple of 32): elements 0..15 are
// the low nibbles of qs[0..15], elements 16..31 the high nibbles.
void DequantizeMXFP4(const void* src, float* dst, std::size_t k);

// Group scale of NVFP4: one scale byte per group of 16 elements. 0 and
// 0x7F decode to zero; otherwise the byte is an unsigned E4M3-like value
// (4-bit exponent, 3-bit mantissa) at half scale.
float Nvfp4ScaleToFloat(std::uint8_t x) noexcept;

// Dequantize row of NVFP4 to float (k a multiple of 64).
void DequantizeNVFP4(const void* src, float* dst, std::size_t k);

// UE4M3 exponent scale used by Q8_0_ROCMFPX (exact in fp16/fp32).
float Ue4m3ScaleToFloat(std::uint8_t e) noexcept;

// Dequantize row of Q8_0_ROCMFPX to float
void DequantizeQ8_0_ROCMFPX(const void* src, float* dst, std::size_t k);

// Lossless repack of Q8_0_ROCMFPX blocks to Q8_0 blocks.
void RepackQ8_0_ROCMFPXToQ8_0(const void* src, void* dst,
                              std::size_t blocks) noexcept;

// Dequantize row of Q4_0 to float
void DequantizeQ4_0(const void* src, float* dst, std::size_t k);

// Dequantize row of Q4_1 (d * code + m) to float
void DequantizeQ4_1(const void* src, float* dst, std::size_t k);

// Dequantize row of Q5_0 (d * (5-bit code - 16), ggml's qh mapping) to float
void DequantizeQ5_0(const void* src, float* dst, std::size_t k);

// Dequantize row of Q5_1 (d * 5-bit code + m, ggml's qh mapping) to float
void DequantizeQ5_1(const void* src, float* dst, std::size_t k);

// Exact decoded value times the float vector, one accumulation per element,
// in the form DotProductQ8_0 uses. For the CPU oracle only.
float DotProductQ4_0(const void* row_data, std::span<const float> vec,
                     std::size_t k);
float DotProductQ4_1(const void* row_data, std::span<const float> vec,
                     std::size_t k);
float DotProductQ5_0(const void* row_data, std::span<const float> vec,
                     std::size_t k);

// Dequantize row of IQ4_NL to float
void DequantizeIQ4_NL(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ4_XS to float
void DequantizeIQ4_XS(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ3_S to float
void DequantizeIQ3_S(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ3_XXS to float
void DequantizeIQ3_XXS(const void* src, float* dst, std::size_t k);

// Dequantize row of Q2_K to float (k a multiple of 256)
void DequantizeQ2_K(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ2_XXS to float (k a multiple of 256)
void DequantizeIQ2_XXS(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ2_XS to float (k a multiple of 256)
void DequantizeIQ2_XS(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ2_S to float (k a multiple of 256)
void DequantizeIQ2_S(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ1_S to float (k a multiple of 256)
void DequantizeIQ1_S(const void* src, float* dst, std::size_t k);

// Dequantize row of IQ1_M to float (k a multiple of 256)
void DequantizeIQ1_M(const void* src, float* dst, std::size_t k);

// Dequantize row of Q2_0 to float (k a multiple of 64)
void DequantizeQ2_0(const void* src, float* dst, std::size_t k);

// Compute dot product of IQ4_NL quantized row with FP32 vector
float DotProductIQ4_NL(const void* row_data, std::span<const float> vec,
                       std::size_t k);
// Compute dot product of IQ4_XS quantized row with FP32 vector
float DotProductIQ4_XS(const void* row_data, std::span<const float> vec,
                       std::size_t k);
// Compute dot product of IQ3_S quantized row with FP32 vector
float DotProductIQ3_S(const void* row_data, std::span<const float> vec,
                      std::size_t k);
// Compute dot product of IQ3_XXS quantized row with FP32 vector
float DotProductIQ3_XXS(const void* row_data, std::span<const float> vec,
                        std::size_t k);

/// Returns the 512-entry IQ3_S grid table (each entry packs four uint8
/// magnitudes).
[[nodiscard]] const std::uint32_t* Iq3sGrid() noexcept;

/// Returns the 256-entry IQ3_XXS grid table (each entry packs four uint8
/// magnitudes) and the 128-entry IQ2 sign table it shares.
[[nodiscard]] const std::uint32_t* Iq3xxsGrid() noexcept;
[[nodiscard]] const std::uint8_t* Iq2xsSigns() noexcept;

/// Returns the 256-entry IQ2_XXS grid table (each entry packs eight uint8
/// magnitudes).
[[nodiscard]] const std::uint64_t* Iq2xxsGrid() noexcept;

/// Returns the 512-entry IQ2_XS grid table (each entry packs eight uint8
/// magnitudes).
[[nodiscard]] const std::uint64_t* Iq2xsGrid() noexcept;

/// Returns the 1024-entry IQ2_S grid table (each entry packs eight uint8
/// magnitudes).
[[nodiscard]] const std::uint64_t* Iq2sGrid() noexcept;

/// Returns the 2048-entry IQ1 grid table (each entry packs eight int8
/// magnitudes).
[[nodiscard]] const std::uint64_t* Iq1sGrid() noexcept;

/// Returns true when this module has a dequantizer for `type`.
[[nodiscard]] bool CanDequantize(core::GgmlType type) noexcept;

/// Dequantizes one row of `type` into `dst`. Returns false when the type has
/// no dequantizer here or when `k` is not a multiple of the type's block
/// size; `dst` is then untouched.
[[nodiscard]] bool DequantizeRow(core::GgmlType type, const void* src,
                                 float* dst, std::size_t k);

// Compute dot product of Q8_0 quantized row with FP32 vector
float DotProductQ8_0(const void* row_data, std::span<const float> vec,
                     std::size_t k);

// Type 100 is 18 B / 32 with two UE4M3 scales. Type 101 is 17
// B / 32. Type 136 is 18 B / 32 with two fine scales (3 exponent,
// 5 fraction bits); steps are those of set 4.
void DequantizeROCMFP4_Dual(const void* src, float* dst, std::size_t k);
void DequantizeROCMFP4_Fast(const void* src, float* dst, std::size_t k);
void DequantizeROCMFP4_Fine(const void* src, float* dst, std::size_t k);
void DequantizeROCMFP5(const void* src, float* dst, std::size_t k);
float DotProductROCMFP4_Dual(const void* row, std::span<const float> vec,
                             std::size_t k);
float DotProductROCMFP4_Fast(const void* row, std::span<const float> vec,
                             std::size_t k);
float DotProductROCMFP4_Fine(const void* row, std::span<const float> vec,
                             std::size_t k);

}  // namespace superroc::quant

#endif  // SUPERROC_CORE_QUANT_GGML_DEQUANT_HPP_
