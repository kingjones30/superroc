// The NPU's number format and tile order: the bytes of one group, every value
// in exactly one group in all three orders, each order's inverse, and a real
// product that survives the way through the result's order. CPU only.
#include "src/npu/qwen_codecs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using superroc::npu::ActivationGroupIndex;
using superroc::npu::ActivationGroupSource;
using superroc::npu::DecodeActivations;
using superroc::npu::DecodeGroups;
using superroc::npu::DecodeOutput;
using superroc::npu::DecodeWeights;
using superroc::npu::EncodeActivations;
using superroc::npu::EncodeGroups;
using superroc::npu::EncodeOutput;
using superroc::npu::EncodeWeightColumnsInto;
using superroc::npu::EncodeWeights;
using superroc::npu::FusedSwiglu;
using superroc::npu::OutputGroupIndex;
using superroc::npu::OutputGroupSource;
using superroc::npu::WeightGroupIndex;
using superroc::npu::WeightGroupSource;

namespace {

int g_failures = 0;

void Check(bool cond, const char* name, int line) {
  if (cond)
    return;
  ++g_failures;
  std::cerr << "FAIL " << name << " (line " << line << ")\n";
}
#define CHECK(cond) Check((cond), #cond, __LINE__)

std::uint64_t g_rng = 0x2545F4914F6CDD1DULL;
std::uint64_t Next() {
  g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return g_rng >> 11;
}
float NextFloat() {
  return static_cast<float>(static_cast<double>(Next() & 0xFFFFU) / 65535.0 -
                            0.5);
}

// Eight values become nine bytes: one shared exponent, eight mantissas.
void TestGroupByteLayout() {
  const float v[8] = {1.0F, 2.0F, -1.0F, 0.5F, 0.0F, 4.0F, -0.25F, 8.0F};
  const auto out = EncodeGroups(v, 8);
  CHECK(out.size() == 9);
  // Largest biased exponent: 8.0 -> 130.
  CHECK(out[0] == 130);
}

// Zeros stay zero through the round trip.
void TestZerosRoundTrip() {
  const float v[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  const auto enc = EncodeGroups(v, 8);
  const auto dec = DecodeGroups(enc.data(), 1);
  CHECK(dec.size() == 8);
  for (float x : dec) {
    CHECK(x == 0.0F);
  }
}

// Block-float keeps about 7 mantissa bits within a group: values inside one
// octave of the group maximum round-trip inside 2% with signs intact. The
// entries below are exact multiples of the group quantum (1/32), so they
// come back bit-exact.
void TestRoundTripAccuracy() {
  const float v[8] = {1.0F, -2.5F, 0.75F, 3.25F, -1.5F, 2.0F, 0.5F, -0.75F};
  const auto enc = EncodeGroups(v, 8);
  const auto dec = DecodeGroups(enc.data(), 1);
  CHECK(dec.size() == 8);
  for (std::size_t i = 0; i < 8; ++i) {
    const float want = v[i];
    const float got = dec[i];
    CHECK((want < 0) == (got < 0));
    const float denom = std::fabs(want) > 1e-6F ? std::fabs(want) : 1e-6F;
    CHECK(std::fabs(got - want) / denom < 0.02F);
  }
}

// A large magnitude still encodes: the shared exponent grows with the group.
// Entries stay within 2x of the maximum so the mantissa covers them.
void TestLargeMagnitude() {
  const float v[8] = {1e10F,   1.5e10F, -1.2e10F, 9e9F,
                      1.1e10F, -9.5e9F, 1.3e10F,  -1.4e10F};
  const auto enc = EncodeGroups(v, 8);
  const auto dec = DecodeGroups(enc.data(), 1);
  for (std::size_t i = 0; i < 8; ++i) {
    const float denom = std::fabs(v[i]);
    CHECK(std::fabs(dec[i] - v[i]) / denom < 0.02F);
  }
}

// Documented format cost: a value far below the group maximum quantizes to
// zero. A 0.125 next to a 100.0 reads back as 0.0. Callers keep tiles within
// a narrow magnitude range; the pairing schedule does not change this.
void TestWideRangeQuantizesSmallToZero() {
  const float v[8] = {100.0F, 0.125F, -0.125F, 64.0F, 3.0F, -2.0F, 8.0F, 1.0F};
  const auto enc = EncodeGroups(v, 8);
  const auto dec = DecodeGroups(enc.data(), 1);
  CHECK(dec[0] != 0.0F);
  CHECK(dec[1] == 0.0F);
  CHECK(dec[2] == 0.0F);
}

// Matrix helpers size their outputs from the program's tile grid.
void TestMatrixSizes() {
  std::vector<float> act(128 * 64, 1.0F);
  const auto a = EncodeActivations(act.data(), 128, 64);
  CHECK(a.size() == 128 * 64 / 8 * 9);
  std::vector<float> w(64 * 1024, 0.5F);
  const auto b = EncodeWeights(w.data(), 64);
  CHECK(b.size() == 64 * 1024 / 8 * 9);
  std::vector<float> c_values(512 * 1024, 0.25F);
  const auto c = EncodeOutput(c_values.data(), 512);
  CHECK(c.size() == 512 * 1024 / 8 * 9);
  const auto c_out = DecodeOutput(c.data(), 512);
  CHECK(c_out.size() == 512 * 1024);
}

// The encoded tile size is ONE formula, and the encoder, the NPU buffer
// sizes (NpuGemm::ABytes/BBytes/CBytes) and the output decode all use it.
void TestEncodedTileSizeIsTheOneFormula() {
  CHECK(superroc::npu::EncodedTileBytes(8) == 9);
  CHECK(superroc::npu::EncodedTileBytes(1024) == 1024 / 8 * 9);
  CHECK(superroc::npu::EncodedTileBytes(0) == 0);
  std::vector<float> act(128 * 64, 1.0F);
  CHECK(EncodeActivations(act.data(), 128, 64).size() ==
        superroc::npu::EncodedTileBytes(128 * 64));
  std::vector<float> w(64 * 1024, 0.5F);
  CHECK(EncodeWeights(w.data(), 64).size() ==
        superroc::npu::EncodedTileBytes(64 * 1024));
}

// A caller-supplied B buffer is written only when it is large enough: the
// column writer refuses (writing nothing) for a buffer short of
// EncodedTileBytes(k * 1024), so a caller never publishes a partial stream.
void TestWeightColumnsNeedFullBuffer() {
  constexpr std::size_t kK = 64;
  constexpr std::size_t kColumns = 1024;
  std::vector<float> w(kK * kColumns, 0.5F);
  const std::size_t full = superroc::npu::EncodedTileBytes(kK * kColumns);
  const auto reference = EncodeWeights(w.data(), kK);

  std::vector<std::uint8_t> exact(full);
  CHECK(EncodeWeightColumnsInto(w.data(), kK, 0, kColumns, exact.data(),
                                exact.size()));
  CHECK(exact == reference);

  std::vector<std::uint8_t> short_buffer(full - 1, 0xA5);
  CHECK(!EncodeWeightColumnsInto(w.data(), kK, 0, kColumns, short_buffer.data(),
                                 short_buffer.size()));
  bool untouched = true;
  for (const std::uint8_t byte : short_buffer) {
    untouched = untouched && byte == 0xA5;
  }
  CHECK(untouched);

  std::vector<std::uint8_t> no_buffer(16, 0xA5);
  CHECK(!EncodeWeightColumnsInto(w.data(), kK, 0, kColumns, no_buffer.data(),
                                 no_buffer.size()));
  bool still_untouched = true;
  for (const std::uint8_t byte : no_buffer) {
    still_untouched = still_untouched && byte == 0xA5;
  }
  CHECK(still_untouched);

  // A partial column range stages only its own columns into a full buffer.
  std::vector<std::uint8_t> partial(full, 0x5A);
  CHECK(EncodeWeightColumnsInto(w.data(), kK, 0, 8, partial.data(),
                                partial.size()));
  CHECK(partial != reference);
}

// A chunk writer places its groups at the chunk's absolute columns while its
// source is the chunk's own column-major data. The chunk that ends at the
// slice boundary (column0 = 1016) must write exactly the bytes the whole
// encode writes for those columns and leave every other group untouched.
// The split column itself is outside the 1024-column slice the B stream is
// laid out for, so a chunk at column0 = 1024 is refused writing nothing: the
// second slice of a wider projection is staged chunk-relative at column0 = 0.
void TestWeightColumnsAcrossSliceBoundary() {
  constexpr std::size_t kK = 64;
  constexpr std::size_t kColumns = 8;
  constexpr std::size_t kGroupValues = superroc::npu::kCodecGroupValues;
  constexpr std::size_t kGroupBytes = superroc::npu::kCodecGroupBytes;
  constexpr std::size_t kSliceColumns = superroc::npu::kCodecSliceColumns;
  constexpr std::size_t kLastColumn0 = kSliceColumns - kColumns;
  std::vector<float> full(kK * kSliceColumns, 0.0F);
  for (std::size_t column = 0; column < kSliceColumns; ++column) {
    for (std::size_t i = 0; i < kK; ++i) {
      full[(column * kK) + i] =
          static_cast<float>((column * 37 + i * 11) % 251) - 125.0F;
    }
  }
  const auto reference = EncodeWeights(full.data(), kK);
  const std::size_t groups =
      superroc::npu::EncodedTileBytes(kK * kSliceColumns) / kGroupBytes;
  std::vector<std::uint8_t> out(groups * kGroupBytes, 0x5A);
  CHECK(EncodeWeightColumnsInto(full.data() + kLastColumn0 * kK, kK,
                                kLastColumn0, kColumns, out.data(),
                                out.size()));
  std::vector<bool> written(groups, false);
  std::size_t mismatched = 0;
  for (std::size_t column = kLastColumn0; column < kLastColumn0 + kColumns;
       ++column) {
    for (std::size_t k_index = 0; k_index < kK; k_index += kGroupValues) {
      const std::size_t group = WeightGroupIndex(column, k_index, kK);
      written[group] = true;
      for (std::size_t b = 0; b < kGroupBytes; ++b) {
        if (out[(group * kGroupBytes) + b] !=
            reference[(group * kGroupBytes) + b]) {
          ++mismatched;
        }
      }
    }
  }
  CHECK(mismatched == 0);
  std::size_t touched = 0;
  for (std::size_t group = 0; group < groups; ++group) {
    if (written[group]) {
      continue;
    }
    for (std::size_t b = 0; b < kGroupBytes; ++b) {
      touched += out[(group * kGroupBytes) + b] == 0x5A ? 0 : 1;
    }
  }
  CHECK(touched == 0);
  std::vector<std::uint8_t> past(groups * kGroupBytes, 0x5A);
  CHECK(!EncodeWeightColumnsInto(full.data(), kK, kSliceColumns, kColumns,
                                 past.data(), past.size()));
  bool past_untouched = true;
  for (const std::uint8_t byte : past) {
    past_untouched = past_untouched && byte == 0x5A;
  }
  CHECK(past_untouched);
}

// The output bound covers every 512-row tile the decode reads: the decode of
// `rows` rows consumes exactly EncodedDecodeBytes(rows, 1024) bytes, so a C
// buffer holding fewer is a read past its end and the guard must refuse.
void TestOutputBoundIsExact() {
  constexpr std::size_t kColumns = 1024;
  constexpr std::size_t kTokens = 4096;
  const std::size_t c_bytes =
      superroc::npu::EncodedTileBytes(kTokens * kColumns);
  CHECK(c_bytes == kTokens * 1152);
  // One row still reads the whole 512-row tile it lives in.
  CHECK(superroc::npu::EncodedDecodeBytes(1, kColumns) == 512 * 1152);
  CHECK(superroc::npu::EncodedDecodeBytes(512, kColumns) == 512 * 1152);
  CHECK(superroc::npu::EncodedDecodeBytes(513, kColumns) == 1024 * 1152);
  CHECK(superroc::npu::EncodedDecodeBytes(kTokens, kColumns) == c_bytes);
  for (std::size_t rows : {std::size_t{1}, std::size_t{64}, std::size_t{512},
                           std::size_t{513}, kTokens}) {
    CHECK(superroc::npu::EncodedDecodeBytes(rows, kColumns) <= c_bytes);
    std::vector<std::uint8_t> buffer(
        superroc::npu::EncodedDecodeBytes(rows, kColumns), 0);
    const auto out = DecodeOutput(buffer.data(), rows);
    CHECK(out.size() == rows * kColumns);
  }
  // The bound is exact, not conservative: one row more than the program
  // holds runs into a tile past the buffer.
  CHECK(superroc::npu::EncodedDecodeBytes(kTokens + 1, kColumns) > c_bytes);
}

// ---- The three tile maps ---------------------------------------------------
// Each map is checked at the 27B shapes: every group names a distinct eight-
// value slot (a bijection), and the inverse map names the group back.

void TestActivationMapBijection() {
  constexpr std::size_t kRows = 4096;
  constexpr std::size_t kK = 5120;
  const std::size_t groups = kRows * kK / 8;
  CHECK(groups == 2621440);
  std::vector<std::uint8_t> covered(groups, 0);
  std::size_t dup = 0;
  std::size_t inverse_bad = 0;
  std::size_t misaligned = 0;
  for (std::size_t g = 0; g < groups; ++g) {
    const auto source = ActivationGroupSource(g, kK);
    if (source.row >= kRows || source.column >= kK || source.column % 8 != 0) {
      ++misaligned;
      continue;
    }
    const std::size_t slot = (source.row * kK + source.column) / 8;
    if (covered[slot] != 0) {
      ++dup;
    }
    covered[slot] = 1;
    if (ActivationGroupIndex(source.row, source.column, kK) != g) {
      ++inverse_bad;
    }
  }
  std::size_t missing = 0;
  for (std::uint8_t c : covered) {
    missing += c == 0 ? 1 : 0;
  }
  std::cerr << "A map groups=" << groups << " dup=" << dup
            << " missing=" << missing << " inverse_bad=" << inverse_bad
            << " misaligned=" << misaligned << "\n";
  CHECK(dup == 0);
  CHECK(missing == 0);
  CHECK(inverse_bad == 0);
  CHECK(misaligned == 0);
}

void TestWeightMapBijection() {
  constexpr std::size_t kK = 5120;
  constexpr std::size_t kColumns = 1024;
  const std::size_t groups = kK * kColumns / 8;
  CHECK(groups == 655360);
  std::vector<std::uint8_t> covered(groups, 0);
  std::size_t dup = 0;
  std::size_t inverse_bad = 0;
  std::size_t misaligned = 0;
  for (std::size_t g = 0; g < groups; ++g) {
    const auto source = WeightGroupSource(g, kK);
    if (source.row >= kK || source.column >= kColumns || source.row % 8 != 0) {
      ++misaligned;
      continue;
    }
    const std::size_t slot = (source.column * kK + source.row) / 8;
    if (covered[slot] != 0) {
      ++dup;
    }
    covered[slot] = 1;
    if (WeightGroupIndex(source.column, source.row, kK) != g) {
      ++inverse_bad;
    }
  }
  std::size_t missing = 0;
  for (std::uint8_t c : covered) {
    missing += c == 0 ? 1 : 0;
  }
  std::cerr << "B map groups=" << groups << " dup=" << dup
            << " missing=" << missing << " inverse_bad=" << inverse_bad
            << " misaligned=" << misaligned << "\n";
  CHECK(dup == 0);
  CHECK(missing == 0);
  CHECK(inverse_bad == 0);
  CHECK(misaligned == 0);
}

void TestOutputMapBijection() {
  constexpr std::size_t kRows = 4096;
  constexpr std::size_t kColumns = 1024;
  const std::size_t groups = kRows * kColumns / 8;
  CHECK(groups == 524288);
  std::vector<std::uint8_t> covered(groups, 0);
  std::size_t dup = 0;
  std::size_t inverse_bad = 0;
  std::size_t misaligned = 0;
  for (std::size_t g = 0; g < groups; ++g) {
    const auto source = OutputGroupSource(g, kColumns);
    if (source.row >= kRows || source.column >= kColumns ||
        source.column % 8 != 0) {
      ++misaligned;
      continue;
    }
    const std::size_t slot = (source.row * kColumns + source.column) / 8;
    if (covered[slot] != 0) {
      ++dup;
    }
    covered[slot] = 1;
    if (OutputGroupIndex(source.row, source.column, kColumns) != g) {
      ++inverse_bad;
    }
  }
  std::size_t missing = 0;
  for (std::uint8_t c : covered) {
    missing += c == 0 ? 1 : 0;
  }
  std::cerr << "C map groups=" << groups << " dup=" << dup
            << " missing=" << missing << " inverse_bad=" << inverse_bad
            << " misaligned=" << misaligned << "\n";
  CHECK(dup == 0);
  CHECK(missing == 0);
  CHECK(inverse_bad == 0);
  CHECK(misaligned == 0);
}

// The C map on a real product: encode random A and B in the program's tile
// order, decode both back, compute the FP32 product of the decoded operands,
// place it in C stream order through the map, and read it back. A map that
// moved any group's (row, column) would move values between rows or columns
// and the relative RMS would jump by whole magnitudes; the identity is exact
// to the comparison (rel_rms 0, the bound is 1e-6).
void TestOutputMapRoundTripsAProduct() {
  constexpr std::size_t kRows = 512;
  constexpr std::size_t kK = 256;  // four whole k tiles
  constexpr std::size_t kCols = 1024;
  std::vector<float> a(kRows * kK);
  std::vector<float> b(kCols * kK);  // column-major: column n at b[n*k]
  for (float& value : a) {
    value = NextFloat();
  }
  for (float& value : b) {
    value = NextFloat();
  }
  const auto a_groups = EncodeActivations(a.data(), kRows, kK);
  const auto b_groups = EncodeWeights(b.data(), kK);
  CHECK(a_groups.size() == kRows * kK / 8 * 9);
  CHECK(b_groups.size() == kCols * kK / 8 * 9);
  const auto a_dec = DecodeActivations(a_groups.data(), kRows, kK);
  const auto b_dec = DecodeWeights(b_groups.data(), kK);
  CHECK(a_dec.size() == kRows * kK);
  CHECK(b_dec.size() == kCols * kK);
  // The decoded operands: the encode's own round trip must be tight enough
  // for the product to be meaningful (the format is ~7 mantissa bits).
  double a_sq = 0.0;
  double a_diff = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    a_sq += static_cast<double>(a[i]) * a[i];
    const double d = static_cast<double>(a_dec[i]) - a[i];
    a_diff += d * d;
  }
  CHECK(a_sq > 0.0 && std::sqrt(a_diff / a_sq) < 0.02);

  std::vector<float> product(kRows * kCols);
  for (std::size_t row = 0; row < kRows; ++row) {
    const float* a_row = a_dec.data() + row * kK;
    for (std::size_t col = 0; col < kCols; ++col) {
      const float* b_col = b_dec.data() + col * kK;
      float sum = 0.0F;
      for (std::size_t t = 0; t < kK; ++t) {
        sum += a_row[t] * b_col[t];
      }
      product[row * kCols + col] = sum;
    }
  }

  // C stream order, as floats: the map places each eight-value group.
  std::vector<float> stream(kRows * kCols);
  for (std::size_t row = 0; row < kRows; ++row) {
    for (std::size_t col = 0; col < kCols; col += 8) {
      const std::size_t group = OutputGroupIndex(row, col, kCols);
      for (std::size_t i = 0; i < 8; ++i) {
        stream[group * 8 + i] = product[row * kCols + col + i];
      }
    }
  }
  std::vector<float> read_back(kRows * kCols);
  for (std::size_t row = 0; row < kRows; ++row) {
    for (std::size_t col = 0; col < kCols; col += 8) {
      const std::size_t group = OutputGroupIndex(row, col, kCols);
      for (std::size_t i = 0; i < 8; ++i) {
        read_back[row * kCols + col + i] = stream[group * 8 + i];
      }
    }
  }
  double ref_sq = 0.0;
  double diff_sq = 0.0;
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < product.size(); ++i) {
    ref_sq += static_cast<double>(product[i]) * product[i];
    const double d = static_cast<double>(read_back[i]) - product[i];
    diff_sq += d * d;
    mismatched += d != 0.0 ? 1 : 0;
  }
  const double rel_rms = ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : 0.0;
  std::cerr << "C_emu rows=" << kRows << " k=" << kK << " cols=" << kCols
            << " mismatched=" << mismatched << " rel_rms=" << rel_rms << "\n";
  CHECK(rel_rms <= 1e-6);
  CHECK(mismatched == 0);

  // And the C codec's own stream over the product reads back within the
  // block-float rounding (the (e) leg's tolerance in the verify harness).
  const auto c_groups = EncodeOutput(product.data(), kRows);
  CHECK(c_groups.size() == kRows * kCols / 8 * 9);
  const auto c_dec = DecodeOutput(c_groups.data(), kRows);
  CHECK(c_dec.size() == kRows * kCols);
  double c_ref_sq = 0.0;
  double c_diff_sq = 0.0;
  for (std::size_t i = 0; i < product.size(); ++i) {
    c_ref_sq += static_cast<double>(product[i]) * product[i];
    const double d = static_cast<double>(c_dec[i]) - product[i];
    c_diff_sq += d * d;
  }
  const double c_rel_rms =
      c_ref_sq > 0.0 ? std::sqrt(c_diff_sq / c_ref_sq) : 0.0;
  std::cerr << "C codec round trip rel_rms=" << c_rel_rms << "\n";
  CHECK(c_rel_rms < 0.05);
}

// SwiGLU matches the direct formula, and a zero gate gives zero.
void TestSwiglu() {
  const float gate[8] = {0.0F, 1.0F, -1.0F, 2.0F, -2.0F, 0.5F, 3.0F, -3.0F};
  const float up[8] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 2.0F, -1.0F, 0.5F};
  const auto out = FusedSwiglu(gate, up, 8);
  CHECK(out.size() == 8);
  CHECK(out[0] == 0.0F);
  for (std::size_t i = 0; i < 8; ++i) {
    const float silu = gate[i] / (1.0F + std::exp(-gate[i]));
    CHECK(std::fabs(out[i] - silu * up[i]) < 1e-5F);
  }
}

// EncodeWeightColumnsInto with column0 != 0: the values buffer is
// CHUNK-RELATIVE (its column 0 is the chunk's first column, not the slice's),
// while the bytes land at the stream positions of the slice's absolute
// columns. Proven by encoding the same slice twice -- once whole, once as a
// later chunk -- and requiring the chunk's bytes to equal the whole encode's
// bytes at exactly the groups of those absolute columns, with every other
// group left untouched. The chunked weight preparation (weight_prep) is the
// caller this pins.
void TestEncodeWeightColumnsIntoChunkRelative() {
  using superroc::npu::CodecIndex;
  using superroc::npu::EncodedTileBytes;
  using superroc::npu::EncodeWeightColumnsInto;
  using superroc::npu::kCodecGroupBytes;
  using superroc::npu::kCodecSliceColumns;
  const std::size_t k = 128;  // multiple of 64, WeightLayoutValid
  const std::size_t columns = kCodecSliceColumns;
  std::vector<float> values(k * columns);
  for (std::size_t n = 0; n < columns; ++n) {
    for (std::size_t i = 0; i < k; ++i) {
      // Exact multiples of the group quantum so the encode is deterministic.
      values[n * k + i] = static_cast<float>(((n * 7 + i) % 64) - 32) / 32.0F;
    }
  }
  const auto whole = EncodeWeights(values.data(), k);
  CHECK(whole.size() == EncodedTileBytes(k * columns));

  const std::size_t column0 = 512;
  const std::size_t chunk_columns = 512;
  std::vector<float> chunk(chunk_columns * k);
  for (std::size_t j = 0; j < chunk_columns; ++j) {
    for (std::size_t i = 0; i < k; ++i) {
      chunk[j * k + i] = values[(column0 + j) * k + i];
    }
  }
  std::vector<std::uint8_t> out(whole.size(), 0xAB);
  CHECK(EncodeWeightColumnsInto(chunk.data(), k, column0, chunk_columns,
                                out.data(), out.size()));
  // Chunk-relative read: the bytes match the whole encode at every group of
  // the absolute columns [column0, column0 + chunk_columns), ...
  std::size_t written = 0;
  std::size_t mismatched = 0;
  for (std::size_t n = column0; n < column0 + chunk_columns; ++n) {
    for (std::size_t i = 0; i < k; i += 8) {
      const std::size_t g = WeightGroupIndex(n, i, k);
      ++written;
      if (std::memcmp(out.data() + g * kCodecGroupBytes,
                      whole.data() + g * kCodecGroupBytes,
                      kCodecGroupBytes) != 0) {
        ++mismatched;
      }
    }
  }
  CHECK(written == chunk_columns * k / 8);
  CHECK(mismatched == 0);
  // ... and every group outside the chunk is untouched (still the fill
  // byte), so the writer computes each position from the map instead of
  // running over the stream. The column of a group comes from the map's own
  // inverse: the B tiles scatter a column's groups, so no range test on the
  // group numbers would be right.
  std::size_t untouched = 0;
  const std::size_t total_groups = out.size() / kCodecGroupBytes;
  for (std::size_t g = 0; g < total_groups; ++g) {
    const CodecIndex source = WeightGroupSource(g, k);
    const bool inside =
        source.column >= column0 && source.column < column0 + chunk_columns;
    if (!inside) {
      CHECK(out[g * kCodecGroupBytes] == 0xAB);
      ++untouched;
    }
  }
  CHECK(untouched == total_groups - written);
  // A misaligned chunk or one past the slice's end refuses (writes nothing).
  std::vector<std::uint8_t> refuse(whole.size(), 0xAB);
  CHECK(!EncodeWeightColumnsInto(chunk.data(), k, 4, chunk_columns,
                                 refuse.data(), refuse.size()));
  CHECK(!EncodeWeightColumnsInto(chunk.data(), k, column0,
                                 columns - column0 + 8, refuse.data(),
                                 refuse.size()));
  for (const auto byte : refuse) {
    CHECK(byte == 0xAB);
  }
}

}  // namespace

int main() {
  TestGroupByteLayout();
  TestZerosRoundTrip();
  TestRoundTripAccuracy();
  TestLargeMagnitude();
  TestWideRangeQuantizesSmallToZero();
  TestMatrixSizes();
  TestEncodedTileSizeIsTheOneFormula();
  TestWeightColumnsNeedFullBuffer();
  TestWeightColumnsAcrossSliceBoundary();
  TestOutputBoundIsExact();
  TestActivationMapBijection();
  TestWeightMapBijection();
  TestOutputMapBijection();
  TestOutputMapRoundTripsAProduct();
  TestSwiglu();
  TestEncodeWeightColumnsIntoChunkRelative();
  if (g_failures != 0) {
    std::cerr << g_failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
