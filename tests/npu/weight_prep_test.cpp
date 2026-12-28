// Weights prepared eight columns at a time, on one thread or many, are the
// bytes of a whole slice prepared at once. CPU only.
#include "src/npu/weight_prep.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "src/npu/qwen_codecs.hpp"
#include "src/npu/weight_rows.hpp"

namespace {

int g_failures = 0;

void Check(bool cond, const char* name, int line) {
  if (cond) {
    return;
  }
  ++g_failures;
  std::cerr << "FAIL " << name << " (line " << line << ")\n";
}
#define CHECK(cond) Check((cond), #cond, __LINE__)

class Lcg {
public:
  explicit Lcg(std::uint64_t seed) : state_(seed) {}
  std::uint64_t Next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return state_ >> 11;
  }
  std::uint8_t NextByte() { return static_cast<std::uint8_t>(Next() & 0xFFU); }
  void Fill(std::vector<std::uint8_t>* out) {
    for (auto& byte : *out) {
      byte = NextByte();
    }
  }
  // One float in [-0.5, 0.5].
  float NextFloat() {
    return static_cast<float>(static_cast<double>(Next() & 0xFFFFU) / 65535.0 -
                              0.5);
  }

private:
  std::uint64_t state_;
};

constexpr std::size_t k = 64;  // whole blocks for every covered type

// Fills `rows` storage rows with FINITE values of `type_id`. Random scale
// bits can decode to Inf/NaN, and the block-float encoder is not defined on
// NaN, so the scales are drawn from a finite range instead.
void FillRows(int type_id, std::vector<std::uint8_t>* bytes, std::size_t rows,
              std::size_t row_bytes, Lcg* rng) {
  for (std::size_t r = 0; r < rows; ++r) {
    std::uint8_t* row = bytes->data() + r * row_bytes;
    switch (type_id) {
      case 0: {  // F32
        auto* floats = reinterpret_cast<float*>(row);
        for (std::size_t i = 0; i < k; ++i) {
          floats[i] = rng->NextFloat();
        }
        break;
      }
      case 8: {  // Q8_0: fp16 scale with biased exponent 8 (finite), then
                 // 32 signed bytes per block.
        for (std::size_t b = 0; b < row_bytes; b += 34) {
          const std::uint16_t d =
              static_cast<std::uint16_t>(0x2000U + (rng->Next() & 0x03FFU));
          std::memcpy(row + b, &d, sizeof(d));
          for (std::size_t i = 2; i < 34; ++i) {
            row[b + i] = rng->NextByte();
          }
        }
        break;
      }
      case 100: {  // ROCmFP4 dual: two UE4M3 scales per 18-byte block.
        for (std::size_t b = 0; b < row_bytes; b += 18) {
          for (std::size_t i = 0; i < 16; ++i) {
            row[b + i] = rng->NextByte();
          }
          row[b + 16] = rng->NextByte() & 0x3FU;
          row[b + 17] = rng->NextByte() & 0x3FU;
        }
        break;
      }
      case 101: {  // ROCmFP4 fast: one UE4M3 scale per 17-byte block.
        for (std::size_t b = 0; b < row_bytes; b += 17) {
          for (std::size_t i = 0; i < 16; ++i) {
            row[b + i] = rng->NextByte();
          }
          row[b + 16] = rng->NextByte() & 0x3FU;
        }
        break;
      }
      default:
        std::cerr << "fixture: unsupported type " << type_id << "\n";
        std::exit(1);
    }
  }
}

// The full-transpose reference: dequantise all 1024 rows of the slice into a
// column-major buffer and encode it in one call.
std::vector<std::uint8_t> ReferenceSlice(
    int type_id, const std::vector<std::uint8_t>& weights,
    std::size_t first_row, std::size_t row_bytes) {
  std::vector<float> slice_values(k * superroc::npu::kWeightSliceColumns);
  std::vector<float> row_scratch(k);
  for (std::size_t j = 0; j < superroc::npu::kWeightSliceColumns; ++j) {
    const std::uint8_t* row = weights.data() + (first_row + j) * row_bytes;
    if (!superroc::npu::DequantizeWeightRow(type_id, row, row_scratch.data(),
                                            k)) {
      std::cerr << "reference: dequantise refused type " << type_id << "\n";
      std::exit(1);
    }
    for (std::size_t i = 0; i < k; ++i) {
      slice_values[j * k + i] = row_scratch[i];
    }
  }
  return superroc::npu::EncodeWeights(slice_values.data(), k);
}

void TestChunkedEqualsFullTranspose(int type_id, const char* name,
                                    std::uint64_t seed) {
  const std::size_t row_bytes = superroc::npu::WeightRowBytes(type_id, k);
  CHECK(row_bytes != 0);
  if (row_bytes == 0) {
    return;
  }
  Lcg rng(seed);
  std::vector<std::uint8_t> weights(superroc::npu::kWeightSliceColumns *
                                    row_bytes);
  FillRows(type_id, &weights, superroc::npu::kWeightSliceColumns, row_bytes,
           &rng);

  const std::size_t want_bytes = superroc::npu::PreparedSliceBytes(k);
  CHECK(want_bytes == 1152 * k);
  std::vector<std::uint8_t> got(want_bytes, 0xAA);
  std::vector<float> row_scratch(k);
  std::vector<float> values(k * superroc::npu::kWeightPrepColumns);
  CHECK(superroc::npu::PrepareWeightSliceInto(type_id, weights.data(), 0,
                                              row_bytes, k, row_scratch.data(),
                                              values.data(), got.data()));

  const std::vector<std::uint8_t> want =
      ReferenceSlice(type_id, weights, 0, row_bytes);
  CHECK(want.size() == got.size());
  const bool same = want.size() == got.size() &&
                    std::memcmp(want.data(), got.data(), want.size()) == 0;
  CHECK(same);
  if (!same) {
    std::cerr << "  " << name
              << ": chunked encode differs from full transpose\n";
  }
}

// Three slices of one tensor, prepared one by one and then on the pool: the
// bytes must match exactly.
void TestParallelEqualsSerial(int type_id, const char* name,
                              std::uint64_t seed) {
  const std::size_t row_bytes = superroc::npu::WeightRowBytes(type_id, k);
  CHECK(row_bytes != 0);
  if (row_bytes == 0) {
    return;
  }
  constexpr std::size_t kSlices = 3;
  const std::size_t rows = kSlices * superroc::npu::kWeightSliceColumns;
  Lcg rng(seed);
  std::vector<std::uint8_t> weights(rows * row_bytes);
  FillRows(type_id, &weights, rows, row_bytes, &rng);

  const std::size_t slice_bytes = superroc::npu::PreparedSliceBytes(k);
  std::vector<std::vector<std::uint8_t>> serial(kSlices);
  std::vector<std::vector<std::uint8_t>> pooled(kSlices);
  std::vector<float> row_scratch(k);
  std::vector<float> values(k * superroc::npu::kWeightPrepColumns);
  for (std::size_t s = 0; s < kSlices; ++s) {
    serial[s].assign(slice_bytes, 0);
    pooled[s].assign(slice_bytes, 0);
    CHECK(superroc::npu::PrepareWeightSliceInto(
        type_id, weights.data(), s * superroc::npu::kWeightSliceColumns,
        row_bytes, k, row_scratch.data(), values.data(), serial[s].data()));
  }

  std::vector<superroc::npu::WeightSliceJob> jobs(kSlices);
  for (std::size_t s = 0; s < kSlices; ++s) {
    jobs[s].type_id = type_id;
    jobs[s].weights = weights.data();
    jobs[s].first_row = s * superroc::npu::kWeightSliceColumns;
    jobs[s].row_bytes = row_bytes;
    jobs[s].out = pooled[s].data();
  }
  CHECK(
      superroc::npu::PrepareWeightSlicesParallel(jobs.data(), jobs.size(), k));
  for (std::size_t s = 0; s < kSlices; ++s) {
    const bool same =
        std::memcmp(serial[s].data(), pooled[s].data(), slice_bytes) == 0;
    CHECK(same);
    if (!same) {
      std::cerr << "  " << name << ": pooled slice " << s
                << " differs from serial\n";
    }
  }
}

// An unsupported type is refused and the caller sees false.
void TestUnsupportedRefuses() {
  const std::size_t row_bytes = 32;  // Q4_1-shaped, not stageable
  std::vector<std::uint8_t> weights(superroc::npu::kWeightSliceColumns *
                                    row_bytes);
  Lcg(11).Fill(&weights);
  std::vector<std::uint8_t> out(superroc::npu::PreparedSliceBytes(k), 0x5A);
  std::vector<float> row_scratch(k);
  std::vector<float> values(k * superroc::npu::kWeightPrepColumns);
  CHECK(!superroc::npu::PrepareWeightSliceInto(3, weights.data(), 0, row_bytes,
                                               k, row_scratch.data(),
                                               values.data(), out.data()));
}

}  // namespace

int main() {
  // The pool is min(16, hardware_concurrency), never zero.
  const unsigned threads = superroc::npu::WeightPrepThreads();
  CHECK(threads >= 1);
  CHECK(threads <= 16);

  TestChunkedEqualsFullTranspose(0, "F32", 0xF32F32ULL);
  TestChunkedEqualsFullTranspose(8, "Q8_0", 0x08000800ULL);
  TestChunkedEqualsFullTranspose(100, "Q4_0_ROCMFP4", 0x64006400ULL);
  TestChunkedEqualsFullTranspose(101, "Q4_0_ROCMFP4_FAST", 0x65006500ULL);

  TestParallelEqualsSerial(0, "F32", 0x1111ULL);
  TestParallelEqualsSerial(8, "Q8_0", 0x2222ULL);
  TestParallelEqualsSerial(100, "Q4_0_ROCMFP4", 0x3333ULL);
  TestParallelEqualsSerial(101, "Q4_0_ROCMFP4_FAST", 0x4444ULL);

  TestUnsupportedRefuses();

  if (g_failures != 0) {
    std::cerr << "weight_prep: " << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "WEIGHT_PREP_PASS threads=" << threads << "\n";
  return 0;
}
