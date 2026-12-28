// Our weights as the NPU's cores decode them: the packer's blocks go through
// the core's own source (tools/npu/array4/kernel/decode_codes.h, compiled for
// the processor) and must give the block-float tiles of the engine's own
// reader. CPU only.
//
// The decoder in this build is for one step set (SUPERROC_STEP_SET, 1 if
// left out); the test makes it the host's set too and checks that set. Build
// it once per set, as tools/npu/array4/build.sh builds one image per set.
#include "src/npu/level_blocks.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

#include "decode_codes.h"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"

namespace {

using superroc::core::GgmlType;
int failures = 0;

#define CHECK(cond)                                              \
  do {                                                           \
    if (!(cond)) {                                               \
      ++failures;                                                \
      std::cerr << "FAIL " #cond " (line " << __LINE__ << ")\n"; \
    }                                                            \
  } while (false)

// Every scale byte and every code in turn, then random ones.
std::vector<std::uint8_t> Weights(std::size_t rows, std::size_t columns) {
  std::vector<std::uint8_t> out(rows * columns / 32 * 17);
  std::uint64_t state = 7;
  for (std::size_t i = 0; i < out.size(); ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    out[i] = static_cast<std::uint8_t>(state >> 33);
    if (i % 17 == 16 && i / 17 < 256)
      out[i] = static_cast<std::uint8_t>(i / 17);
  }
  return out;
}

// The tiles the core makes of `blocks` against the reader's numbers.
void CheckTiles(const std::vector<float>& exact,
                const std::vector<std::uint8_t>& blocks, std::size_t rows,
                std::size_t columns) {
  std::size_t wrong = 0;
  std::size_t nonzero = 0;
  std::vector<std::uint8_t> tiles(4608);
  alignas(64) std::array<bfloat16, 512> table;
  for (std::size_t pair = 0; pair < rows / 64; ++pair) {
    for (std::size_t slice = 0; slice < columns / 256; ++slice) {
      for (std::size_t half = 0; half < 4; ++half) {
        const std::size_t below = half / 2;
        const std::size_t kh = half % 2;
        const std::uint8_t* block =
            blocks.data() +
            ((pair * (columns / 256) + slice) * 2 + below) * 4736;
        dq_half2(tiles.data(), block, static_cast<int>(kh), table.data());
        for (std::size_t tile = 0; tile < 64; ++tile) {
          aie::accum<accfloat, 64> want;
          for (std::size_t lane = 0; lane < 64; ++lane) {
            const std::size_t row =
                pair * 64 + below * 32 + tile % 4 * 8 + lane / 8;
            const std::size_t column =
                slice * 256 + kh * 128 + tile / 4 * 8 + lane % 8;
            want.v[lane] = exact[row * columns + column];
            nonzero += want.v[lane] != 0;
          }
          const auto expected = to_v64bfp16ebs8(want);
          for (std::size_t b = 0; b < 72; ++b) {
            wrong += tiles[tile * 72 + b] != expected[b];
          }
        }
      }
    }
  }
  CHECK(wrong == 0);
  CHECK(nonzero > rows * columns / 4);
}

void TestCoreReadsOurWeights() {
  constexpr std::size_t kRows = 128;
  constexpr std::size_t kColumns = 768;
  constexpr std::size_t kRowBytes = kColumns / 32 * 17;
  const auto file = Weights(kRows, kColumns);
  std::vector<float> exact(kRows * kColumns);
  for (std::size_t r = 0; r < kRows; ++r) {
    superroc::quant::DequantizeROCMFP4_Fast(
        file.data() + r * kRowBytes, exact.data() + r * kColumns, kColumns);
  }
  std::vector<std::uint8_t> blocks(
      superroc::npu::LevelBlocksBytes(kRows, kColumns));
  CHECK(superroc::npu::PackLevelBlocks(GgmlType::kQ4_0_ROCMFP4_FAST,
                                       file.data(), kRowBytes, kRows, kColumns,
                                       blocks.data()));
  CheckTiles(exact, blocks, kRows, kColumns);
}

// Every file code with every scale byte a file may hold (0 to 255; the
// reader and the packer both read the ones over 0x7E as zero).
void TestEveryCodeAndScale() {
  constexpr std::size_t kRows = 64;
  constexpr std::size_t kColumns = 256;
  constexpr std::size_t kRowBytes = kColumns / 32 * 17;
  std::vector<std::uint8_t> file(kRows * kRowBytes, 0);
  for (std::size_t group = 0; group < kRows * kColumns / 32; ++group) {
    std::uint8_t* at = file.data() + group * 17;
    for (std::size_t i = 0; i < 32; ++i) {
      const auto nibble = static_cast<std::uint8_t>((i + group) % 16);
      if (i < 16) {
        at[i] |= nibble;
      } else {
        at[i - 16] |= static_cast<std::uint8_t>(nibble << 4);
      }
    }
    at[16] = static_cast<std::uint8_t>(group % 256);
  }
  std::vector<float> exact(kRows * kColumns);
  for (std::size_t r = 0; r < kRows; ++r) {
    superroc::quant::DequantizeROCMFP4_Fast(
        file.data() + r * kRowBytes, exact.data() + r * kColumns, kColumns);
  }
  std::vector<std::uint8_t> blocks(
      superroc::npu::LevelBlocksBytes(kRows, kColumns));
  CHECK(superroc::npu::PackLevelBlocks(GgmlType::kQ4_0_ROCMFP4_FAST,
                                       file.data(), kRowBytes, kRows, kColumns,
                                       blocks.data()));
  CheckTiles(exact, blocks, kRows, kColumns);
}

// Set 1's packed bytes, unchanged: the hash of the seeded matrix above,
// taken with the packer as it was before the other sets were added.
void TestPackedBytesUnchanged() {
  const auto file = Weights(64, 256);
  std::vector<std::uint8_t> blocks(superroc::npu::LevelBlocksBytes(64, 256));
  CHECK(superroc::npu::PackLevelBlocks(
      GgmlType::kQ4_0_ROCMFP4_FAST, file.data(), 136, 64, 256, blocks.data()));
  std::uint64_t hash = 14695981039346656037ULL;
  for (const std::uint8_t byte : blocks) {
    hash = (hash ^ byte) * 1099511628211ULL;
  }
  CHECK(hash == 0x4cb7c67595099789ULL);
}

void TestRefusals() {
  std::vector<std::uint8_t> file(64 * 8 * 17);
  std::vector<std::uint8_t> out(2 * 4736, 0xA5);
  const auto untouched = out;
  const auto pack = [&](GgmlType type, std::size_t bytes, std::size_t rows,
                        std::size_t columns) {
    return superroc::npu::PackLevelBlocks(type, file.data(), bytes, rows,
                                          columns, out.data());
  };
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4, 136, 64, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_FAST, 136, 32, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_FAST, 136, 64, 128));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_FAST, 135, 64, 256));
  CHECK(out == untouched);
  CHECK(superroc::npu::LevelBlocksBytes(1024, 6656) == 1024 / 32 * 26 * 4736);
  // The types of the other sets are refused; this set's own are taken.
#if SUPERROC_STEP_SET == 1
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_STEPS2, 136, 64, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2, 136, 64, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_STEPS3, 136, 64, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3, 136, 64, 256));
#elif SUPERROC_STEP_SET == 2
  CHECK(pack(GgmlType::kQ4_0_ROCMFP4_STEPS2, 136, 64, 256));
  CHECK(pack(GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2, 136, 64, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_STEPS3, 136, 64, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3, 136, 64, 256));
#else
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_STEPS2, 136, 64, 256));
  CHECK(!pack(GgmlType::kQ4_0_ROCMFP4_FAST_STEPS2, 136, 64, 256));
  CHECK(pack(GgmlType::kQ4_0_ROCMFP4_STEPS3, 136, 64, 256));
  CHECK(pack(GgmlType::kQ4_0_ROCMFP4_FAST_STEPS3, 136, 64, 256));
#endif
}

}  // namespace

int main() {
  // One set per process: the decoder in this build decides the host's set.
  if (!superroc::core::SelectFp4Steps(SUPERROC_STEP_SET)) {
    std::cerr << "FAIL SelectFp4Steps(" << SUPERROC_STEP_SET << ")\n";
    return 1;
  }
  TestEveryCodeAndScale();
#if SUPERROC_STEP_SET == 1
  TestCoreReadsOurWeights();
  TestPackedBytesUnchanged();
#endif
  TestRefusals();
  std::cout << (failures == 0 ? "all checks passed\n" : "checks failed\n");
  return failures == 0 ? 0 : 1;
}
