// Adapted from host/seq_gen.hpp and npu_utils of AMD's open NPU kernels.
// Copyright (c) 2026 Advanced Micro Devices, Inc. SPDX-License-Identifier: MIT
#include "src/npu/level_stream.hpp"

#include <array>

#include "src/npu/level_blocks.hpp"

namespace superroc::npu {
namespace {

constexpr std::uint32_t kRoundRows = 512;
constexpr std::uint32_t kRoundOutputs = 1024;
constexpr std::uint32_t kTileBytes = 72;
constexpr std::uint32_t kPairWords = 2 * kLevelBlockBytes / 4;
constexpr std::size_t kMaxSteps = 63;  // Repeats of one transfer.

// Where the cores read a run's numbers (tools/npu/array4/check_rtp.py).
constexpr std::uint32_t kStepsAddress = 5376;
constexpr std::uint32_t kResultAddress = 5440;
constexpr std::uint32_t kPlain = 0;
constexpr std::uint32_t kJoin = 5;

enum Direction : std::uint32_t { kFromArray = 0, kToArray = 1 };
enum Argument : std::uint32_t { kInput = 0, kWeights = 1, kResult = 2 };

// Words: start, then sizes and strides from the outermost dimension inwards.
// The outermost is the repeat of the whole transfer; the innermost runs on.
struct Transfer {
  std::uint64_t start;
  std::array<std::uint32_t, 4> size;
  std::array<std::uint32_t, 3> stride;
};

class Stream {
public:
  Stream() {
    // Array of six rows and eight columns, one row of them memory tiles; then
    // the number of commands and the length, filled in at the end.
    words_ = {0x06040100, 0x00000108, 0, 0};
  }

  void Tell(std::uint32_t row, std::uint32_t column, std::uint32_t address,
            std::uint32_t value) {
    Add({0, 0, Tile(row, column) + address, 0, value, 24});
  }

  void Queue(std::uint32_t column, Direction direction, std::uint32_t channel,
             std::uint32_t slot, Argument argument, const Transfer& t,
             std::uint32_t cache) {
    const std::uint32_t tile = Tile(0, column);
    const std::uint32_t descriptor = tile | (slot << 5);
    const bool linear = t.size[1] == 1 && t.size[2] == 1;
    const auto dimension = [&](std::uint32_t size, std::uint32_t stride) {
      if (size > 1023 || stride > (1U << 20))
        good_ = false;
      return linear ? 0U : (size << 20) | (size == 1 ? 0U : stride - 1);
    };
    const bool walks = !linear && t.size[0] > 1 && t.stride[0] != 0;
    if (t.size[0] > kMaxSteps + 1 || t.stride[0] > (1U << 20))
      good_ = false;
    const std::uint32_t last_stride =
        linear || t.size[1] == 1 ? 0U : t.stride[1] - 1;
    if (last_stride >= (1U << 20))
      good_ = false;
    Add({1, 0, descriptor | 0x1D000, 48, t.size[1] * t.size[2] * t.size[3], 0,
         0, dimension(t.size[3], 1),
         0xC0000000U | dimension(t.size[2], t.stride[2]),
         (cache << 24) | last_stride,
         walks ? ((t.size[0] - 1) << 20) | (t.stride[0] - 1) : 0U,
         (1U << 25) | (128U << 18)});
    // The buffer's address goes into the descriptor when the run starts.
    const std::uint64_t bytes = t.start * 4;
    if (bytes > 0xFFFFFFFFU)
      good_ = false;
    Add({0x81, 48, 0, 0, 0, 0, descriptor | 0x1D004, 0, argument, 0,
         static_cast<std::uint32_t>(bytes), 0});
    const std::uint32_t registers = tile + channel * 8 + direction * 16;
    const std::uint32_t token = direction == kFromArray ? 1 : 0;
    if (token != 0) {
      Add({3, 0, registers + 0x1D200, 0, 15U << 8, 0x1F00, 28});
    }
    Add({0, 0, registers + 0x1D204, 0,
         slot | ((t.size[0] - 1) << 16) | (token << 31), 24});
  }

  void WaitForResults() {
    for (std::uint32_t column = 0; column < 8; ++column) {
      Add({0x80, 16, column << 16, 0x10100});
    }
  }

  std::vector<std::uint32_t> Take() {
    if (!good_)
      return {};
    words_[2] = commands_;
    words_[3] = static_cast<std::uint32_t>(words_.size() * 4);
    return std::move(words_);
  }

private:
  static std::uint32_t Tile(std::uint32_t row, std::uint32_t column) {
    return (column << 25) | (row << 20);
  }
  void Add(std::initializer_list<std::uint32_t> command) {
    words_.insert(words_.end(), command);
    ++commands_;
  }

  std::vector<std::uint32_t> words_;
  std::uint32_t commands_ = 0;
  bool good_ = true;
};

}  // namespace

std::vector<std::uint32_t> LevelStream(const LevelRun& run) {
  constexpr std::uint32_t kStepTileWords = 32 * kTileBytes / 4;
  constexpr std::uint32_t kRegionWords = kJoinedRegionBytes / 4;
  constexpr std::uint32_t kKeep = 0x0E;  // Weights: caches may keep them.
  constexpr std::uint32_t kNormal = 0x02;
  const std::size_t all_steps = run.columns / kLevelBlockColumns;
  const std::size_t steps =
      run.steps == 0 ? all_steps - run.first_step : run.steps;
  const std::size_t width = run.join ? run.weight_rows / 2 : run.weight_rows;
  const std::size_t pitch = run.result_pitch == 0 ? width : run.result_pitch;
  // 512 outputs more than whole rounds: a first round computes them twice, on
  // both halves of the array. The second copy lands where the same channel
  // writes the next round's outputs, so that they overwrite it.
  const bool half_round = run.weight_rows % kRoundOutputs == kRoundOutputs / 2;
  if (run.rows == 0 || run.rows % kRoundRows != 0 || run.weight_rows == 0 ||
      (run.weight_rows % kRoundOutputs != 0 &&
       (!half_round || run.join || run.weight_rows < kRoundOutputs)) ||
      run.columns % kLevelBlockColumns != 0 || run.first_step >= all_steps ||
      steps > kMaxSteps || run.first_step + steps > all_steps ||
      pitch < width || pitch % (run.join ? 512 : 2) != 0 ||
      run.weight_offset % 4 != 0) {
    return {};
  }
  const auto n_steps = static_cast<std::uint32_t>(steps);
  // A pair of weight blocks is 64 rows of the matrix over all columns.
  const std::uint64_t pair_words = std::uint64_t{all_steps} * kPairWords;
  const std::uint64_t input_words = run.columns / 8 * kTileBytes / 4;
  if (8 * pair_words > (1U << 20) && run.join)
    return {};

  Stream out;
  for (std::uint32_t row = 2; row < 6; ++row) {
    for (std::uint32_t column = 0; column < 8; ++column) {
      out.Tell(row, column, kStepsAddress, n_steps);
      out.Tell(row, column, kResultAddress, run.join ? kJoin : kPlain);
    }
  }
  std::uint32_t round = 0;
  for (std::size_t m = 0; m < run.rows / kRoundRows; ++m) {
    const std::size_t rounds =
        run.weight_rows / kRoundOutputs + (half_round ? 1 : 0);
    for (std::size_t n = 0; n < rounds; ++n) {
      const bool twice = half_round && n == 0;
      // Where the round starts, in steps of 512 outputs.
      const std::size_t outputs = 2 * n - (half_round && n > 0 ? 1 : 0);
      const std::uint32_t slot = round % 2 * 8;
      for (std::uint32_t c = 0; c < 8; ++c) {
        // Core column c: 128 rows of the matrix, or 64 of up and 64 of gate.
        const std::uint64_t pair =
            8 * outputs + (run.join ? c : 2 * (twice ? c % 4 : c));
        const std::uint64_t second = run.join ? 8 : 1;
        out.Queue(c, kToArray, 1, slot + 2, kWeights,
                  {run.weight_offset / 4 + pair * pair_words +
                       run.first_step * kPairWords,
                   {n_steps, 2, 4, kPairWords / 4},
                   {kPairWords, static_cast<std::uint32_t>(second * pair_words),
                    kPairWords / 4}},
                  kKeep);
        // Memory tile c collects 128 rows x 512 outputs.
        const std::size_t half = outputs + (twice ? 2 : 1) * (c / 4);
        if (run.join) {
          const std::uint64_t region = (4 * m + c % 4) * (pitch / 256) + half;
          out.Queue(c, kFromArray, 0, slot, kResult,
                    {region * kRegionWords, {1, 128, 4, 64}, {0, 64, 8192}},
                    kNormal);
        } else {
          const std::uint64_t row = kRoundRows * m + 128 * (c % 4);
          out.Queue(c, kFromArray, 0, slot, kResult,
                    {(row * pitch + 512 * half) / 2,
                     {1, 1, 128, 256},
                     {0, 1, static_cast<std::uint32_t>(pitch / 2)}},
                    kNormal);
        }
      }
      for (std::uint32_t r = 0; r < 4; ++r) {
        // Core row r: 128 rows, in groups of eight, one step after the other.
        if (run.joined_input) {
          const std::uint64_t region = (4 * m + r) * all_steps + run.first_step;
          out.Queue(2 * r, kToArray, 0, slot + 1, kInput,
                    {region * kRegionWords,
                     {n_steps, 16, 4, 8 * kTileBytes / 4},
                     {kRegionWords, 512, 8192}},
                    kNormal);
        } else {
          out.Queue(
              2 * r, kToArray, 0, slot + 1, kInput,
              {(64 * m + 16 * r) * input_words +
                   run.first_step * kStepTileWords,
               {1, n_steps, 16, kStepTileWords},
               {0, kStepTileWords, static_cast<std::uint32_t>(input_words)}},
              kNormal);
        }
      }
      // A round's transfers use the slots of the round before the last.
      if (round > 0)
        out.WaitForResults();
      ++round;
    }
  }
  out.WaitForResults();
  return out.Take();
}

}  // namespace superroc::npu
