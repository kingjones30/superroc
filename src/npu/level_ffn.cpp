#include "src/npu/level_ffn.hpp"

#include <atomic>
#include <thread>
#include <vector>

#include "src/npu/level_blocks.hpp"
#include "src/npu/weight_prep.hpp"

namespace superroc::npu {
namespace {

// Rows of up and of gate that take turns in the weights of a joined run.
constexpr std::size_t kPiece = 512;

}  // namespace

bool LevelFfn::Valid() const {
  return !LevelStream(Gated(kPiece, channels)).empty() &&
         !LevelStream(Down(kPiece, channels)).empty();
}

std::size_t LevelFfn::InputBytes(std::size_t rows) const {
  return rows * width / 8 * 9;
}

std::size_t LevelFfn::HiddenBytes(std::size_t rows) const {
  return JoinedBytes(rows, channels);
}

std::size_t LevelFfn::ResultBytes(std::size_t rows) const {
  return rows * width * 2;
}

std::size_t LevelFfn::WeightBytes() const {
  return LevelBlocksBytes(2 * channels, width) +
         LevelBlocksBytes(width, channels);
}

LevelRun LevelFfn::Gated(std::size_t rows, std::size_t used) const {
  LevelRun run;
  run.rows = rows;
  run.columns = width;
  run.weight_rows = 2 * used;
  run.join = true;
  run.result_pitch = channels;
  return run;
}

LevelRun LevelFfn::Down(std::size_t rows, std::size_t used) const {
  LevelRun run;
  run.rows = rows;
  run.columns = channels;
  run.steps = used / kLevelBlockColumns;
  run.weight_rows = width;
  run.joined_input = true;
  run.weight_offset = LevelBlocksBytes(2 * channels, width);
  return run;
}

bool PackLevelFfn(const LevelFfn& ffn, const LevelFfnWeights& weights,
                  std::uint8_t* out) {
  if (!HasLevelBlocks(weights.type) || !ffn.Valid() ||
      ffn.channels > weights.hidden || weights.hidden % 32 != 0) {
    return false;
  }
  struct Piece {
    const std::uint8_t* weights;
    std::size_t row_bytes;
    std::size_t columns;
    std::uint8_t* out;
  };
  // 17 bytes hold 32 weights.
  const std::size_t gated_row = ffn.width / 32 * 17;
  const std::size_t down_row = weights.hidden / 32 * 17;
  std::vector<Piece> pieces;
  for (std::size_t c = 0; c < ffn.channels; c += kPiece) {
    std::uint8_t* const to = out + LevelBlocksBytes(2 * c, ffn.width);
    const auto from = [&](const void* matrix) {
      return static_cast<const std::uint8_t*>(matrix) + c * gated_row;
    };
    pieces.push_back({from(weights.up), gated_row, ffn.width, to});
    pieces.push_back({from(weights.gate), gated_row, ffn.width,
                      to + LevelBlocksBytes(kPiece, ffn.width)});
  }
  for (std::size_t r = 0; r < ffn.width; r += kPiece) {
    pieces.push_back(
        {static_cast<const std::uint8_t*>(weights.down) + r * down_row,
         down_row, ffn.channels,
         out + ffn.Down(kPiece, ffn.channels).weight_offset +
             LevelBlocksBytes(r, ffn.channels)});
  }
  std::atomic<std::size_t> next{0};
  std::atomic<bool> good{true};
  const auto work = [&] {
    for (std::size_t i = next++; i < pieces.size(); i = next++) {
      const Piece& p = pieces[i];
      if (!PackLevelBlocks(weights.type, p.weights, p.row_bytes, kPiece,
                           p.columns, p.out)) {
        good = false;
      }
    }
  };
  std::vector<std::thread> threads;
  for (unsigned t = 1; t < WeightPrepThreads(); ++t) {
    threads.emplace_back(work);
  }
  work();
  for (std::thread& t : threads) {
    t.join();
  }
  return good;
}

}  // namespace superroc::npu
