// The number format and the order in which the NPU's program reads and writes
// its matrices.
//
// Eight values stand in nine bytes, a group: a shared exponent and eight signed
// mantissas; a value is mantissa * 2^(exponent - 127) / 64. The exponent is the
// largest one of the eight values.
//
// The groups stand in the order of the program's tiles:
//
//   A, the input rows (rows x K): tiles of 128 x 64, the tile column fastest. A
//     group is eight neighbouring values of one row. Group gi of a tile:
//     rib = gi & 7, blk = (gi >> 3) & 1, sc = (gi >> 4) & 7, sr = gi >> 7;
//     row = sr*16 + blk*8 + rib, k = tile_col*64 + sc*8.
//   B, the weights (K x 1024): tiles of 64 x 128, the tile row fastest. A group
//     is eight neighbouring K values of one output column n: cib = gi & 7,
//     blk = (gi >> 3) & 1, sr = (gi >> 4) & 7, sc2 = gi >> 7;
//     k = tile_row*64 + sr*8, n = tile_col*128 + (sc2*2 + blk)*8 + cib.
//   C, the result (rows x 1024): tiles of 512 x 128, the tile column fastest. A
//     group is eight neighbouring columns of one row: rib = gi & 7,
//     bc = (gi >> 3) & 1, br = (gi >> 4) & 1, sc = (gi >> 5) & 7, sr = gi >> 8;
//     row = (sr*2 + br)*8 + rib, n = tile_col*128 + (sc*2 + bc)*8.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// The maps below are used by the CPU code here and by the GPU's kernels
// (npu_stage.hip).
#if defined(__HIPCC__)
#define SUPERROC_CODEC_HD __host__ __device__
#else
#define SUPERROC_CODEC_HD
#endif

namespace superroc::npu {

inline constexpr std::size_t kCodecGroupValues = 8;
inline constexpr std::size_t kCodecGroupBytes = 9;

inline constexpr std::size_t kCodecTileM = 128;
inline constexpr std::size_t kCodecTileK = 64;
inline constexpr std::size_t kCodecTileN = 128;
inline constexpr std::size_t kCodecTileRowsC = 4 * kCodecTileM;
inline constexpr std::size_t kCodecGroupsPerTile =
    kCodecTileM * kCodecTileK / kCodecGroupValues;
inline constexpr std::size_t kCodecGroupsPerTileC =
    kCodecTileRowsC * kCodecTileN / kCodecGroupValues;

// Output columns of one run.
inline constexpr std::size_t kCodecSliceColumns = 1024;

// Where the eight values of a group start in the matrix.
struct CodecIndex {
  std::size_t row;
  std::size_t column;
};

// ---- Group -> values -------------------------------------------------------
// Every value belongs to exactly one group when the rows are a multiple of 128
// (A), K one of 64 (A, B) and the columns one of 128 (C).

SUPERROC_CODEC_HD inline CodecIndex ActivationGroupSource(std::size_t group,
                                                          std::size_t k) {
  const std::size_t tiles_k = k / kCodecTileK;
  const std::size_t tile = group / kCodecGroupsPerTile;
  const std::size_t gi = group % kCodecGroupsPerTile;
  const std::size_t tile_row = tile / tiles_k;
  const std::size_t tile_col = tile % tiles_k;
  const std::size_t rib = gi & 7;
  const std::size_t blk = (gi >> 3) & 1;
  const std::size_t sc = (gi >> 4) & 7;
  const std::size_t sr = gi >> 7;
  return CodecIndex{tile_row * kCodecTileM + sr * 16 + blk * 8 + rib,
                    tile_col * kCodecTileK + sc * 8};
}

SUPERROC_CODEC_HD inline CodecIndex WeightGroupSource(std::size_t group,
                                                      std::size_t k) {
  const std::size_t tiles_k = k / kCodecTileK;
  const std::size_t tile = group / kCodecGroupsPerTile;
  const std::size_t gi = group % kCodecGroupsPerTile;
  const std::size_t tile_col = tile / tiles_k;
  const std::size_t tile_row = tile % tiles_k;
  const std::size_t cib = gi & 7;
  const std::size_t blk = (gi >> 3) & 1;
  const std::size_t sr = (gi >> 4) & 7;
  const std::size_t sc2 = gi >> 7;
  return CodecIndex{tile_row * kCodecTileK + sr * 8,
                    tile_col * kCodecTileN + (sc2 * 2 + blk) * 8 + cib};
}

SUPERROC_CODEC_HD inline CodecIndex OutputGroupSource(std::size_t group,
                                                      std::size_t columns) {
  const std::size_t tiles_n = columns / kCodecTileN;
  const std::size_t tile = group / kCodecGroupsPerTileC;
  const std::size_t gi = group % kCodecGroupsPerTileC;
  const std::size_t tile_row = tile / tiles_n;
  const std::size_t tile_col = tile % tiles_n;
  const std::size_t rib = gi & 7;
  const std::size_t bc = (gi >> 3) & 1;
  const std::size_t br = (gi >> 4) & 1;
  const std::size_t sc = (gi >> 5) & 7;
  const std::size_t sr = gi >> 8;
  return CodecIndex{tile_row * kCodecTileRowsC + (sr * 2 + br) * 8 + rib,
                    tile_col * kCodecTileN + (sc * 2 + bc) * 8};
}

// ---- Values -> group -------------------------------------------------------

SUPERROC_CODEC_HD inline std::size_t ActivationGroupIndex(std::size_t row,
                                                          std::size_t column,
                                                          std::size_t k) {
  const std::size_t tiles_k = k / kCodecTileK;
  const std::size_t tile = (row / kCodecTileM) * tiles_k + column / kCodecTileK;
  const std::size_t local_row = row % kCodecTileM;
  const std::size_t gi = (local_row & 7) + ((local_row >> 3) & 1) * 8 +
                         ((column % kCodecTileK) / 8) * 16 +
                         (local_row >> 4) * 128;
  return tile * kCodecGroupsPerTile + gi;
}

SUPERROC_CODEC_HD inline std::size_t WeightGroupIndex(std::size_t column,
                                                      std::size_t k_index,
                                                      std::size_t k) {
  const std::size_t tiles_k = k / kCodecTileK;
  const std::size_t tile =
      (column / kCodecTileN) * tiles_k + k_index / kCodecTileK;
  const std::size_t local_col = column % kCodecTileN;
  const std::size_t block = local_col / 8;  // 0..15, sc2*2 + blk
  const std::size_t gi = (local_col & 7) + (block & 1) * 8 +
                         ((k_index % kCodecTileK) / 8) * 16 +
                         (block >> 1) * 128;
  return tile * kCodecGroupsPerTile + gi;
}

SUPERROC_CODEC_HD inline std::size_t OutputGroupIndex(std::size_t row,
                                                      std::size_t column,
                                                      std::size_t columns) {
  const std::size_t tiles_n = columns / kCodecTileN;
  const std::size_t tile =
      (row / kCodecTileRowsC) * tiles_n + column / kCodecTileN;
  const std::size_t local_row = row % kCodecTileRowsC;
  const std::size_t local_col = column % kCodecTileN;
  const std::size_t block = local_col / 8;  // 0..15, sc*2 + bc
  const std::size_t gi = (local_row & 7) + (block & 1) * 8 +
                         ((local_row >> 3) & 1) * 16 + (block >> 1) * 32 +
                         (local_row >> 4) * 256;
  return tile * kCodecGroupsPerTileC + gi;
}

// ---- Shapes that are whole tiles -------------------------------------------

inline bool ActivationLayoutValid(std::size_t rows, std::size_t k) {
  return rows != 0 && k != 0 && rows % kCodecTileM == 0 && k % kCodecTileK == 0;
}

inline bool WeightLayoutValid(std::size_t k) {
  return k != 0 && k % kCodecTileK == 0;
}

inline bool OutputLayoutValid(std::size_t rows, std::size_t columns) {
  return rows != 0 && columns != 0 && columns % kCodecTileN == 0;
}

// `count` values, a multiple of eight, one group after the other.
std::vector<std::uint8_t> EncodeGroups(const float* values, std::size_t count);

void EncodeGroupsInto(const float* values, std::size_t count,
                      std::uint8_t* out);

std::vector<float> DecodeGroups(const std::uint8_t* groups,
                                std::size_t group_count);

// Input rows, row by row. Empty for a shape that is not whole tiles.
std::vector<std::uint8_t> EncodeActivations(const float* values,
                                            std::size_t rows, std::size_t cols);

std::vector<float> DecodeActivations(const std::uint8_t* groups,
                                     std::size_t rows, std::size_t cols);

// 1024 output columns of the weights, `k` values of column n at values[n * k].
std::vector<std::uint8_t> EncodeWeights(const float* values, std::size_t k);

// The groups of `columns` columns from `column0` on, both multiples of eight,
// in their places of a whole slice. False, and nothing written, for a wrong
// shape or a buffer that is too small.
bool EncodeWeightColumnsInto(const float* values, std::size_t k,
                             std::size_t column0, std::size_t columns,
                             std::uint8_t* out, std::size_t out_bytes);

std::vector<float> DecodeWeights(const std::uint8_t* groups, std::size_t k);

// A result, as the NPU writes it: whole tiles, zeros in the rows after `rows`.
std::vector<std::uint8_t> EncodeOutput(const float* values, std::size_t rows);

// The first `rows` rows of a result. Reads EncodedDecodeBytes(rows, 1024)
// bytes.
std::vector<float> DecodeOutput(const std::uint8_t* groups, std::size_t rows);

// Bytes of `values` values, a multiple of eight.
inline std::size_t EncodedTileBytes(std::size_t values) {
  return values / kCodecGroupValues * kCodecGroupBytes;
}

// The rows of all result tiles that `rows` rows stand in.
inline std::size_t EncodedOutputRows(std::size_t rows) {
  return (rows + kCodecTileRowsC - 1) / kCodecTileRowsC * kCodecTileRowsC;
}

inline std::size_t EncodedDecodeBytes(std::size_t rows, std::size_t columns) {
  return EncodedTileBytes(EncodedOutputRows(rows) * columns);
}

// gate[i] * sigmoid(gate[i]) * up[i]
std::vector<float> FusedSwiglu(const float* gate, const float* up,
                               std::size_t count);

}  // namespace superroc::npu
