// A whole run on a model of the array: the instruction stream is replayed word
// by word, moves the packed weights and the input to 32 cores, the cores decode
// with their own source and multiply in their number format, and the results go
// back where the stream sends them. A weight order, a stream and a core that do
// not belong together cannot pass. CPU only.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "decode_codes.h"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/npu/level_blocks.hpp"
#include "src/npu/level_ffn.hpp"
#include "src/npu/level_stream.hpp"

namespace {

using superroc::npu::JoinedTileOffset;
using superroc::npu::LevelRun;
using Bytes = std::vector<std::uint8_t>;
using Floats = std::vector<float>;
int failures = 0;

#define CHECK(cond)                                              \
  do {                                                           \
    if (!(cond)) {                                               \
      ++failures;                                                \
      std::cerr << "FAIL " #cond " (line " << __LINE__ << ")\n"; \
    }                                                            \
  } while (false)

constexpr std::size_t kTile = 72;
constexpr std::size_t kCoreRows = 128;
constexpr std::size_t kCoreOutputs = 128;
constexpr std::size_t kStep = 256;

float Rounded(float x) {
  return bfloat16(x);
}

float Silu(float x) {
  return x / (1.0F + std::exp(-x));
}

std::array<float, 64> ReadTile(const std::uint8_t* tile) {
  std::array<float, 64> out{};
  for (std::size_t i = 0; i < 64; ++i) {
    const std::uint8_t e = tile[i / 8 * 9];
    const auto q = static_cast<std::int8_t>(tile[i / 8 * 9 + 1 + i % 8]);
    out[i] = e == 0 ? 0.0F : std::ldexp(static_cast<float>(q), int{e} - 133);
  }
  return out;
}

class ArrayModel {
public:
  // 0 the input, 1 the weights, 2 the result.
  explicit ArrayModel(std::array<Bytes*, 3> buffers) : buffers_(buffers) {}

  bool Run(const std::vector<std::uint32_t>& words) {
    if (words.size() < 4 || words[3] != words.size() * 4)
      return false;
    std::size_t at = 4;
    for (std::uint32_t i = 0; i < words[2]; ++i) {
      at = Command(words, at);
      if (at == 0)
        return false;
    }
    if (at != words.size() || pending_ != std::array<int, 8>{})
      return false;
    if (steps_ == 0)
      return false;
    written_.assign(buffers_[2]->size(), 0);
    // A step takes four blocks of weights per column, 4,736 words.
    const std::size_t rounds = to_[0][1].size() / (steps_ * 4736);
    for (std::size_t round = 0; round < rounds; ++round)
      Round(round);
    for (std::size_t c = 0; c < 8; ++c) {
      if (sent_[c] != from_[c].size())
        return false;
    }
    return good_;
  }

  // How often each byte of the result was written.
  [[nodiscard]] const std::vector<int>& Written() const { return written_; }

private:
  using Places = std::vector<std::size_t>;  // One byte offset per word.

  std::size_t Command(const std::vector<std::uint32_t>& w, std::size_t at) {
    if (w[at] == 0) {  // Write one register.
      const std::uint32_t column = w[at + 2] >> 25;
      const std::uint32_t address = w[at + 2] & 0xFFFFFU;
      if (((w[at + 2] >> 20) & 31U) != 0) {
        if (address == 5376)
          steps_ = w[at + 4];
        if (address == 5440)
          kind_ = w[at + 4];
      } else {
        Start(column, (address >> 4) & 1U, (address >> 3) & 1U, w[at + 4]);
      }
      return at + 6;
    }
    if (w[at] == 1) {  // A transfer's description.
      const std::uint32_t column = w[at + 2] >> 25;
      const std::uint32_t slot = (w[at + 2] >> 5) & 15U;
      // A slot may be written again once its result was waited for.
      if (slot % 8 == 0 && in_slot_[column][slot])
        good_ = false;
      std::copy_n(w.begin() + static_cast<std::ptrdiff_t>(at) + 4, 8,
                  slots_[column][slot].begin());
      return at + 12;
    }
    if (w[at] == 3)
      return at + 7;      // Who gets the token.
    if (w[at] == 0x80) {  // Wait for a column's oldest result.
      const std::uint32_t column = (w[at + 2] >> 16) & 0xFFU;
      if (pending_[column] == 0)
        return 0;
      --pending_[column];
      in_slot_[column][order_[column].front()] = false;
      order_[column].erase(order_[column].begin());
      return at + 4;
    }
    if (w[at] == 0x81) {  // The address of a buffer.
      const std::uint32_t column = w[at + 6] >> 25;
      const std::uint32_t slot = (w[at + 6] >> 5) & 15U;
      base_[column][slot] = {w[at + 8], w[at + 10]};
      return at + 12;
    }
    return 0;
  }

  void Start(std::uint32_t column, std::uint32_t to_array,
             std::uint32_t channel, std::uint32_t value) {
    const std::uint32_t slot = value & 15U;
    const auto& d = slots_[column][slot];
    const auto [buffer, offset] = base_[column][slot];
    const std::uint32_t run = (d[3] >> 20) == 0 ? d[0] : d[3] >> 20;
    const std::uint32_t lines = std::max((d[4] >> 20) & 0x3FFU, 1U);
    const std::uint32_t blocks = d[0] / (run * lines);
    if (blocks * run * lines != d[0])
      good_ = false;
    Places& places = to_array != 0 ? to_[column][channel] : from_[column];
    for (std::uint32_t r = 0; r <= ((value >> 16) & 0xFFU); ++r) {
      const std::size_t walk =
          r % ((d[6] >> 20) + 1) * std::size_t{(d[6] & 0xFFFFFU) + 1};
      for (std::uint32_t b = 0; b < blocks; ++b) {
        for (std::uint32_t l = 0; l < lines; ++l) {
          const std::size_t first =
              offset + 4 * (walk + b * std::size_t{(d[5] & 0xFFFFFU) + 1} +
                            l * std::size_t{(d[4] & 0xFFFFFU) + 1});
          for (std::uint32_t i = 0; i < run; ++i) {
            places.push_back(first + 4 * std::size_t{i});
          }
        }
      }
    }
    if (buffer != (to_array == 0 ? 2U : channel))
      good_ = false;
    if (to_array == 0) {
      ++pending_[column];
      in_slot_[column][slot] = true;
      order_[column].push_back(slot);
    }
  }

  Bytes Fetch(const Places& places, std::size_t first, std::size_t words,
              std::size_t buffer) {
    Bytes out(words * 4);
    for (std::size_t i = 0; i < words; ++i) {
      if (first + i >= places.size() ||
          places[first + i] + 4 > buffers_[buffer]->size()) {
        good_ = false;
        return out;
      }
      std::memcpy(out.data() + 4 * i,
                  buffers_[buffer]->data() + places[first + i], 4);
    }
    return out;
  }

  void Round(std::size_t round) {
    // Every core row gets its 128 rows, every column its 128 rows of weights.
    std::vector<Floats> sums(32, Floats(kCoreRows * kCoreOutputs));
    for (std::size_t step = 0; step < steps_; ++step) {
      std::array<Floats, 4> x;
      for (std::size_t r = 0; r < 4; ++r) {
        const std::size_t words = 16 * 32 * kTile / 4;
        x[r] = Input(
            Fetch(to_[2 * r][0], (round * steps_ + step) * words, words, 0));
      }
      for (std::size_t c = 0; c < 8; ++c) {
        const Floats w =
            Weights(Fetch(to_[c][1], (round * steps_ + step) * 4736, 4736, 1));
        for (std::size_t r = 0; r < 4; ++r) {
          Multiply(x[r], w, &sums[r * 8 + c]);
        }
      }
    }
    for (std::size_t c = 0; c < 8; ++c)
      Send(c, sums);
  }

  static Floats Input(const Bytes& tiles) {
    Floats x(kCoreRows * kStep);
    for (std::size_t t = 0; t < 16 * 32; ++t) {
      const auto v = ReadTile(tiles.data() + t * kTile);
      for (std::size_t i = 0; i < 64; ++i) {
        x[(t / 32 * 8 + i / 8) * kStep + t % 32 * 8 + i % 8] = v[i];
      }
    }
    return x;
  }

  static Floats Weights(const Bytes& blocks) {
    Floats w(kCoreOutputs * kStep);
    std::vector<std::uint8_t> tiles(64 * kTile);
    std::array<bfloat16, 512> table;
    for (std::size_t b = 0; b < 4; ++b) {
      for (std::size_t half = 0; half < 2; ++half) {
        dq_half2(tiles.data(), blocks.data() + b * 4736, static_cast<int>(half),
                 table.data());
        for (std::size_t t = 0; t < 64; ++t) {
          const auto v = ReadTile(tiles.data() + t * kTile);
          for (std::size_t i = 0; i < 64; ++i) {
            w[(b * 32 + t % 4 * 8 + i / 8) * kStep + half * 128 + t / 4 * 8 +
              i % 8] = v[i];
          }
        }
      }
    }
    return w;
  }

  static void Multiply(const Floats& x, const Floats& w, Floats* sums) {
    for (std::size_t m = 0; m < kCoreRows; ++m) {
      for (std::size_t n = 0; n < kCoreOutputs; ++n) {
        float sum = (*sums)[m * kCoreOutputs + n];
        for (std::size_t k = 0; k < kStep; ++k) {
          sum += x[m * kStep + k] * w[n * kStep + k];
        }
        (*sums)[m * kCoreOutputs + n] = Rounded(sum);
      }
    }
  }

  // Memory tile c joins core row c % 4 of columns 0-3 or 4-7.
  void Send(std::size_t c, const std::vector<Floats>& sums) {
    Bytes out(kCoreRows * 4 * kCoreOutputs * 2);
    for (std::size_t q = 0; q < 4; ++q) {
      const Floats& y = sums[c % 4 * 8 + c / 4 * 4 + q];
      for (std::size_t g = 0; g < 16; ++g) {
        if (kind_ == 5) {
          for (std::size_t t = 0; t < 8; ++t) {
            aie::accum<accfloat, 64> v;
            for (std::size_t i = 0; i < 64; ++i) {
              const float* row = y.data() + (g * 8 + i / 8) * kCoreOutputs;
              const std::size_t at = t * 8 + i % 8;
              v.v[i] = row[at] * Rounded(Silu(row[64 + at]));
            }
            const auto tile = to_v64bfp16ebs8(v);
            for (std::size_t b = 0; b < kTile; ++b) {
              const std::size_t place = t * kTile + b;
              out[(g * 8 + place / 256) * 1024 + q * 256 + place % 256] =
                  tile[b];
            }
          }
          continue;
        }
        for (std::size_t i = 0; i < 8 * kCoreOutputs; ++i) {
          const bfloat16 v = y[g * 8 * kCoreOutputs + i];
          std::memcpy(out.data() + ((g * 8 + i / kCoreOutputs) * 512 +
                                    q * kCoreOutputs + i % kCoreOutputs) *
                                       2,
                      &v.bits, 2);
        }
      }
    }
    for (std::size_t i = 0; i < out.size() / 4; ++i, ++sent_[c]) {
      if (sent_[c] >= from_[c].size() ||
          from_[c][sent_[c]] + 4 > buffers_[2]->size()) {
        good_ = false;
        return;
      }
      const std::size_t place = from_[c][sent_[c]];
      std::memcpy(buffers_[2]->data() + place, out.data() + 4 * i, 4);
      for (std::size_t b = 0; b < 4; ++b)
        ++written_[place + b];
    }
  }

  std::array<Bytes*, 3> buffers_;
  std::array<std::array<std::array<std::uint32_t, 8>, 16>, 8> slots_{};
  std::array<std::array<std::pair<std::uint32_t, std::uint32_t>, 16>, 8>
      base_{};
  std::array<std::array<bool, 16>, 8> in_slot_{};
  std::array<std::vector<std::uint32_t>, 8> order_;
  std::array<int, 8> pending_{};
  std::array<std::array<Places, 2>, 8> to_;
  std::array<Places, 8> from_;
  std::array<std::size_t, 8> sent_{};
  std::vector<int> written_;
  std::size_t steps_ = 0;
  std::uint32_t kind_ = 0;
  bool good_ = true;
};

struct Matrix {
  Bytes file;
  Floats exact;
  std::size_t columns;
};

Matrix RandomWeights(std::size_t rows, std::size_t columns, std::mt19937* rng) {
  Matrix m{Bytes(rows * columns / 32 * 17), Floats(rows * columns), columns};
  for (std::size_t i = 0; i < m.file.size(); ++i) {
    m.file[i] =
        static_cast<std::uint8_t>(i % 17 == 16 ? 30 + (*rng)() % 16 : (*rng)());
  }
  superroc::quant::DequantizeROCMFP4_Fast(m.file.data(), m.exact.data(),
                                          rows * columns);
  return m;
}

// `rows` rows from row `first` on, at block row `to` of the packed matrix.
void Pack(const Matrix& m, std::size_t first, std::size_t rows, std::size_t to,
          Bytes* out) {
  const std::size_t row_bytes = m.columns / 32 * 17;
  CHECK(superroc::npu::PackLevelBlocks(
      superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST,
      m.file.data() + first * row_bytes, row_bytes, rows, m.columns,
      out->data() + superroc::npu::LevelBlocksBytes(to, m.columns)));
}

Floats RandomInput(std::size_t rows, std::size_t columns, std::mt19937* rng) {
  std::normal_distribution<float> normal;
  Floats x(rows * columns);
  for (float& v : x)
    v = Rounded(normal(*rng));
  return x;
}

Bytes EncodeInput(const Floats& x, std::size_t rows, std::size_t columns) {
  Bytes out(rows * columns / 8 * 9);
  for (std::size_t t = 0; t < rows * columns / 64; ++t) {
    aie::accum<accfloat, 64> v;
    for (std::size_t i = 0; i < 64; ++i) {
      v.v[i] = x[(t / (columns / 8) * 8 + i / 8) * columns +
                 t % (columns / 8) * 8 + i % 8];
    }
    const auto tile = to_v64bfp16ebs8(v);
    std::copy(tile.begin(), tile.end(),
              out.begin() + static_cast<std::ptrdiff_t>(t * kTile));
  }
  return out;
}

Floats Product(const Floats& x, const Matrix& w, std::size_t rows,
               std::size_t outputs, std::size_t from, std::size_t to) {
  Floats y(rows * outputs);
  for (std::size_t m = 0; m < rows; ++m) {
    for (std::size_t n = 0; n < outputs; ++n) {
      float sum = 0;
      for (std::size_t k = from; k < to; ++k) {
        sum += x[m * w.columns + k] * w.exact[n * w.columns + k];
      }
      y[m * outputs + n] = sum;
    }
  }
  return y;
}

double RelativeError(const Floats& got, const Floats& want) {
  double off = 0;
  double all = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    off += std::pow(double{got[i]} - double{want[i]}, 2);
    all += double{want[i]} * double{want[i]};
  }
  return std::sqrt(off / all);
}

Floats ReadPlain(const Bytes& result, std::size_t rows, std::size_t outputs,
                 std::size_t pitch) {
  Floats y(rows * outputs);
  for (std::size_t i = 0; i < y.size(); ++i) {
    bfloat16 v;
    std::memcpy(&v.bits,
                result.data() + (i / outputs * pitch + i % outputs) * 2, 2);
    y[i] = v;
  }
  return y;
}

void TestPlain(std::size_t rows, std::size_t columns, std::size_t outputs,
               std::size_t pitch, std::size_t first_step, std::size_t steps) {
  std::mt19937 rng(5);
  const Matrix w = RandomWeights(outputs, columns, &rng);
  Bytes blocks(superroc::npu::LevelBlocksBytes(outputs, columns) + 128);
  Bytes shifted(blocks.size());
  Pack(w, 0, outputs, 0, &blocks);
  std::copy(blocks.begin(), blocks.end() - 128, shifted.begin() + 128);
  const Floats x = RandomInput(rows, columns, &rng);
  Bytes input = EncodeInput(x, rows, columns);
  Bytes result(rows * pitch * 2);
  LevelRun run;
  run.rows = rows;
  run.columns = columns;
  run.weight_rows = outputs;
  run.result_pitch = pitch;
  run.first_step = first_step;
  run.steps = steps;
  run.weight_offset = 128;
  ArrayModel array({&input, &shifted, &result});
  CHECK(array.Run(superroc::npu::LevelStream(run)));
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < result.size(); ++i) {
    // An odd 512 outputs: the first round's second copy, and the real values.
    const std::size_t column = i / 2 % pitch;
    const bool twice = outputs % 1024 == 512 && column / 512 == 2;
    wrong += array.Written()[i] != (column >= outputs ? 0 : twice ? 2 : 1);
  }
  CHECK(wrong == 0);
  const std::size_t last = steps == 0 ? columns : (first_step + steps) * kStep;
  const double error =
      RelativeError(ReadPlain(result, rows, outputs, pitch),
                    Product(x, w, rows, outputs, first_step * kStep, last));
  std::cout << rows << " x " << columns << " -> " << outputs << ": "
            << error * 100 << " %\n";
  CHECK(error < 0.02);
}

// The share of a gated feed-forward block, packed and run as one unit:
// `channels` of the `packed` ones, which are the first of `hidden`.
void TestFfn(std::size_t rows, std::size_t width, std::size_t hidden,
             std::size_t packed, std::size_t channels) {
  std::mt19937 rng(9);
  const Matrix up = RandomWeights(hidden, width, &rng);
  const Matrix gate = RandomWeights(hidden, width, &rng);
  const Matrix down = RandomWeights(width, hidden, &rng);
  const superroc::npu::LevelFfn ffn{width, packed};
  CHECK(ffn.Valid());
  Bytes blocks(ffn.WeightBytes());
  CHECK(superroc::npu::PackLevelFfn(
      ffn,
      {superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST, up.file.data(),
       gate.file.data(), down.file.data(), hidden},
      blocks.data()));
  const Floats x = RandomInput(rows, width, &rng);
  Bytes input = EncodeInput(x, rows, width);
  CHECK(input.size() == ffn.InputBytes(rows));
  Bytes joined(ffn.HiddenBytes(rows));
  Bytes result(ffn.ResultBytes(rows));
  ArrayModel first({&input, &blocks, &joined});
  CHECK(first.Run(superroc::npu::LevelStream(ffn.Gated(rows, channels))));

  const Floats exact_up = Product(x, up, rows, channels, 0, width);
  Floats want = Product(x, gate, rows, channels, 0, width);
  Floats got(rows * hidden);
  Floats exact(rows * hidden);
  for (std::size_t i = 0; i < want.size(); ++i) {
    want[i] = Silu(want[i]) * exact_up[i];
    exact[i / channels * hidden + i % channels] = want[i];
  }
  for (std::size_t t = 0; t < rows * channels / 64; ++t) {
    const std::size_t row8 = t / (channels / 8);
    const std::size_t column8 = t % (channels / 8);
    const auto v =
        ReadTile(joined.data() + JoinedTileOffset(row8, column8, packed));
    for (std::size_t i = 0; i < 64; ++i) {
      got[(row8 * 8 + i / 8) * hidden + column8 * 8 + i % 8] = v[i];
    }
  }
  const double error = RelativeError(got, exact);
  ArrayModel second({&joined, &blocks, &result});
  CHECK(second.Run(superroc::npu::LevelStream(ffn.Down(rows, channels))));
  const double whole =
      RelativeError(ReadPlain(result, rows, width, width),
                    Product(exact, down, rows, width, 0, channels));
  std::cout << "feed-forward " << rows << " x " << width << ", " << channels
            << " of " << hidden << " channels: hidden " << error * 100
            << " %, result " << whole * 100 << " %\n";
  CHECK(error < 0.03);
  CHECK(whole < 0.03);
}

void TestRefusals() {
  LevelRun good;
  good.rows = 512;
  good.columns = 6656;
  good.weight_rows = 1024;
  CHECK(!superroc::npu::LevelStream(good).empty());
  const auto refused = [&](auto change) {
    LevelRun run = good;
    change(run);
    return superroc::npu::LevelStream(run).empty();
  };
  CHECK(refused([](LevelRun& r) { r.rows = 256; }));
  CHECK(refused([](LevelRun& r) { r.rows = 0; }));
  CHECK(refused([](LevelRun& r) { r.columns = 6700; }));
  CHECK(refused([](LevelRun& r) { r.columns = 19968; }));  // 78 steps.
  CHECK(!refused([](LevelRun& r) { r.columns = 19968, r.steps = 39; }));
  CHECK(refused([](LevelRun& r) { r.weight_rows = 512; }));
  CHECK(!refused([](LevelRun& r) { r.weight_rows = 6656; }));
  CHECK(refused([](LevelRun& r) { r.weight_rows = 1536, r.join = true; }));
  CHECK(refused([](LevelRun& r) { r.first_step = 26; }));
  CHECK(refused([](LevelRun& r) { r.result_pitch = 1000; }));
}

}  // namespace

int main() {
  TestPlain(512, 512, 1024, 1024, 0, 0);
  TestPlain(1024, 256, 2048, 2560, 0, 0);
  TestPlain(512, 1024, 1024, 1024, 1, 2);
  TestPlain(1024, 512, 2560, 2560, 0, 0);
  TestFfn(1024, 1024, 1536, 1024, 1024);
  TestFfn(512, 1024, 2048, 1536, 512);
  TestRefusals();
  std::cout << (failures == 0 ? "all checks passed\n" : "checks failed\n");
  return failures == 0 ? 0 : 1;
}
