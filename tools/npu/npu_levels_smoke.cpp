// Checks the NPU's program for 4-bit weights without a model: the share of a
// random gated feed-forward block (src/npu/level_ffn.hpp) against the same
// block on the CPU. First each of the two runs alone, so that a wrong result
// names its run, then both as a chain, then, with --seconds, one chain after
// the other to measure speed and power.
//
//   superroc_npu_levels_smoke NPU_DIR WIDTH CHANNELS [--seconds S]
//
// SUPERROC_SMOKE_STEPS=2, 3 or 4 checks the program of another step set.
//
// The engine's own question comes first: may the NPU and the GPU work together
// on this machine?
//
// Exit codes: 0 good, 64 wrong use, 3 the machine may not, 4 no NPU or no
// memory, 5 a run failed, 6 a wrong result.
#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/fp4_steps.hpp"
#include "src/npu/level_ffn.hpp"
#include "src/npu/npu_config.hpp"
#include "src/npu/npu_gemm.hpp"
#include "src/npu/npu_stage.hpp"
#include "src/npu/platform_gate.hpp"
#include "src/npu/weight_rows.hpp"

namespace {

using superroc::npu::LevelFfn;
using superroc::npu::LevelRun;
using superroc::npu::NpuGemm;
using superroc::npu::NpuRun;
using Clock = std::chrono::steady_clock;

// A replay on the CPU with the cores' own code was 0.013 off.
constexpr double kLargestError = 0.03;
constexpr std::size_t kMostRows = 4096;
// Rows between two that are compared.
constexpr std::size_t kRowStep = 509;

struct Block {
  LevelFfn ffn;
  std::vector<std::uint8_t> file[3];  // up, gate, down
  std::vector<float> weight[3];
  std::vector<std::uint16_t> input;

  Block(std::size_t width, std::size_t channels) : ffn{width, channels} {
    std::mt19937 random(3);
    std::normal_distribution<float> normal;
    for (int m = 0; m < 3; ++m) {
      file[m].resize(width * channels / 32 * 17);
      for (std::size_t i = 0; i < file[m].size(); ++i) {
        file[m][i] = static_cast<std::uint8_t>(i % 17 == 16 ? 34 + random() % 8
                                                            : random());
      }
      weight[m].resize(width * channels);
      superroc::quant::DequantizeROCMFP4_Fast(file[m].data(), weight[m].data(),
                                              weight[m].size());
    }
    input.resize(kMostRows * width);
    for (std::uint16_t& v : input) {
      v = __builtin_bit_cast(std::uint16_t,
                             static_cast<_Float16>(normal(random)));
    }
  }

  // Row `row` of the hidden channels and of the result.
  void Exact(std::size_t row, std::vector<double>* hidden,
             std::vector<double>* result) const {
    const std::size_t width = ffn.width;
    std::vector<double> x(width);
    for (std::size_t k = 0; k < width; ++k) {
      x[k] = superroc::npu::HalfBitsToFloat(input[row * width + k]);
    }
    hidden->assign(ffn.channels, 0);
    for (std::size_t c = 0; c < ffn.channels; ++c) {
      double up = 0;
      double gate = 0;
      for (std::size_t k = 0; k < width; ++k) {
        up += x[k] * double{weight[0][c * width + k]};
        gate += x[k] * double{weight[1][c * width + k]};
      }
      (*hidden)[c] = up * gate / (1.0 + std::exp(-gate));
    }
    result->assign(width, 0);
    for (std::size_t n = 0; n < width; ++n) {
      for (std::size_t c = 0; c < ffn.channels; ++c) {
        (*result)[n] += (*hidden)[c] * double{weight[2][n * ffn.channels + c]};
      }
    }
  }
};

class Error {
public:
  void Add(double got, double want) {
    off_ += (got - want) * (got - want);
    all_ += want * want;
  }
  [[nodiscard]] double Part() const { return std::sqrt(off_ / all_); }

private:
  double off_ = 0;
  double all_ = 0;
};

struct Runner {
  NpuGemm* gemm;
  hipStream_t stream;

  bool Run(std::span<const NpuRun> runs, double* ms) const {
    const auto start = Clock::now();
    const bool ok =
        gemm->Submit(stream, runs) && gemm->Wait(stream, gemm->Ticket()) &&
        hipStreamSynchronize(stream) == hipSuccess && gemm->Healthy();
    *ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return ok;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 && (argc != 6 || std::strcmp(argv[4], "--seconds") != 0)) {
    std::fprintf(stderr, "usage: %s NPU_DIR WIDTH CHANNELS [--seconds S]\n",
                 argv[0]);
    return 64;
  }
  const std::size_t width = std::strtoul(argv[2], nullptr, 10);
  const std::size_t channels = std::strtoul(argv[3], nullptr, 10);
  const double seconds = argc == 6 ? std::atof(argv[5]) : 0.0;
  const char* const steps = std::getenv("SUPERROC_SMOKE_STEPS");
  const int set = steps == nullptr ? 1 : std::atoi(steps);
  if (set < 1 || set > 4 || !superroc::core::SelectFp4Steps(set)) {
    std::fprintf(stderr, "the step set is 1, 2, 3 or 4\n");
    return 64;
  }
  std::printf("step set %d\n", set);
  if (!LevelFfn{width, channels}.Valid()) {
    std::fprintf(stderr, "the array has no block of %zu x %zu\n", width,
                 channels);
    return 64;
  }
  const auto facts = superroc::npu::ReadPlatformFacts();
  const auto verdict = superroc::npu::MayOverlapNpuAndGpu(facts);
  if (verdict != superroc::npu::OverlapVerdict::Allowed &&
      std::getenv("SUPERROC_NPU_PLUGIN") == nullptr) {
    std::fprintf(stderr, "%s\n",
                 superroc::npu::VerdictExplanation(verdict).c_str());
    return 3;
  }
  const auto files = superroc::npu::LevelFilesFor(argv[1]);
  std::string error;
  if (!superroc::npu::VerifyImage(files, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 4;
  }
  const Block block(width, channels);
  const LevelFfn& ffn = block.ffn;
  NpuGemm::Config config;
  config.xclbin = files.xclbin;
  config.tokens = kMostRows;
  auto gemm = NpuGemm::Create(config, facts, &error);
  hipStream_t stream = nullptr;
  void* d_input = nullptr;
  if (gemm == nullptr || hipStreamCreate(&stream) != hipSuccess ||
      hipMalloc(&d_input, block.input.size() * 2) != hipSuccess ||
      hipMemcpy(d_input, block.input.data(), block.input.size() * 2,
                hipMemcpyHostToDevice) != hipSuccess) {
    std::fprintf(stderr, "no NPU: %s\n", error.c_str());
    return 4;
  }
  const int input = gemm->NewBuffer(ffn.InputBytes(kMostRows), &error);
  const int hidden = gemm->NewBuffer(ffn.HiddenBytes(kMostRows), &error);
  const int result = gemm->NewBuffer(ffn.ResultBytes(kMostRows), &error);
  const int packed = gemm->NewBuffer(ffn.WeightBytes(), &error);
  if (input < 0 || hidden < 0 || result < 0 || packed < 0) {
    std::fprintf(stderr, "no memory: %s\n", error.c_str());
    return 4;
  }
  if (!superroc::npu::PackLevelFfn(
          ffn,
          {superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST, block.file[0].data(),
           block.file[1].data(), block.file[2].data(), channels},
          static_cast<std::uint8_t*>(gemm->Host(packed))) ||
      !gemm->FinalizeWeights(packed)) {
    std::fprintf(stderr, "the weights could not be packed\n");
    return 4;
  }

  const Runner runner{gemm.get(), stream};
  const auto* tiles = static_cast<const std::uint8_t*>(gemm->Host(hidden));
  const auto* values = static_cast<const std::uint16_t*>(gemm->Host(result));
  // What a wrong or missing run would leave: nothing that looks right. Written
  // by the GPU, so that no line of the CPU's cache lands on a result later.
  const auto clear = [&](int id, std::size_t bytes) {
    return hipMemsetAsync(gemm->Device(id), 0x5A, bytes, stream) ==
               hipSuccess &&
           hipStreamSynchronize(stream) == hipSuccess;
  };
  bool good = true;
  std::array<NpuRun, 2> chain{};
  double products = 0;
  for (const std::size_t rows :
       {std::size_t{512}, std::size_t{1536}, std::size_t{2560}, kMostRows}) {
    chain = {{{input, packed, hidden,
               gemm->LevelProgram(ffn.Gated(rows, channels), &error)},
              {hidden, packed, result,
               gemm->LevelProgram(ffn.Down(rows, channels), &error)}}};
    if (chain[0].program < 0 || chain[1].program < 0) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 4;
    }
    products =
        3.0 * static_cast<double>(rows * width) * static_cast<double>(channels);
    double gated_ms = 0;
    double down_ms = 0;
    double chain_ms = 0;
    if (!clear(hidden, ffn.HiddenBytes(rows)) ||
        !clear(result, ffn.ResultBytes(rows)) ||
        !superroc::npu::LaunchNpuLevelInput(
            d_input, static_cast<std::uint8_t*>(gemm->Device(input)), rows,
            rows, width, stream) ||
        !runner.Run(std::span(chain).first(1), &gated_ms) ||
        !runner.Run(std::span(chain).last(1), &down_ms)) {
      std::fprintf(stderr, "a run failed: %s\n", gemm->LastError().c_str());
      return 5;
    }
    Error gated;
    Error whole;
    std::vector<double> h;
    std::vector<double> y;
    const auto result_value = [&](std::size_t i) {
      return double{__builtin_bit_cast(
          float, static_cast<std::uint32_t>(values[i]) << 16)};
    };
    for (std::size_t row = 0; row < rows; row += kRowStep) {
      block.Exact(row, &h, &y);
      for (std::size_t c = 0; c < channels; ++c) {
        const std::uint8_t* group =
            tiles + superroc::npu::JoinedTileOffset(row / 8, c / 8, channels) +
            row % 8 * 9;
        gated.Add(group[0] == 0
                      ? 0.0
                      : std::ldexp(static_cast<std::int8_t>(group[1 + c % 8]),
                                   int{group[0]} - 133),
                  h[c]);
      }
      for (std::size_t n = 0; n < width; ++n) {
        whole.Add(result_value(row * width + n), y[n]);
      }
    }
    // The chain gives the same bytes as its runs one by one.
    const std::vector<std::uint16_t> before(values, values + rows * width);
    if (!clear(result, ffn.ResultBytes(rows)) ||
        !runner.Run(chain, &chain_ms)) {
      std::fprintf(stderr, "a chain failed: %s\n", gemm->LastError().c_str());
      return 5;
    }
    const bool same =
        std::memcmp(before.data(), values, before.size() * 2) == 0;
    // Written so that a result that is not a number counts as wrong.
    const bool right =
        gated.Part() < kLargestError && whole.Part() < kLargestError && same;
    good = good && right;
    std::printf(
        "rows %4zu: gate, up %.2f ms, error %.4f; down %.2f ms, error %.4f; "
        "chain %.2f ms, %.2f T products/s, %s%s\n",
        rows, gated_ms, gated.Part(), down_ms, whole.Part(), chain_ms,
        products / chain_ms / 1e9, same ? "same bytes" : "OTHER BYTES",
        right ? "" : "  WRONG");
  }
  if (!good) {
    return 6;
  }
  if (seconds > 0) {
    const auto start = Clock::now();
    double ms = 0;
    double past = 0;
    int count = 0;
    while (
        (past = std::chrono::duration<double>(Clock::now() - start).count()) <
        seconds) {
      if (!runner.Run(chain, &ms)) {
        std::fprintf(stderr, "a chain failed: %s\n", gemm->LastError().c_str());
        return 5;
      }
      ++count;
    }
    std::printf("%d chains of %zu rows in %.2f s: %.2f T products/s\n", count,
                kMostRows, past, count * products / past / 1e12);
  }
  (void)hipFree(d_input);
  (void)hipStreamDestroy(stream);
  return 0;
}
