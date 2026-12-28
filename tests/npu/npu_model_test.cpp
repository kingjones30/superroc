// The stand-in for the NPU (npu_model_backend.hip): its products have the error
// that a real run was measured to have, and a run lasts as long as asked. GPU,
// no NPU.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/npu/level_ffn.hpp"
#include "src/npu/npu_gemm.hpp"
#include "src/npu/npu_stage.hpp"
#include "src/npu/platform_gate.hpp"
#include "src/npu/qwen_codecs.hpp"
#include "src/npu/weight_rows.hpp"

namespace {

int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      ++failures;                                                      \
      std::cerr << "FAIL " << #cond << " (line " << __LINE__ << ")\n"; \
    }                                                                  \
  } while (0)

constexpr std::uint32_t kRows = 1024;
constexpr std::uint32_t kInput = 2048;
constexpr std::uint32_t kColumns = 1024;

// A platform on which a real NPU must stay off: the stand-in runs all the same.
superroc::npu::PlatformFacts NoNpu() {
  return {};
}

std::unique_ptr<superroc::npu::NpuGemm> Make() {
  std::string error;
  auto gemm = superroc::npu::NpuGemm::Create(
      {"/nowhere/gemm.xclbin", "/nowhere/gemm-1024x2048.insts", kRows, kRows,
       kInput, kColumns},
      NoNpu(), &error);
  if (gemm == nullptr)
    std::cerr << error << "\n";
  return gemm;
}

void TestProduct() {
  setenv("SUPERROC_NPU_MODEL_COMPUTE", "1", 1);
  unsetenv("SUPERROC_NPU_MODEL_RATE");
  auto gemm = Make();
  CHECK(gemm != nullptr);
  if (gemm == nullptr)
    return;
  std::mt19937 random(7);
  std::normal_distribution<float> normal;
  std::vector<float> x(std::size_t{kRows} * kInput);
  std::vector<float> w(std::size_t{kColumns} * kInput);
  for (float& v : x)
    v = normal(random);
  for (float& v : w)
    v = 0.05F * normal(random);
  const auto a = superroc::npu::EncodeActivations(x.data(), kRows, kInput);
  const auto b = superroc::npu::EncodeWeights(w.data(), kInput);
  CHECK(a.size() == gemm->ABytes());
  CHECK(b.size() == gemm->BBytes());
  std::string error;
  const int a_id = gemm->NewBuffer(a.size(), &error);
  const int b_id = gemm->NewBuffer(b.size(), &error);
  const int c_id = gemm->NewBuffer(gemm->CBytes(), &error);
  std::memcpy(gemm->Host(a_id), a.data(), a.size());
  std::memcpy(gemm->Host(b_id), b.data(), b.size());
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreate(&stream) == hipSuccess);
  CHECK(gemm->Submit(stream, a_id, &b_id, &c_id, 1));
  CHECK(gemm->Wait(stream, gemm->Ticket()));
  CHECK(hipStreamSynchronize(stream) == hipSuccess);
  CHECK(gemm->Healthy());
  const auto xd = superroc::npu::DecodeActivations(a.data(), kRows, kInput);
  const auto wd = superroc::npu::DecodeWeights(b.data(), kInput);
  const auto y = superroc::npu::DecodeOutput(
      static_cast<const std::uint8_t*>(gemm->Host(c_id)), kRows);
  double sum = 0;
  double off = 0;
  for (std::size_t r = 0; r < kRows; r += 7) {
    for (std::size_t n = 0; n < kColumns; ++n) {
      double exact = 0;
      for (std::size_t k = 0; k < kInput; ++k)
        exact += double{xd[r * kInput + k]} * double{wd[n * kInput + k]};
      const double d = double{y[r * kColumns + n]} - exact;
      sum += exact * exact;
      off += d * d;
    }
  }
  const double error_part = std::sqrt(off / sum);
  std::cout << "error of a run " << error_part << "\n";
  CHECK(error_part > 0.008);
  CHECK(error_part < 0.012);
  (void)hipStreamDestroy(stream);
}

void TestTime() {
  setenv("SUPERROC_NPU_MODEL_COMPUTE", "0", 1);
  // 20 runs of 2.1475 G products at 1 T products per second: 42.9 ms.
  setenv("SUPERROC_NPU_MODEL_RATE", "1", 1);
  setenv("SUPERROC_NPU_MODEL_TRAFFIC", "1", 1);
  auto gemm = Make();
  CHECK(gemm != nullptr);
  if (gemm == nullptr)
    return;
  std::string error;
  const int a = gemm->NewBuffer(gemm->ABytes(), &error);
  const int b = gemm->NewBuffer(gemm->BBytes(), &error);
  const int c = gemm->NewBuffer(gemm->CBytes(), &error);
  const std::vector<int> bs(20, b);
  const std::vector<int> cs(20, c);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreate(&stream) == hipSuccess);
  const auto start = std::chrono::steady_clock::now();
  CHECK(gemm->Submit(stream, a, bs.data(), cs.data(), 20));
  CHECK(gemm->Wait(stream, gemm->Ticket()));
  CHECK(hipStreamSynchronize(stream) == hipSuccess);
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
  std::cout << "20 runs " << ms << " ms\n";
  CHECK(ms > 42.8);
  CHECK(ms < 60.0);
  (void)hipStreamDestroy(stream);
}

std::uint16_t Half(float v) {
  return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(v));
}

// The NPU's share of a feed-forward block with 4-bit weights: the GPU writes
// the input, two runs follow each other, the GPU adds the result to what it has
// computed itself.
void TestFeedForward() {
  setenv("SUPERROC_NPU_MODEL_COMPUTE", "1", 1);
  unsetenv("SUPERROC_NPU_MODEL_RATE");
  constexpr std::size_t kLive = 500;  // The run takes 512 rows.
  constexpr std::size_t kTokens = 512;
  constexpr std::size_t kHidden = 2560;
  // More channels than the block is wide, as in a real model.
  const superroc::npu::LevelFfn ffn{1536, 2048};
  constexpr auto kType = superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
  std::mt19937 random(11);
  const std::size_t weights = ffn.width * kHidden;
  std::vector<std::uint8_t> file[3];  // up, gate, down
  std::vector<float> exact[3];
  for (int m = 0; m < 3; ++m) {
    file[m].resize(weights / 32 * 17);
    for (std::size_t i = 0; i < file[m].size(); ++i)
      file[m][i] = static_cast<std::uint8_t>(i % 17 == 16 ? 34 + random() % 8
                                                          : random());
    exact[m].resize(weights);
    superroc::quant::DequantizeROCMFP4_Fast(file[m].data(), exact[m].data(),
                                            weights);
  }
  std::normal_distribution<float> normal;
  std::vector<std::uint16_t> x(kLive * ffn.width);
  std::vector<float> xf(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = Half(normal(random));
    xf[i] = superroc::npu::HalfBitsToFloat(x[i]);
  }

  std::string error;
  superroc::npu::NpuGemm::Config config;
  config.xclbin = "/nowhere/levels.xclbin";
  config.tokens = kTokens;
  auto gemm = superroc::npu::NpuGemm::Create(config, NoNpu(), &error);
  CHECK(gemm != nullptr);
  if (gemm == nullptr)
    return;
  const int input = gemm->NewBuffer(ffn.InputBytes(kTokens), &error);
  const int hidden = gemm->NewBuffer(ffn.HiddenBytes(kTokens), &error);
  const int result = gemm->NewBuffer(ffn.ResultBytes(kTokens), &error);
  const int packed = gemm->NewBuffer(ffn.WeightBytes(), &error);
  CHECK(superroc::npu::PackLevelFfn(
      ffn, {kType, file[0].data(), file[1].data(), file[2].data(), kHidden},
      static_cast<std::uint8_t*>(gemm->Host(packed))));
  CHECK(gemm->FinalizeWeights(packed));
  const int gated =
      gemm->LevelProgram(ffn.Gated(kTokens, ffn.channels), &error);
  const int down = gemm->LevelProgram(ffn.Down(kTokens, ffn.channels), &error);
  CHECK(gated >= 0 && down >= 0 && gated != down);
  CHECK(gemm->LevelProgram(ffn.Gated(kTokens, ffn.channels), &error) == gated);
  superroc::npu::LevelRun impossible = ffn.Down(kTokens, ffn.channels);
  impossible.rows = 100;
  CHECK(gemm->LevelProgram(impossible, &error) < 0);

  hipStream_t stream = nullptr;
  void* d_x = nullptr;
  float* d_y = nullptr;
  std::vector<float> y(kLive * ffn.width, 1.0F);
  CHECK(hipStreamCreate(&stream) == hipSuccess);
  CHECK(hipMalloc(&d_x, x.size() * 2) == hipSuccess);
  CHECK(hipMalloc(&d_y, y.size() * 4) == hipSuccess);
  CHECK(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice) ==
        hipSuccess);
  CHECK(hipMemcpy(d_y, y.data(), y.size() * 4, hipMemcpyHostToDevice) ==
        hipSuccess);
  CHECK(superroc::npu::LaunchNpuLevelInput(
      d_x, static_cast<std::uint8_t*>(gemm->Device(input)), kLive, kTokens,
      ffn.width, stream));
  const superroc::npu::NpuRun runs[] = {{input, packed, hidden, gated},
                                        {hidden, packed, result, down}};
  CHECK(gemm->Submit(stream, runs));
  CHECK(gemm->Wait(stream, gemm->Ticket()));
  CHECK(superroc::npu::LaunchNpuAddResult(gemm->Device(result), d_y, kLive,
                                          ffn.width, stream));
  CHECK(hipStreamSynchronize(stream) == hipSuccess);
  CHECK(gemm->Healthy());
  CHECK(hipMemcpy(y.data(), d_y, y.size() * 4, hipMemcpyDeviceToHost) ==
        hipSuccess);

  double sum = 0;
  double off = 0;
  std::vector<double> h(ffn.channels);
  for (std::size_t r = 0; r < kLive; r += 83) {
    for (std::size_t c = 0; c < ffn.channels; ++c) {
      double up = 0;
      double gate = 0;
      for (std::size_t k = 0; k < ffn.width; ++k) {
        const double v = xf[r * ffn.width + k];
        up += v * double{exact[0][c * ffn.width + k]};
        gate += v * double{exact[1][c * ffn.width + k]};
      }
      h[c] = up * gate / (1.0 + std::exp(-gate));
    }
    for (std::size_t n = 0; n < ffn.width; ++n) {
      double want = 0;
      for (std::size_t c = 0; c < ffn.channels; ++c)
        want += h[c] * double{exact[2][n * kHidden + c]};
      const double d = double{y[r * ffn.width + n]} - 1.0 - want;
      sum += want * want;
      off += d * d;
    }
  }
  const double part = std::sqrt(off / sum);
  std::cout << "error of a feed-forward share " << part << "\n";
  CHECK(part < 0.03);
  (void)hipFree(d_x);
  (void)hipFree(d_y);
  (void)hipStreamDestroy(stream);
}

}  // namespace

int main() {
  TestProduct();
  TestFeedForward();
  TestTime();
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
