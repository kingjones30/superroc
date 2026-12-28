// Checks the NPU without a model: for every row count that has a program, one
// product of random matrices against the same product on the CPU, then, with
// --seconds, one run after the other to measure speed and power.
//
//   superroc_npu_smoke NPU_DIR WIDTH[,WIDTH...] [--seconds S]
//
// Several widths take turns on one open NPU, as a model with products of
// several widths uses it.
//
// It asks the same question as the engine before it opens the device: may the
// NPU and the GPU work together on this machine?
//
// Exit codes: 0 good, 64 wrong use, 3 the machine may not, 4 no NPU or no
// memory, 5 a run failed, 6 a wrong result.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "src/npu/npu_config.hpp"
#include "src/npu/npu_gemm.hpp"
#include "src/npu/platform_gate.hpp"
#include "src/npu/qwen_codecs.hpp"

namespace {

using superroc::npu::kProgramRowQuantum;
using superroc::npu::kProgramRows;
using superroc::npu::kProgramRowsMin;
using superroc::npu::kSliceColumns;
using superroc::npu::NpuGemm;
using Clock = std::chrono::steady_clock;

// A run's error against the exact product was measured to be 0.010 of it.
constexpr double kLargestError = 0.015;
// Rows between two that are compared.
constexpr std::size_t kRowStep = 61;

double Seconds(Clock::time_point from) {
  return std::chrono::duration<double>(Clock::now() - from).count();
}

struct Runner {
  NpuGemm* gemm;
  hipStream_t stream;
  int a;
  int b;
  int c;

  bool Run(int program, double* ms) const {
    const auto start = Clock::now();
    const bool ok = gemm->Submit(stream, a, &b, &c, 1, program) &&
                    gemm->Wait(stream, gemm->Ticket()) &&
                    hipStreamSynchronize(stream) == hipSuccess &&
                    gemm->Healthy();
    *ms = 1e3 * Seconds(start);
    if (!ok) {
      std::printf("run failed: %s\n", gemm->LastError().c_str());
    }
    return ok;
  }
};

// The root mean square of the error, as a part of the result's.
double Error(const std::uint8_t* out, const std::vector<float>& a,
             const std::vector<float>& w, std::size_t rows, std::size_t k) {
  const std::vector<float> y = superroc::npu::DecodeOutput(out, rows);
  double sum = 0;
  double off = 0;
  for (std::size_t r = 0; r < rows; r += kRowStep) {
    for (std::size_t n = 0; n < kSliceColumns; ++n) {
      double exact = 0;
      for (std::size_t i = 0; i < k; ++i) {
        exact += double{a[r * k + i]} * double{w[n * k + i]};
      }
      const double d = double{y[r * kSliceColumns + n]} - exact;
      sum += exact * exact;
      off += d * d;
    }
  }
  return std::sqrt(off / sum);
}

}  // namespace

int main(int argc, char** argv) {
  const auto usage = [&] {
    std::fprintf(stderr, "usage: %s NPU_DIR WIDTH[,WIDTH...] [--seconds S]\n",
                 argv[0]);
    return 64;
  };
  if (argc != 3 && (argc != 5 || std::strcmp(argv[3], "--seconds") != 0)) {
    return usage();
  }
  const std::string dir = argv[1];
  std::vector<std::uint32_t> widths;
  for (const char* at = argv[2]; *at != '\0';) {
    char* end = nullptr;
    widths.push_back(static_cast<std::uint32_t>(std::strtoul(at, &end, 10)));
    if (end == at || widths.back() == 0 || widths.back() % 64 != 0) {
      return usage();
    }
    at = *end == ',' ? end + 1 : end;
  }
  const double seconds = argc == 5 ? std::atof(argv[4]) : 0.0;
  if (widths.empty()) {
    return usage();
  }
  // The buffers are made for the widest one.
  const std::uint32_t k = *std::max_element(widths.begin(), widths.end());

  const auto facts = superroc::npu::ReadPlatformFacts();
  const auto verdict = superroc::npu::MayOverlapNpuAndGpu(facts);
  std::printf("firmware %s, AGESA %s\n", facts.pmfw.c_str(),
              facts.agesa.c_str());
  if (verdict != superroc::npu::OverlapVerdict::Allowed) {
    std::printf("%s\n", superroc::npu::VerdictExplanation(verdict).c_str());
    return 3;
  }

  const auto files = superroc::npu::ProgramFilesFor(dir, kProgramRows, k);
  std::string error;
  std::unique_ptr<NpuGemm> gemm;
  if (superroc::npu::VerifyProgram(files, kProgramRows, k, &error)) {
    gemm = NpuGemm::Create({files.xclbin, files.insts, kProgramRows,
                            kProgramRows, k, kSliceColumns},
                           facts, &error);
  }
  hipStream_t stream = nullptr;
  if (gemm == nullptr || hipStreamCreate(&stream) != hipSuccess) {
    std::printf("no NPU: %s\n", error.c_str());
    return 4;
  }
  const int input = gemm->NewBuffer(gemm->ABytes(), &error);
  const int result = gemm->NewBuffer(gemm->CBytes(), &error);
  if (input < 0 || result < 0) {
    std::printf("no memory for the NPU: %s\n", error.c_str());
    return 4;
  }

  std::mt19937 random(1234);
  std::normal_distribution<float> normal;
  struct Product {
    std::uint32_t k;
    Runner npu;
    std::vector<float> a;
    std::vector<float> w;
  };
  std::vector<Product> products;
  for (const std::uint32_t width : widths) {
    std::vector<float> a(std::size_t{kProgramRows} * width);
    std::vector<float> w(std::size_t{kSliceColumns} * width);
    for (float& v : a) {
      v = normal(random);
    }
    for (float& v : w) {
      v = 0.05F * normal(random);
    }
    const auto b_bytes = superroc::npu::EncodeWeights(w.data(), width);
    const int weights = gemm->NewBuffer(b_bytes.size(), &error);
    if (weights < 0) {
      std::printf("no memory for the NPU: %s\n", error.c_str());
      return 4;
    }
    std::memcpy(gemm->Host(weights), b_bytes.data(), b_bytes.size());
    if (!gemm->FinalizeWeights(weights)) {
      std::printf("no NPU: it did not take the weights\n");
      return 4;
    }
    products.push_back(
        {width,
         {gemm.get(), stream, input, weights, result},
         superroc::npu::DecodeActivations(
             superroc::npu::EncodeActivations(a.data(), kProgramRows, width)
                 .data(),
             kProgramRows, width),
         superroc::npu::DecodeWeights(b_bytes.data(), width)});
  }

  // Down and up again, so that every row count follows a larger and a smaller
  // one: a run may not go on with what the one before left in the array.
  std::vector<std::uint32_t> order;
  for (std::uint32_t r = kProgramRows; r >= kProgramRowsMin;
       r -= kProgramRowQuantum) {
    order.push_back(r);
  }
  for (std::size_t i = order.size(); i-- > 1;) {
    order.push_back(order[i - 1]);
  }
  int program = 0;
  bool good = true;
  for (std::size_t step = 0; step < order.size() * products.size(); ++step) {
    const std::uint32_t rows = order[step / products.size()];
    const auto& [width, npu, a, w] = products[step % products.size()];
    program = gemm->ProgramForRows(rows, width, dir, &error);
    if (program < 0) {
      std::printf("%u rows of %u: %s\n", rows, width, error.c_str());
      return 4;
    }
    const auto a_bytes =
        superroc::npu::EncodeActivations(a.data(), rows, width);
    std::memcpy(gemm->Host(npu.a), a_bytes.data(), a_bytes.size());
    std::memset(gemm->Host(npu.c), 0, gemm->CBytes());
    // The host touched C to detect incomplete writes. Publish those dirty
    // cache lines before DMA, just as for the other host-written buffer.
    if (!gemm->FinalizeWeights(npu.c)) {
      std::fprintf(stderr, "could not sync the cleared output buffer\n");
      return 4;
    }
    double ms = 0;
    if (!npu.Run(program, &ms)) {
      std::printf("%u rows of %u: the run failed\n", rows, width);
      return 5;
    }
    const double part = Error(
        static_cast<const std::uint8_t*>(gemm->Host(npu.c)), a, w, rows, width);
    const bool ok = part < kLargestError;
    good = good && ok;
    std::printf("%u rows of %u: %.3f ms, error %.5f %s\n", rows, width, ms,
                part, ok ? "good" : "WRONG");
  }
  if (!good) {
    return 6;
  }

  const auto& [width, npu, a, w] = products.back();
  for (const auto start = Clock::now(); Seconds(start) < seconds;) {
    const auto second = Clock::now();
    int runs = 0;
    double ms = 0;
    while (Seconds(second) < 1.0) {
      if (!npu.Run(program, &ms)) {
        return 5;
      }
      ++runs;
    }
    const double took = Seconds(second);
    std::printf("%d runs, %.3f ms each, %.2f T products/s\n", runs,
                1e3 * took / runs,
                1e-12 * runs * kProgramRows * static_cast<double>(width) *
                    kSliceColumns / took);
  }
  (void)hipStreamDestroy(stream);
  return 0;
}
