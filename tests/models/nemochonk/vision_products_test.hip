#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/blaslt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/testing/or_inf.hpp"

namespace superroc::models::nemochonk::vision {
__global__ void PackVisionHalf(const float*, __half*, unsigned);
__global__ void Split219(const float*, hip_bfloat16*, hip_bfloat16*, unsigned);
__global__ void Add219(float*, const float*, unsigned);
}  // namespace superroc::models::nemochonk::vision

namespace {

namespace vision = superroc::models::nemochonk::vision;
using superroc::models::qwen38_flash_next::rocm::BlasLt;
constexpr unsigned kReferenceRows = 64;
constexpr unsigned kThreads = 256;

void Require(bool ok, const std::string& message) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", message.c_str());
    std::exit(1);
  }
}

void Check(hipError_t status) {
  if (status != hipSuccess)
    Require(false, hipGetErrorString(status));
}

template<class T>
struct Device {
  T* data{};
  explicit Device(std::size_t count) {
    Check(hipMalloc(&data, count * sizeof(T)));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { Check(hipFree(data)); }
};

template<class Product>
float Time(hipStream_t stream, Product product) {
  hipEvent_t start{}, end{};
  Check(hipEventCreate(&start));
  Check(hipEventCreate(&end));
  product();
  Check(hipStreamSynchronize(stream));
  std::array<float, 5> times{};
  for (float& ms : times) {
    Check(hipEventRecord(start, stream));
    product();
    Check(hipEventRecord(end, stream));
    Check(hipEventSynchronize(end));
    Check(hipEventElapsedTime(&ms, start, end));
  }
  Check(hipEventDestroy(end));
  Check(hipEventDestroy(start));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

double RelativeError(const float* output, const std::vector<double>& reference) {
  std::vector<float> values(reference.size());
  Check(hipMemcpy(values.data(), output, values.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
  double diff = 0, norm = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double delta = values[i] - reference[i];
    diff += delta * delta;
    norm += reference[i] * reference[i];
  }
  return superroc::test::OrInf(std::sqrt(diff / norm));
}

bool Test(unsigned rows, unsigned in, unsigned out, float sigma,
          std::mt19937_64& rng, hipStream_t stream,
          superroc::hip::HipblasLtGemm& bf16, BlasLt& fp16) {
  std::normal_distribution<float> weight_dist(0, 0.02F), input_dist(0, sigma);
  const unsigned nx = rows * in, nw = in * out, ny = rows * out;
  std::vector<float> input(nx);
  for (float& x : input)
    x = input_dist(rng);
  std::vector<std::uint16_t> half_weights(nw), bf_weights(nw);
  std::vector<double> reference(kReferenceRows * out);
  std::vector<double> column(in);
  for (unsigned j = 0; j < out; ++j) {
    for (unsigned k = 0; k < in; ++k) {
      const unsigned index = j * in + k;
      half_weights[index] = superroc::quant::FloatToFp16(weight_dist(rng));
      const float w = superroc::quant::Fp16ToFloat(half_weights[index]);
      column[k] = w;
      const auto bits = std::bit_cast<std::uint32_t>(w);
      bf_weights[index] = static_cast<std::uint16_t>(
          (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    }
    for (unsigned r = 0; r < kReferenceRows; ++r) {
      double sum = 0;
      for (unsigned k = 0; k < in; ++k)
        sum += column[k] * static_cast<double>(input[r * in + k]);
      reference[r * out + j] = sum;
    }
  }

  Device<float> x(nx), y(ny), tail(ny);
  Device<hip_bfloat16> hi(nx), lo(nx);
  Device<std::uint16_t> wh(nw), wb(nw);
  Check(hipMemcpy(x.data, input.data(), nx * sizeof(float), hipMemcpyHostToDevice));
  Check(hipMemcpy(wh.data, half_weights.data(), nw * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice));
  Check(hipMemcpy(wb.data, bf_weights.data(), nw * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice));
  const unsigned blocks = (nx + kThreads - 1) / kThreads;
  const float two_ms = Time(stream, [&] {
    vision::Split219<<<blocks, kThreads, 0, stream>>>(x.data, hi.data, lo.data, nx);
    Check(hipGetLastError());
    if (!bf16.RunBf16(wb.data, hi.data, y.data, rows, out, in, stream) ||
        !bf16.RunBf16(wb.data, lo.data, tail.data, rows, out, in, stream))
      Require(false, "BF16 product failed");
    vision::Add219<<<(ny + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        y.data, tail.data, ny);
    Check(hipGetLastError());
  });
  const double two_error = RelativeError(y.data, reference);
  std::string error;
  Require(fp16.Prepare(HIP_R_16F, out, rows, in, &error), error);
  const float one_ms = Time(stream, [&] {
    vision::PackVisionHalf<<<blocks, kThreads, 0, stream>>>(
        x.data, reinterpret_cast<__half*>(hi.data), nx);
    Check(hipGetLastError());
    Require(fp16.Gemm(wh.data, hi.data, y.data, HIP_R_16F, out, rows, in,
                      &error), error);
  });
  const double one_error = RelativeError(y.data, reference);
  const float own_ms = Time(stream, [&] {
    auto* packed = reinterpret_cast<__half*>(hi.data);
    vision::PackVisionHalf<<<blocks, kThreads, 0, stream>>>(x.data, packed, nx);
    Check(hipGetLastError());
    if (!superroc::models::qwen38_flash_next::rocm::UnquantizedF16Gemm(
            wh.data, packed, y.data, rows, out, in, stream))
      Require(false, "the FP16 product refuses this shape");
    Check(hipGetLastError());
  });
  const double own_error = RelativeError(y.data, reference);
  const double tera_ms = 2.0 * rows * in * out / 1e9;
  auto accurate = [&](double error) {
    return error < 5e-4 && error <= two_error;
  };
  const bool pass = std::isfinite(two_error) && accurate(one_error) &&
                    accurate(own_error);
  std::printf("rows=%u in=%u out=%u sigma=%g bf16_l2=%.10g bf16_ms=%.6f "
              "fp16_l2=%.10g fp16_ms=%.6f "
              "own_l2=%.10g own_ms=%.6f own_tflops=%.6f %s\n",
              rows, in, out, sigma, two_error, two_ms, one_error, one_ms,
              own_error, own_ms, tera_ms / own_ms, pass ? "PASS" : "FAIL");
  return pass;
}

}  // namespace

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    std::printf("SKIP no GPU\n");
    return 77;
  }
  hipStream_t stream{};
  Check(hipStreamCreate(&stream));
  bool pass = true;
  {
    std::mt19937_64 rng(0x51ab1e);
    superroc::hip::HipblasLtGemm bf16(
        superroc::hip::HipblasLtGemmOptions{.ignore_environment = true});
    std::string error;
    auto fp16 = BlasLt::Create(stream, &error);
    Require(fp16 != nullptr, error);
    for (unsigned rows : {2048U, 1372U}) {
      pass &= Test(rows, 2048, 2048, 1, rng, stream, bf16, *fp16);
      pass &= Test(rows, 2048, 6144, 1, rng, stream, bf16, *fp16);
      pass &= Test(rows, 6144, 2048, 1, rng, stream, bf16, *fp16);
    }
    pass &= Test(1372, 6144, 2048, 30, rng, stream, bf16, *fp16);
  }
  Check(hipStreamDestroy(stream));
  return pass ? 0 : 1;
}
