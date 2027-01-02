// Check fused image attention against double precision on the CPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/nemochonk/vision/fused_attention.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 128;
constexpr unsigned kHidden = kHeads * kHeadDim;
constexpr double kScoreScale = 0.08838834764831845;
constexpr unsigned kGuardBytes = 4096;

void CheckHip(hipError_t error, int line) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "FAIL hip %s at line %d\n", hipGetErrorString(error),
                 line);
    std::exit(1);
  }
}

#define CHECK_HIP(call) CheckHip((call), __LINE__)

std::uint16_t ToF16(double value) {
  return superroc::quant::FloatToFp16(static_cast<float>(value));
}

double FromF16(std::uint16_t value) {
  return static_cast<double>(superroc::quant::Fp16ToFloat(value));
}

double Median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

}  // namespace

int main() {
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::printf("SKIP no GPU\n");
    return 77;
  }
  hipStream_t stream = nullptr;
  CHECK_HIP(hipStreamCreate(&stream));
  const unsigned counts[] = {1, 63, 64, 65, 1000, 4096, 9564};
  bool failed = false;
  std::mt19937_64 rng(0x51ab1e);
  std::normal_distribution<double> normal(0.0, 1.0);
  const double stretch = std::sqrt(2.0);
  for (unsigned count : counts) {
    const std::size_t plane = static_cast<std::size_t>(count) * kHeadDim;
    std::vector<std::uint16_t> q(kHeads * plane), k(kHeads * plane),
        v(kHeads * plane);
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] = ToF16(normal(rng) * stretch);
      k[i] = ToF16(normal(rng) * stretch);
      v[i] = ToF16(normal(rng));
    }
    // Check every row of small cases and sample larger pictures.
    const unsigned refs = std::min(count, 64U);
    std::vector<unsigned> ref_rows(refs);
    for (unsigned j = 0; j < refs; ++j)
      ref_rows[j] = refs == 1 ? 0 : j * (count - 1) / (refs - 1);
    std::vector<double> ref(refs * kHidden, 0.0);
    std::vector<double> scores(count);
    for (unsigned j = 0; j < refs; ++j) {
      for (unsigned h = 0; h < kHeads; ++h) {
        const std::uint16_t* qr = &q[(h * count + ref_rows[j]) * kHeadDim];
        double maximum = -1e300;
        for (unsigned c = 0; c < count; ++c) {
          const std::uint16_t* kr = &k[(h * count + c) * kHeadDim];
          double dot = 0;
          for (unsigned d = 0; d < kHeadDim; ++d)
            dot += FromF16(qr[d]) *
                   FromF16(kr[d]);
          scores[c] = dot * kScoreScale;
          maximum = std::max(maximum, scores[c]);
        }
        double sum = 0;
        for (unsigned c = 0; c < count; ++c) {
          scores[c] = std::exp(scores[c] - maximum);
          sum += scores[c];
        }
        double* out = &ref[(j * kHeads + h) * kHeadDim];
        for (unsigned c = 0; c < count; ++c) {
          const double weight = scores[c] / sum;
          const std::uint16_t* vr = &v[(h * count + c) * kHeadDim];
          for (unsigned d = 0; d < kHeadDim; ++d)
            out[d] += weight * FromF16(vr[d]);
        }
      }
    }

    std::uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr;
    float* output = nullptr;
    const std::size_t output_bytes = q.size() * sizeof(float);
    const std::size_t bytes = q.size() * sizeof(std::uint16_t);
    CHECK_HIP(hipMalloc(&dq, bytes));
    CHECK_HIP(hipMalloc(&dk, bytes));
    CHECK_HIP(hipMalloc(&dv, bytes));
    CHECK_HIP(hipMalloc(&output, output_bytes + kGuardBytes));
    CHECK_HIP(hipMemcpy(dq, q.data(), bytes, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dk, k.data(), bytes, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv, v.data(), bytes, hipMemcpyHostToDevice));

    auto run = [&](unsigned chunk) {
      for (unsigned begin = 0; begin < count; begin += chunk) {
        superroc::models::nemochonk::vision::FusedImageAttention(
            dq, dk, dv, output, count, begin, std::min(chunk, count - begin),
            stream);
      }
    };
    auto guard_ok = [&](unsigned char expected) {
      std::vector<unsigned char> guard(kGuardBytes);
      CHECK_HIP(hipMemcpy(guard.data(), output + q.size(), kGuardBytes,
                          hipMemcpyDeviceToHost));
      return std::all_of(guard.begin(), guard.end(),
                         [expected](unsigned char x) { return x == expected; });
    };
    std::vector<float> single(q.size()), sliced(q.size());
    CHECK_HIP(hipMemsetAsync(output, 0xa5, output_bytes + kGuardBytes, stream));
    run(count);
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(single.data(), output, output_bytes, hipMemcpyDeviceToHost));
    const bool single_guard = guard_ok(0xa5);

    // Different initial bytes expose any rows left unwritten by both runs.
    CHECK_HIP(hipMemsetAsync(output, 0x5a, output_bytes + kGuardBytes, stream));
    run(1024);
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipMemcpy(sliced.data(), output, output_bytes, hipMemcpyDeviceToHost));
    const bool exact = std::memcmp(single.data(), sliced.data(), output_bytes) == 0;
    const bool sliced_guard = guard_ok(0x5a);

    std::vector<double> times;
    for (int rep = 0; rep < 5; ++rep) {
      const auto start = std::chrono::steady_clock::now();
      run(1024);
      CHECK_HIP(hipStreamSynchronize(stream));
      times.push_back(std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count());
    }
    const bool guards = single_guard && sliced_guard && guard_ok(0x5a);
    double num = 0, den = 0;
    for (unsigned j = 0; j < refs; ++j) {
      for (unsigned d = 0; d < kHidden; ++d) {
        const double r = ref[j * kHidden + d];
        const double delta = single[ref_rows[j] * kHidden + d] - r;
        num += delta * delta;
        den += r * r;
      }
    }
    const double error = superroc::test::OrInf(std::sqrt(num / den));
    std::printf("count=%u refs=%u rel_l2=%.9g exact=%d guards=%d ms=%.6f\n",
                count, refs, error, exact, guards, Median(times));
    std::fflush(stdout);
    if (!(error < 2e-3 && exact && guards))
      failed = true;

    CHECK_HIP(hipFree(dq));
    CHECK_HIP(hipFree(dk));
    CHECK_HIP(hipFree(dv));
    CHECK_HIP(hipFree(output));
  }
  CHECK_HIP(hipStreamDestroy(stream));
  if (failed) {
    std::printf("RESULT FAIL\n");
    return 1;
  }
  std::printf("RESULT PASS\n");
  return 0;
}
