#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/blaslt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Check(hipError_t status) {
  Require(status == hipSuccess, hipGetErrorString(status));
}

float AsFloat(std::uint16_t value, hipDataType type) {
  return type == HIP_R_16BF
             ? std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16)
             : __half2float(std::bit_cast<__half>(value));
}

struct Buffer {
  void* data{nullptr};
  explicit Buffer(std::size_t bytes) { Check(hipMalloc(&data, bytes)); }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

}  // namespace

int main() {
  try {
    using superroc::models::qwen38_flash_next::rocm::BlasLt;
    std::string error;
    auto warmed = BlasLt::Create(nullptr, &error);
    Require(warmed != nullptr, error);
    constexpr int max_n = 4096;
    for (const auto [type, m, k] :
         {std::tuple{HIP_R_16F, 96, 2560}, std::tuple{HIP_R_16F, 513, 2560},
          std::tuple{HIP_R_16F, 33, 96}, std::tuple{HIP_R_16BF, 64, 2560},
          std::tuple{HIP_R_16BF, 512, 2560}, std::tuple{HIP_R_16F, 257, 2048},
          std::tuple{HIP_R_16F, 64, 2048}, std::tuple{HIP_R_16BF, 128, 2048},
          std::tuple{HIP_R_16BF, 512, 2048},
          std::tuple{HIP_R_16BF, 2048, 2048}}) {
      // Prepare before inputs exist, then compare against lazy plan creation
      // in a fresh instance, including ragged shapes after the prepared one.
      Require(warmed->Prepare(type, m, max_n, k, &error), error);
      std::vector<std::uint16_t> weights(static_cast<std::size_t>(m) * k);
      std::vector<std::uint16_t> input(static_cast<std::size_t>(max_n) * k);
      unsigned rng = 123;
      for (auto* values : {&weights, &input}) {
        for (auto& v : *values) {
          rng ^= rng << 13;
          rng ^= rng >> 17;
          rng ^= rng << 5;
          const float value =
              static_cast<float>(int(rng % 8193) - 4096) / 4096.0F;
          // Independent round-to-nearest-even for these finite BF16 inputs.
          const auto bits = std::bit_cast<std::uint32_t>(value);
          v = type == HIP_R_16BF
                  ? static_cast<std::uint16_t>(
                        (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16)
                  : std::bit_cast<std::uint16_t>(__float2half_rn(value));
        }
      }
      Buffer a(weights.size() * sizeof(__half));
      Buffer b(input.size() * sizeof(__half));
      Buffer c(static_cast<std::size_t>(m) * max_n * sizeof(float));
      Check(hipMemcpy(a.data, weights.data(), weights.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
      Check(hipMemcpy(b.data, input.data(), input.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
      if (type == HIP_R_16F && k != 96) {
        // Exercise both an unaligned cache boundary and a wide prefill split.
        for (const auto [total, boundary] :
             {std::pair{136, 94}, std::pair{2048, 1025}}) {
          std::vector<float> bulk(std::size_t(m) * total), split(bulk.size());
          Require(warmed->Gemm(a.data, b.data, static_cast<float*>(c.data),
                               HIP_R_16F, m, total, k, &error),
                  error);
          Check(hipMemcpy(bulk.data(), c.data, bulk.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
          for (const auto [off, n] : {std::pair{0, boundary},
                                      std::pair{boundary, total - boundary}}) {
            Require(
                warmed->Gemm(
                    a.data, static_cast<__half*>(b.data) + std::size_t(off) * k,
                    static_cast<float*>(c.data) + std::size_t(off) * m,
                    HIP_R_16F, m, n, k, &error),
                error);
          }
          Check(hipMemcpy(split.data(), c.data, split.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
          Require(bulk == split, "projection changed across prefill chunks");
        }
      }
      if (type == HIP_R_16BF && k == 2560) {
        // Flash-Next's own projections: a row has the same bits in every pass
        // that reads it.
        const auto run = [&](int first, int rows, std::int64_t position) {
          Check(hipMemset(c.data, 0xFF, std::size_t(m) * rows * sizeof(float)));
          Require(
              warmed->Gemm(
                  a.data, static_cast<__half*>(b.data) + std::size_t(first) * k,
                  static_cast<float*>(c.data), type, m, rows, k, &error, 0,
                  position),
              error);
          std::vector<float> out(std::size_t(m) * rows);
          Check(hipMemcpy(out.data(), c.data, out.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
          return out;
        };
        for (const int at : {0, 777}) {
          const auto whole = run(0, 2000, at);
          for (int sample = 0; sample < 64; ++sample) {
            const int row = (sample * 79) % 2000;
            const int col = (sample * 127) % m;
            double expected = 0.0;
            for (int j = 0; j < k; ++j)
              expected +=
                  double(AsFloat(weights[std::size_t(col) * k + j], type)) *
                  AsFloat(input[std::size_t(row) * k + j], type);
            Require(
                std::abs(whole[std::size_t(row) * m + col] - expected) < 0.002,
                "placed projection differs from the F64 reference");
          }
          for (const int cut : {1, 17, 32, 100, 128, 300, 1024, 1991}) {
            const auto rest = run(cut, 2000 - cut, at + cut);
            Require(std::equal(rest.begin(), rest.end(),
                               whole.begin() + std::ptrdiff_t(cut) * m),
                    "projection changed with the place in the pass, row " +
                        std::to_string(cut));
          }
        }
      }
      if (BlasLt::TakesPitch(type, m, k)) {
        // Padded rows, and the weight rows in pieces of 64 (another tile),
        // must give the same bits.
        constexpr int pad = 64;
        for (const int total : {200, 2048}) {
          std::vector<std::uint16_t> padded(
              static_cast<std::size_t>(total) * (k + pad), 0x7E00);
          for (int t = 0; t < total; ++t)
            std::copy_n(input.data() + std::size_t(t) * k, k,
                        padded.data() + std::size_t(t) * (k + pad));
          Buffer d(padded.size() * sizeof(__half));
          Check(hipMemcpy(d.data, padded.data(), padded.size() * sizeof(__half),
                          hipMemcpyHostToDevice));
          std::vector<float> packed(std::size_t(m) * total);
          std::vector<float> other(packed.size());
          const auto run = [&](const void* w, const void* x, int rows,
                               int pitch, std::vector<float>* out) {
            Require(warmed->Gemm(w, x, static_cast<float*>(c.data), type, rows,
                                 total, k, &error, pitch),
                    error);
            Check(hipMemcpy(out->data(), c.data,
                            std::size_t(rows) * total * sizeof(float),
                            hipMemcpyDeviceToHost));
          };
          run(a.data, b.data, m, 0, &packed);
          run(a.data, d.data, m, k + pad, &other);
          Require(packed == other, "padded input rows changed the projection");
          if (type == HIP_R_16BF) {
            constexpr std::size_t half = sizeof(__half);
            Buffer w(std::size_t(m) * (k + pad) * half);
            Check(hipMemset(w.data, 0xFF, std::size_t(m) * (k + pad) * half));
            Check(hipMemcpy2D(w.data, (k + pad) * half, a.data, k * half,
                              k * half, m, hipMemcpyDeviceToDevice));
            Require(superroc::models::qwen38_flash_next::rocm::DenseBf16Gemm(
                        w.data, d.data, static_cast<float*>(c.data), total, m,
                        k, nullptr, true, k + pad, k + pad),
                    "padded weight rows rejected");
            Check(hipMemcpy(other.data(), c.data, other.size() * sizeof(float),
                            hipMemcpyDeviceToHost));
            Require(packed == other, "padded weights changed the projection");
          }
          for (int r = 0; type == HIP_R_16BF && r < m; r += 64) {
            run(static_cast<__half*>(a.data) + std::size_t(r) * k, b.data, 64,
                0, &other);
            for (int t = 0; t < total; ++t)
              Require(std::equal(other.begin() + std::ptrdiff_t(t) * 64,
                                 other.begin() + std::ptrdiff_t(t + 1) * 64,
                                 packed.begin() + std::ptrdiff_t(t) * m + r),
                      "tile height changed the projection");
          }
        }
      }
      // Vary shape order and use ragged sizes between the calibrated widths.
      for (int n : {4096, 2048, 9, 1024, 512, 129, 128, 513, 256}) {
        auto fresh = BlasLt::Create(nullptr, &error);
        Require(fresh != nullptr, error);
        std::vector<float> reference(static_cast<std::size_t>(m) * n);
        std::vector<float> actual(reference.size());
        for (int pass = 0; pass < 3; ++pass) {
          auto& blas = pass == 1 ? fresh : warmed;
          Require(blas->Gemm(a.data, b.data, static_cast<float*>(c.data), type,
                             m, n, k, &error),
                  error);
          Check(hipDeviceSynchronize());
          Check(hipMemcpy(actual.data(), c.data, actual.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
          if (pass == 0) {
            reference = actual;
          } else {
            Require(std::memcmp(reference.data(), actual.data(),
                                actual.size() * sizeof(float)) == 0,
                    "projection changed across instances or plan reuse");
          }
        }
        for (int sample = 0; sample < 32; ++sample) {
          const int row = (sample * 79) % n;
          const int col = (sample * 127) % m;
          double expected = 0.0;
          for (int j = 0; j < k; ++j) {
            expected += static_cast<double>(
                            AsFloat(weights[std::size_t(col) * k + j], type)) *
                        AsFloat(input[std::size_t(row) * k + j], type);
          }
          const float result = actual[std::size_t(row) * m + col];
          Require(std::isfinite(result) && std::abs(result - expected) < 0.002,
                  "projection differs from the F64 reference");
        }
      }
    }
    std::cout << "PASS: F16/BF16 prepared/lazy projection replay, F16 chunk "
                 "boundaries, ragged shapes and F64\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
