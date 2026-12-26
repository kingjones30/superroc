// The one-row norms on eight blocks and the 8-bit form they write along,
// against the one-block kernels, bit for bit. The blocks must not depend on
// running together: the test also passes on a GPU narrowed to one compute unit
// (HSA_CU_MASK=0:0).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/models/ling3/kernels/ling3_gemv_q8.hpp"
#include "src/models/ling3/kernels/ling3_ops.hpp"

namespace {

constexpr int kWidth = 2560;
constexpr float kEps = 1e-6F;
constexpr int kRowsTested = 400;

void Require(hipError_t status, const char* what) {
  if (status == hipSuccess)
    return;
  std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
  std::exit(1);
}

struct Row {
  float* data = nullptr;
  Row() { Require(hipMalloc(&data, kWidth * sizeof(float)), "allocate"); }
  ~Row() { (void)hipFree(data); }
  Row(const Row&) = delete;
  Row& operator=(const Row&) = delete;
  void Upload(const std::vector<float>& host) {
    Require(hipMemcpy(data, host.data(), kWidth * sizeof(float),
                      hipMemcpyHostToDevice),
            "upload");
  }
  std::vector<float> Download() const {
    std::vector<float> host(kWidth);
    Require(hipMemcpy(host.data(), data, kWidth * sizeof(float),
                      hipMemcpyDeviceToHost),
            "download");
    return host;
  }
};

/// The 8-bit form of a row in a named slot: codes, then one scale per 32.
struct Slot {
  std::int8_t* codes = nullptr;
  float* scales = nullptr;
  explicit Slot(int id) {
    if (ling3_q8_slot_device(id, kWidth, &codes, &scales) != 0) {
      std::fprintf(stderr, "no 8-bit slot\n");
      std::exit(1);
    }
  }
  [[nodiscard]] std::vector<char> Download() const {
    std::vector<char> host(kWidth + kWidth / 32 * sizeof(float));
    Require(hipMemcpy(host.data(), codes, kWidth, hipMemcpyDeviceToHost),
            "download codes");
    Require(hipMemcpy(host.data() + kWidth, scales, kWidth / 32 * sizeof(float),
                      hipMemcpyDeviceToHost),
            "download scales");
    return host;
  }
};

bool Same(const Row& a, const Row& b) {
  const auto x = a.Download(), y = b.Download();
  // Zeros or non-finite rows would compare nothing.
  if (std::ranges::count_if(x, [](float v) {
        return std::isfinite(v) && v != 0.0F;
      }) < kWidth * 9 / 10) {
    std::fprintf(stderr, "the reference row is empty\n");
    return false;
  }
  return std::memcmp(x.data(), y.data(), kWidth * sizeof(float)) == 0;
}

}  // namespace

int main() {
  std::mt19937 random(20261224U);
  Row a, b, w, y_one, y_many, sum_one, sum_many, plain_one, plain_many;
  const Slot slot_one(LING3_Q8_SLOT_GENERIC), slot_many(LING3_Q8_SLOT_FFN_X);
  int wrong = 0;
  for (int i = 0; i < kRowsTested; ++i) {
    // Sizes from quiet to loud rows, with a few outliers as in real residuals.
    std::normal_distribution<float> value(0.0F, std::pow(10.0F, i % 7 - 3));
    std::uniform_real_distribution<float> gain(0.05F, 4.0F);
    std::vector<float> host_a(kWidth), host_b(kWidth), host_w(kWidth);
    for (int k = 0; k < kWidth; ++k) {
      host_a[k] = value(random) * (random() % 200 == 0 ? 60.0F : 1.0F);
      host_b[k] = value(random);
      host_w[k] = gain(random);
    }
    a.Upload(host_a);
    b.Upload(host_b);
    w.Upload(host_w);
    ling3::ops_add_rms_norm(a.data, b.data, w.data, y_one.data, sum_one.data,
                            kWidth, 1, kEps, nullptr);
    ling3::ops_rms_norm(a.data, w.data, plain_one.data, kWidth, 1, kEps, kWidth,
                        kWidth, nullptr);
    if (!ling3::ops_add_rms_norm_mb(
            a.data, b.data, w.data, y_many.data, sum_many.data, kWidth, kEps,
            slot_many.codes, slot_many.scales, nullptr) ||
        !ling3::ops_rms_norm_mb(a.data, w.data, plain_many.data, kWidth, kEps,
                                nullptr, nullptr, nullptr)) {
      std::fprintf(stderr, "the eight-block norm refused a served row\n");
      return 1;
    }
    if (ling3_act_prepare(y_one.data, kWidth, LING3_Q8_SLOT_GENERIC) != 0) {
      std::fprintf(stderr, "the reference 8-bit form failed\n");
      return 1;
    }
    Require(hipDeviceSynchronize(), "norms");
    if (!Same(y_one, y_many) || !Same(sum_one, sum_many) ||
        !Same(plain_one, plain_many) ||
        slot_one.Download() != slot_many.Download())
      ++wrong;
  }
  // An output in the memory of an input: other blocks still read it.
  if (ling3::ops_add_rms_norm_mb(a.data, b.data, w.data, y_many.data, a.data,
                                 kWidth, kEps, nullptr, nullptr, nullptr) ||
      ling3::ops_add_rms_norm_mb(a.data, b.data, w.data, b.data + 8,
                                 sum_many.data, kWidth, kEps, nullptr, nullptr,
                                 nullptr) ||
      ling3::ops_rms_norm_mb(a.data, w.data, a.data, kWidth, kEps, nullptr,
                             nullptr, nullptr)) {
    std::fprintf(stderr, "an overlapping launch was not refused\n");
    return 1;
  }
  std::printf("LING3_NORM %d rows, %d differ\n", kRowsTested, wrong);
  return wrong == 0 ? 0 : 1;
}
