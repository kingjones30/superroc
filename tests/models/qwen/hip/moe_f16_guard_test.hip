// The F16 routed-expert route's overflow guard (LaunchQwenMoeRoutedF16).
// Synthetic type-101 experts, no model file. Two weight sets:
//   small  the expert products stay far inside the F16 range at shift 0;
//   large  gate and up carry a 2^2 block scale, so the gate x up products
//          pass 65504 at shift 0 (checked on the float reference) but fit
//          at shift 8.
// Default (guard on, no SUPERROC_MOE_F16_SHIFT): both sets come back finite
// and within 3e-2 of a double reference on the first tokens. With the
// argument "off" (run under SUPERROC_MOE_F16_GUARD=0) the large set must come
// back non-finite: that is the failure the guard exists for.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"

namespace {

void Expect(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL " << msg << "\n";
    std::exit(1);
  }
}

#define HIP_REQUIRE(expr)                                          \
  do {                                                             \
    const hipError_t err_ = (expr);                                \
    if (err_ != hipSuccess) {                                      \
      std::cerr << "FAIL hip " << hipGetErrorString(err_) << "\n"; \
      std::exit(1);                                                \
    }                                                              \
  } while (0)

struct DeviceBuf {
  void* p = nullptr;
  explicit DeviceBuf(std::size_t bytes) { HIP_REQUIRE(hipMalloc(&p, bytes)); }
  ~DeviceBuf() {
    const hipError_t e = hipFree(p);
    (void)e;
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};

std::uint32_t Mix(std::uint32_t x) {
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return x;
}

constexpr int kHidden = 512;
constexpr int kFf = 256;
constexpr int kExperts = 8;
constexpr int kTokens = 128;
constexpr int kUsed = 2;
constexpr int kRefTokens = 4;
constexpr std::size_t kRowK = static_cast<std::size_t>(kHidden / 32) * 17;
constexpr std::size_t kRowFf = static_cast<std::size_t>(kFf / 32) * 17;
constexpr float kF16Max = 65504.0F;

// Random codes, one ue4m3 scale byte per 17-byte block.
std::vector<std::uint8_t> Fp4Tensor(std::size_t bytes, std::uint8_t scale,
                                    std::uint32_t seed) {
  std::vector<std::uint8_t> out(bytes);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < bytes; ++i) {
    s = Mix(s);
    out[i] = (i % 17 == 16) ? scale : static_cast<std::uint8_t>(s >> 24);
  }
  return out;
}

double RowDot(const std::uint8_t* row, const double* x, int k) {
  std::vector<float> w(static_cast<std::size_t>(k));
  superroc_fp4_dequant_row(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, row, w.data(), k);
  double acc = 0.0;
  for (int i = 0; i < k; ++i) {
    acc += static_cast<double>(w[static_cast<std::size_t>(i)]) * x[i];
  }
  return acc;
}

struct Case {
  std::vector<std::uint8_t> gate, up, down;
  std::vector<float> x, w;
  std::vector<int> ids;
  // Double reference: y for the first kRefTokens tokens, and the largest
  // gate x up product and down output over every token.
  std::vector<double> ref;
  double act_max = 0.0;
  double down_max = 0.0;
};

Case MakeCase(std::uint8_t pair_scale, std::uint32_t seed) {
  Case c;
  c.gate = Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf * kRowK,
                     pair_scale, seed + 1);
  c.up = Fp4Tensor(static_cast<std::size_t>(kExperts) * kFf * kRowK,
                   pair_scale, seed + 2);
  c.down = Fp4Tensor(static_cast<std::size_t>(kExperts) * kHidden * kRowFf,
                     0x18 /* 2^-5 */, seed + 3);
  c.x.resize(static_cast<std::size_t>(kTokens) * kHidden);
  std::uint32_t s = seed + 4;
  for (float& v : c.x) {
    s = Mix(s);
    v = static_cast<float>(static_cast<int>(s % 2001) - 1000) / 1000.0F;
  }
  c.ids.resize(static_cast<std::size_t>(kTokens) * kUsed);
  c.w.resize(c.ids.size());
  for (int t = 0; t < kTokens; ++t) {
    for (int u = 0; u < kUsed; ++u) {
      const std::size_t at = static_cast<std::size_t>(t) * kUsed + u;
      c.ids[at] = (t * kUsed + u) % kExperts;
      c.w[at] = 1.0F / static_cast<float>(u + 1);
    }
  }
  c.ref.assign(static_cast<std::size_t>(kRefTokens) * kHidden, 0.0);
  std::vector<double> xt(kHidden);
  std::vector<double> act(kFf);
  for (int t = 0; t < kTokens; ++t) {
    for (int i = 0; i < kHidden; ++i) {
      // The route narrows the token rows to F16 first.
      xt[static_cast<std::size_t>(i)] = static_cast<double>(__half2float(
          __float2half(c.x[static_cast<std::size_t>(t) * kHidden + i])));
    }
    for (int u = 0; u < kUsed; ++u) {
      const std::size_t at = static_cast<std::size_t>(t) * kUsed + u;
      const std::size_t e = static_cast<std::size_t>(c.ids[at]);
      for (int r = 0; r < kFf; ++r) {
        const std::size_t row = e * kFf + static_cast<std::size_t>(r);
        const double g = RowDot(c.gate.data() + row * kRowK, xt.data(), kHidden);
        const double v = RowDot(c.up.data() + row * kRowK, xt.data(), kHidden);
        act[static_cast<std::size_t>(r)] = g / (1.0 + std::exp(-g)) * v;
        c.act_max =
            std::max(c.act_max, std::fabs(act[static_cast<std::size_t>(r)]));
      }
      for (int i = 0; i < kHidden; ++i) {
        const std::size_t row = e * kHidden + static_cast<std::size_t>(i);
        const double d = RowDot(c.down.data() + row * kRowFf, act.data(), kFf);
        c.down_max = std::max(c.down_max, std::fabs(d));
        if (t < kRefTokens) {
          c.ref[static_cast<std::size_t>(t) * kHidden + i] += c.w[at] * d;
        }
      }
    }
  }
  return c;
}

// Runs the route once; returns its y (and the route's return code).
std::vector<float> RunRoute(const Case& c, int* rc) {
  DeviceBuf gate(c.gate.size());
  DeviceBuf up(c.up.size());
  DeviceBuf down(c.down.size());
  DeviceBuf x(c.x.size() * sizeof(float));
  DeviceBuf ids(c.ids.size() * sizeof(int));
  DeviceBuf w(c.w.size() * sizeof(float));
  DeviceBuf y(static_cast<std::size_t>(kTokens) * kHidden * sizeof(float));
  HIP_REQUIRE(hipMemcpy(gate.p, c.gate.data(), c.gate.size(),
                        hipMemcpyHostToDevice));
  HIP_REQUIRE(
      hipMemcpy(up.p, c.up.data(), c.up.size(), hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(down.p, c.down.data(), c.down.size(),
                        hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(x.p, c.x.data(), c.x.size() * sizeof(float),
                        hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(ids.p, c.ids.data(), c.ids.size() * sizeof(int),
                        hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(w.p, c.w.data(), c.w.size() * sizeof(float),
                        hipMemcpyHostToDevice));
  *rc = LaunchQwenMoeRoutedF16(
      SUPERROC_FP4_Q4_0_ROCMFP4_FAST, gate.p, up.p, down.p,
      static_cast<const float*>(x.p), static_cast<const int*>(ids.p),
      static_cast<const float*>(w.p), kTokens, kUsed, kExperts, kHidden, kFf,
      static_cast<float*>(y.p), nullptr);
  HIP_REQUIRE(hipDeviceSynchronize());
  std::vector<float> out(static_cast<std::size_t>(kTokens) * kHidden);
  HIP_REQUIRE(hipMemcpy(out.data(), y.p, out.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
  return out;
}

bool AllFinite(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(),
                     [](float f) { return std::isfinite(f); });
}

double RelToRef(const Case& c, const std::vector<float>& y) {
  double diff = 0.0;
  double top = 0.0;
  for (std::size_t i = 0; i < c.ref.size(); ++i) {
    diff = std::max(diff, std::fabs(static_cast<double>(y[i]) - c.ref[i]));
    top = std::max(top, std::fabs(c.ref[i]));
  }
  return top > 0.0 ? diff / top : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
  const bool guard_off = argc > 1 && std::string(argv[1]) == "off";
  const char* shift_env = std::getenv("SUPERROC_MOE_F16_SHIFT");
  Expect(shift_env == nullptr, "run without SUPERROC_MOE_F16_SHIFT");

  const Case small = MakeCase(0x18 /* 2^-5 */, 0x51A0u);
  const Case large = MakeCase(0x50 /* 2^2 */, 0x51B0u);
  std::cout << "small act_max=" << small.act_max
            << " down_max=" << small.down_max << "\n"
            << "large act_max=" << large.act_max
            << " down_max=" << large.down_max << "\n";
  Expect(small.act_max < kF16Max / 16 && small.down_max < kF16Max / 16,
         "small case stays inside F16 at shift 0");
  Expect(large.act_max > kF16Max, "large case overflows F16 at shift 0");
  Expect(large.act_max < kF16Max * 256 / 4 &&
             large.down_max < kF16Max * 256 / 4,
         "large case fits at shift 8");

  int rc = -1;
  const std::vector<float> ys = RunRoute(small, &rc);
  Expect(rc == SUPERROC_FP4_OK, "small case taken");
  Expect(AllFinite(ys), "small case finite");
  const double rel_small = RelToRef(small, ys);
  std::cout << "small rel_vs_ref=" << rel_small << "\n";
  Expect(rel_small <= 3.0e-2, "small case matches the reference");

  const std::vector<float> yl = RunRoute(large, &rc);
  Expect(rc == SUPERROC_FP4_OK, "large case taken");
  if (guard_off) {
    std::cout << "large (guard off) finite=" << AllFinite(yl) << "\n";
    Expect(!AllFinite(yl), "large case overflows with the guard off");
    std::cout << "PASS moe_f16_guard off\n";
    return 0;
  }
  Expect(AllFinite(yl), "large case finite with the guard");
  const double rel_large = RelToRef(large, yl);
  std::cout << "large rel_vs_ref=" << rel_large << "\n";
  Expect(rel_large <= 3.0e-2, "large case matches the reference");
  // A second call with the same inputs gives the same bits (the guard's
  // rerun leaves no state behind).
  const std::vector<float> yl2 = RunRoute(large, &rc);
  Expect(rc == SUPERROC_FP4_OK &&
             std::memcmp(yl.data(), yl2.data(), yl.size() * sizeof(float)) ==
                 0,
         "large case repeats bit for bit");
  const std::vector<float> ys2 = RunRoute(small, &rc);
  Expect(rc == SUPERROC_FP4_OK &&
             std::memcmp(ys.data(), ys2.data(), ys.size() * sizeof(float)) ==
                 0,
         "small case repeats bit for bit after an overflowing call");
  std::cout << "PASS moe_f16_guard\n";
  return 0;
}
