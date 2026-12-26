// Variant check: bit-identity + timing of the rows-per-wave gate/down
// variants vs today's defaults. The variant is selected by env
// (SUPERROC_FP4_SITU_WAVE_R / _NW, SUPERROC_FP4_DOWN_ROWS_R / _NW), read once
// by the kernels, so the ticket script runs this binary once per variant and
// memcmps the dumped y files bitwise (must be 0 differing of 2304).
// Usage: fp4_situ_variant_test <out_prefix>
// Writes <out_prefix>.q<qtype>.l<layer>.bin (2304 raw floats) per file/layer.
// Env: SUPERROC_INK_FP4_GGUF (type 100) and/or SUPERROC_INK_FP4FAST_GGUF
// (type 101); SKIP 77 when neither is readable or <out_prefix> is missing.
// Layers 0 and 19, fixed
// inputs (same seeds as fp4_situ_expert_test), 20 warmups + 200 timed calls.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/step_set.hpp"

namespace {

int g_fail = 0;

#define VARIANT_REQUIRE_HIP(e)                                        \
  do {                                                                \
    const hipError_t _e = (e);                                        \
    if (_e != hipSuccess) {                                           \
      std::fprintf(stderr, "FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(_e));                            \
      ++g_fail;                                                       \
      return 1;                                                       \
    }                                                                 \
  } while (0)

#define VARIANT_EXPECT(cond, msg)                                       \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
      ++g_fail;                                                         \
      return 1;                                                         \
    }                                                                   \
  } while (0)

constexpr int kK = 2304;
constexpr int kNFf = 1152;
constexpr int kNExpert = 128;
constexpr int kNUsed = 8;
constexpr float kBeta = 4.0f;
constexpr float kLb = 25.0f;

std::uint64_t SplitMix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
double UnitOpen(std::uint64_t& s) {
  return (static_cast<double>(SplitMix(s) >> 11) + 0.5) / 9007199254740992.0;
}
void FillNormal(std::vector<float>& v, std::uint64_t seed, float scale) {
  std::uint64_t s = seed;
  for (std::size_t i = 0; i < v.size(); i += 2) {
    const double u1 = UnitOpen(s);
    const double u2 = UnitOpen(s);
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double t = 6.283185307179586 * u2;
    v[i] = static_cast<float>(r * std::cos(t)) * scale;
    if (i + 1 < v.size())
      v[i + 1] = static_cast<float>(r * std::sin(t)) * scale;
  }
}

struct DeviceBuf {
  void* p = nullptr;
  explicit DeviceBuf(std::size_t bytes) {
    if (hipMalloc(&p, bytes) != hipSuccess)
      p = nullptr;
  }
  ~DeviceBuf() {
    if (p != nullptr)
      (void)hipFree(p);
  }
  float* f32() { return static_cast<float*>(p); }
  int* i32() { return static_cast<int*>(p); }
};

bool Readable(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return f.good();
}

int RunOne(const std::string& path, int want_qtype, int layer,
           const std::string& out_prefix) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  VARIANT_EXPECT(reader != nullptr, "open gguf");
  const std::string gu =
      "blk." + std::to_string(layer) + ".ffn_gate_up_exps.weight";
  const std::string dn =
      "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
  const auto* tgu = reader->FindTensor(gu);
  const auto* tdn = reader->FindTensor(dn);
  VARIANT_EXPECT(tgu != nullptr && tdn != nullptr, "tensors present");
  VARIANT_EXPECT(static_cast<int>(tgu->type) == want_qtype, "gate_up qtype");
  VARIANT_EXPECT(static_cast<int>(tdn->type) == want_qtype, "down qtype");

  const int kIds[kNUsed] = {0, 3, 17, 64, 99, 127, 5, 42};
  const float kW[kNUsed] = {1.9f, 1.2f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f};
  std::vector<float> x(kK);
  FillNormal(x, 0xC0FFEE11ULL, 0.5f);

  DeviceBuf d_gu(tgu->size_bytes);
  DeviceBuf d_dn(tdn->size_bytes);
  DeviceBuf d_x(kK * sizeof(float));
  DeviceBuf d_ids(kNUsed * sizeof(int));
  DeviceBuf d_w(kNUsed * sizeof(float));
  DeviceBuf d_y(kK * sizeof(float));
  VARIANT_EXPECT(d_gu.p && d_dn.p && d_x.p && d_ids.p && d_w.p && d_y.p,
                 "alloc");
  VARIANT_REQUIRE_HIP(
      hipMemcpy(d_gu.p, tgu->data, tgu->size_bytes, hipMemcpyHostToDevice));
  VARIANT_REQUIRE_HIP(
      hipMemcpy(d_dn.p, tdn->data, tdn->size_bytes, hipMemcpyHostToDevice));
  VARIANT_REQUIRE_HIP(
      hipMemcpy(d_x.p, x.data(), kK * sizeof(float), hipMemcpyHostToDevice));
  VARIANT_REQUIRE_HIP(
      hipMemcpy(d_ids.p, kIds, kNUsed * sizeof(int), hipMemcpyHostToDevice));
  VARIANT_REQUIRE_HIP(
      hipMemcpy(d_w.p, kW, kNUsed * sizeof(float), hipMemcpyHostToDevice));

  for (int i = 0; i < 20; ++i) {
    VARIANT_EXPECT(
        superroc_fp4_expert_ffn_dev_situ(
            want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(),
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr) == 0,
        "warmup ok");
  }
  VARIANT_REQUIRE_HIP(hipDeviceSynchronize());
  hipEvent_t start = nullptr, stop = nullptr;
  VARIANT_REQUIRE_HIP(hipEventCreate(&start));
  VARIANT_REQUIRE_HIP(hipEventCreate(&stop));
  VARIANT_REQUIRE_HIP(hipEventRecord(start, nullptr));
  for (int i = 0; i < 200; ++i) {
    VARIANT_EXPECT(
        superroc_fp4_expert_ffn_dev_situ(
            want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(),
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr) == 0,
        "timed ok");
  }
  VARIANT_REQUIRE_HIP(hipEventRecord(stop, nullptr));
  VARIANT_REQUIRE_HIP(hipEventSynchronize(stop));
  float ms = 0.0f;
  VARIANT_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
  VARIANT_REQUIRE_HIP(hipEventDestroy(start));
  VARIANT_REQUIRE_HIP(hipEventDestroy(stop));
  const double us_call = static_cast<double>(ms) * 1000.0 / 200.0;

  std::vector<float> y(kK);
  VARIANT_REQUIRE_HIP(
      hipMemcpy(y.data(), d_y.p, kK * sizeof(float), hipMemcpyDeviceToHost));
  const std::string out = out_prefix + ".q" + std::to_string(want_qtype) +
                          ".l" + std::to_string(layer) + ".bin";
  std::ofstream f(out, std::ios::binary | std::ios::trunc);
  VARIANT_EXPECT(f.good(), "open out");
  f.write(reinterpret_cast<const char*>(y.data()),
          static_cast<std::streamsize>(y.size() * sizeof(float)));
  f.close();
  VARIANT_EXPECT(f.good(), "write out");
  double sum = 0.0;
  for (float v : y)
    sum += v;
  std::printf("VARIANT qtype=%d layer=%d us_call=%.1f sum=%.6f out=%s\n",
              want_qtype, layer, us_call, sum, out.c_str());
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, const char* const* argv) {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  const char* g100 = std::getenv("SUPERROC_INK_FP4_GGUF");
  const char* g101 = std::getenv("SUPERROC_INK_FP4FAST_GGUF");
  const bool has100 = g100 != nullptr && Readable(g100);
  const bool has101 = g101 != nullptr && Readable(g101);
  if (!has100 && !has101) {
    std::cout
        << "SKIP: set SUPERROC_INK_FP4_GGUF + SUPERROC_INK_FP4FAST_GGUF\n";
    return 77;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: fp4_situ_variant_test <out_prefix>\n");
    std::cout << "SKIP: fp4_situ_variant_test needs <out_prefix>\n";
    return 77;
  }
  const char* envs[] = {"SUPERROC_FP4_SITU_WAVE_R", "SUPERROC_FP4_SITU_WAVE_NW",
                        "SUPERROC_FP4_DOWN_ROWS_R",
                        "SUPERROC_FP4_DOWN_ROWS_NW"};
  std::printf("VARIANTCFG");
  for (const char* e : envs) {
    const char* v = std::getenv(e);
    std::printf(" %s=%s", e, v != nullptr ? v : "<unset>");
  }
  std::printf("\n");
  std::fflush(stdout);
  const std::string prefix = argv[1];
  const int layers[2] = {0, 19};
  for (int li = 0; li < 2; ++li) {
    if (has100) {
      if (RunOne(g100, SUPERROC_FP4_Q4_0_ROCMFP4, layers[li], prefix) != 0)
        return 1;
    }
    if (has101) {
      if (RunOne(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, layers[li], prefix) != 0)
        return 1;
    }
  }
  if (g_fail != 0)
    return 1;
  std::printf("VARIANT-OK\n");
  return 0;
}
