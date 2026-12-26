// LaunchFlintPromptQkKv must leave the bytes of the launches it stands for: the
// per-head RMS norms of q and k, the rotation of both, the F32 cache rows and
// the F16 cache rows. Two layers, 32 and 8 query heads with 4 KV heads, chunk
// starts up to a million positions, with and without rotation and F16 plane.
// Everything outside the chunk's rows must keep its bytes.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/glimmer/hip/glimmer_attention.hpp"
#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_prompt_qk_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kKv = 4;
constexpr std::uint32_t kHd = 128;
constexpr std::uint32_t kLayers = 2;
constexpr float kEps = 1e-6F;
constexpr float kTheta = 1.0e6F;

struct Case {
  std::uint32_t start;
  std::uint32_t batch;
  std::uint32_t max_ctx;
  std::uint32_t heads;
  std::uint32_t layer;
  bool rope;
  bool half;
};

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  return false;
}

struct Buf {
  void* p = nullptr;
  std::size_t bytes = 0;
  explicit Buf(std::size_t n) : bytes(n) {
    if (!HipOk(hipMalloc(&p, n), "malloc") ||
        !HipOk(hipMemset(p, 0x5A, n), "fill")) {
      std::exit(1);
    }
  }
  ~Buf() { (void)HipOk(hipFree(p), "free"); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  float* F() const { return static_cast<float*>(p); }
  void Put(const std::vector<float>& v) const {
    if (!HipOk(hipMemcpy(p, v.data(), v.size() * 4U, hipMemcpyHostToDevice),
               "copy in")) {
      std::exit(1);
    }
  }
  [[nodiscard]] std::vector<unsigned char> Get(std::size_t at,
                                               std::size_t n) const {
    std::vector<unsigned char> v(n);
    if (!HipOk(hipMemcpy(v.data(), static_cast<char*>(p) + at, n,
                         hipMemcpyDeviceToHost),
               "copy out")) {
      std::exit(1);
    }
    return v;
  }
};

}  // namespace

int main() {
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional, "flint_prompt_qk_test");
  if (gate != 0) {
    return gate;
  }
  // `max_ctx` only sets how far apart the rows of two layers and heads lie;
  // the last case puts a chunk at a million positions.
  const std::vector<Case> cases = {
      {0, 2048, 4096, 32, 1, true, true},
      {2048, 2048, 4096, 32, 0, true, true},
      {4000, 96, 4096, 32, 1, false, true},
      {777, 1431, 4096, 32, 1, false, true},
      {1000, 130, 4096, 8, 1, true, true},
      {1234, 2000, 4096, 32, 0, true, false},
      {250000, 2048, 262144, 32, 0, true, true},
      {1000000, 1024, 1048576, 32, 0, true, true},
  };
  std::mt19937 rng(20261224);
  std::normal_distribution<float> dist(0.0F, 1.0F);
  int fail = 0;
  for (const Case& c : cases) {
    // One layer of planes is enough for the long cases.
    const std::uint32_t layers = c.max_ctx > 4096U ? 1U : kLayers;
    const std::size_t plane =
        static_cast<std::size_t>(layers) * c.max_ctx * kKv * kHd;
    const std::size_t q_n = static_cast<std::size_t>(c.batch) * c.heads * kHd;
    const std::size_t kv_n = static_cast<std::size_t>(c.batch) * kKv * kHd;
    const auto fill = [&](std::size_t n, float scale) {
      std::vector<float> v(n);
      for (float& x : v) {
        x = dist(rng) * scale;
      }
      return v;
    };
    const auto q = fill(q_n, 5.0F);
    const auto k = fill(kv_n, 7.0F);
    const auto v = fill(kv_n, 3.0F);
    const auto q_norm = fill(kHd, 1.5F);
    const auto k_norm = fill(kHd, 1.5F);
    Buf qa(q_n * 4U), qb(q_n * 4U), ka(kv_n * 4U), kb(kv_n * 4U), dv(kv_n * 4U);
    Buf qw(kHd * 4U), kw(kHd * 4U);
    Buf f32a(2U * plane * 4U), f32b(2U * plane * 4U);
    Buf f16a(2U * plane * 2U), f16b(2U * plane * 2U);
    qa.Put(q);
    qb.Put(q);
    ka.Put(k);
    kb.Put(k);
    dv.Put(v);
    qw.Put(q_norm);
    kw.Put(k_norm);
    superroc::hip::LaunchBatchedPerHeadRMSNormWarp(
        qa.F(), qw.F(), qa.F(), c.batch, c.heads, kHd, kEps, nullptr);
    superroc::hip::LaunchBatchedPerHeadRMSNormWarp(
        ka.F(), kw.F(), ka.F(), c.batch, kKv, kHd, kEps, nullptr);
    if (c.rope) {
      superroc::hip::LaunchBatchedRoPE(qa.F(), ka.F(), c.batch, c.heads, kKv,
                                       kHd, kHd, c.start, kTheta, nullptr,
                                       nullptr);
    }
    const auto wrote = superroc::hip::LaunchGlimmerBatchedWriteKv(
        ka.F(), dv.F(), f32a.F(), f32a.F() + plane, c.layer, c.start, c.batch,
        c.max_ctx, kKv, kHd, kv_n, plane, nullptr);
    if (!wrote.ok) {
      std::cout << "FAIL reference cache write: " << wrote.error << "\n";
      return 1;
    }
    if (c.half) {
      const auto cast = superroc::hip::LaunchGlimmerCastKvFp16Range(
          f32a.F(), f16a.p, 1, c.max_ctx, kKv, kHd, c.start, c.start + c.batch,
          nullptr, c.layer, layers);
      if (!cast.ok) {
        std::cout << "FAIL reference cache cast: " << cast.error << "\n";
        return 1;
      }
    }
    const auto fused = superroc::hip::LaunchFlintPromptQkKv(
        qb.F(), kb.F(), dv.F(), qw.F(), kw.F(), f32b.F(),
        c.half ? f16b.p : nullptr, plane, c.layer, c.start, c.batch, c.max_ctx,
        c.heads, kKv, kHd, c.rope, kTheta, kEps, nullptr);
    if (!fused.ok || !HipOk(hipDeviceSynchronize(), "sync")) {
      std::cout << "FAIL fused launch: "
                << (fused.error != nullptr ? fused.error : "") << "\n";
      return 1;
    }
    const auto same = [](const Buf& x, const Buf& y) {
      constexpr std::size_t kStep = std::size_t{256} << 20U;
      for (std::size_t at = 0; at < x.bytes; at += kStep) {
        const std::size_t n = std::min(kStep, x.bytes - at);
        if (x.Get(at, n) != y.Get(at, n)) {
          return false;
        }
      }
      return true;
    };
    const bool q_same = same(qa, qb);
    const bool f32_same = same(f32a, f32b);
    const bool f16_same = same(f16a, f16b);
    const bool ok = q_same && f32_same && f16_same;
    std::cout << (ok ? "PASS" : "FAIL") << " start=" << c.start
              << " batch=" << c.batch << " heads=" << c.heads
              << " layer=" << c.layer << " rope=" << c.rope
              << " half=" << c.half << " q=" << q_same << " f32=" << f32_same
              << " f16=" << f16_same << "\n";
    fail |= ok ? 0 : 1;
  }
  float one = 0.0F;
  const auto refused = superroc::hip::LaunchFlintPromptQkKv(
      &one, &one, &one, &one, &one, &one, nullptr, 4096, 0, 0, 1, 64, 32, 4, 64,
      true, kTheta, kEps, nullptr);
  if (refused.ok) {
    std::cout << "FAIL head width 64 taken\n";
    fail = 1;
  }
  std::cout << (fail == 0 ? "FLINT_PROMPT_QK OK\n"
                          : "FLINT_PROMPT_QK FAILED\n");
  return fail;
}
#endif  // defined(ENGINE_ENABLE_HIP)
