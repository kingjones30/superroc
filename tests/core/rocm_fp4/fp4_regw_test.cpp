// Register-weight FP4 F16 GEMM checks (no model file): Fp4RegWF16Gemm
// must be memcmp-identical to Fp4DenseF16Gemm, and the SwiGLU epilogue
// launcher must match silu(gate)*up rounded to F16 from the two dense
// outputs, on the dense 6656-hidden shapes and ragged edges.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace f16 = superroc::models::qwen38_flash_next::rocm;

#define HIP_OK(call)                                                 \
  do {                                                               \
    const hipError_t e_hip_ok_ = (call);                             \
    if (e_hip_ok_ != hipSuccess) {                                   \
      printf("HIP FATAL %s:%d: %s: %s\n", __FILE__, __LINE__, #call, \
             hipGetErrorString(e_hip_ok_));                          \
      fflush(stdout);                                                \
      exit(1);                                                       \
    }                                                                \
  } while (0)

static std::uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static std::uint64_t Next() {
  g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return g_rng >> 11;
}

static std::vector<std::uint8_t> FillFP4(std::size_t rows, std::size_t k,
                                         bool fast) {
  const std::size_t nb = k / 32;
  const std::size_t bb = fast ? 17 : 18;
  std::vector<std::uint8_t> buf(rows * nb * bb);
  for (std::size_t i = 0; i < rows * nb; ++i) {
    auto* blk = &buf[i * bb];
    for (int j = 0; j < 16; ++j)
      blk[j] = std::uint8_t(Next());
    blk[16] = std::uint8_t(0x28 + Next() % 0x30);
    if (!fast)
      blk[17] = std::uint8_t(0x28 + Next() % 0x30);
  }
  return buf;
}

struct Dev {
  void* p = nullptr;
  explicit Dev(std::size_t n) { HIP_OK(hipMalloc(&p, n ? n : 1)); }
  ~Dev() {
    if (p)
      hipFree(p);
  }
};

static int CheckShape(std::size_t batch, std::size_t m, std::size_t k,
                      bool fast, hipStream_t st) {
  const auto w = FillFP4(m, k, fast);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh)
    v = __float2half((static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f) *
                     0.05f);
  Dev dw(w.size()), dx(xh.size() * 2), dref(batch * m * 4), dcur(batch * m * 4);
  HIP_OK(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dx.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  const auto* xp = static_cast<const __half*>(dx.p);
  if (!f16::Fp4DenseF16Gemm(dw.p, xp, static_cast<float*>(dref.p), batch, m, k,
                            fast, st) ||
      !f16::Fp4RegWF16Gemm(dw.p, xp, static_cast<float*>(dcur.p), batch, m, k,
                           fast, st)) {
    std::printf("REGW batch=%zu m=%zu k=%zu fast=%d DECLINED\n", batch, m, k,
                int(fast));
    return 1;
  }
  HIP_OK(hipStreamSynchronize(st));
  std::vector<float> a(batch * m), b(batch * m);
  HIP_OK(hipMemcpy(a.data(), dref.p, a.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(b.data(), dcur.p, b.size() * 4, hipMemcpyDeviceToHost));
  const int diff = std::memcmp(a.data(), b.data(), a.size() * 4) != 0;
  std::printf("REGW batch=%zu m=%zu k=%zu fast=%d memcmp=%s\n", batch, m, k,
              int(fast), diff ? "DIFF" : "same");
  return diff;
}

static int CheckSwiGLU(std::size_t batch, hipStream_t st) {
  const std::size_t m = 19968, k = 6656;
  const auto wg = FillFP4(m, k, true);
  const auto wu = FillFP4(m, k, true);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh)
    v = __float2half((static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f) *
                     0.02f);
  Dev dg(wg.size()), du(wu.size()), dx(xh.size() * 2), dgf(batch * m * 4),
      duf(batch * m * 4), dact(batch * m * 2);
  HIP_OK(hipMemcpy(dg.p, wg.data(), wg.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(du.p, wu.data(), wu.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dx.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  const auto* xp = static_cast<const __half*>(dx.p);
  auto* gf = static_cast<float*>(dgf.p);
  auto* uf = static_cast<float*>(duf.p);
  if (!f16::Fp4DenseF16Gemm(dg.p, xp, gf, batch, m, k, true, st) ||
      !f16::Fp4DenseF16Gemm(du.p, xp, uf, batch, m, k, true, st) ||
      !f16::Fp4RegWUpSwiGLUGemm(du.p, xp, gf, static_cast<__half*>(dact.p),
                                batch, m, k, true, st)) {
    std::printf("REGW-SWIGLU batch=%zu DECLINED\n", batch);
    return 1;
  }
  HIP_OK(hipStreamSynchronize(st));
  std::vector<float> g(batch * m), u(batch * m);
  std::vector<__half> act(batch * m);
  HIP_OK(hipMemcpy(g.data(), dgf.p, g.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(u.data(), duf.p, u.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(act.data(), dact.p, act.size() * 2, hipMemcpyDeviceToHost));
  std::size_t exact = 0;
  double mx = 0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    const float ref = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    if (__float2half_rn(ref) == act[i])
      ++exact;
    mx = std::max(
        mx, OrInf(std::abs(static_cast<double>(ref - __half2float(act[i])))));
  }
  // The device expf differs from the host's by ~1 F32 ulp, which flips
  // the F16 rounding of roughly 1 in 10^4 outputs by one F16 ulp. Require
  // near-total exactness and a few-ulp bound instead of bit equality.
  const int ok = exact * 1000 >= g.size() * 999 && mx <= 0.5;
  std::printf("REGW-SWIGLU batch=%zu f16-exact %zu/%zu maxabs %.6g %s\n", batch,
              exact, g.size(), mx, ok ? "ok" : "DIFF");
  return ok ? 0 : 1;
}

// `pairs`: the same shapes with SUPERROC_FP4_DOWN_PAIRS=1, which is read once
// per process. Two row tiles in one group must give the bits of the default.
int main(int argc, char** argv) {
  const bool pairs = argc > 1 && std::strcmp(argv[1], "pairs") == 0;
  if (pairs) {
    setenv("SUPERROC_FP4_DOWN_PAIRS", "1", 1);
  } else {
    unsetenv("SUPERROC_FP4_DOWN_PAIRS");
  }
  hipStream_t st = nullptr;
  HIP_OK(hipStreamCreate(&st));
  int fail = 0;
  for (const std::size_t batch : {300, 2048, 4096}) {
    const auto order = f16::Fp4RegWLaunchOrder(batch, 6656, 19968);
    const auto other = f16::Fp4RegWLaunchOrder(batch, 19968, 6656);
    if (((order & f16::kRowTilePairs) != 0) != pairs ||
        (other & f16::kRowTilePairs) != 0) {
      std::printf("REGW batch=%zu order 0x%x / 0x%x is not the asked form\n",
                  batch, order, other);
      fail = 1;
    }
  }
  fail |= CheckShape(2048, 4096, 6656, true, st);
  fail |= CheckShape(2048, 6656, 4096, true, st);
  fail |= CheckShape(2048, 19968, 6656, true, st);
  fail |= CheckShape(2048, 6656, 19968, true, st);
  // The widest prompt pass: the launch order may depend on the row count.
  fail |= CheckShape(4096, 4096, 6656, true, st);
  fail |= CheckShape(4096, 6656, 4096, true, st);
  fail |= CheckShape(4096, 19968, 6656, true, st);
  fail |= CheckShape(4096, 6656, 19968, true, st);
  fail |= CheckShape(738, 19968, 6656, true, st);
  fail |= CheckShape(300, 6656, 19968, false, st);
  fail |= CheckShape(260, 4096, 6656, false, st);
  // Short passes: the last block of 128 tokens without its empty columns.
  fail |= CheckShape(77, 19968, 6656, true, st);
  fail |= CheckShape(278, 6656, 19968, true, st);
  fail |= CheckShape(260, 6656, 19968, true, st);
  fail |= CheckShape(512, 6656, 19968, false, st);
  fail |= CheckShape(4000, 6656, 19968, true, st);
  fail |= CheckSwiGLU(1, st);
  fail |= CheckSwiGLU(77, st);
  fail |= CheckSwiGLU(128, st);
  fail |= CheckSwiGLU(129, st);
  fail |= CheckSwiGLU(278, st);
  fail |= CheckSwiGLU(512, st);
  fail |= CheckSwiGLU(738, st);
  std::printf(fail ? "REGW-FAIL\n" : "REGW-OK\n");
  return fail;
}
