// Timing-only bench for the Glimmer prompt GEMM shapes (H=6656, A=4096,
// KV=256, I=19968). Compares the production Fp4DenseF16Gemm routing against
// every Fp4DenseF16GemmTile tile and the register-weight plain launcher,
// and reports the int8 route for reference. Random type-101 weights.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

namespace {
namespace rocm = superroc::models::qwen38_flash_next::rocm;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::printf("HIP FATAL %s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}
#define HIP(x) Check((x), #x)

std::uint64_t rng = 0x243F6A8885A308D3ULL;
std::uint64_t Next() {
  rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return rng >> 11;
}

// Type-101 weights: 16 code bytes + 1 scale byte per 32-elem block.
std::vector<std::uint8_t> MakeFp4(std::size_t m, std::size_t k) {
  const std::size_t nb = k / 32;
  std::vector<std::uint8_t> w(m * nb * 17);
  for (std::size_t i = 0; i < m * nb; ++i) {
    std::uint8_t* blk = &w[i * 17];
    for (int j = 0; j < 16; ++j)
      blk[j] = static_cast<std::uint8_t>(Next());
    blk[16] = static_cast<std::uint8_t>(0x30 + (Next() & 0x1F));
  }
  return w;
}

// Q8_0 weights: F16 scale + 32 int8 codes per block (ceiling reference).
std::vector<std::uint8_t> MakeQ80(std::size_t m, std::size_t k) {
  const std::size_t nb = k / 32;
  std::vector<std::uint8_t> w(m * nb * 34);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < nb; ++b) {
      std::uint8_t* blk = &w[(r * nb + b) * 34];
      const __half d = __float2half(0.02f);
      __builtin_memcpy(blk, &d, 2);
      for (int i = 0; i < 32; ++i)
        blk[2 + i] = static_cast<std::uint8_t>(Next());
    }
  }
  return w;
}

double Median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

struct Dev {
  void* p = nullptr;
  explicit Dev(std::size_t n) { HIP(hipMalloc(&p, n ? n : 1)); }
  ~Dev() {
    if (p)
      hipFree(p);
  }
};

hipStream_t g_st = nullptr;
hipEvent_t g_e0{}, g_e1{};

template<class Fn>
double Time(Fn fn) {
  for (int i = 0; i < 3; ++i)
    fn();
  HIP(hipGetLastError());
  HIP(hipStreamSynchronize(g_st));
  std::vector<float> ms;
  for (int i = 0; i < 20; ++i) {
    HIP(hipEventRecord(g_e0, g_st));
    fn();
    HIP(hipEventRecord(g_e1, g_st));
    HIP(hipEventSynchronize(g_e1));
    float v = 0;
    HIP(hipEventElapsedTime(&v, g_e0, g_e1));
    ms.push_back(v);
  }
  HIP(hipGetLastError());
  HIP(hipStreamSynchronize(g_st));
  return Median(ms);
}

int Run(std::size_t batch, const char* name, std::size_t m, std::size_t k) {
  const double flops = 2.0 * batch * m * k;
  const auto w = MakeFp4(m, k);
  std::vector<float> xf(batch * k);
  for (float& v : xf)
    v = (static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f);
  std::vector<__half> xh(batch * k);
  for (std::size_t i = 0; i < xf.size(); ++i)
    xh[i] = __float2half(xf[i]);
  Dev d_w(w.size()), d_xh(xh.size() * 2), d_xf(xf.size() * 4),
      d_out(batch * m * 4), d_ref(batch * m * 4);
  Dev d_q8t(rocm::Q8TiledBytes(batch, k));
  HIP(hipMemcpy(d_w.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP(hipMemcpy(d_xh.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  HIP(hipMemcpy(d_xf.p, xf.data(), xf.size() * 4, hipMemcpyHostToDevice));
  const auto* wf = static_cast<const void*>(d_w.p);
  const auto* xhp = static_cast<const __half*>(d_xh.p);
  const auto* xfp = static_cast<const float*>(d_xf.p);
  auto* out = static_cast<float*>(d_out.p);
  auto* ref = static_cast<float*>(d_ref.p);

  auto diff = [&](const char* tag) {
    HIP(hipStreamSynchronize(g_st));
    std::vector<float> a(batch * m), b(batch * m);
    HIP(hipMemcpy(a.data(), d_ref.p, a.size() * 4, hipMemcpyDeviceToHost));
    HIP(hipMemcpy(b.data(), d_out.p, b.size() * 4, hipMemcpyDeviceToHost));
    double mx = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
      mx = std::max(mx, OrInf(std::abs(static_cast<double>(a[i] - b[i]))));
    std::printf("      maxabs %-10s %.6g\n", tag, mx);
  };

  std::printf("%s batch=%zu m=%zu k=%zu\n", name, batch, m, k);
  const double t_prod = Time(
      [&] { rocm::Fp4DenseF16Gemm(wf, xhp, out, batch, m, k, true, g_st); });
  std::printf("  prod   %8.3f ms %6.2f TF\n", t_prod, flops / t_prod / 1e9);
  HIP(hipMemcpy(d_ref.p, d_out.p, batch * m * 4, hipMemcpyDeviceToDevice));
  for (int tile = 0; tile < 4; ++tile) {
    const double t = Time([&] {
      rocm::Fp4DenseF16GemmTile(tile, wf, xhp, out, batch, m, k, true, g_st);
    });
    std::printf("  tile%d %8.3f ms %6.2f TF\n", tile, t, flops / t / 1e9);
    char tag[16];
    std::snprintf(tag, sizeof(tag), "tile%d", tile);
    diff(tag);
  }
  {
    const double t = Time(
        [&] { rocm::Fp4RegWF16Gemm(wf, xhp, out, batch, m, k, true, g_st); });
    std::printf("  regw   %8.3f ms %6.2f TF\n", t, flops / t / 1e9);
    diff("regw");
    for (std::uint32_t ord : {0u, 2u, 4u, 8u, 0x101u, 0x104u}) {
      const double to = Time([&] {
        rocm::Fp4RegWF16Gemm(wf, xhp, out, batch, m, k, true, g_st, ord);
      });
      std::printf("  regw-o%-5u %8.3f ms %6.2f TF\n", ord, to,
                  flops / to / 1e9);
    }
  }
  if (batch % 128 == 0 && m % 256 == 0 && k % 256 == 0) {
    const double t = Time([&] {
      rocm::Fp4DenseRegF16Gemm(wf, xhp, out, static_cast<std::uint32_t>(batch),
                               static_cast<std::uint32_t>(m),
                               static_cast<std::uint32_t>(k), true, g_st, true,
                               1u);
    });
    std::printf("  reg    %8.3f ms %6.2f TF\n", t, flops / t / 1e9);
    diff("reg");
  }
  {
    std::vector<__half> wh(m * k);
    for (__half& v : wh)
      v = __float2half((static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f) *
                       0.04f);
    Dev d_wh(wh.size() * 2);
    HIP(hipMemcpy(d_wh.p, wh.data(), wh.size() * 2, hipMemcpyHostToDevice));
    const double t = Time(
        [&] { rocm::UnquantizedF16Gemm(d_wh.p, xhp, out, batch, m, k, g_st); });
    std::printf("  unqnt  %8.3f ms %6.2f TF (F16 weights)\n", t,
                flops / t / 1e9);
    // hipBLASLt timing reference: plain col-major NN GEMM of the same
    // dimensions over the same buffers (values differ; flops identical).
    hipblasLtHandle_t lt = nullptr;
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr;
    if (hipblasLtCreate(&lt) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) ==
            HIPBLAS_STATUS_SUCCESS) {
      hipblasLtMatrixLayoutCreate(&lay_a, HIP_R_16F, m, k, m);
      hipblasLtMatrixLayoutCreate(&lay_b, HIP_R_16F, k, batch, k);
      hipblasLtMatrixLayoutCreate(&lay_c, HIP_R_32F, m, batch, m);
      const float alpha = 1.0f, beta = 0.0f;
      auto run_lt = [&] {
        hipblasLtMatmul(lt, op, &alpha, d_wh.p, lay_a, d_xh.p, lay_b, &beta,
                        out, lay_c, out, lay_c, nullptr, nullptr, 0, g_st);
      };
      run_lt();
      if (hipGetLastError() == hipSuccess &&
          hipStreamSynchronize(g_st) == hipSuccess) {
        const double tlt = Time(run_lt);
        std::printf("  blaslt %8.3f ms %6.2f TF (F16 weights, heuristic)\n",
                    tlt, flops / tlt / 1e9);
      } else {
        std::printf("  blaslt FAILED\n");
        (void)hipGetLastError();
      }
      hipblasLtMatrixLayoutDestroy(lay_a);
      hipblasLtMatrixLayoutDestroy(lay_b);
      hipblasLtMatrixLayoutDestroy(lay_c);
      hipblasLtMatmulDescDestroy(op);
      hipblasLtDestroy(lt);
    }
  }
  {
    const auto wq8 = MakeQ80(m, k);
    Dev d_wq8(wq8.size());
    HIP(hipMemcpy(d_wq8.p, wq8.data(), wq8.size(), hipMemcpyHostToDevice));
    const double t =
        Time([&] { rocm::DenseF16Gemm(d_wq8.p, xhp, out, batch, m, k, g_st); });
    std::printf("  q8ceil %8.3f ms %6.2f TF\n", t, flops / t / 1e9);
  }
  {
    Dev d_w2(w.size());
    HIP(hipMemcpy(d_w2.p, w.data(), w.size(), hipMemcpyHostToDevice));
    Dev d_out2(batch * m * 4);
    auto* out2 = static_cast<float*>(d_out2.p);
    const double t = Time([&] {
      rocm::Fp4DenseF16GemmTile(0, wf, xhp, out, batch, m, k, true, g_st);
      rocm::Fp4DenseF16GemmTile(0, d_w2.p, xhp, out2, batch, m, k, true, g_st);
    });
    std::printf("  pair0  %8.3f ms %6.2f TF (2x same x, tile0)\n", t,
                2 * flops / t / 1e9);
  }
  for (std::uint32_t ord : {0u, 2u, 4u, 8u, 16u}) {
    const double t = Time([&] {
      rocm::Fp4DenseF16Gemm(wf, xhp, out, batch, m, k, true, g_st, ord);
    });
    std::printf("  ord%-3u %8.3f ms %6.2f TF\n", ord, t, flops / t / 1e9);
  }
  {
    rocm::QuantizeQ8Tiled(xfp, d_q8t.p, batch, k, g_st);
    HIP(hipStreamSynchronize(g_st));
    const double tq =
        Time([&] { rocm::QuantizeQ8Tiled(xfp, d_q8t.p, batch, k, g_st); });
    const double t = Time(
        [&] { rocm::Fp4Int8Gemm(wf, d_q8t.p, out, batch, m, k, true, g_st); });
    std::printf("  int8   %8.3f ms %6.2f TF (quant %8.3f ms)\n", t,
                flops / t / 1e9, tq);
    diff("int8");
  }
  std::fflush(stdout);
  return 0;
}

int RunDual(std::size_t batch) {
  const std::size_t m = 19968, k = 6656;
  const double flops = 2.0 * batch * m * k;
  const auto wg = MakeFp4(m, k);
  const auto wu = MakeFp4(m, k);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh)
    v = __float2half((static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f) *
                     0.02f);
  Dev d_g(wg.size()), d_u(wu.size()), d_xh(xh.size() * 2), d_act(batch * m * 2),
      d_g32(batch * m * 4), d_u32(batch * m * 4);
  HIP(hipMemcpy(d_g.p, wg.data(), wg.size(), hipMemcpyHostToDevice));
  HIP(hipMemcpy(d_u.p, wu.data(), wu.size(), hipMemcpyHostToDevice));
  HIP(hipMemcpy(d_xh.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  const auto* xhp = static_cast<const __half*>(d_xh.p);
  auto* act = static_cast<__half*>(d_act.p);
  auto* g32p = static_cast<float*>(d_g32.p);
  auto* u32p = static_cast<float*>(d_u32.p);
  std::printf("dual batch=%zu m=%zu k=%zu\n", batch, m, k);
  const double t_rpair = Time([&] {
    rocm::Fp4RegWF16Gemm(d_g.p, xhp, g32p, batch, m, k, true, g_st);
    rocm::Fp4RegWF16Gemm(d_u.p, xhp, u32p, batch, m, k, true, g_st);
  });
  std::printf("  rpair  %8.3f ms %6.2f TF (2x regw, f32 outs)\n", t_rpair,
              2 * flops / t_rpair / 1e9);
  const double t_repi = Time([&] {
    rocm::Fp4RegWF16Gemm(d_g.p, xhp, g32p, batch, m, k, true, g_st);
    rocm::Fp4RegWUpSwiGLUGemm(d_u.p, xhp, g32p, act, batch, m, k, true, g_st);
  });
  std::printf("  repi   %8.3f ms %6.2f TF (regw gate + regw up swiglu epi)\n",
              t_repi, 2 * flops / t_repi / 1e9);
  rocm::Fp4RegWF16Gemm(d_g.p, xhp, g32p, batch, m, k, true, g_st);
  rocm::Fp4RegWF16Gemm(d_u.p, xhp, u32p, batch, m, k, true, g_st);
  rocm::Fp4RegWUpSwiGLUGemm(d_u.p, xhp, g32p, act, batch, m, k, true, g_st);
  HIP(hipStreamSynchronize(g_st));
  HIP(hipGetLastError());
  std::vector<float> g32(batch * m), u32(batch * m);
  std::vector<__half> ah(batch * m);
  HIP(hipMemcpy(g32.data(), d_g32.p, g32.size() * 4, hipMemcpyDeviceToHost));
  HIP(hipMemcpy(u32.data(), d_u32.p, u32.size() * 4, hipMemcpyDeviceToHost));
  HIP(hipMemcpy(ah.data(), d_act.p, ah.size() * 2, hipMemcpyDeviceToHost));
  double mx = 0;
  std::size_t exact = 0;
  for (std::size_t i = 0; i < g32.size(); ++i) {
    const float g = g32[i];
    const float ref = (g / (1.0f + std::exp(-g))) * u32[i];
    const float got = __half2float(ah[i]);
    if (__float2half_rn(ref) == ah[i])
      ++exact;
    mx = std::max(mx, OrInf(std::abs(static_cast<double>(ref - got))));
  }
  std::printf("  repi vs pair+host silu: maxabs %.6g  f16-exact %zu/%zu\n", mx,
              exact, g32.size());
  std::fflush(stdout);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  std::size_t batch = 2048;
  if (argc > 1)
    batch = std::strtoul(argv[1], nullptr, 10);
  HIP(hipStreamCreate(&g_st));
  HIP(hipEventCreate(&g_e0));
  HIP(hipEventCreate(&g_e1));
  Run(batch, "q+gate", 4096, 6656);
  Run(batch, "k+v", 256, 6656);
  Run(batch, "o", 6656, 4096);
  Run(batch, "ffn_gate+up", 19968, 6656);
  Run(batch, "ffn_down", 6656, 19968);
  RunDual(batch);
  return 0;
}
