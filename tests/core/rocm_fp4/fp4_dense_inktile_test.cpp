// microbench: Inkling dense shapes across Fp4DenseF16 tiles (no model).
//
// Batch 2048, (m, k) in {(3072,2304),(2304,3072),(1024,2304),(384,2304)},
// random type-100 / type-101 weights + F16 activations. For each shape x type,
// runs tiles 0..3 (0=<256,128,2,8,1> 1=<256,128,1,4,2> 2=<64,128,2,2,4>
// 3=<128,64,4,4,2>) via Fp4DenseF16GemmTile, memcmps each output against
// tile 1 (wide shapes) or tile 2 (narrow shapes), and times 20 launches
// (hipEvent) on a single stream (side stream OFF).
//
// Prints one TILE line per shape x type x tile (us per call, TFLOP/s,
// memcmp diff bytes) plus TILE-OK. Exit 0 only when every tile output is
// memcmp-identical to its reference (pick gate).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"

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

static std::uint64_t g_rng = 0xD312E041234ULL;
static std::uint64_t Next() {
  g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return g_rng >> 11;
}

// Round-to-nearest-even float -> f16 bits (same as the qwen fp16 test).
static std::uint16_t F32ToF16(float f) {
  std::uint32_t u;
  memcpy(&u, &f, sizeof(u));
  const std::uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = int((u >> 23) & 0xFFu) - 112;
  const std::uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0)
    return std::uint16_t(sign);
  if (exp >= 31)
    return std::uint16_t(sign | 0x7BFFu);
  return std::uint16_t(sign | (std::uint32_t(exp) << 10) | (mant >> 13));
}

static void FillFP4(std::vector<std::uint8_t>& buf, std::size_t rows,
                    std::size_t k, bool fast) {
  const std::size_t nb = k / 32;
  const std::size_t bb = fast ? 17 : 18;
  buf.resize(rows * nb * bb);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t n = 0; n < nb; ++n) {
      auto* blk = &buf[(r * nb + n) * bb];
      for (int j = 0; j < 16; ++j)
        blk[j] = std::uint8_t(Next());
      const std::uint64_t pick = Next() % 8;
      blk[16] = pick == 0   ? 0x00
                : pick == 1 ? 0x07
                : pick == 2 ? 0x7F
                : pick == 3 ? 0xFF
                            : std::uint8_t(0x10 + Next() % 0x50);
      if (!fast)
        blk[17] = std::uint8_t(Next());
    }
}

static double Median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

static int RunCase(std::size_t m, std::size_t k, bool fast, hipStream_t st,
                   hipEvent_t e0, hipEvent_t e1, int* fail) {
  const std::size_t kBatch = 2048;
  const char* type = fast ? "101" : "100";
  const int ref_tile = (m > 1024) ? 1 : 2;
  const double flops = 2.0 * kBatch * m * k;

  std::vector<std::uint8_t> w;
  FillFP4(w, m, k, fast);
  std::vector<float> xf(kBatch * k);
  for (float& v : xf) {
    float u = 0.5f * (0.125f + 0.875f * float(Next() % 1000000) / 1000000.0f);
    v = (Next() & 1) ? u : -u;
  }
  std::vector<std::uint16_t> xh(xf.size());
  for (std::size_t i = 0; i < xf.size(); ++i)
    xh[i] = F32ToF16(xf[i]);

  void *dw = nullptr, *dx = nullptr;
  float *d_ref = nullptr, *d_cur = nullptr;
  HIP_OK(hipMalloc(&dw, w.size()));
  HIP_OK(hipMalloc(&dx, xh.size() * 2));
  HIP_OK(hipMalloc(&d_ref, kBatch * m * 4));
  HIP_OK(hipMalloc(&d_cur, kBatch * m * 4));
  HIP_OK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dx, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));

  auto launch = [&](int tile, float* out) {
    return f16::Fp4DenseF16GemmTile(tile, dw, (const __half*)dx, out, kBatch, m,
                                    k, fast, st);
  };
  if (!launch(ref_tile, d_ref)) {
    printf("D3-TILE m=%zu k=%zu type=%s: ref tile %d declined\n", m, k, type,
           ref_tile);
    *fail = 1;
    return 1;
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipStreamSynchronize(st));
  std::vector<float> ref(kBatch * m);
  HIP_OK(hipMemcpy(ref.data(), d_ref, ref.size() * 4, hipMemcpyDeviceToHost));

  // Reference determinism: run the reference tile again, expect 0 diff.
  if (!launch(ref_tile, d_cur)) {
    printf("D3-TILE m=%zu k=%zu type=%s: ref rerun declined\n", m, k, type);
    *fail = 1;
    return 1;
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipStreamSynchronize(st));
  std::vector<float> ref2(kBatch * m);
  HIP_OK(hipMemcpy(ref2.data(), d_cur, ref2.size() * 4, hipMemcpyDeviceToHost));
  if (memcmp(ref.data(), ref2.data(), ref.size() * 4) != 0) {
    printf("D3-TILE m=%zu k=%zu type=%s: ref tile %d NOT deterministic\n", m, k,
           type, ref_tile);
    *fail = 1;
  }

  std::vector<float> got(kBatch * m);
  for (int tile = 0; tile <= 3; ++tile) {
    if (!launch(tile, d_cur)) {
      printf("D3-TILE m=%zu k=%zu type=%s tile=%d declined\n", m, k, type,
             tile);
      *fail = 1;
      continue;
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(st));
    HIP_OK(hipMemcpy(got.data(), d_cur, got.size() * 4, hipMemcpyDeviceToHost));
    std::size_t diff = 0;
    const auto* a = reinterpret_cast<const unsigned char*>(got.data());
    const auto* b = reinterpret_cast<const unsigned char*>(ref.data());
    for (std::size_t i = 0; i < got.size() * 4; ++i)
      diff += (a[i] != b[i]);
    if (diff != 0)
      *fail = 1;
    for (int i = 0; i < 3; ++i) {
      launch(tile, d_cur);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(st));
    std::vector<float> ms;
    for (int i = 0; i < 20; ++i) {
      HIP_OK(hipEventRecord(e0, st));
      launch(tile, d_cur);
      HIP_OK(hipEventRecord(e1, st));
      HIP_OK(hipEventSynchronize(e1));
      float v = 0;
      HIP_OK(hipEventElapsedTime(&v, e0, e1));
      ms.push_back(v);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(st));
    const double med_ms = Median(ms);
    const double us = med_ms * 1000.0;
    const double tflops = flops / (med_ms / 1000.0) / 1e12;
    printf(
        "D3-TILE m=%zu k=%zu type=%s tile=%d ref=%d ms=%.4f us=%.1f "
        "TFLOPS=%.2f diff=%zu/%zu%s\n",
        m, k, type, tile, ref_tile, med_ms, us, tflops, diff, got.size() * 4,
        tile == ref_tile ? " (self)" : "");
  }
  HIP_OK(hipFree(dw));
  HIP_OK(hipFree(dx));
  HIP_OK(hipFree(d_ref));
  HIP_OK(hipFree(d_cur));
  return 0;
}

int main() {
  hipStream_t st = nullptr;
  HIP_OK(hipStreamCreate(&st));
  hipEvent_t e0 = nullptr, e1 = nullptr;
  HIP_OK(hipEventCreate(&e0));
  HIP_OK(hipEventCreate(&e1));
  int fail = 0;
  const std::size_t shapes[][2] = {
      {3072, 2304}, {2304, 3072}, {1024, 2304}, {384, 2304}};
  for (const auto& s : shapes)
    for (int f = 0; f <= 1; ++f)
      RunCase(s[0], s[1], f != 0, st, e0, e1, &fail);
  HIP_OK(hipEventDestroy(e0));
  HIP_OK(hipEventDestroy(e1));
  HIP_OK(hipStreamDestroy(st));
  printf("D3-TILE-OK cases=32 fail=%d\n", fail);
  return fail != 0;
}
