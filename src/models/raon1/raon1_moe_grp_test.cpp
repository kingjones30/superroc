// raon1_moe_grp_test: unit gate for the grouped Q4_K, Q5_0, Q6_K and Q8_0
// GEMMs.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/models/ling3/kernels/ling3_wmma.hpp"
#include "src/models/raon1/raon1_kernels.hpp"
#include "tests/testing/or_inf.hpp"

namespace rk = superroc::models::raon1::gpu;

namespace {

int g_fail = 0;
unsigned g_state = 0xE14u;
unsigned Rnd() {
  g_state = g_state * 1664525u + 1013904223u;
  return g_state;
}

#define HIPCK(expr)                                                       \
  do {                                                                    \
    hipError_t e_ = (expr);                                               \
    if (e_ != hipSuccess) {                                               \
      std::fprintf(stderr, "HIP %s: %s\n", #expr, hipGetErrorString(e_)); \
      std::exit(9);                                                       \
    }                                                                     \
  } while (0)

std::uint16_t F32ToF16(float f) {
  std::uint32_t b = 0;
  std::memcpy(&b, &f, 4);
  std::uint32_t s = (b >> 16) & 0x8000u;
  int e = static_cast<int>((b >> 23) & 0xFFu) - 112;
  std::uint32_t m = b & 0x7FFFFFu;
  if (e <= 0)
    return static_cast<std::uint16_t>(s);
  if (e >= 31)
    return static_cast<std::uint16_t>(s | 0x7BFFu);
  return static_cast<std::uint16_t>(s | (static_cast<std::uint32_t>(e) << 10) |
                                    (m >> 13));
}
float F16ToF32(std::uint16_t h) {
  std::uint32_t s = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  unsigned e = (h >> 10) & 0x1Fu;
  unsigned m = h & 0x3FFu;
  std::uint32_t b = 0;
  if (e == 0) {
    if (m == 0) {
      b = s;
    } else {
      float f = static_cast<float>(m) / 1024.0f * 6.103515625e-05f;
      std::memcpy(&b, &f, 4);
      b |= s;
      float o = 0;
      std::memcpy(&o, &b, 4);
      return (h & 0x8000u) ? -o : o;
    }
  } else if (e == 31) {
    b = s | 0x7F800000u | (m << 13);
  } else {
    b = s | ((e + 112u) << 23) | (m << 13);
  }
  float o = 0;
  std::memcpy(&o, &b, 4);
  return o;
}

void PackQ8ActTile(std::vector<std::int8_t>& tiled, int tiles, int num_kb,
                   const std::vector<std::int8_t>& xint,
                   const std::vector<float>& xscale, int slots) {
  // tiled: tiles*num_kb*LING3_WMMA_ACT_TILE_BYTES bytes. xint: slots*K int8,
  int K = num_kb * 32;
  for (int ti = 0; ti < tiles; ++ti) {
    for (int kb = 0; kb < num_kb; ++kb) {
      std::int8_t* tile =
          tiled.data() + (static_cast<std::size_t>(ti) * num_kb + kb) *
                             LING3_WMMA_ACT_TILE_BYTES;
      for (int t = 0; t < 16; ++t) {
        int slot = ti * 16 + t;
        float dx = 0;
        if (slot < slots)
          dx = xscale[slot * num_kb + kb];
        std::memcpy(tile + 512 + t * 4, &dx, 4);
        for (int e = 0; e < 16; ++e) {
          int v0 = 0, v1 = 0;
          if (slot < slots) {
            v0 = xint[slot * K + kb * 32 + e];
            v1 = xint[slot * K + kb * 32 + 16 + e];
          }
          tile[t * 16 + e] = static_cast<std::int8_t>(v0);
          tile[256 + t * 16 + e] = static_cast<std::int8_t>(v1);
        }
      }
    }
  }
}

void Check(const char* name, const std::vector<float>& got,
           const std::vector<float>& ref) {
  double max_rel = 0;
  double max_abs = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    double a = std::fabs(ref[i]);
    double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
    // A NaN difference must fail the gate, not read as zero.
    max_abs = std::max(max_abs, superroc::test::OrInf(d));
    double r = (a > 1e-6) ? d / a : d;
    max_rel = std::max(max_rel, superroc::test::OrInf(r));
  }
  bool ok = max_rel < 2e-6;
  std::printf("%s max_rel=%.3g max_abs=%.3g %s\n", name, max_rel, max_abs,
              ok ? "PASS" : "FAIL");
  if (!ok)
    g_fail = 1;
}

}  // namespace

int main() {
  std::setbuf(stdout, nullptr);
  // ---- Q4_K variant: K=256 (one 256-block), n=64, slots=16, one group.
  {
    const int K = 256, N = 64, slots = 16;
    const int num_kb = K / 32;
    // Weights: one expert, N rows.
    std::vector<std::uint8_t> w(N * 144, 0);
    std::vector<float> wscale(N * num_kb, 0), woff(N * num_kb, 0);
    std::vector<std::uint8_t> wq(N * K, 0);
    for (int r = 0; r < N; ++r) {
      std::uint8_t* blk = w.data() + r * 144;
      std::uint16_t d = F32ToF16(1.0f), dmin = F32ToF16(0.5f);
      std::memcpy(blk, &d, 2);
      std::memcpy(blk + 2, &dmin, 2);
      blk[4 + 0] = 2;
      blk[4 + 1] = 2;
      blk[4 + 2] = 2;
      blk[4 + 3] = 2;
      blk[4 + 4] = 1;
      blk[4 + 5] = 1;
      blk[4 + 6] = 1;
      blk[4 + 7] = 1;
      for (int i = 8; i < 12; ++i)
        blk[4 + i] = 0x12;
      for (int i = 0; i < K; ++i) {
        int q = static_cast<int>(Rnd() & 15u);
        wq[r * K + i] = static_cast<std::uint8_t>(q);
      }
      // Pack qs: pair p holds subs 2p (low) and 2p+1 (high).
      for (int p = 0; p < 4; ++p) {
        for (int lane = 0; lane < 32; ++lane) {
          int s0 = 2 * p, s1 = 2 * p + 1;
          int q0 = wq[r * K + s0 * 32 + lane];
          int q1 = wq[r * K + s1 * 32 + lane];
          blk[16 + p * 32 + lane] =
              static_cast<std::uint8_t>((q0 & 15) | ((q1 & 15) << 4));
        }
      }
      for (int kb = 0; kb < num_kb; ++kb) {
        wscale[r * num_kb + kb] = 2.0f;
        woff[r * num_kb + kb] = 0.5f;
      }
    }
    // Activations: random int8, dx exact halves.
    std::vector<std::int8_t> xint(slots * K, 0);
    std::vector<float> xscale(slots * num_kb, 0);
    for (int s = 0; s < slots; ++s)
      for (int i = 0; i < K; ++i)
        xint[s * K + i] =
            static_cast<std::int8_t>(static_cast<int>(Rnd() % 21u) - 10);
    for (std::size_t i = 0; i < xscale.size(); ++i)
      xscale[i] = 0.25f * (1 + (Rnd() % 4u));
    std::vector<std::int8_t> tiled(1 * num_kb * LING3_WMMA_ACT_TILE_BYTES, 0);
    PackQ8ActTile(tiled, 1, num_kb, xint, xscale, slots);
    // Group arrays: one group of 16.
    std::vector<int> ge = {0}, go = {0}, gc = {slots}, gz = {0, 1};
    std::vector<float> y(slots * N, 0);
    // CPU reference: per 32-block, k-ascending float accumulation.
    std::vector<float> ref(slots * N, 0);
    for (int s = 0; s < slots; ++s) {
      for (int r = 0; r < N; ++r) {
        float acc = 0;
        for (int kb = 0; kb < num_kb; ++kb) {
          int c = 0, sx = 0;
          for (int e = 0; e < 32; ++e) {
            int q = wq[r * K + kb * 32 + e];
            int x = xint[s * K + kb * 32 + e];
            c += q * x;
            sx += x;
          }
          acc += (2.0f * xscale[s * num_kb + kb]) * c -
                 (0.5f * xscale[s * num_kb + kb]) * sx;
        }
        ref[s * N + r] = acc;
      }
    }
    // GPU.
    void *dW = nullptr, *dX = nullptr, *dY = nullptr;
    void *dE = nullptr, *dO = nullptr, *dC = nullptr, *dZ = nullptr;
    HIPCK(hipMalloc(&dW, w.size()));
    HIPCK(hipMalloc(&dX, tiled.size()));
    HIPCK(hipMalloc(&dY, y.size() * 4));
    HIPCK(hipMalloc(&dE, ge.size() * 4));
    HIPCK(hipMalloc(&dO, go.size() * 4));
    HIPCK(hipMalloc(&dC, gc.size() * 4));
    HIPCK(hipMalloc(&dZ, gz.size() * 4));
    HIPCK(hipMemcpy(dW, w.data(), w.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dX, tiled.data(), tiled.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dE, ge.data(), ge.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dO, go.data(), go.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dC, gc.data(), gc.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dZ, gz.data(), gz.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemset(dY, 0, y.size() * 4));
    bool ok = rk::moe_grp_q4k(dW, N * 144, (const int*)dE, (const int*)dO,
                              (const int*)dC, (const int*)dZ, 1, 1, dX,
                              (float*)dY, K, N, 0);
    HIPCK(hipDeviceSynchronize());
    std::printf("Q4K launch %s\n", ok ? "ok" : "REFUSED");
    if (!ok)
      g_fail = 1;
    HIPCK(hipMemcpy(y.data(), dY, y.size() * 4, hipMemcpyDeviceToHost));
    Check("Q4K", y, ref);
    HIPCK(hipFree(dW));
    HIPCK(hipFree(dX));
    HIPCK(hipFree(dY));
    HIPCK(hipFree(dE));
    HIPCK(hipFree(dO));
    HIPCK(hipFree(dC));
    HIPCK(hipFree(dZ));
  }
  // ---- Q5_0 variant: K=64 (two blocks), n=64, slots=16, one group.
  {
    const int K = 64, N = 64, slots = 16;
    const int num_kb = K / 32;
    std::vector<std::uint8_t> w(N * num_kb * 22, 0);
    std::vector<std::uint8_t> wq(N * K, 0);
    for (int r = 0; r < N; ++r) {
      for (int kb = 0; kb < num_kb; ++kb) {
        std::uint8_t* blk = w.data() + (r * num_kb + kb) * 22;
        std::uint16_t d = F32ToF16(1.0f);
        std::memcpy(blk, &d, 2);
        std::uint32_t qh = 0;
        for (int j = 0; j < 16; ++j) {
          int q = static_cast<int>(Rnd() % 32u);
          wq[r * K + kb * 32 + j] = static_cast<std::uint8_t>(q);
          wq[r * K + kb * 32 + 16 + j] =
              static_cast<std::uint8_t>(static_cast<int>(Rnd() % 32u));
        }
        for (int j = 0; j < 16; ++j) {
          int q0 = wq[r * K + kb * 32 + j];
          int q1 = wq[r * K + kb * 32 + 16 + j];
          blk[6 + j] = static_cast<std::uint8_t>((q0 & 15) | ((q1 & 15) << 4));
          if (q0 & 16)
            qh |= (1u << j);
          if (q1 & 16)
            qh |= (1u << (j + 16));
        }
        std::memcpy(blk + 2, &qh, 4);
      }
    }
    std::vector<std::int8_t> xint(slots * K, 0);
    std::vector<float> xscale(slots * num_kb, 0);
    for (int s = 0; s < slots; ++s)
      for (int i = 0; i < K; ++i)
        xint[s * K + i] =
            static_cast<std::int8_t>(static_cast<int>(Rnd() % 21u) - 10);
    for (std::size_t i = 0; i < xscale.size(); ++i)
      xscale[i] = 0.25f * (1 + (Rnd() % 4u));
    std::vector<std::int8_t> tiled(1 * num_kb * LING3_WMMA_ACT_TILE_BYTES, 0);
    PackQ8ActTile(tiled, 1, num_kb, xint, xscale, slots);
    std::vector<int> ge = {0}, go = {0}, gc = {slots}, gz = {0, 1};
    std::vector<float> y(slots * N, 0), ref(slots * N, 0);
    for (int s = 0; s < slots; ++s) {
      for (int r = 0; r < N; ++r) {
        float acc = 0;
        for (int kb = 0; kb < num_kb; ++kb) {
          int c = 0, sx = 0;
          for (int e = 0; e < 32; ++e) {
            int q = wq[r * K + kb * 32 + e];
            int x = xint[s * K + kb * 32 + e];
            c += q * x;
            sx += x;
          }
          acc += xscale[s * num_kb + kb] * (c - 16 * sx);
        }
        ref[s * N + r] = acc;
      }
    }
    void *dW = nullptr, *dX = nullptr, *dY = nullptr;
    void *dE = nullptr, *dO = nullptr, *dC = nullptr, *dZ = nullptr;
    HIPCK(hipMalloc(&dW, w.size()));
    HIPCK(hipMalloc(&dX, tiled.size()));
    HIPCK(hipMalloc(&dY, y.size() * 4));
    HIPCK(hipMalloc(&dE, ge.size() * 4));
    HIPCK(hipMalloc(&dO, go.size() * 4));
    HIPCK(hipMalloc(&dC, gc.size() * 4));
    HIPCK(hipMalloc(&dZ, gz.size() * 4));
    HIPCK(hipMemcpy(dW, w.data(), w.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dX, tiled.data(), tiled.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dE, ge.data(), ge.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dO, go.data(), go.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dC, gc.data(), gc.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dZ, gz.data(), gz.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemset(dY, 0, y.size() * 4));
    bool ok = rk::moe_grp_q5_0(dW, N * num_kb * 22, (const int*)dE,
                               (const int*)dO, (const int*)dC, (const int*)dZ,
                               1, 1, dX, (float*)dY, K, N, 0);
    HIPCK(hipDeviceSynchronize());
    std::printf("Q5_0 launch %s\n", ok ? "ok" : "REFUSED");
    if (!ok)
      g_fail = 1;
    HIPCK(hipMemcpy(y.data(), dY, y.size() * 4, hipMemcpyDeviceToHost));
    Check("Q5_0", y, ref);
    HIPCK(hipFree(dW));
    HIPCK(hipFree(dX));
    HIPCK(hipFree(dY));
    HIPCK(hipFree(dE));
    HIPCK(hipFree(dO));
    HIPCK(hipFree(dC));
    HIPCK(hipFree(dZ));
  }
  // ---- Q6_K one-group dense case: exact arithmetic, max_abs must be 0.
  // The dense prompt-pass route calls the grouped kernel with a single group
  // holding every row of the chunk; this case covers that shape (one group
  // of 16 rows, K = 256 = one 210-byte block) with power-of-two scales so
  // every float operation is exact. Each 32-wide sub-block carries its two
  // per-half scales; the CPU reference runs the kernel's own per-half
  // expression in the same order.
  {
    const int K = 256, N = 64, slots = 16;
    const int num_kb = K / 32;
    std::vector<std::uint8_t> w(N * 210, 0);
    std::vector<std::uint8_t> wq(N * K, 0);
    std::vector<float> wsc0(N * num_kb, 0), wsc1(N * num_kb, 0);
    for (int r = 0; r < N; ++r) {
      std::uint16_t d = F32ToF16(2.0f);
      std::memcpy(w.data() + r * 210 + 208, &d, 2);
      std::int8_t* scales =
          reinterpret_cast<std::int8_t*>(w.data() + r * 210 + 192);
      std::uint8_t* ql = w.data() + r * 210;
      std::uint8_t* qh = w.data() + r * 210 + 128;
      for (int kb = 0; kb < num_kb; ++kb) {
        const int half = (kb & 7) >> 2;
        const int seg = kb & 3;
        const int s0 = static_cast<int>(Rnd() % 9u) - 4;
        const int s1 = static_cast<int>(Rnd() % 9u) - 4;
        const int sc0 = (s0 == 0) ? 1 : s0;
        const int sc1 = (s1 == 0) ? 1 : s1;
        scales[(half * 8) + (seg * 2)] = static_cast<std::int8_t>(sc0);
        scales[(half * 8) + (seg * 2) + 1] = static_cast<std::int8_t>(sc1);
        wsc0[r * num_kb + kb] = 2.0f * sc0;
        wsc1[r * num_kb + kb] = 2.0f * sc1;
        std::uint8_t* qlb =
            ql + static_cast<std::size_t>(half) * 64 + ((seg & 1) ? 32 : 0);
        std::uint8_t* qhb = qh + static_cast<std::size_t>(half) * 32;
        const unsigned ql_shift = (seg >= 2) ? 4U : 0U;
        const unsigned qh_shift = 2U * static_cast<unsigned>(seg);
        for (int j = 0; j < 32; ++j) {
          int q = static_cast<int>(Rnd() % 64u);
          wq[r * K + kb * 32 + j] = static_cast<std::uint8_t>(q);
          std::uint8_t* qb = (j < 16) ? qlb : qlb + 16;
          std::uint8_t* hb = (j < 16) ? qhb : qhb + 16;
          const int jj = j & 15;
          qb[jj] = static_cast<std::uint8_t>((qb[jj] & ~(0xFU << ql_shift)) |
                                             (((q & 15) << ql_shift) & 0xFFU));
          hb[jj] =
              static_cast<std::uint8_t>((hb[jj] & ~(0x03U << qh_shift)) |
                                        ((((q >> 4) & 3) << qh_shift) & 0xFFU));
        }
      }
    }
    std::vector<std::int8_t> xint(slots * K, 0);
    std::vector<float> xscale(slots * num_kb, 0);
    for (int s = 0; s < slots; ++s)
      for (int i = 0; i < K; ++i)
        xint[s * K + i] =
            static_cast<std::int8_t>(static_cast<int>(Rnd() % 21u) - 10);
    for (std::size_t i = 0; i < xscale.size(); ++i)
      xscale[i] = 0.5f * static_cast<float>(1 << (Rnd() % 3u));
    std::vector<std::int8_t> tiled(1 * num_kb * LING3_WMMA_ACT_TILE_BYTES, 0);
    PackQ8ActTile(tiled, 1, num_kb, xint, xscale, slots);
    std::vector<int> ge = {0}, go = {0}, gc = {slots}, gz = {0, 1};
    std::vector<float> y(slots * N, 0), ref(slots * N, 0);
    for (int s = 0; s < slots; ++s) {
      for (int r = 0; r < N; ++r) {
        float acc = 0;
        for (int kb = 0; kb < num_kb; ++kb) {
          int c0 = 0, c1 = 0, sx0 = 0, sx1 = 0;
          for (int e = 0; e < 16; ++e) {
            int q = wq[r * K + kb * 32 + e];
            int x = xint[s * K + kb * 32 + e];
            c0 += q * x;
            sx0 += x;
          }
          for (int e = 16; e < 32; ++e) {
            int q = wq[r * K + kb * 32 + e];
            int x = xint[s * K + kb * 32 + e];
            c1 += q * x;
            sx1 += x;
          }
          const float dx = xscale[s * num_kb + kb];
          const float dw0 = wsc0[r * num_kb + kb];
          const float dw1 = wsc1[r * num_kb + kb];
          acc += (dw0 * dx) * static_cast<float>(c0) +
                 (dw1 * dx) * static_cast<float>(c1) -
                 ((dw0 * dx) * (32.0f * static_cast<float>(sx0)) +
                  (dw1 * dx) * (32.0f * static_cast<float>(sx1)));
        }
        ref[s * N + r] = acc;
      }
    }
    void *dW = nullptr, *dX = nullptr, *dY = nullptr;
    void *dE = nullptr, *dO = nullptr, *dC = nullptr, *dZ = nullptr;
    HIPCK(hipMalloc(&dW, w.size()));
    HIPCK(hipMalloc(&dX, tiled.size()));
    HIPCK(hipMalloc(&dY, y.size() * 4));
    HIPCK(hipMalloc(&dE, ge.size() * 4));
    HIPCK(hipMalloc(&dO, go.size() * 4));
    HIPCK(hipMalloc(&dC, gc.size() * 4));
    HIPCK(hipMalloc(&dZ, gz.size() * 4));
    HIPCK(hipMemcpy(dW, w.data(), w.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dX, tiled.data(), tiled.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dE, ge.data(), ge.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dO, go.data(), go.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dC, gc.data(), gc.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dZ, gz.data(), gz.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemset(dY, 0, y.size() * 4));
    bool ok = rk::moe_grp_q6k(dW, N * 210, (const int*)dE, (const int*)dO,
                              (const int*)dC, (const int*)dZ, 1, 1, dX,
                              (float*)dY, K, N, 0);
    HIPCK(hipDeviceSynchronize());
    std::printf("Q6K launch %s\n", ok ? "ok" : "REFUSED");
    if (!ok)
      g_fail = 1;
    HIPCK(hipMemcpy(y.data(), dY, y.size() * 4, hipMemcpyDeviceToHost));
    double max_abs = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double d = std::fabs(static_cast<double>(y[i]) - ref[i]);
      // A NaN difference must fail the gate, not read as zero.
      max_abs = std::max(max_abs, superroc::test::OrInf(d));
    }
    std::printf("Q6_K_EXACT max_abs=%.3g %s\n", max_abs,
                max_abs == 0 ? "PASS" : "FAIL");
    if (max_abs != 0)
      g_fail = 1;
    HIPCK(hipFree(dW));
    HIPCK(hipFree(dX));
    HIPCK(hipFree(dY));
    HIPCK(hipFree(dE));
    HIPCK(hipFree(dO));
    HIPCK(hipFree(dC));
    HIPCK(hipFree(dZ));
  }
  // ---- Q8_0 one-group dense case: exact arithmetic, max_abs must be 0.
  // The dense prompt-pass route calls the grouped kernel with a single group
  // holding every row of the chunk; this case covers that shape (one group
  // of 16 rows) with power-of-two scales so every float operation is exact.
  {
    const int K = 64, N = 64, slots = 16;
    const int num_kb = K / 32;
    std::vector<std::uint8_t> w(N * num_kb * 34, 0);
    std::vector<std::int8_t> wq(N * K, 0);
    for (int r = 0; r < N; ++r) {
      for (int kb = 0; kb < num_kb; ++kb) {
        std::uint8_t* blk = w.data() + (r * num_kb + kb) * 34;
        std::uint16_t d = F32ToF16(2.0f);
        std::memcpy(blk, &d, 2);
        for (int e = 0; e < 32; ++e) {
          int q = static_cast<int>(Rnd() % 21u) - 10;
          wq[r * K + kb * 32 + e] = static_cast<std::int8_t>(q);
        }
        std::memcpy(blk + 2, wq.data() + r * K + kb * 32, 16);
        std::memcpy(blk + 18, wq.data() + r * K + kb * 32 + 16, 16);
      }
    }
    std::vector<std::int8_t> xint(slots * K, 0);
    std::vector<float> xscale(slots * num_kb, 0);
    for (int s = 0; s < slots; ++s)
      for (int i = 0; i < K; ++i)
        xint[s * K + i] =
            static_cast<std::int8_t>(static_cast<int>(Rnd() % 21u) - 10);
    for (std::size_t i = 0; i < xscale.size(); ++i)
      xscale[i] = static_cast<float>(1 << (Rnd() % 3u)) * 0.5f;
    std::vector<std::int8_t> tiled(1 * num_kb * LING3_WMMA_ACT_TILE_BYTES, 0);
    PackQ8ActTile(tiled, 1, num_kb, xint, xscale, slots);
    std::vector<int> ge = {0}, go = {0}, gc = {slots}, gz = {0, 1};
    std::vector<float> y(slots * N, 0), ref(slots * N, 0);
    for (int s = 0; s < slots; ++s) {
      for (int r = 0; r < N; ++r) {
        float acc = 0;
        for (int kb = 0; kb < num_kb; ++kb) {
          int c0 = 0, c1 = 0;
          for (int e = 0; e < 16; ++e) {
            c0 += wq[r * K + kb * 32 + e] * xint[s * K + kb * 32 + e];
            c1 += wq[r * K + kb * 32 + 16 + e] * xint[s * K + kb * 32 + 16 + e];
          }
          const float dx = xscale[s * num_kb + kb];
          acc += (2.0f * dx) * static_cast<float>(c0) +
                 (2.0f * dx) * static_cast<float>(c1);
        }
        ref[s * N + r] = acc;
      }
    }
    void *dW = nullptr, *dX = nullptr, *dY = nullptr;
    void *dE = nullptr, *dO = nullptr, *dC = nullptr, *dZ = nullptr;
    HIPCK(hipMalloc(&dW, w.size()));
    HIPCK(hipMalloc(&dX, tiled.size()));
    HIPCK(hipMalloc(&dY, y.size() * 4));
    HIPCK(hipMalloc(&dE, ge.size() * 4));
    HIPCK(hipMalloc(&dO, go.size() * 4));
    HIPCK(hipMalloc(&dC, gc.size() * 4));
    HIPCK(hipMalloc(&dZ, gz.size() * 4));
    HIPCK(hipMemcpy(dW, w.data(), w.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dX, tiled.data(), tiled.size(), hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dE, ge.data(), ge.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dO, go.data(), go.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dC, gc.data(), gc.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemcpy(dZ, gz.data(), gz.size() * 4, hipMemcpyHostToDevice));
    HIPCK(hipMemset(dY, 0, y.size() * 4));
    bool ok = rk::moe_grp_q8(dW, N * num_kb * 34, (const int*)dE,
                             (const int*)dO, (const int*)dC, (const int*)dZ, 1,
                             1, dX, (float*)dY, K, N, 0);
    HIPCK(hipDeviceSynchronize());
    std::printf("Q8_0 one-group launch %s\n", ok ? "ok" : "REFUSED");
    if (!ok)
      g_fail = 1;
    HIPCK(hipMemcpy(y.data(), dY, y.size() * 4, hipMemcpyDeviceToHost));
    double max_abs = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double d = std::fabs(static_cast<double>(y[i]) - ref[i]);
      // A NaN difference must fail the gate, not read as zero.
      max_abs = std::max(max_abs, superroc::test::OrInf(d));
    }
    std::printf("Q8_0_EXACT max_abs=%.3g %s\n", max_abs,
                max_abs == 0 ? "PASS" : "FAIL");
    if (max_abs != 0)
      g_fail = 1;
    HIPCK(hipFree(dW));
    HIPCK(hipFree(dX));
    HIPCK(hipFree(dY));
    HIPCK(hipFree(dE));
    HIPCK(hipFree(dO));
    HIPCK(hipFree(dC));
    HIPCK(hipFree(dZ));
  }
  if (g_fail == 0)
    std::printf("MOE_GRP_UNIT ALL PASS\n");
  return g_fail;
}
