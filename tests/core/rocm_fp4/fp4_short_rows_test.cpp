// Short-rows dispatch checks (no model file): for every rule of
// Fp4ShortRowsRules the short kernel (through its public launcher) must be
// memcmp-identical to the older Fp4DenseF16GemmTile(2) tile, and the SwiGLU
// rules must match silu(gate)*up rounded to F16 from the two dense
// products. Guard bytes behind every output must stay untouched, and
// every row must hold a finite non-zero value.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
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
      HIP_OK(hipFree(p));
  }
};

static std::vector<std::size_t> Batches(std::uint16_t from, std::uint16_t to) {
  std::vector<std::size_t> b;
  const auto add = [&](std::size_t v) {
    if (v >= from && v <= to && std::find(b.begin(), b.end(), v) == b.end())
      b.push_back(v);
  };
  add(from);
  add(std::size_t{from} + 1);
  for (std::size_t v = (std::size_t{from} + 15) / 16 * 16; v <= to; v += 16)
    if (v > from && v < to)
      add(v);
  add(std::size_t{to} - 1);
  add(to);
  return b;
}

static int GuardOk(const std::vector<std::uint8_t>& buf, std::size_t data) {
  for (std::size_t i = data; i < buf.size(); ++i)
    if (buf[i] != 0xA5)
      return 0;
  return 1;
}

static int RowsLive(const float* v, std::size_t batch, std::size_t m) {
  for (std::size_t r = 0; r < batch; ++r) {
    int live = 0;
    for (std::size_t i = 0; i < m; ++i) {
      const float x = v[r * m + i];
      if (std::isfinite(x) && x != 0.0F) {
        live = 1;
        break;
      }
    }
    if (!live)
      return 0;
  }
  return 1;
}

// Path 0 = Fp4RegWF16Gemm, path 1 = Fp4DenseF16Gemm.
static int CheckPlain(std::size_t rule, const f16::ShortRowsRule& r,
                      std::size_t batch, int path, hipStream_t st) {
  const std::size_t m = r.m, k = r.k;
  const bool fast = r.fast;
  const std::size_t out_bytes = batch * m * 4;
  const auto w = FillFP4(m, k, fast);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh)
    v = __float2half((static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f) *
                     0.05f);
  Dev dw(w.size()), dx(xh.size() * 2), dcur(out_bytes + 64),
      dref(out_bytes + 64);
  HIP_OK(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dx.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  HIP_OK(hipMemset(dcur.p, 0xA5, out_bytes + 64));
  HIP_OK(hipMemset(dref.p, 0xA5, out_bytes + 64));
  const auto* xp = static_cast<const __half*>(dx.p);
  const bool launched =
      path == 0 ? f16::Fp4RegWF16Gemm(dw.p, xp, static_cast<float*>(dcur.p),
                                      batch, m, k, fast, st)
                : f16::Fp4DenseF16Gemm(dw.p, xp, static_cast<float*>(dcur.p),
                                       batch, m, k, fast, st);
  if (!launched ||
      !f16::Fp4DenseF16GemmTile(2, dw.p, xp, static_cast<float*>(dref.p), batch,
                                m, k, fast, st)) {
    std::printf("SHORTROWS rule=%zu batch=%zu DECLINED\n", rule, batch);
    return 1;
  }
  HIP_OK(hipStreamSynchronize(st));
  std::vector<std::uint8_t> cur(out_bytes + 64), ref(out_bytes + 64);
  HIP_OK(hipMemcpy(cur.data(), dcur.p, cur.size(), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(ref.data(), dref.p, ref.size(), hipMemcpyDeviceToHost));
  const int same = std::memcmp(cur.data(), ref.data(), out_bytes) == 0;
  const int guard = GuardOk(cur, out_bytes) && GuardOk(ref, out_bytes);
  const int live =
      RowsLive(reinterpret_cast<const float*>(cur.data()), batch, m);
  std::printf(
      "SHORTROWS rule=%zu m=%u k=%u fast=%d batch=%zu memcmp=%s "
      "guard=%s rows=%s\n",
      rule, r.m, r.k, int(fast), batch, same ? "same" : "DIFF",
      guard ? "ok" : "HIT", live ? "live" : "DEAD");
  return (same && guard && live) ? 0 : 1;
}

static int CheckSwiGLU(std::size_t rule, const f16::ShortRowsRule& r,
                       std::size_t batch, hipStream_t st) {
  const std::size_t m = r.m, k = r.k;
  const bool fast = r.fast;
  const auto wg = FillFP4(m, k, fast);
  const auto wu = FillFP4(m, k, fast);
  std::vector<__half> xh(batch * k);
  for (__half& v : xh)
    v = __float2half((static_cast<float>(Next() & 0xFFFF) / 65535.f - 0.5f) *
                     0.02f);
  Dev dg(wg.size()), du(wu.size()), dx(xh.size() * 2), dgf(batch * m * 4),
      duf(batch * m * 4), dact(batch * m * 2 + 64);
  HIP_OK(hipMemcpy(dg.p, wg.data(), wg.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(du.p, wu.data(), wu.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dx.p, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
  HIP_OK(hipMemset(dact.p, 0xA5, batch * m * 2 + 64));
  const auto* xp = static_cast<const __half*>(dx.p);
  auto* gf = static_cast<float*>(dgf.p);
  auto* uf = static_cast<float*>(duf.p);
  if (!f16::Fp4DenseF16GemmTile(2, dg.p, xp, gf, batch, m, k, fast, st) ||
      !f16::Fp4DenseF16GemmTile(2, du.p, xp, uf, batch, m, k, fast, st) ||
      !f16::Fp4RegWUpSwiGLUGemm(du.p, xp, gf, static_cast<__half*>(dact.p),
                                batch, m, k, fast, st)) {
    std::printf("SHORTROWS rule=%zu batch=%zu DECLINED\n", rule, batch);
    return 1;
  }
  HIP_OK(hipStreamSynchronize(st));
  std::vector<float> g(batch * m), u(batch * m);
  std::vector<std::uint8_t> act(batch * m * 2 + 64);
  HIP_OK(hipMemcpy(g.data(), dgf.p, g.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(u.data(), duf.p, u.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(act.data(), dact.p, act.size(), hipMemcpyDeviceToHost));
  const auto* ah = reinterpret_cast<const __half*>(act.data());
  const int guard = GuardOk(act, batch * m * 2);
  std::size_t exact = 0;
  double mx = 0;
  int live = 1;
  for (std::size_t r = 0; r < batch; ++r) {
    int row_live = 0;
    for (std::size_t i = 0; i < m; ++i) {
      const std::size_t at = r * m + i;
      const float ref = (g[at] / (1.0f + std::exp(-g[at]))) * u[at];
      const __half got = ah[at];
      if (__float2half_rn(ref) == got)
        ++exact;
      mx = std::max(
          mx, OrInf(std::abs(static_cast<double>(ref - __half2float(got)))));
      const float f = __half2float(got);
      if (std::isfinite(f) && f != 0.0F)
        row_live = 1;
    }
    live = live && row_live;
  }
  const int ok = exact * 1000 >= g.size() * 999 && mx <= 0.5;
  std::printf(
      "SHORTROWS rule=%zu m=%u k=%u fast=%d batch=%zu f16-exact "
      "%zu/%zu maxabs %.6g %s guard=%s rows=%s\n",
      rule, r.m, r.k, int(fast), batch, exact, g.size(), mx, ok ? "ok" : "DIFF",
      guard ? "ok" : "HIT", live ? "live" : "DEAD");
  return (ok && guard && live) ? 0 : 1;
}

static std::vector<std::uint8_t> FillQ8(unsigned m, unsigned k) {
  std::vector<std::uint8_t> w(std::size_t(m) * (k / 32) * 34);
  for (std::size_t i = 0; i < w.size(); i += 34) {
    const __half d = __float2half((1 + Next() % 64) / 8192.f);
    std::memcpy(&w[i], &d, 2);
    for (int j = 2; j < 34; ++j)
      w[i + j] = Next();
  }
  return w;
}

static int CheckProduct(unsigned m, unsigned k, unsigned n, bool q8, bool fast,
                        const superroc::hip::ShortRowsEntry* rule,
                        hipStream_t st) {
  namespace q = superroc::hip;
  using E = q::ShortRowsEpilogue;
  const bool packed = !rule;
  const bool pair = rule && rule->epi == E::Pair;
  const bool half = pair || (rule && rule->epi == E::SwiGLU);
  const bool residual = rule && rule->epi == E::Residual;
  const auto w = q8 ? FillQ8(m, k) : FillFP4(m, k, fast);
  const auto up = pair ? FillFP4(m, k, fast) : std::vector<std::uint8_t>{};
  const std::size_t count = n * m, bytes = count * (half ? 2 : 4);
  // The reference fetches whole 64-token tiles even for the final partial tile.
  const auto padded = ((n + 127) / 128) * 128;
  std::vector<std::uint8_t> x(packed ? (padded / 16) * (k / 32) * 576
                                     : n * k * 2);
  if (packed) {
    for (std::size_t i = 0; i < x.size(); i += 576) {
      for (int j = 0; j < 512; ++j)
        x[i + j] = Next();
      for (int j = 0; j < 16; ++j) {
        const float scale = (1 + Next() % 79) * 0.000013f;
        std::memcpy(&x[i + 512 + 4 * j], &scale, 4);
      }
    }
  } else {
    for (std::size_t i = 0; i < x.size(); i += 2) {
      const auto v = __float2half((int(Next() % 1024) - 512) / 16384.f);
      std::memcpy(&x[i], &v, 2);
    }
  }
  Dev dw(w.size()), du(up.size()), dx(x.size()), aux(count * 4 + 64),
      dy(bytes + 64);
  HIP_OK(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dx.p, x.data(), x.size(), hipMemcpyHostToDevice));
  if (pair)
    HIP_OK(hipMemcpy(du.p, up.data(), up.size(), hipMemcpyHostToDevice));
  std::vector<float> initial(count);
  for (float& v : initial)
    v = (int(Next() % 1000) - 500) / 1024.f;
  std::vector<std::uint8_t> a(bytes + 64), b(bytes + 64);
  for (bool ref : {false, true}) {
    HIP_OK(hipMemsetAsync(dy.p, 0xa5, bytes + 64, st));
    HIP_OK(hipMemsetAsync(aux.p, 0xa5, count * 4 + 64, st));
    HIP_OK(hipMemcpyAsync(aux.p, initial.data(), count * 4,
                          hipMemcpyHostToDevice, st));
    if (residual)
      HIP_OK(hipMemcpyAsync(dy.p, initial.data(), bytes, hipMemcpyHostToDevice,
                            st));
    else
      HIP_OK(hipMemsetAsync(dy.p, ref ? 0x40 : 0x3f, bytes, st));
    auto* y = static_cast<float*>(dy.p);
    bool ok = true;
    if (rule)
      ok = q::RunShortRowsCheck(*rule, dw.p, du.p, dx.p, y,
                                static_cast<float*>(aux.p), n, ref, st);
    else if (ref)
      f16::PackedShortReference(dw.p, dx.p, y, n, m, k, fast, st);
    else
      ok = f16::TryPackedShortRows(dw.p, dx.p, y, n, m, k, fast, st);
    HIP_OK(hipStreamSynchronize(st));
    auto& dest = ref ? b : a;
    HIP_OK(hipMemcpy(dest.data(), dy.p, bytes + 64, hipMemcpyDeviceToHost));
    std::vector<std::uint8_t> guard(64);
    HIP_OK(hipMemcpy(guard.data(),
                     static_cast<std::uint8_t*>(aux.p) + count * 4, 64,
                     hipMemcpyDeviceToHost));
    if (!ok || !GuardOk(dest, bytes) || !GuardOk(guard, 0)) {
      std::printf("DECLINED/GUARD %u x %u n=%u ref=%d\n", m, k, n, ref);
      return 1;
    }
  }
  bool ok = a == b;
  for (unsigned r = 0; r < n; ++r) {
    bool live = false;
    for (unsigned j = 0; j < m; ++j) {
      const auto i = r * m + j;
      const float v =
          half ? __half2float(reinterpret_cast<const __half*>(a.data())[i])
               : reinterpret_cast<const float*>(a.data())[i];
      if (!std::isfinite(v))
        ok = false;
      live |= v != 0 && (!residual || v != initial[i]);
    }
    ok &= live;
  }
  std::printf("PRODUCT %u x %u n=%u epi=%d type=%d %s\n", m, k, n,
              rule ? int(rule->epi) : -1,
              q8     ? 8
              : fast ? 101
                     : 100,
              ok ? "exact" : "DIFF");
  return !ok;
}

int main() {
  const std::vector<f16::ShortRowsRule> rules = f16::Fp4ShortRowsRules();
  if (rules.empty()) {
    std::printf("SHORTROWS no rules\n");
    return 1;
  }
  hipStream_t st = nullptr;
  HIP_OK(hipStreamCreate(&st));
  int fail = 0;
  const auto direct = superroc::hip::QwenShortRowsRules();
  if (direct.empty() || !f16::Fp4ShortRowsOn())
    return 1;
  std::printf("RULES core=%zu direct=%zu\n", rules.size(), direct.size());
  for (const auto& r : direct) {
    using T = superroc::core::GgmlType;
    for (auto n : Batches(r.from, r.to))
      fail |= CheckProduct(r.m, r.k, n, r.type == T::kQ8_0,
                           r.type == T::kQ4_0_ROCMFP4_FAST, &r, st);
  }
  for (std::size_t i = 0; i < rules.size(); ++i) {
    const f16::ShortRowsRule& r = rules[i];
    using Entry = f16::ShortRowsRule::Entry;
    const int path = r.entry == Entry::kRegister ? 0 : 1;
    for (const std::size_t batch : Batches(r.from, r.to))
      fail |= r.entry == Entry::kPacked
                  ? CheckProduct(r.m, r.k, batch, !r.fast, r.fast, nullptr, st)
              : r.entry == Entry::kSwiGlu ? CheckSwiGLU(i, r, batch, st)
                                          : CheckPlain(i, r, batch, path, st);
  }
  HIP_OK(hipStreamDestroy(st));
  std::printf(fail ? "SHORTROWS-FAIL\n" : "SHORTROWS-OK\n");
  return fail;
}
