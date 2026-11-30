// R-row (1..8) remaining small decode kernels vs one
// single-row call per row, on synthetic data at the real shapes. No model
// file.
//
// Kernels: RMSNormQ8 (decode attn-norm width, F32 + Q8), InkRmsRows strided
// (the fused 3-input norm, F32-only and F32 + Q8), Inkling2AttnPrologue
// (clips + per-row tau, tau on and off), Inkling2Softcap (logits, plus the
// cap == 0 no-op), Inkling2KvWriteF16 (full 4096-cell planes and the local
// 3072 ring, pos0 in {0, 1023, 1024, 3000}). Per case: one rows call vs one
// single-row call per row; memcmp of every output row (F32 and Q8 where the
// kernel writes Q8) — 0 differing bytes, else the first difference and exit
// 1. Timing (prologue, rows 8): 2 warm-up + 20 samples, median ms per call
// for single-row x 8 vs rows.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/inkling2_ctrl_fused.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_small_rows_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;
int g_cases = 0;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << " ("
            << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

struct DevMem {
  void* p = nullptr;
  explicit DevMem(std::size_t bytes = 16) { HIP_CHECK(hipMalloc(&p, bytes)); }
  ~DevMem() {
    if (p != nullptr) {
      (void)hipFree(p);
    }
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  DevMem(DevMem&& other) noexcept : p(other.p) { other.p = nullptr; }
  DevMem& operator=(DevMem&&) = delete;
};

void Fill(std::mt19937& rng, std::vector<float>* v, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& x : *v) {
    x = dist(rng);
  }
}

std::vector<float> CopyDtoH(const float* src, std::size_t n) {
  std::vector<float> out(n);
  HIP_CHECK(
      hipMemcpy(out.data(), src, n * sizeof(float), hipMemcpyDeviceToHost));
  return out;
}

void CopyHtoD(void* dst, const std::vector<float>& src) {
  HIP_CHECK(hipMemcpy(dst, src.data(), src.size() * sizeof(float),
                      hipMemcpyHostToDevice));
}

void CopyHtoD16(void* dst, const std::vector<__half>& src) {
  HIP_CHECK(hipMemcpy(dst, src.data(), src.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
}

// Byte memcmp of got slice [off, off + n) vs ref[0, n); floats shown on diff.
bool CompareBytes(const char* cas, const void* got, std::size_t got_off,
                  const void* ref, std::size_t n, bool as_float) {
  const auto* g = static_cast<const unsigned char*>(got) + got_off;
  const auto* r = static_cast<const unsigned char*>(ref);
  bool pass = true;
  std::size_t diff = 0;
  std::size_t first = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (g[i] != r[i]) {
      if (diff == 0) {
        first = i;
        pass = false;
      }
      ++diff;
    }
  }
  char nums[256];
  if (pass) {
    std::snprintf(nums, sizeof(nums), "diffbytes=0/%zu", n);
  } else {
    std::snprintf(nums, sizeof(nums), "diffbytes=%zu/%zu firstbyte=%zu", diff,
                  n, first);
    if (as_float) {
      const std::size_t f = first / 4 * 4;
      float a = 0.0F, b = 0.0F;
      std::memcpy(&a, g + f, 4);
      std::memcpy(&b, r + f, 4);
      char extra[128];
      std::snprintf(extra, sizeof(extra), " got=%a ref=%a", (double)a,
                    (double)b);
      std::strncat(nums, extra, sizeof(nums) - std::strlen(nums) - 1);
    }
  }
  Report(cas, pass, nums);
  return pass;
}

// Real Inkling 2 Mini shapes.
constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kRelDims = 16;
constexpr std::uint32_t kHidden = 2304;
constexpr float kEps = 1e-6F;

// One RMSNormQ8 case (decode attn-norm width 2304, in place like the decode
// step): rows sequential single-row calls vs one rows call. `gamma` selects
// a shared weight vs null; `padded` selects padded vs contiguous strides.
bool RunNormQ8(std::mt19937& rng, std::uint32_t rows, bool gamma, bool padded) {
  const std::uint32_t dim = kHidden;
  const std::size_t xs = padded ? dim + 64 : dim;
  const std::size_t qss = padded ? dim + 64 : dim;
  const std::size_t dss = padded ? dim / 32 + 8 : dim / 32;
  std::vector<float> h_x(rows * xs);
  std::vector<float> h_w(gamma ? dim : 0);
  Fill(rng, &h_x, -2.0F, 2.0F);
  if (gamma) {
    Fill(rng, &h_w, -1.0F, 1.0F);
  }
  DevMem d_x(h_x.size() * sizeof(float));
  DevMem d_w(gamma ? h_w.size() * sizeof(float) : 16);
  DevMem d_qs(rows * qss * sizeof(std::int8_t));
  DevMem d_ds(rows * dss * sizeof(float));
  CopyHtoD(d_x.p, h_x);
  if (gamma) {
    CopyHtoD(d_w.p, h_w);
  }
  const float* w = gamma ? static_cast<const float*>(d_w.p) : nullptr;
  bool ok = true;
  try {
    std::vector<float> ref_out(rows * dim);
    std::vector<std::int8_t> ref_qs(rows * dim);
    std::vector<float> ref_ds(rows * (dim / 32));
    for (std::uint32_t r = 0; r < rows; ++r) {
      float* xr = static_cast<float*>(d_x.p) + r * xs;
      superroc::hip::LaunchRMSNormQ8(
          xr, w, xr, static_cast<std::int8_t*>(d_qs.p) + r * qss,
          static_cast<float*>(d_ds.p) + r * dss, dim, kEps, nullptr);
      std::vector<float> go = CopyDtoH(xr, dim);
      std::memcpy(ref_out.data() + r * dim, go.data(), dim * sizeof(float));
      std::vector<std::int8_t> gq(dim);
      HIP_CHECK(hipMemcpy(gq.data(),
                          static_cast<std::int8_t*>(d_qs.p) + r * qss,
                          dim * sizeof(std::int8_t), hipMemcpyDeviceToHost));
      std::memcpy(ref_qs.data() + r * dim, gq.data(), dim);
      std::vector<float> gd =
          CopyDtoH(static_cast<float*>(d_ds.p) + r * dss, dim / 32);
      std::memcpy(ref_ds.data() + r * (dim / 32), gd.data(),
                  (dim / 32) * sizeof(float));
    }
    CopyHtoD(d_x.p, h_x);
    superroc::hip::LaunchRMSNormQ8Rows(
        static_cast<const float*>(d_x.p), xs, w, static_cast<float*>(d_x.p), xs,
        static_cast<std::int8_t*>(d_qs.p), qss, static_cast<float*>(d_ds.p),
        dss, dim, rows, kEps, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync normq8 rows")) {
      return false;
    }
    std::vector<float> got_x = CopyDtoH(static_cast<float*>(d_x.p), h_x.size());
    std::vector<std::int8_t> got_qs(rows * qss);
    HIP_CHECK(hipMemcpy(got_qs.data(), d_qs.p, rows * qss * sizeof(std::int8_t),
                        hipMemcpyDeviceToHost));
    std::vector<float> got_ds =
        CopyDtoH(static_cast<float*>(d_ds.p), rows * dss);
    char cas[128];
    for (std::uint32_t r = 0; r < rows; ++r) {
      std::snprintf(cas, sizeof(cas), "normq8-rows %s %s rows=%u r=%u out",
                    gamma ? "gamma" : "nogamma", padded ? "pad" : "cont", rows,
                    r);
      ok &= CompareBytes(cas, got_x.data(), r * xs * sizeof(float),
                         ref_out.data() + r * dim, dim * sizeof(float), true);
      std::snprintf(cas, sizeof(cas), "normq8-rows %s %s rows=%u r=%u qs",
                    gamma ? "gamma" : "nogamma", padded ? "pad" : "cont", rows,
                    r);
      ok &= CompareBytes(cas, got_qs.data(), r * qss, ref_qs.data() + r * dim,
                         dim, false);
      std::snprintf(cas, sizeof(cas), "normq8-rows %s %s rows=%u r=%u ds",
                    gamma ? "gamma" : "nogamma", padded ? "pad" : "cont", rows,
                    r);
      ok &= CompareBytes(cas, got_ds.data(), r * dss * sizeof(float),
                         ref_ds.data() + r * (dim / 32),
                         (dim / 32) * sizeof(float), true);
    }
  } catch (const std::exception& e) {
    Report("normq8-rows throw", false, e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

// One strided fused-norm case: rows sequential LaunchInkling2RmsNormRows
// calls vs one LaunchInkling2RmsRows call. n_rows = 3 carries Q8 on all
// three inputs (the decode fold path); n_rows = 1 is F32-only. Every
// per-token pointer has its own padded stride.
bool RunRmsRows(std::mt19937& rng, std::uint32_t rows, std::uint32_t n_rows,
                bool q8) {
  const std::uint32_t n = kHidden;
  const std::uint32_t xstr[3] = {n + 16, n + 32, n + 64};
  const std::uint32_t qsstr[3] = {n + 16, n + 32, n + 64};
  const std::uint32_t dsstr[3] = {n / 32 + 4, n / 32 + 8, n / 32 + 12};
  std::vector<float> h_x[3] = {std::vector<float>(rows * xstr[0]),
                               std::vector<float>(rows * xstr[1]),
                               std::vector<float>(rows * xstr[2])};
  std::vector<float> h_w[3] = {std::vector<float>(n), std::vector<float>(n),
                               std::vector<float>(n)};
  for (int i = 0; i < 3; ++i) {
    Fill(rng, &h_x[i], -2.0F, 2.0F);
    Fill(rng, &h_w[i], -1.0F, 1.0F);
  }
  DevMem d_x[3] = {DevMem(h_x[0].size() * sizeof(float)),
                   DevMem(h_x[1].size() * sizeof(float)),
                   DevMem(h_x[2].size() * sizeof(float))};
  DevMem d_w[3] = {DevMem(n * sizeof(float)), DevMem(n * sizeof(float)),
                   DevMem(n * sizeof(float))};
  DevMem d_qs[3] = {DevMem(q8 ? rows * qsstr[0] : 16),
                    DevMem(q8 ? rows * qsstr[1] : 16),
                    DevMem(q8 ? rows * qsstr[2] : 16)};
  DevMem d_ds[3] = {DevMem(q8 ? rows * dsstr[0] * sizeof(float) : 16),
                    DevMem(q8 ? rows * dsstr[1] * sizeof(float) : 16),
                    DevMem(q8 ? rows * dsstr[2] * sizeof(float) : 16)};
  for (int i = 0; i < 3; ++i) {
    CopyHtoD(d_x[i].p, h_x[i]);
    CopyHtoD(d_w[i].p, h_w[i]);
  }
  bool ok = true;
  try {
    std::vector<float> ref_x[3] = {std::vector<float>(rows * n),
                                   std::vector<float>(rows * n),
                                   std::vector<float>(rows * n)};
    std::vector<std::int8_t> ref_qs[3];
    std::vector<float> ref_ds[3];
    for (int i = 0; i < 3; ++i) {
      if (q8) {
        ref_qs[i].assign(rows * n, 0);
        ref_ds[i].assign(rows * (n / 32), 0.0F);
      }
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
      float* xr[3] = {
          static_cast<float*>(d_x[0].p) + r * xstr[0],
          n_rows > 1 ? static_cast<float*>(d_x[1].p) + r * xstr[1] : nullptr,
          n_rows > 2 ? static_cast<float*>(d_x[2].p) + r * xstr[2] : nullptr};
      superroc::hip::LaunchInkling2RmsNormRows(
          xr[0], static_cast<const float*>(d_w[0].p), xr[1],
          n_rows > 1 ? static_cast<const float*>(d_w[1].p) : nullptr, xr[2],
          n_rows > 2 ? static_cast<const float*>(d_w[2].p) : nullptr, n_rows, n,
          kEps, nullptr,
          q8 ? static_cast<std::int8_t*>(d_qs[0].p) + r * qsstr[0] : nullptr,
          q8 ? static_cast<float*>(d_ds[0].p) + r * dsstr[0] : nullptr,
          q8 && n_rows > 1 ? static_cast<std::int8_t*>(d_qs[1].p) + r * qsstr[1]
                           : nullptr,
          q8 && n_rows > 1 ? static_cast<float*>(d_ds[1].p) + r * dsstr[1]
                           : nullptr,
          q8 && n_rows > 2 ? static_cast<std::int8_t*>(d_qs[2].p) + r * qsstr[2]
                           : nullptr,
          q8 && n_rows > 2 ? static_cast<float*>(d_ds[2].p) + r * dsstr[2]
                           : nullptr);
      for (std::uint32_t s = 0; s < n_rows; ++s) {
        std::vector<float> gx = CopyDtoH(xr[s], n);
        std::memcpy(ref_x[s].data() + r * n, gx.data(), n * sizeof(float));
        if (q8) {
          std::vector<std::int8_t> gq(n);
          HIP_CHECK(hipMemcpy(
              gq.data(), static_cast<std::int8_t*>(d_qs[s].p) + r * qsstr[s], n,
              hipMemcpyDeviceToHost));
          std::memcpy(ref_qs[s].data() + r * n, gq.data(), n);
          std::vector<float> gd =
              CopyDtoH(static_cast<float*>(d_ds[s].p) + r * dsstr[s], n / 32);
          std::memcpy(ref_ds[s].data() + r * (n / 32), gd.data(),
                      (n / 32) * sizeof(float));
        }
      }
    }
    for (int i = 0; i < 3; ++i) {
      CopyHtoD(d_x[i].p, h_x[i]);
    }
    superroc::hip::LaunchInkling2RmsRows(
        static_cast<float*>(d_x[0].p), xstr[0],
        static_cast<const float*>(d_w[0].p),
        n_rows > 1 ? static_cast<float*>(d_x[1].p) : nullptr, xstr[1],
        n_rows > 1 ? static_cast<const float*>(d_w[1].p) : nullptr,
        n_rows > 2 ? static_cast<float*>(d_x[2].p) : nullptr, xstr[2],
        n_rows > 2 ? static_cast<const float*>(d_w[2].p) : nullptr, n_rows, n,
        rows, kEps, nullptr,
        q8 ? static_cast<std::int8_t*>(d_qs[0].p) : nullptr, qsstr[0],
        q8 ? static_cast<float*>(d_ds[0].p) : nullptr, dsstr[0],
        q8 && n_rows > 1 ? static_cast<std::int8_t*>(d_qs[1].p) : nullptr,
        qsstr[1], q8 && n_rows > 1 ? static_cast<float*>(d_ds[1].p) : nullptr,
        dsstr[1],
        q8 && n_rows > 2 ? static_cast<std::int8_t*>(d_qs[2].p) : nullptr,
        qsstr[2], q8 && n_rows > 2 ? static_cast<float*>(d_ds[2].p) : nullptr,
        dsstr[2]);
    if (!HipOk(hipDeviceSynchronize(), "sync rms rows")) {
      return false;
    }
    char cas[128];
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t s = 0; s < n_rows; ++s) {
        std::vector<float> gx =
            CopyDtoH(static_cast<float*>(d_x[s].p) + r * xstr[s], n);
        std::snprintf(cas, sizeof(cas), "rms-rows n=%u %s rows=%u r=%u s=%u",
                      n_rows, q8 ? "q8" : "f32", rows, r, s);
        ok &= CompareBytes(cas, gx.data(), 0, ref_x[s].data() + r * n,
                           n * sizeof(float), true);
        if (q8) {
          std::vector<std::int8_t> gq(qsstr[s]);
          HIP_CHECK(hipMemcpy(
              gq.data(), static_cast<std::int8_t*>(d_qs[s].p) + r * qsstr[s],
              qsstr[s], hipMemcpyDeviceToHost));
          std::snprintf(cas, sizeof(cas),
                        "rms-rows n=%u q8 rows=%u r=%u s=%u qs", n_rows, rows,
                        r, s);
          ok &= CompareBytes(cas, gq.data(), 0, ref_qs[s].data() + r * n, n,
                             false);
          std::vector<float> gd =
              CopyDtoH(static_cast<float*>(d_ds[s].p) + r * dsstr[s], dsstr[s]);
          std::snprintf(cas, sizeof(cas),
                        "rms-rows n=%u q8 rows=%u r=%u s=%u ds", n_rows, rows,
                        r, s);
          ok &= CompareBytes(cas, gd.data(), 0, ref_ds[s].data() + r * (n / 32),
                             (n / 32) * sizeof(float), true);
        }
      }
    }
  } catch (const std::exception& e) {
    Report("rms-rows throw", false, e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

// One attention-prologue case: rows sequential single-row calls (per-row
// scalar tau) vs one rows call with per-row taus. Padded strides.
bool RunPrologue(std::mt19937& rng, std::uint32_t rows, bool apply_tau) {
  const std::uint32_t q_elems = kHeads * kHeadDim;
  const std::uint32_t k_elems = kKvHeads * kHeadDim;
  const std::uint32_t r_elems = kHeads * kRelDims;
  const std::uint32_t qs = q_elems + 64;
  const std::uint32_t ks = k_elems + 32;
  const std::uint32_t rs = r_elems + 16;
  const float qk_clip = 10.0F;
  const float rel_clip = 10.0F;
  std::vector<float> h_q(rows * qs);
  std::vector<float> h_k(rows * ks);
  std::vector<float> h_rel(rows * rs);
  std::vector<float> h_qscale(q_elems);
  std::vector<float> h_relscale(r_elems);
  std::vector<float> h_tau(rows);
  Fill(rng, &h_q, -20.0F, 20.0F);
  Fill(rng, &h_k, -20.0F, 20.0F);
  Fill(rng, &h_rel, -20.0F, 20.0F);
  Fill(rng, &h_qscale, 0.5F, 1.5F);
  Fill(rng, &h_relscale, 0.5F, 1.5F);
  Fill(rng, &h_tau, 0.5F, 2.0F);
  DevMem d_q(h_q.size() * sizeof(float));
  DevMem d_k(h_k.size() * sizeof(float));
  DevMem d_rel(h_rel.size() * sizeof(float));
  DevMem d_qscale(h_qscale.size() * sizeof(float));
  DevMem d_relscale(h_relscale.size() * sizeof(float));
  DevMem d_tau(h_tau.size() * sizeof(float));
  CopyHtoD(d_q.p, h_q);
  CopyHtoD(d_k.p, h_k);
  CopyHtoD(d_rel.p, h_rel);
  CopyHtoD(d_qscale.p, h_qscale);
  CopyHtoD(d_relscale.p, h_relscale);
  CopyHtoD(d_tau.p, h_tau);
  bool ok = true;
  try {
    std::vector<float> ref_q(rows * q_elems);
    std::vector<float> ref_k(rows * k_elems);
    std::vector<float> ref_rel(rows * r_elems);
    for (std::uint32_t r = 0; r < rows; ++r) {
      superroc::hip::LaunchInkling2AttnPrologue(
          static_cast<float*>(d_q.p) + r * qs,
          static_cast<const float*>(d_qscale.p),
          static_cast<float*>(d_k.p) + r * ks,
          static_cast<float*>(d_rel.p) + r * rs,
          static_cast<const float*>(d_relscale.p), kHeads, kKvHeads, kHeadDim,
          kRelDims, qk_clip, rel_clip, h_tau[r], apply_tau, nullptr);
      std::vector<float> gq =
          CopyDtoH(static_cast<float*>(d_q.p) + r * qs, q_elems);
      std::vector<float> gk =
          CopyDtoH(static_cast<float*>(d_k.p) + r * ks, k_elems);
      std::vector<float> gr =
          CopyDtoH(static_cast<float*>(d_rel.p) + r * rs, r_elems);
      std::memcpy(ref_q.data() + r * q_elems, gq.data(),
                  q_elems * sizeof(float));
      std::memcpy(ref_k.data() + r * k_elems, gk.data(),
                  k_elems * sizeof(float));
      std::memcpy(ref_rel.data() + r * r_elems, gr.data(),
                  r_elems * sizeof(float));
    }
    CopyHtoD(d_q.p, h_q);
    CopyHtoD(d_k.p, h_k);
    CopyHtoD(d_rel.p, h_rel);
    superroc::hip::LaunchInkling2AttnPrologueRows(
        static_cast<float*>(d_q.p), qs, static_cast<const float*>(d_qscale.p),
        static_cast<float*>(d_k.p), ks, static_cast<float*>(d_rel.p), rs,
        static_cast<const float*>(d_relscale.p), kHeads, kKvHeads, kHeadDim,
        kRelDims, qk_clip, rel_clip, static_cast<const float*>(d_tau.p),
        apply_tau, rows, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync prologue rows")) {
      return false;
    }
    char cas[128];
    for (std::uint32_t r = 0; r < rows; ++r) {
      std::vector<float> gq =
          CopyDtoH(static_cast<float*>(d_q.p) + r * qs, q_elems);
      std::vector<float> gk =
          CopyDtoH(static_cast<float*>(d_k.p) + r * ks, k_elems);
      std::vector<float> gr =
          CopyDtoH(static_cast<float*>(d_rel.p) + r * rs, r_elems);
      std::snprintf(cas, sizeof(cas), "prologue-rows tau=%d rows=%u r=%u q",
                    apply_tau ? 1 : 0, rows, r);
      ok &= CompareBytes(cas, gq.data(), 0, ref_q.data() + r * q_elems,
                         q_elems * sizeof(float), true);
      std::snprintf(cas, sizeof(cas), "prologue-rows tau=%d rows=%u r=%u k",
                    apply_tau ? 1 : 0, rows, r);
      ok &= CompareBytes(cas, gk.data(), 0, ref_k.data() + r * k_elems,
                         k_elems * sizeof(float), true);
      std::snprintf(cas, sizeof(cas), "prologue-rows tau=%d rows=%u r=%u rel",
                    apply_tau ? 1 : 0, rows, r);
      ok &= CompareBytes(cas, gr.data(), 0, ref_rel.data() + r * r_elems,
                         r_elems * sizeof(float), true);
    }
  } catch (const std::exception& e) {
    Report("prologue-rows throw", false, e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

// One softcap case: rows sequential single-row calls vs one rows call.
// cap == 0 is the complete no-op (buffers must stay identical).
bool RunSoftcap(std::mt19937& rng, std::uint32_t rows, float cap) {
  const std::uint32_t n = 32768;
  const std::uint32_t stride = n + 256;
  std::vector<float> h_x(rows * stride);
  Fill(rng, &h_x, -50.0F, 50.0F);
  DevMem d_x(h_x.size() * sizeof(float));
  CopyHtoD(d_x.p, h_x);
  bool ok = true;
  try {
    std::vector<float> ref(rows * n);
    for (std::uint32_t r = 0; r < rows; ++r) {
      float* xr = static_cast<float*>(d_x.p) + r * stride;
      superroc::hip::LaunchInkling2Softcap(xr, n, cap, nullptr);
      std::vector<float> gx = CopyDtoH(xr, n);
      std::memcpy(ref.data() + r * n, gx.data(), n * sizeof(float));
    }
    CopyHtoD(d_x.p, h_x);
    superroc::hip::LaunchInkling2SoftcapRows(static_cast<float*>(d_x.p), stride,
                                             n, cap, rows, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync softcap rows")) {
      return false;
    }
    char cas[128];
    for (std::uint32_t r = 0; r < rows; ++r) {
      std::vector<float> gx =
          CopyDtoH(static_cast<float*>(d_x.p) + r * stride, n);
      std::snprintf(cas, sizeof(cas), "softcap-rows cap=%g rows=%u r=%u",
                    (double)cap, rows, r);
      const float* expect =
          cap == 0.0F ? h_x.data() + r * stride : ref.data() + r * n;
      ok &= CompareBytes(cas, gx.data(), 0, expect, n * sizeof(float), true);
    }
  } catch (const std::exception& e) {
    Report("softcap-rows throw", false, e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

// One F16 KV-write case: rows sequential single-row calls at plane rows
// pos0 + r (ring: modulo) vs one rows call. The whole K and V planes are
// compared, so stray writes fail too.
bool RunKvWrite(std::mt19937& rng, const char* plane_name,
                std::uint32_t plane_rows, std::uint32_t ring,
                std::uint32_t pos0, std::uint32_t rows) {
  const std::uint32_t kv_elems = kKvHeads * kHeadDim;
  const std::uint32_t ks = kv_elems + 32;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
  std::vector<float> h_k(rows * ks);
  std::vector<float> h_v(rows * ks);
  for (float& x : h_k) {
    x = dist(rng);
  }
  for (float& x : h_v) {
    x = dist(rng);
  }
  std::vector<__half> h_kplane(plane_elems);
  std::vector<__half> h_vplane(plane_elems);
  for (__half& v : h_kplane) {
    v = __float2half(dist(rng));
  }
  for (__half& v : h_vplane) {
    v = __float2half(dist(rng));
  }
  DevMem d_k(h_k.size() * sizeof(float));
  DevMem d_v(h_v.size() * sizeof(float));
  DevMem d_kplane(plane_elems * sizeof(__half));
  DevMem d_vplane(plane_elems * sizeof(__half));
  CopyHtoD(d_k.p, h_k);
  CopyHtoD(d_v.p, h_v);
  bool ok = true;
  try {
    CopyHtoD16(d_kplane.p, h_kplane);
    CopyHtoD16(d_vplane.p, h_vplane);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const std::uint32_t plane_row =
          ring != 0 ? (pos0 + r) % plane_rows : pos0 + r;
      superroc::hip::LaunchInkling2KvWriteF16(
          static_cast<const float*>(d_k.p) + r * ks,
          static_cast<const float*>(d_v.p) + r * ks,
          static_cast<__half*>(d_kplane.p), static_cast<__half*>(d_vplane.p),
          kKvHeads, kHeadDim, plane_rows, plane_row, nullptr);
    }
    std::vector<__half> ref_kplane(plane_elems);
    std::vector<__half> ref_vplane(plane_elems);
    HIP_CHECK(hipMemcpy(ref_kplane.data(), d_kplane.p,
                        plane_elems * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(ref_vplane.data(), d_vplane.p,
                        plane_elems * sizeof(__half), hipMemcpyDeviceToHost));
    CopyHtoD16(d_kplane.p, h_kplane);
    CopyHtoD16(d_vplane.p, h_vplane);
    superroc::hip::LaunchInkling2KvWriteF16Rows(
        static_cast<const float*>(d_k.p), ks, static_cast<const float*>(d_v.p),
        ks, static_cast<__half*>(d_kplane.p), static_cast<__half*>(d_vplane.p),
        kKvHeads, kHeadDim, plane_rows, ring, pos0, rows, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync kvwrite rows")) {
      return false;
    }
    std::vector<__half> got_kplane(plane_elems);
    std::vector<__half> got_vplane(plane_elems);
    HIP_CHECK(hipMemcpy(got_kplane.data(), d_kplane.p,
                        plane_elems * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(got_vplane.data(), d_vplane.p,
                        plane_elems * sizeof(__half), hipMemcpyDeviceToHost));
    char cas[128];
    std::snprintf(cas, sizeof(cas), "kvwrite-rows %s pos0=%u rows=%u kplane",
                  plane_name, pos0, rows);
    ok &= CompareBytes(cas, got_kplane.data(), 0, ref_kplane.data(),
                       plane_elems * sizeof(__half), false);
    std::snprintf(cas, sizeof(cas), "kvwrite-rows %s pos0=%u rows=%u vplane",
                  plane_name, pos0, rows);
    ok &= CompareBytes(cas, got_vplane.data(), 0, ref_vplane.data(),
                       plane_elems * sizeof(__half), false);
  } catch (const std::exception& e) {
    Report("kvwrite-rows throw", false, e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

double MedianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

// Timing on the prologue (56 blocks, rows 8, tau on): 8 single-row calls
// vs one rows call. 2 warm-up + 20 samples, median ms.
bool RunTime(std::mt19937& rng, double* single_ms, double* rows_ms) {
  constexpr std::uint32_t rows = 8;
  const std::uint32_t q_elems = kHeads * kHeadDim;
  const std::uint32_t k_elems = kKvHeads * kHeadDim;
  const std::uint32_t r_elems = kHeads * kRelDims;
  std::vector<float> h_q(rows * q_elems);
  std::vector<float> h_k(rows * k_elems);
  std::vector<float> h_rel(rows * r_elems);
  std::vector<float> h_qscale(q_elems);
  std::vector<float> h_relscale(r_elems);
  std::vector<float> h_tau(rows);
  Fill(rng, &h_q, -20.0F, 20.0F);
  Fill(rng, &h_k, -20.0F, 20.0F);
  Fill(rng, &h_rel, -20.0F, 20.0F);
  Fill(rng, &h_qscale, 0.5F, 1.5F);
  Fill(rng, &h_relscale, 0.5F, 1.5F);
  Fill(rng, &h_tau, 0.5F, 2.0F);
  DevMem d_q(h_q.size() * sizeof(float));
  DevMem d_k(h_k.size() * sizeof(float));
  DevMem d_rel(h_rel.size() * sizeof(float));
  DevMem d_qscale(h_qscale.size() * sizeof(float));
  DevMem d_relscale(h_relscale.size() * sizeof(float));
  DevMem d_tau(h_tau.size() * sizeof(float));
  CopyHtoD(d_q.p, h_q);
  CopyHtoD(d_k.p, h_k);
  CopyHtoD(d_rel.p, h_rel);
  CopyHtoD(d_qscale.p, h_qscale);
  CopyHtoD(d_relscale.p, h_relscale);
  CopyHtoD(d_tau.p, h_tau);
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  if (!HipOk(hipEventCreate(&start), "create start") ||
      !HipOk(hipEventCreate(&stop), "create stop")) {
    return false;
  }
  try {
    for (int i = 0; i < 2; ++i) {
      superroc::hip::LaunchInkling2AttnPrologueRows(
          static_cast<float*>(d_q.p), q_elems,
          static_cast<const float*>(d_qscale.p), static_cast<float*>(d_k.p),
          k_elems, static_cast<float*>(d_rel.p), r_elems,
          static_cast<const float*>(d_relscale.p), kHeads, kKvHeads, kHeadDim,
          kRelDims, 10.0F, 10.0F, static_cast<const float*>(d_tau.p), true,
          rows, nullptr);
      for (std::uint32_t r = 0; r < rows; ++r) {
        superroc::hip::LaunchInkling2AttnPrologue(
            static_cast<float*>(d_q.p) + r * q_elems,
            static_cast<const float*>(d_qscale.p),
            static_cast<float*>(d_k.p) + r * k_elems,
            static_cast<float*>(d_rel.p) + r * r_elems,
            static_cast<const float*>(d_relscale.p), kHeads, kKvHeads, kHeadDim,
            kRelDims, 10.0F, 10.0F, h_tau[r], true, nullptr);
      }
    }
    if (!HipOk(hipDeviceSynchronize(), "sync warmup")) {
      return false;
    }
    std::vector<double> samples;
    samples.reserve(20);
    for (int i = 0; i < 20; ++i) {
      HipOk(hipEventRecord(start, nullptr), "record start");
      superroc::hip::LaunchInkling2AttnPrologueRows(
          static_cast<float*>(d_q.p), q_elems,
          static_cast<const float*>(d_qscale.p), static_cast<float*>(d_k.p),
          k_elems, static_cast<float*>(d_rel.p), r_elems,
          static_cast<const float*>(d_relscale.p), kHeads, kKvHeads, kHeadDim,
          kRelDims, 10.0F, 10.0F, static_cast<const float*>(d_tau.p), true,
          rows, nullptr);
      HipOk(hipEventRecord(stop, nullptr), "record stop");
      HipOk(hipEventSynchronize(stop), "sync stop");
      float ms = 0.0F;
      HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      samples.push_back(ms);
    }
    *rows_ms = MedianMs(samples);
    samples.clear();
    for (int i = 0; i < 20; ++i) {
      HipOk(hipEventRecord(start, nullptr), "record start");
      for (std::uint32_t r = 0; r < rows; ++r) {
        superroc::hip::LaunchInkling2AttnPrologue(
            static_cast<float*>(d_q.p) + r * q_elems,
            static_cast<const float*>(d_qscale.p),
            static_cast<float*>(d_k.p) + r * k_elems,
            static_cast<float*>(d_rel.p) + r * r_elems,
            static_cast<const float*>(d_relscale.p), kHeads, kKvHeads, kHeadDim,
            kRelDims, 10.0F, 10.0F, h_tau[r], true, nullptr);
      }
      HipOk(hipEventRecord(stop, nullptr), "record stop");
      HipOk(hipEventSynchronize(stop), "sync stop");
      float ms = 0.0F;
      HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      samples.push_back(ms);
    }
    *single_ms = MedianMs(samples);
  } catch (const std::exception& e) {
    Report("small-rows timing", false, e.what());
    return false;
  }
  HipOk(hipEventDestroy(start), "destroy start");
  HipOk(hipEventDestroy(stop), "destroy stop");
  std::cout << "SMALL-ROWS time rows=8 single-x8=" << *single_ms
            << "ms rows=" << *rows_ms << "ms\n";
  return g_fail == 0;
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_small_rows_test: no HIP device; skipping\n";
    return 77;
  }
  // Every rows launcher refuses rows outside 1..8.
  int refused = 0;
  for (std::uint32_t bad : {0u, 9u}) {
    try {
      superroc::hip::LaunchRMSNormQ8Rows(nullptr, 0, nullptr, nullptr, 0,
                                         nullptr, 0, nullptr, 0, kHidden, bad,
                                         kEps, nullptr);
    } catch (const std::runtime_error&) {
      ++refused;
    }
    try {
      superroc::hip::LaunchInkling2RmsRows(
          nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, 3,
          kHidden, bad, kEps, nullptr, nullptr, 0, nullptr, 0, nullptr, 0,
          nullptr, 0, nullptr, 0, nullptr, 0);
    } catch (const std::runtime_error&) {
      ++refused;
    }
    try {
      superroc::hip::LaunchInkling2AttnPrologueRows(
          nullptr, 0, nullptr, nullptr, 0, nullptr, 0, nullptr, kHeads,
          kKvHeads, kHeadDim, kRelDims, 10.0F, 10.0F, nullptr, true, bad,
          nullptr);
    } catch (const std::runtime_error&) {
      ++refused;
    }
    try {
      superroc::hip::LaunchInkling2SoftcapRows(nullptr, 0, 32768, 30.0F, bad,
                                               nullptr);
    } catch (const std::runtime_error&) {
      ++refused;
    }
    try {
      superroc::hip::LaunchInkling2KvWriteF16Rows(
          nullptr, 0, nullptr, 0, nullptr, nullptr, kKvHeads, kHeadDim, 4096, 0,
          0, bad, nullptr);
    } catch (const std::runtime_error&) {
      ++refused;
    }
  }
  Report("small-rows refused", refused == 10,
         refused == 10 ? "all threw" : "missing throw");
  std::mt19937 rng(20261129u);
  for (std::uint32_t r = 1; r <= 8; ++r) {
    RunNormQ8(rng, r, false, false);
    RunNormQ8(rng, r, true, false);
    RunNormQ8(rng, r, false, true);
    RunNormQ8(rng, r, true, true);
    RunRmsRows(rng, r, 3, true);
    RunRmsRows(rng, r, 1, false);
    RunPrologue(rng, r, true);
    RunPrologue(rng, r, false);
    RunSoftcap(rng, r, 30.0F);
  }
  RunSoftcap(rng, 8, 0.0F);
  for (std::uint32_t r = 1; r <= 8; ++r) {
    for (std::uint32_t pos0 : {0u, 1023u, 1024u, 3000u}) {
      RunKvWrite(rng, "full", 4096, 0, pos0, r);
      RunKvWrite(rng, "local", 3072, 1, pos0, r);
    }
  }
  double single_ms = 0.0;
  double rows_ms = 0.0;
  if (g_fail == 0) {
    RunTime(rng, &single_ms, &rows_ms);
  }
  std::cout << "SMALL-ROWS-SUMMARY exact-cases=" << g_cases
            << " rows8 single-x8=" << single_ms << "ms rows=" << rows_ms
            << "ms\n";
  if (g_fail == 0) {
    std::cout << "INKLING2_SMALL_ROWS ALL PASS\n";
  }
  return g_fail;
}
#endif
