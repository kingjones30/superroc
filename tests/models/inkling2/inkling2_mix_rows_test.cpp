// R-row (1..8) depth-mix / norm kernels vs one single-row
// call per row, on synthetic states at the real shape (dim 2304). No model
// file.
//
// Kernels: Inkling2DepthMix (n_cols 3), InkDepthMixCopies (copies 3),
// InkDepthMixRms (gamma + 3 Q8 slots), InkDepthMixRmsRows (n_cols 3, 3
// gammas + 3 Q8 slots), InkRmsRows (n_rows 3, 3 gammas + 3 Q8 slots).
// count 1..6 x rows 1..8 x F32 + Q8 (kernels without Q8 outputs run F32
// only). Per case: one VerifyRows call vs one single-row call per row;
// memcmp of every output (F32 out, and Q8 qs/ds when set) — 0 differing
// bytes, else the first difference and exit 1. Timing (DepthMixRms,
// count 6, rows 8, Q8 on): 2 warm-up + 20 samples, median ms per call for
// single-row x 8 vs rows.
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

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_mix_rows_test built without HIP\n";
  return 1;
}
#else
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

std::vector<std::int8_t> CopyDtoH8(const std::int8_t* src, std::size_t n) {
  std::vector<std::int8_t> out(n);
  HIP_CHECK(hipMemcpy(out.data(), src, n * sizeof(std::int8_t),
                      hipMemcpyDeviceToHost));
  return out;
}

void CopyHtoD(void* dst, const std::vector<float>& src) {
  HIP_CHECK(hipMemcpy(dst, src.data(), src.size() * sizeof(float),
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

constexpr std::uint32_t kDim = 2304;
constexpr float kEps = 1e-6F;

// One case's buffers: `count` states of rows x dim, one query block and one
// out block per row (widths depend on the kernel), gammas, Q8 rows and the
// device args array. Freed at the end of the case (no shadow cache here).
struct CaseBufs {
  std::uint32_t count = 0;
  std::uint32_t rows = 0;
  std::uint32_t q_width = 0;
  std::uint32_t o_width = 0;
  std::vector<DevMem> d_state;
  DevMem d_query;
  DevMem d_out;
  DevMem d_args;
  CaseBufs(std::uint32_t c, std::uint32_t r, std::uint32_t qw, std::uint32_t ow)
      : count(c),
        rows(r),
        q_width(qw),
        o_width(ow),
        d_query(static_cast<std::size_t>(r) * qw * sizeof(float)),
        d_out(static_cast<std::size_t>(r) * ow * sizeof(float)),
        d_args(static_cast<std::size_t>(r) *
               sizeof(superroc::hip::Inkling2MixArgs)) {
    d_state.reserve(c);
    for (std::uint32_t i = 0; i < c; ++i) {
      d_state.emplace_back(static_cast<std::size_t>(r) * kDim * sizeof(float));
    }
  }
};

void FillArgs(std::mt19937& rng, CaseBufs* b, std::vector<float>* h_query) {
  for (std::uint32_t k = 0; k < b->count; ++k) {
    std::vector<float> h(static_cast<std::size_t>(b->rows) * kDim);
    Fill(rng, &h, -2.0F, 2.0F);
    CopyHtoD(b->d_state[k].p, h);
  }
  h_query->assign(static_cast<std::size_t>(b->rows) * b->q_width, 0.0F);
  Fill(rng, h_query, -2.0F, 2.0F);
  CopyHtoD(b->d_query.p, *h_query);
  std::vector<superroc::hip::Inkling2MixArgs> h_args(b->rows);
  for (std::uint32_t r = 0; r < b->rows; ++r) {
    h_args[r].count = b->count;
    for (std::uint32_t k = 0; k < b->count; ++k) {
      h_args[r].state[k] = static_cast<const float*>(b->d_state[k].p) +
                           static_cast<std::size_t>(r) * kDim;
    }
    for (std::uint32_t k = b->count; k < 6; ++k) {
      h_args[r].state[k] = nullptr;
    }
  }
  HIP_CHECK(hipMemcpy(b->d_args.p, h_args.data(),
                      h_args.size() * sizeof(h_args[0]),
                      hipMemcpyHostToDevice));
}

bool RunDepthMix(std::mt19937& rng, std::uint32_t count, std::uint32_t rows) {
  constexpr std::uint32_t n_cols = 3;
  CaseBufs b(count, rows, n_cols * kDim, n_cols * kDim);
  std::vector<float> h_query;
  FillArgs(rng, &b, &h_query);
  const auto* args_rows =
      static_cast<const superroc::hip::Inkling2MixArgs*>(b.d_args.p);
  try {
    superroc::hip::LaunchInkling2DepthMixVerifyRows(
        count, args_rows, static_cast<const float*>(b.d_query.p),
        static_cast<float*>(b.d_out.p), kDim, n_cols, rows, kEps, nullptr);
  } catch (const std::exception& e) {
    Report("mix-rows depthmix-launch", false, e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync depthmix rows")) {
    return false;
  }
  std::vector<float> out_got =
      CopyDtoH(static_cast<const float*>(b.d_out.p),
               static_cast<std::size_t>(rows) * n_cols * kDim);
  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    superroc::hip::Inkling2MixArgs args;
    args.count = count;
    for (std::uint32_t k = 0; k < count; ++k) {
      args.state[k] = static_cast<const float*>(b.d_state[k].p) +
                      static_cast<std::size_t>(r) * kDim;
    }
    std::vector<float> h_out(n_cols * kDim, 0.0F);
    DevMem d_out1(h_out.size() * sizeof(float));
    try {
      superroc::hip::LaunchInkling2DepthMix(
          args,
          static_cast<const float*>(b.d_query.p) +
              static_cast<std::size_t>(r) * n_cols * kDim,
          static_cast<float*>(d_out1.p), kDim, n_cols, kEps, nullptr);
    } catch (const std::exception& e) {
      Report("mix-rows depthmix-single", false, e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync depthmix single")) {
      return false;
    }
    std::vector<float> out_1 =
        CopyDtoH(static_cast<const float*>(d_out1.p), h_out.size());
    char cas[128];
    std::snprintf(cas, sizeof(cas), "mix-rows depthmix count=%u rows=%u r=%u",
                  count, rows, r);
    ok &= CompareBytes(cas, out_got.data(),
                       static_cast<std::size_t>(r) * n_cols * kDim * 4,
                       out_1.data(), out_1.size() * 4, true);
  }
  ++g_cases;
  return ok;
}

bool RunCopies(std::mt19937& rng, std::uint32_t count, std::uint32_t rows) {
  constexpr std::uint32_t copies = 3;
  CaseBufs b(count, rows, kDim, copies * kDim);
  std::vector<float> h_query;
  FillArgs(rng, &b, &h_query);
  const auto* args_rows =
      static_cast<const superroc::hip::Inkling2MixArgs*>(b.d_args.p);
  try {
    superroc::hip::LaunchInkling2DepthMixCopiesVerifyRows(
        count, args_rows, static_cast<const float*>(b.d_query.p),
        static_cast<float*>(b.d_out.p), kDim, copies, rows, kEps, nullptr);
  } catch (const std::exception& e) {
    Report("mix-rows copies-launch", false, e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync copies rows")) {
    return false;
  }
  std::vector<float> out_got =
      CopyDtoH(static_cast<const float*>(b.d_out.p),
               static_cast<std::size_t>(rows) * copies * kDim);
  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    superroc::hip::Inkling2MixArgs args;
    args.count = count;
    for (std::uint32_t k = 0; k < count; ++k) {
      args.state[k] = static_cast<const float*>(b.d_state[k].p) +
                      static_cast<std::size_t>(r) * kDim;
    }
    DevMem d_out1(static_cast<std::size_t>(copies) * kDim * sizeof(float));
    try {
      superroc::hip::LaunchInkling2DepthMixCopies(
          args,
          static_cast<const float*>(b.d_query.p) +
              static_cast<std::size_t>(r) * kDim,
          static_cast<float*>(d_out1.p), kDim, copies, kEps, nullptr);
    } catch (const std::exception& e) {
      Report("mix-rows copies-single", false, e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync copies single")) {
      return false;
    }
    std::vector<float> out_1 =
        CopyDtoH(static_cast<const float*>(d_out1.p),
                 static_cast<std::size_t>(copies) * kDim);
    char cas[128];
    std::snprintf(cas, sizeof(cas), "mix-rows copies count=%u rows=%u r=%u",
                  count, rows, r);
    ok &= CompareBytes(cas, out_got.data(),
                       static_cast<std::size_t>(r) * copies * kDim * 4,
                       out_1.data(), out_1.size() * 4, true);
  }
  ++g_cases;
  return ok;
}

// Q8 row-block: dim int8 codes + dim/32 float scales per row (Q8_1: 32
// codes + 1 scale per 32 values).
struct Q8Rows {
  DevMem qs;
  DevMem ds;
  Q8Rows(std::uint32_t rows)
      : qs(static_cast<std::size_t>(rows) * kDim),
        ds(static_cast<std::size_t>(rows) * kDim / 32 * sizeof(float)) {}
};

bool RunRms(std::mt19937& rng, std::uint32_t count, std::uint32_t rows,
            bool q8) {
  CaseBufs b(count, rows, kDim, kDim);
  std::vector<float> h_query;
  FillArgs(rng, &b, &h_query);
  std::vector<float> h_gamma(kDim);
  Fill(rng, &h_gamma, -1.0F, 1.0F);
  DevMem d_gamma(h_gamma.size() * sizeof(float));
  CopyHtoD(d_gamma.p, h_gamma);
  Q8Rows q0(rows), q1(rows), q2(rows);
  const auto* args_rows =
      static_cast<const superroc::hip::Inkling2MixArgs*>(b.d_args.p);
  try {
    if (q8) {
      superroc::hip::LaunchInkling2DepthMixRmsVerifyRows(
          count, args_rows, static_cast<const float*>(b.d_query.p),
          static_cast<float*>(b.d_out.p), static_cast<const float*>(d_gamma.p),
          kDim, rows, kEps, nullptr, static_cast<std::int8_t*>(q0.qs.p),
          static_cast<float*>(q0.ds.p), static_cast<std::int8_t*>(q1.qs.p),
          static_cast<float*>(q1.ds.p), static_cast<std::int8_t*>(q2.qs.p),
          static_cast<float*>(q2.ds.p));
    } else {
      superroc::hip::LaunchInkling2DepthMixRmsVerifyRows(
          count, args_rows, static_cast<const float*>(b.d_query.p),
          static_cast<float*>(b.d_out.p), static_cast<const float*>(d_gamma.p),
          kDim, rows, kEps, nullptr);
    }
  } catch (const std::exception& e) {
    Report("mix-rows rms-launch", false, e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync rms rows")) {
    return false;
  }
  std::vector<float> out_got = CopyDtoH(static_cast<const float*>(b.d_out.p),
                                        static_cast<std::size_t>(rows) * kDim);
  std::vector<std::int8_t> qs_got[3];
  std::vector<float> ds_got[3];
  if (q8) {
    const Q8Rows* qs[3] = {&q0, &q1, &q2};
    for (int s = 0; s < 3; ++s) {
      qs_got[s] = CopyDtoH8(static_cast<const std::int8_t*>(qs[s]->qs.p),
                            static_cast<std::size_t>(rows) * kDim);
      ds_got[s] = CopyDtoH(static_cast<const float*>(qs[s]->ds.p),
                           static_cast<std::size_t>(rows) * kDim / 32);
    }
  }
  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    superroc::hip::Inkling2MixArgs args;
    args.count = count;
    for (std::uint32_t k = 0; k < count; ++k) {
      args.state[k] = static_cast<const float*>(b.d_state[k].p) +
                      static_cast<std::size_t>(r) * kDim;
    }
    DevMem d_out1(kDim * sizeof(float));
    DevMem d_qs1(kDim), d_ds1(kDim / 32 * sizeof(float));
    DevMem d_qs2(kDim), d_ds2(kDim / 32 * sizeof(float));
    DevMem d_qs3(kDim), d_ds3(kDim / 32 * sizeof(float));
    try {
      if (q8) {
        superroc::hip::LaunchInkling2DepthMixRms(
            args,
            static_cast<const float*>(b.d_query.p) +
                static_cast<std::size_t>(r) * kDim,
            static_cast<float*>(d_out1.p), static_cast<const float*>(d_gamma.p),
            kDim, kEps, nullptr, static_cast<std::int8_t*>(d_qs1.p),
            static_cast<float*>(d_ds1.p), static_cast<std::int8_t*>(d_qs2.p),
            static_cast<float*>(d_ds2.p), static_cast<std::int8_t*>(d_qs3.p),
            static_cast<float*>(d_ds3.p));
      } else {
        superroc::hip::LaunchInkling2DepthMixRms(
            args,
            static_cast<const float*>(b.d_query.p) +
                static_cast<std::size_t>(r) * kDim,
            static_cast<float*>(d_out1.p), static_cast<const float*>(d_gamma.p),
            kDim, kEps, nullptr);
      }
    } catch (const std::exception& e) {
      Report("mix-rows rms-single", false, e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync rms single")) {
      return false;
    }
    std::vector<float> out_1 =
        CopyDtoH(static_cast<const float*>(d_out1.p), kDim);
    char cas[128];
    std::snprintf(cas, sizeof(cas), "mix-rows rms%s count=%u rows=%u r=%u out",
                  q8 ? "-q8" : "", count, rows, r);
    ok &= CompareBytes(cas, out_got.data(),
                       static_cast<std::size_t>(r) * kDim * 4, out_1.data(),
                       out_1.size() * 4, true);
    if (q8) {
      const void* qp[3] = {d_qs1.p, d_qs2.p, d_qs3.p};
      const void* dp[3] = {d_ds1.p, d_ds2.p, d_ds3.p};
      for (int s = 0; s < 3; ++s) {
        std::vector<std::int8_t> qs_1 =
            CopyDtoH8(static_cast<const std::int8_t*>(qp[s]), kDim);
        std::vector<float> ds_1 =
            CopyDtoH(static_cast<const float*>(dp[s]), kDim / 32);
        std::snprintf(cas, sizeof(cas),
                      "mix-rows rms-q8 count=%u rows=%u r=%u qs%d", count, rows,
                      r, s);
        ok &= CompareBytes(cas, qs_got[s].data(),
                           static_cast<std::size_t>(r) * kDim, qs_1.data(),
                           qs_1.size(), false);
        std::snprintf(cas, sizeof(cas),
                      "mix-rows rms-q8 count=%u rows=%u r=%u ds%d", count, rows,
                      r, s);
        ok &= CompareBytes(cas, ds_got[s].data(),
                           static_cast<std::size_t>(r) * kDim / 32 * 4,
                           ds_1.data(), ds_1.size() * 4, true);
      }
    }
  }
  ++g_cases;
  return ok;
}

bool RunRmsRows(std::mt19937& rng, std::uint32_t count, std::uint32_t rows,
                bool q8) {
  constexpr std::uint32_t n_cols = 3;
  CaseBufs b(count, rows, n_cols * kDim, n_cols * kDim);
  std::vector<float> h_query;
  FillArgs(rng, &b, &h_query);
  std::vector<float> h_w[3];
  DevMem d_w[3] = {DevMem(kDim * sizeof(float)), DevMem(kDim * sizeof(float)),
                   DevMem(kDim * sizeof(float))};
  for (int s = 0; s < 3; ++s) {
    h_w[s].resize(kDim);
    Fill(rng, &h_w[s], -1.0F, 1.0F);
    CopyHtoD(d_w[s].p, h_w[s]);
  }
  Q8Rows q0(rows), q1(rows), q2(rows);
  const auto* args_rows =
      static_cast<const superroc::hip::Inkling2MixArgs*>(b.d_args.p);
  const float* ws[3] = {static_cast<const float*>(d_w[0].p),
                        static_cast<const float*>(d_w[1].p),
                        static_cast<const float*>(d_w[2].p)};
  try {
    if (q8) {
      superroc::hip::LaunchInkling2DepthMixRmsRowsVerifyRows(
          count, args_rows, static_cast<const float*>(b.d_query.p),
          static_cast<float*>(b.d_out.p), ws[0], ws[1], ws[2], n_cols, kDim,
          rows, kEps, nullptr, static_cast<std::int8_t*>(q0.qs.p),
          static_cast<float*>(q0.ds.p), static_cast<std::int8_t*>(q1.qs.p),
          static_cast<float*>(q1.ds.p), static_cast<std::int8_t*>(q2.qs.p),
          static_cast<float*>(q2.ds.p));
    } else {
      superroc::hip::LaunchInkling2DepthMixRmsRowsVerifyRows(
          count, args_rows, static_cast<const float*>(b.d_query.p),
          static_cast<float*>(b.d_out.p), ws[0], ws[1], ws[2], n_cols, kDim,
          rows, kEps, nullptr);
    }
  } catch (const std::exception& e) {
    Report("mix-rows rmsrows-launch", false, e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync rmsrows rows")) {
    return false;
  }
  std::vector<float> out_got =
      CopyDtoH(static_cast<const float*>(b.d_out.p),
               static_cast<std::size_t>(rows) * n_cols * kDim);
  std::vector<std::int8_t> qs_got[3];
  std::vector<float> ds_got[3];
  if (q8) {
    const Q8Rows* qs[3] = {&q0, &q1, &q2};
    for (int s = 0; s < 3; ++s) {
      qs_got[s] = CopyDtoH8(static_cast<const std::int8_t*>(qs[s]->qs.p),
                            static_cast<std::size_t>(rows) * kDim);
      ds_got[s] = CopyDtoH(static_cast<const float*>(qs[s]->ds.p),
                           static_cast<std::size_t>(rows) * kDim / 32);
    }
  }
  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    superroc::hip::Inkling2MixArgs args;
    args.count = count;
    for (std::uint32_t k = 0; k < count; ++k) {
      args.state[k] = static_cast<const float*>(b.d_state[k].p) +
                      static_cast<std::size_t>(r) * kDim;
    }
    DevMem d_out1(static_cast<std::size_t>(n_cols) * kDim * sizeof(float));
    DevMem d_qs1(kDim), d_ds1(kDim / 32 * sizeof(float));
    DevMem d_qs2(kDim), d_ds2(kDim / 32 * sizeof(float));
    DevMem d_qs3(kDim), d_ds3(kDim / 32 * sizeof(float));
    try {
      if (q8) {
        superroc::hip::LaunchInkling2DepthMixRmsRows(
            args,
            static_cast<const float*>(b.d_query.p) +
                static_cast<std::size_t>(r) * n_cols * kDim,
            static_cast<float*>(d_out1.p), ws[0], ws[1], ws[2], n_cols, kDim,
            kEps, nullptr, static_cast<std::int8_t*>(d_qs1.p),
            static_cast<float*>(d_ds1.p), static_cast<std::int8_t*>(d_qs2.p),
            static_cast<float*>(d_ds2.p), static_cast<std::int8_t*>(d_qs3.p),
            static_cast<float*>(d_ds3.p));
      } else {
        superroc::hip::LaunchInkling2DepthMixRmsRows(
            args,
            static_cast<const float*>(b.d_query.p) +
                static_cast<std::size_t>(r) * n_cols * kDim,
            static_cast<float*>(d_out1.p), ws[0], ws[1], ws[2], n_cols, kDim,
            kEps, nullptr);
      }
    } catch (const std::exception& e) {
      Report("mix-rows rmsrows-single", false, e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync rmsrows single")) {
      return false;
    }
    // One single call covers all 3 columns (and all 3 Q8 slots).
    std::vector<float> out_1 =
        CopyDtoH(static_cast<const float*>(d_out1.p),
                 static_cast<std::size_t>(n_cols) * kDim);
    for (std::uint32_t c = 0; c < n_cols; ++c) {
      char cas[160];
      std::snprintf(cas, sizeof(cas),
                    "mix-rows rmsrows%s count=%u rows=%u r=%u c=%u out",
                    q8 ? "-q8" : "", count, rows, r, c);
      ok &= CompareBytes(cas, out_got.data(),
                         (static_cast<std::size_t>(r) * n_cols + c) * kDim * 4,
                         out_1.data() + static_cast<std::size_t>(c) * kDim,
                         kDim * 4, true);
    }
    if (q8) {
      const void* qp[3] = {d_qs1.p, d_qs2.p, d_qs3.p};
      const void* dp[3] = {d_ds1.p, d_ds2.p, d_ds3.p};
      for (int s = 0; s < 3; ++s) {
        std::vector<std::int8_t> qs_1 =
            CopyDtoH8(static_cast<const std::int8_t*>(qp[s]), kDim);
        std::vector<float> ds_1 =
            CopyDtoH(static_cast<const float*>(dp[s]), kDim / 32);
        char cas[160];
        std::snprintf(cas, sizeof(cas),
                      "mix-rows rmsrows-q8 count=%u rows=%u r=%u qs%d", count,
                      rows, r, s);
        ok &= CompareBytes(cas, qs_got[s].data(),
                           static_cast<std::size_t>(r) * kDim, qs_1.data(),
                           qs_1.size(), false);
        std::snprintf(cas, sizeof(cas),
                      "mix-rows rmsrows-q8 count=%u rows=%u r=%u ds%d", count,
                      rows, r, s);
        ok &= CompareBytes(cas, ds_got[s].data(),
                           static_cast<std::size_t>(r) * kDim / 32 * 4,
                           ds_1.data(), ds_1.size() * 4, true);
      }
    }
  }
  ++g_cases;
  return ok;
}

bool RunNormRows(std::mt19937& rng, std::uint32_t rows, bool q8) {
  constexpr std::uint32_t n_rows = 3;
  std::vector<std::vector<float>> h_x(n_rows);
  std::vector<DevMem> d_x;
  d_x.reserve(n_rows);
  std::vector<float> h_w(n_rows * kDim);
  Fill(rng, &h_w, -1.0F, 1.0F);
  std::vector<DevMem> d_w;
  d_w.reserve(n_rows);
  for (std::uint32_t s = 0; s < n_rows; ++s) {
    h_x[s].resize(static_cast<std::size_t>(rows) * kDim);
    Fill(rng, &h_x[s], -2.0F, 2.0F);
    d_x.emplace_back(static_cast<std::size_t>(rows) * kDim * sizeof(float));
    CopyHtoD(d_x.back().p, h_x[s]);
    d_w.emplace_back(kDim * sizeof(float));
    CopyHtoD(d_w.back().p,
             std::vector<float>(
                 h_w.begin() + static_cast<std::size_t>(s) * kDim,
                 h_w.begin() + (static_cast<std::size_t>(s) + 1) * kDim));
  }
  Q8Rows q0(rows), q1(rows), q2(rows);
  float* xs[3] = {static_cast<float*>(d_x[0].p), static_cast<float*>(d_x[1].p),
                  static_cast<float*>(d_x[2].p)};
  const float* ws[3] = {static_cast<const float*>(d_w[0].p),
                        static_cast<const float*>(d_w[1].p),
                        static_cast<const float*>(d_w[2].p)};
  try {
    if (q8) {
      superroc::hip::LaunchInkling2RmsNormRowsVerifyRows(
          xs[0], ws[0], xs[1], ws[1], xs[2], ws[2], n_rows, kDim, rows, kEps,
          nullptr, static_cast<std::int8_t*>(q0.qs.p),
          static_cast<float*>(q0.ds.p), static_cast<std::int8_t*>(q1.qs.p),
          static_cast<float*>(q1.ds.p), static_cast<std::int8_t*>(q2.qs.p),
          static_cast<float*>(q2.ds.p));
    } else {
      superroc::hip::LaunchInkling2RmsNormRowsVerifyRows(
          xs[0], ws[0], xs[1], ws[1], xs[2], ws[2], n_rows, kDim, rows, kEps,
          nullptr);
    }
  } catch (const std::exception& e) {
    Report("mix-rows normrows-launch", false, e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync normrows rows")) {
    return false;
  }
  std::vector<std::vector<float>> x_got(n_rows);
  for (std::uint32_t s = 0; s < n_rows; ++s) {
    x_got[s] = CopyDtoH(static_cast<const float*>(d_x[s].p),
                        static_cast<std::size_t>(rows) * kDim);
  }
  std::vector<std::int8_t> qs_got[3];
  std::vector<float> ds_got[3];
  if (q8) {
    const Q8Rows* qs[3] = {&q0, &q1, &q2};
    for (int s = 0; s < 3; ++s) {
      qs_got[s] = CopyDtoH8(static_cast<const std::int8_t*>(qs[s]->qs.p),
                            static_cast<std::size_t>(rows) * kDim);
      ds_got[s] = CopyDtoH(static_cast<const float*>(qs[s]->ds.p),
                           static_cast<std::size_t>(rows) * kDim / 32);
    }
  }
  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    // Stage row r of each input at row 0 (the rows leg updated in place).
    float* xs1[3];
    DevMem d_s[3] = {DevMem(kDim * sizeof(float)), DevMem(kDim * sizeof(float)),
                     DevMem(kDim * sizeof(float))};
    DevMem d_q[3] = {DevMem(kDim), DevMem(kDim), DevMem(kDim)};
    DevMem d_d[3] = {DevMem(kDim / 32 * sizeof(float)),
                     DevMem(kDim / 32 * sizeof(float)),
                     DevMem(kDim / 32 * sizeof(float))};
    for (std::uint32_t s = 0; s < n_rows; ++s) {
      HIP_CHECK(hipMemcpy(d_s[s].p,
                          h_x[s].data() + static_cast<std::size_t>(r) * kDim,
                          kDim * sizeof(float), hipMemcpyHostToDevice));
      xs1[s] = static_cast<float*>(d_s[s].p);
    }
    try {
      if (q8) {
        superroc::hip::LaunchInkling2RmsNormRows(
            xs1[0], ws[0], xs1[1], ws[1], xs1[2], ws[2], n_rows, kDim, kEps,
            nullptr, static_cast<std::int8_t*>(d_q[0].p),
            static_cast<float*>(d_d[0].p), static_cast<std::int8_t*>(d_q[1].p),
            static_cast<float*>(d_d[1].p), static_cast<std::int8_t*>(d_q[2].p),
            static_cast<float*>(d_d[2].p));
      } else {
        superroc::hip::LaunchInkling2RmsNormRows(xs1[0], ws[0], xs1[1], ws[1],
                                                 xs1[2], ws[2], n_rows, kDim,
                                                 kEps, nullptr);
      }
    } catch (const std::exception& e) {
      Report("mix-rows normrows-single", false, e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync normrows single")) {
      return false;
    }
    for (std::uint32_t s = 0; s < n_rows; ++s) {
      std::vector<float> x_1 =
          CopyDtoH(static_cast<const float*>(d_s[s].p), kDim);
      char cas[160];
      std::snprintf(cas, sizeof(cas), "mix-rows normrows%s rows=%u r=%u x%u",
                    q8 ? "-q8" : "", rows, r, s);
      ok &= CompareBytes(cas, x_got[s].data(),
                         static_cast<std::size_t>(r) * kDim * 4, x_1.data(),
                         x_1.size() * 4, true);
      if (q8) {
        std::vector<std::int8_t> qs_1 =
            CopyDtoH8(static_cast<const std::int8_t*>(d_q[s].p), kDim);
        std::vector<float> ds_1 =
            CopyDtoH(static_cast<const float*>(d_d[s].p), kDim / 32);
        std::snprintf(cas, sizeof(cas),
                      "mix-rows normrows-q8 rows=%u r=%u qs%u", rows, r, s);
        ok &= CompareBytes(cas, qs_got[s].data(),
                           static_cast<std::size_t>(r) * kDim, qs_1.data(),
                           qs_1.size(), false);
        std::snprintf(cas, sizeof(cas),
                      "mix-rows normrows-q8 rows=%u r=%u ds%u", rows, r, s);
        ok &= CompareBytes(cas, ds_got[s].data(),
                           static_cast<std::size_t>(r) * kDim / 32 * 4,
                           ds_1.data(), ds_1.size() * 4, true);
      }
    }
  }
  ++g_cases;
  return ok;
}

double MedianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

// Timing at count 6, rows 8, Q8 on (DepthMixRms): 8 single-row calls vs one
// rows call. 2 warm-up + 20 samples, median ms per call.
bool RunTime(std::mt19937& rng, double* single_ms, double* rows_ms) {
  constexpr std::uint32_t count = 6;
  constexpr std::uint32_t rows = 8;
  CaseBufs b(count, rows, kDim, kDim);
  std::vector<float> h_query;
  FillArgs(rng, &b, &h_query);
  std::vector<float> h_gamma(kDim);
  Fill(rng, &h_gamma, -1.0F, 1.0F);
  DevMem d_gamma(h_gamma.size() * sizeof(float));
  CopyHtoD(d_gamma.p, h_gamma);
  Q8Rows q0(rows), q1(rows), q2(rows);
  Q8Rows q1s(1), q2s(1), q3s(1);
  const auto* args_rows =
      static_cast<const superroc::hip::Inkling2MixArgs*>(b.d_args.p);
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  if (!HipOk(hipEventCreate(&start), "create start") ||
      !HipOk(hipEventCreate(&stop), "create stop")) {
    return false;
  }
  superroc::hip::Inkling2MixArgs args;
  args.count = count;
  try {
    for (int i = 0; i < 2; ++i) {
      superroc::hip::LaunchInkling2DepthMixRmsVerifyRows(
          count, args_rows, static_cast<const float*>(b.d_query.p),
          static_cast<float*>(b.d_out.p), static_cast<const float*>(d_gamma.p),
          kDim, rows, kEps, nullptr, static_cast<std::int8_t*>(q0.qs.p),
          static_cast<float*>(q0.ds.p), static_cast<std::int8_t*>(q1.qs.p),
          static_cast<float*>(q1.ds.p), static_cast<std::int8_t*>(q2.qs.p),
          static_cast<float*>(q2.ds.p));
      for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t k = 0; k < count; ++k) {
          args.state[k] = static_cast<const float*>(b.d_state[k].p) +
                          static_cast<std::size_t>(r) * kDim;
        }
        superroc::hip::LaunchInkling2DepthMixRms(
            args,
            static_cast<const float*>(b.d_query.p) +
                static_cast<std::size_t>(r) * kDim,
            static_cast<float*>(b.d_out.p),
            static_cast<const float*>(d_gamma.p), kDim, kEps, nullptr,
            static_cast<std::int8_t*>(q1s.qs.p), static_cast<float*>(q1s.ds.p),
            static_cast<std::int8_t*>(q2s.qs.p), static_cast<float*>(q2s.ds.p),
            static_cast<std::int8_t*>(q3s.qs.p), static_cast<float*>(q3s.ds.p));
      }
    }
    if (!HipOk(hipDeviceSynchronize(), "sync warmup")) {
      return false;
    }
    std::vector<double> samples;
    samples.reserve(20);
    for (int i = 0; i < 20; ++i) {
      HipOk(hipEventRecord(start, nullptr), "record start");
      superroc::hip::LaunchInkling2DepthMixRmsVerifyRows(
          count, args_rows, static_cast<const float*>(b.d_query.p),
          static_cast<float*>(b.d_out.p), static_cast<const float*>(d_gamma.p),
          kDim, rows, kEps, nullptr, static_cast<std::int8_t*>(q0.qs.p),
          static_cast<float*>(q0.ds.p), static_cast<std::int8_t*>(q1.qs.p),
          static_cast<float*>(q1.ds.p), static_cast<std::int8_t*>(q2.qs.p),
          static_cast<float*>(q2.ds.p));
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
        for (std::uint32_t k = 0; k < count; ++k) {
          args.state[k] = static_cast<const float*>(b.d_state[k].p) +
                          static_cast<std::size_t>(r) * kDim;
        }
        superroc::hip::LaunchInkling2DepthMixRms(
            args,
            static_cast<const float*>(b.d_query.p) +
                static_cast<std::size_t>(r) * kDim,
            static_cast<float*>(b.d_out.p),
            static_cast<const float*>(d_gamma.p), kDim, kEps, nullptr,
            static_cast<std::int8_t*>(q1s.qs.p), static_cast<float*>(q1s.ds.p),
            static_cast<std::int8_t*>(q2s.qs.p), static_cast<float*>(q2s.ds.p),
            static_cast<std::int8_t*>(q3s.qs.p), static_cast<float*>(q3s.ds.p));
      }
      HipOk(hipEventRecord(stop, nullptr), "record stop");
      HipOk(hipEventSynchronize(stop), "sync stop");
      float ms = 0.0F;
      HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      samples.push_back(ms);
    }
    *single_ms = MedianMs(samples);
  } catch (const std::exception& e) {
    Report("mix-rows timing", false, e.what());
    return false;
  }
  HipOk(hipEventDestroy(start), "destroy start");
  HipOk(hipEventDestroy(stop), "destroy stop");
  std::cout << "MIX-ROWS time rows=8 single-x8=" << *single_ms
            << "ms rows=" << *rows_ms << "ms\n";
  return g_fail == 0;
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_mix_rows_test: no HIP device; skipping\n";
    return 77;
  }
  // Every launcher refuses rows outside 1..8.
  int refused = 0;
  try {
    superroc::hip::LaunchInkling2DepthMixVerifyRows(
        6, nullptr, nullptr, nullptr, kDim, 3, 9, kEps, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2DepthMixCopiesVerifyRows(
        6, nullptr, nullptr, nullptr, kDim, 3, 9, kEps, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2DepthMixRmsVerifyRows(
        6, nullptr, nullptr, nullptr, nullptr, kDim, 9, kEps, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2DepthMixRmsRowsVerifyRows(
        6, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3, kDim, 9,
        kEps, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2RmsNormRowsVerifyRows(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3, kDim, 9, kEps,
        nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  Report("mix-rows rows=9 refused", refused == 5,
         refused == 5 ? "all threw" : "missing throw");
  std::mt19937 rng(20261127u);
  for (std::uint32_t c = 1; c <= 6; ++c) {
    for (std::uint32_t r = 1; r <= 8; ++r) {
      RunDepthMix(rng, c, r);
      RunCopies(rng, c, r);
      for (int q = 0; q < 2; ++q) {
        RunRms(rng, c, r, q == 1);
        RunRmsRows(rng, c, r, q == 1);
        if (c == 1) {
          RunNormRows(rng, r, q == 1);
        }
      }
    }
  }
  double single_ms = 0.0;
  double rows_ms = 0.0;
  if (g_fail == 0) {
    RunTime(rng, &single_ms, &rows_ms);
  }
  std::cout << "MIX-ROWS-SUMMARY exact-cases=" << g_cases
            << " rows8 single-x8=" << single_ms << "ms rows=" << rows_ms
            << "ms\n";
  if (g_fail == 0) {
    std::cout << "INKLING2_MIX_ROWS ALL PASS\n";
  }
  return g_fail;
}
#endif
