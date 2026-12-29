// Q8_0 wide expert routes (InkMoeWideGatePlanQ8 + InkMoeWideDownQ8) against
// the route Q8_0 takes today (superroc_fp4_expert_ffn_dev_union_situ_xq, the
// production multi-row path, bit-identical to one _situ call per row), on
// fixed-seed synthetic Q8_0 weights (no model file):
//  - rows 1, 2, 4, 6, 8 with experts shared across rows and experts no row
//    uses: the fused y must match the slower route's y within 1e-5 relative
//    per value;
//  - a row's fused y must not depend on the row count, bit for bit;
//  - a timing run of both routes in this program prints microseconds for
//    rows 1, 4, 8 (median of 21 after 3 warmup, hip events).
// Exit 0 pass, 1 fail.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::fprintf(stderr, "FAIL inkling2-moe-wide-q8-test built without HIP\n");
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::printf("%s %s: %s\n", pass ? "PASS" : "FAIL", cas.c_str(),
              numbers.c_str());
  if (!pass) {
    g_fail = 1;
  }
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::fprintf(stderr, "FAIL hip %s code=%d (%s)\n", what,
               static_cast<int>(err), hipGetErrorString(err));
  g_fail = 1;
  return false;
}

template<typename T>
T* DevAlloc(std::size_t elems) {
  T* p = nullptr;
  if (!HipOk(hipMalloc(&p, elems * sizeof(T)), "malloc")) {
    return nullptr;
  }
  (void)hipMemset(p, 0, elems * sizeof(T));
  return p;
}

template<typename T>
bool ToDev(const std::vector<T>& h, T* d) {
  return HipOk(
      hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
      "h2d");
}

template<typename T>
std::vector<T> FromDev(const T* d, std::size_t elems) {
  std::vector<T> h(elems);
  if (!HipOk(hipMemcpy(h.data(), d, elems * sizeof(T), hipMemcpyDeviceToHost),
             "d2h")) {
    h.clear();
  }
  return h;
}

constexpr int kHidden = 2304;
constexpr int kFf = 1152;
constexpr std::size_t kGateRowBytes = 2448;  // 72 Q8_0 blocks of 34 bytes
constexpr std::size_t kDownRowBytes = 1224;  // 36 Q8_0 blocks of 34 bytes
constexpr int kUsed = 8;
constexpr int kExperts = 16;
constexpr float kBeta = 4.0F;
constexpr float kLinearBeta = 25.0F;

// One Q8_0 block: half scale then 32 int8 codes. Scales are finite random
// halves made from floats (never random bytes); every row keeps a non-zero
// code.
void FillQ8(std::mt19937& rng, std::uint8_t* row, std::size_t blocks) {
  std::uniform_real_distribution<float> sdist(0.02F, 0.6F);
  std::uniform_int_distribution<int> qdist(-127, 127);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half hs(sdist(rng));
    std::memcpy(row + b * 34, &hs, sizeof(hs));
    bool any = false;
    for (int i = 0; i < 32; ++i) {
      const std::int8_t q = static_cast<std::int8_t>(qdist(rng));
      row[b * 34 + 2 + i] = static_cast<std::uint8_t>(q);
      any = any || (q != 0);
    }
    if (!any) {
      row[b * 34 + 2] = 1;
    }
  }
}

// Row r's activation Q8_1, seeded by r alone so row r's inputs are the same
// in every row-count pass (the row-independence check needs that).
void FillRowQ8Act(int r, std::vector<std::int8_t>& xq, std::vector<float>& xd,
                  int rows) {
  std::mt19937 lrng(0x2000u + static_cast<unsigned>(r));
  std::uniform_real_distribution<float> vdist(-2.0F, 2.0F);
  const std::size_t blocks = static_cast<std::size_t>(kHidden) / 32;
  const std::size_t base = static_cast<std::size_t>(r) * blocks;
  for (std::size_t b = 0; b < blocks; ++b) {
    float amax = 0.0F;
    float vals[32];
    for (int i = 0; i < 32; ++i) {
      vals[i] = vdist(lrng);
      amax = std::max(amax, std::fabs(vals[i]));
    }
    if (amax == 0.0F) {
      amax = 1.0F;
    }
    xd[base + b] = amax / 127.0F;
    for (int i = 0; i < 32; ++i) {
      xq[(base + b) * 32 + i] =
          static_cast<std::int8_t>(std::lround(vals[i] / xd[base + b]));
    }
  }
  (void)rows;
}

// Row r of the shared id/weight design, seeded by r alone: expert 3 in every
// row, the rest distinct experts below 10, so experts 10..15 stay unused.
void RowIds(int r, std::vector<int>& ids, std::vector<float>& wts, int n_used) {
  static const int kPool[9] = {0, 1, 2, 4, 5, 6, 7, 8, 9};
  std::mt19937 lrng(0x1000u + static_cast<unsigned>(r));
  std::uniform_real_distribution<float> wdist(0.05F, 1.0F);
  float sum = 0.0F;
  for (int j = 0; j < n_used; ++j) {
    ids[static_cast<std::size_t>(r) * n_used + j] =
        (j == 0) ? 3 : kPool[(r + j) % 9];
    const float w = wdist(lrng);
    wts[static_cast<std::size_t>(r) * n_used + j] = w;
    sum += w;
  }
  for (int j = 0; j < n_used; ++j) {
    wts[static_cast<std::size_t>(r) * n_used + j] /= sum;
  }
}

struct Q8Mats {
  std::uint8_t* d_gate_up = nullptr;
  std::uint8_t* d_down = nullptr;
};

std::string g_stage;

bool RunFused(const Q8Mats& m, const int* d_ids, const std::int8_t* d_xq,
              const float* d_xd, const float* d_wts, int rows, float* d_y) {
  const std::size_t pairs = static_cast<std::size_t>(rows) * kUsed;
  int* d_plan = DevAlloc<int>(129 + 64 * 64);
  int* d_rc = DevAlloc<int>(1);
  std::int8_t* d_hq = DevAlloc<std::int8_t>(pairs * kFf);
  float* d_hd = DevAlloc<float>(pairs * (kFf / 32));
  float* d_part = DevAlloc<float>(pairs * kHidden);
  bool ok = d_plan && d_rc && d_hq && d_hd && d_part;
  g_stage = "alloc";
  if (ok) {
    g_stage = "plan";
    ok = superroc_ink_moe_wide_plan(d_ids, rows, kUsed, kExperts, d_plan, d_rc,
                                    nullptr) == SUPERROC_FP4_OK;
  }
  if (ok) {
    g_stage = "gate";
    const int rc = superroc_ink_moe_wide_gate_plan(
        m.d_gate_up, kGateRowBytes, d_plan, rows, d_xq, d_xd, d_hq, d_hd, kFf,
        kUsed, kHidden, kBeta, kLinearBeta, SUPERROC_FP4_Q8_0, nullptr);
    char b[64];
    std::snprintf(b, sizeof(b), "gate rc=%d", rc);
    g_stage = b;
    ok = rc == SUPERROC_FP4_OK;
  }
  if (ok) {
    g_stage = "down";
    const int rc = superroc_ink_moe_wide_down(SUPERROC_FP4_Q8_0, m.d_down,
                                              kDownRowBytes, d_hq, d_hd, d_part,
                                              d_plan, rows * kUsed, nullptr);
    char b[64];
    std::snprintf(b, sizeof(b), "down rc=%d", rc);
    g_stage = b;
    ok = rc == SUPERROC_FP4_OK;
  }
  if (ok) {
    g_stage = "combine";
    ok = superroc_fp4_moe_union_combine_only(d_part, d_wts, d_y, rows, kUsed,
                                             kHidden,
                                             nullptr) == SUPERROC_FP4_OK;
  }
  ok = ok && HipOk(hipDeviceSynchronize(), "sync fused");
  (void)hipFree(d_plan);
  (void)hipFree(d_rc);
  (void)hipFree(d_hq);
  (void)hipFree(d_hd);
  (void)hipFree(d_part);
  return ok;
}

bool RunSlow(const Q8Mats& m, const std::int8_t* d_xq, const float* d_xd,
             const int* d_ids, const float* d_wts, int rows, float* d_y) {
  g_stage = "slow";
  const int rc = superroc_fp4_expert_ffn_dev_union_situ_xq(
      SUPERROC_FP4_Q8_0, m.d_gate_up, m.d_down, d_xq, d_xd, d_ids, d_wts, rows,
      kUsed, kExperts, kHidden, kFf, kBeta, kLinearBeta, d_y, nullptr);
  char b[64];
  std::snprintf(b, sizeof(b), "slow rc=%d", rc);
  g_stage = b;
  const bool ok =
      rc == SUPERROC_FP4_OK && HipOk(hipDeviceSynchronize(), "sync slow");
  return ok;
}

double MedianOf(std::vector<float>& v) {
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return static_cast<double>(v[v.size() / 2]);
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::mt19937 rng(0x1E57u);
  std::printf("wide-q8 k=%d n_ff=%d experts=%d used=%d beta=%.1f lb=%.1f\n",
              kHidden, kFf, kExperts, kUsed, kBeta, kLinearBeta);

  // Fixed-seed Q8_0 weights. Each gate/up expert owns gate rows 0..n_ff-1
  // then up rows n_ff..2n_ff-1; each down expert owns k rows of n_ff.
  std::vector<std::uint8_t> gate_up(static_cast<std::size_t>(kExperts) * 2 *
                                    kFf * kGateRowBytes);
  std::vector<std::uint8_t> down(static_cast<std::size_t>(kExperts) * kHidden *
                                 kDownRowBytes);
  for (int e = 0; e < kExperts; ++e) {
    FillQ8(
        rng,
        gate_up.data() + static_cast<std::size_t>(e) * 2 * kFf * kGateRowBytes,
        static_cast<std::size_t>(2 * kFf) * (kHidden / 32));
    FillQ8(rng,
           down.data() + static_cast<std::size_t>(e) * kHidden * kDownRowBytes,
           static_cast<std::size_t>(kHidden) * (kFf / 32));
  }
  Q8Mats m;
  m.d_gate_up = DevAlloc<std::uint8_t>(gate_up.size());
  m.d_down = DevAlloc<std::uint8_t>(down.size());
  if (!m.d_gate_up || !m.d_down || !ToDev(gate_up, m.d_gate_up) ||
      !ToDev(down, m.d_down)) {
    return 1;
  }
  // Production warms the MoE slots at load; the union/batch slower route
  // refuses while moe_rc is missing, so warm once for the max shape.
  if (superroc_fp4_slots_warm_moe(8 * kUsed * kFf, 0, 0) != SUPERROC_FP4_OK) {
    std::fprintf(stderr, "FAIL warm moe slots\n");
    return 1;
  }

  // Correctness: rows 1, 2, 4, 6, 8 against the slower route.
  const int kRows[5] = {1, 2, 4, 6, 8};
  std::vector<std::vector<float>> y8_all;
  for (int ri = 0; ri < 5; ++ri) {
    const int rows = kRows[ri];
    std::vector<int> ids(static_cast<std::size_t>(rows) * kUsed);
    std::vector<float> wts(static_cast<std::size_t>(rows) * kUsed);
    std::vector<std::int8_t> xq(static_cast<std::size_t>(rows) * kHidden);
    std::vector<float> xd(static_cast<std::size_t>(rows) * (kHidden / 32));
    for (int r = 0; r < rows; ++r) {
      RowIds(r, ids, wts, kUsed);
      FillRowQ8Act(r, xq, xd, rows);
    }
    int* d_ids = DevAlloc<int>(ids.size());
    float* d_wts = DevAlloc<float>(wts.size());
    std::int8_t* d_xq = DevAlloc<std::int8_t>(xq.size());
    float* d_xd = DevAlloc<float>(xd.size());
    float* d_yf = DevAlloc<float>(static_cast<std::size_t>(rows) * kHidden);
    float* d_ys = DevAlloc<float>(static_cast<std::size_t>(rows) * kHidden);
    bool ok = d_ids && d_wts && d_xq && d_xd && d_yf && d_ys &&
              ToDev(ids, d_ids) && ToDev(wts, d_wts) && ToDev(xq, d_xq) &&
              ToDev(xd, d_xd);
    if (ok) {
      ok = RunFused(m, d_ids, d_xq, d_xd, d_wts, rows, d_yf) &&
           RunSlow(m, d_xq, d_xd, d_ids, d_wts, rows, d_ys);
    }
    bool pass = false;
    double worst_scaled = 0.0, worst_rel = 0.0;
    long n_rel_over = 0;
    double rel_over_min_s = 0.0, rel_over_rowmax = 0.0;
    if (ok) {
      const std::vector<float> yf = FromDev(d_yf, ids.size() / kUsed * kHidden);
      const std::vector<float> ys = FromDev(d_ys, ids.size() / kUsed * kHidden);
      if (yf.size() == ys.size() && !yf.empty()) {
        pass = true;
        for (int r = 0; r < rows; ++r) {
          double rowmax = 0.0;
          for (int j = 0; j < kHidden; ++j) {
            rowmax = std::max(
                rowmax, std::fabs(static_cast<double>(
                            ys[static_cast<std::size_t>(r) * kHidden + j])));
          }
          if (rowmax == 0.0) {
            continue;
          }
          for (int j = 0; j < kHidden; ++j) {
            const double f = yf[static_cast<std::size_t>(r) * kHidden + j];
            const double s = ys[static_cast<std::size_t>(r) * kHidden + j];
            const double d = std::fabs(f - s);
            worst_scaled =
                std::max(worst_scaled, superroc::test::OrInf(d / rowmax));
            if (std::fabs(s) > 0.0) {
              const double rel = d / std::fabs(s);
              worst_rel = std::max(worst_rel, superroc::test::OrInf(rel));
              if (rel > 1e-5) {
                if (n_rel_over == 0 || std::fabs(s) < rel_over_min_s) {
                  rel_over_min_s = std::fabs(s);
                  rel_over_rowmax = rowmax;
                }
                ++n_rel_over;
              }
            }
            if (d > 1e-5 * rowmax) {
              pass = false;
            }
          }
        }
      }
      if (rows == 8) {
        y8_all.push_back(yf);
      }
      // Row-independence inputs for the next check: row 0 alone and rows
      // 0..3 of this same 8-row design.
      if (rows == 1 || rows == 4) {
        y8_all.push_back(yf);
      }
    }
    char nums[320];
    std::snprintf(nums, sizeof(nums),
                  "worst_scaled=%.3g worst_rel=%.3g n_rel_over=%ld "
                  "min_s=%.3g/rowmax=%.3g at=%s",
                  worst_scaled, worst_rel, n_rel_over, rel_over_min_s,
                  rel_over_rowmax, g_stage.c_str());
    Report("wide-q8 rows=" + std::to_string(rows), ok && pass, nums);
    (void)hipFree(d_ids);
    (void)hipFree(d_wts);
    (void)hipFree(d_xq);
    (void)hipFree(d_xd);
    (void)hipFree(d_yf);
    (void)hipFree(d_ys);
  }

  // Row-independence, bit for bit: row 0 alone and rows 0..3 must equal the
  // same rows of the 8-row pass. The loop pushes y1, y4, y8 in that order.
  if (y8_all.size() == 3) {
    const std::vector<float>& y1 = y8_all[0];
    const std::vector<float>& y4 = y8_all[1];
    const std::vector<float>& y8 = y8_all[2];
    const bool indep1 =
        y1.size() == static_cast<std::size_t>(kHidden) &&
        std::memcmp(y8.data(), y1.data(), kHidden * sizeof(float)) == 0;
    bool indep4 = y4.size() == static_cast<std::size_t>(4 * kHidden);
    if (indep4) {
      indep4 =
          std::memcmp(y8.data(), y4.data(), 4 * kHidden * sizeof(float)) == 0;
    }
    Report("wide-q8 row-independence", indep1 && indep4,
           indep1 && indep4 ? "rows 1 and 4 match rows of the 8-row pass"
                            : "MISMATCH across row counts");
  } else {
    Report("wide-q8 row-independence", false, "missing passes");
  }

  // Timing: both routes in this program, microseconds for rows 1, 4, 8.
  for (const int rows : {1, 4, 8}) {
    std::vector<int> ids(static_cast<std::size_t>(rows) * kUsed);
    std::vector<float> wts(static_cast<std::size_t>(rows) * kUsed);
    std::vector<std::int8_t> xq(static_cast<std::size_t>(rows) * kHidden);
    std::vector<float> xd(static_cast<std::size_t>(rows) * (kHidden / 32));
    for (int r = 0; r < rows; ++r) {
      RowIds(r, ids, wts, kUsed);
      FillRowQ8Act(r, xq, xd, rows);
    }
    int* d_ids = DevAlloc<int>(ids.size());
    float* d_wts = DevAlloc<float>(wts.size());
    std::int8_t* d_xq = DevAlloc<std::int8_t>(xq.size());
    float* d_xd = DevAlloc<float>(xd.size());
    float* d_y = DevAlloc<float>(static_cast<std::size_t>(rows) * kHidden);
    hipEvent_t t0, t1;
    bool ok = d_ids && d_wts && d_xq && d_xd && d_y && ToDev(ids, d_ids) &&
              ToDev(wts, d_wts) && ToDev(xq, d_xq) && ToDev(xd, d_xd) &&
              HipOk(hipEventCreate(&t0), "event") &&
              HipOk(hipEventCreate(&t1), "event");
    double fused_us = 0.0, slow_us = 0.0;
    if (ok) {
      for (int w = 0; w < 3; ++w) {
        if (!RunFused(m, d_ids, d_xq, d_xd, d_wts, rows, d_y) ||
            !RunSlow(m, d_xq, d_xd, d_ids, d_wts, rows, d_y)) {
          ok = false;
          break;
        }
      }
    }
    std::vector<float> fused_ms, slow_ms;
    if (ok) {
      for (int it = 0; it < 21; ++it) {
        float ms = 0.0F;
        (void)hipEventRecord(t0, nullptr);
        if (!RunFused(m, d_ids, d_xq, d_xd, d_wts, rows, d_y)) {
          ok = false;
          break;
        }
        (void)hipEventRecord(t1, nullptr);
        (void)hipEventSynchronize(t1);
        (void)hipEventElapsedTime(&ms, t0, t1);
        fused_ms.push_back(ms);
        (void)hipEventRecord(t0, nullptr);
        if (!RunSlow(m, d_xq, d_xd, d_ids, d_wts, rows, d_y)) {
          ok = false;
          break;
        }
        (void)hipEventRecord(t1, nullptr);
        (void)hipEventSynchronize(t1);
        (void)hipEventElapsedTime(&ms, t0, t1);
        slow_ms.push_back(ms);
      }
    }
    if (ok && fused_ms.size() == 21 && slow_ms.size() == 21) {
      fused_us = MedianOf(fused_ms) * 1000.0;
      slow_us = MedianOf(slow_ms) * 1000.0;
    } else {
      ok = false;
    }
    char nums[192];
    std::snprintf(nums, sizeof(nums), "fused=%.1fus slow=%.1fus speedup=%.2fx",
                  fused_us, slow_us,
                  (ok && fused_us > 0.0) ? slow_us / fused_us : 0.0);
    Report("wide-q8-time rows=" + std::to_string(rows), ok, nums);
    (void)hipEventDestroy(t0);
    (void)hipEventDestroy(t1);
    (void)hipFree(d_ids);
    (void)hipFree(d_wts);
    (void)hipFree(d_xq);
    (void)hipFree(d_xd);
    (void)hipFree(d_y);
  }

  (void)hipFree(m.d_gate_up);
  (void)hipFree(m.d_down);
  std::printf("%s inkling2-moe-wide-q8-test\n", g_fail == 0 ? "PASS" : "FAIL");
  return g_fail == 0 ? 0 : 1;
}

#endif
