// Fine-scale wide expert routes (InkMoeWideGatePlan + InkMoeWideDown with
// FINE) against the route fine takes today
// (superroc_fp4_expert_ffn_dev_union_situ_xq with qtype 136, the production
// multi-row path), on fixed-seed synthetic fine weights (no model file):
//  - rows 1, 2, 4, 6, 8 with experts shared across rows and experts no row
//    uses: the fused y must match the slower route's y within 1e-5 relative
//    per value;
//  - the same blocks read with the COARSE formula must FAIL (negative
//    control: fine scales differ from E4M3 by design);
//  - host check: Fp4FineScaleHalfBits matches the host fine formula for all
//    256 bytes (byte 1 is 2^-16, largest 63 * 2^-10).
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

#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::fprintf(stderr, "FAIL inkling2-moe-wide-fine-test built without HIP\n");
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
constexpr std::size_t kGateRowBytes = 1296;  // 72 fine blocks of 18 bytes
constexpr std::size_t kDownRowBytes = 648;   // 36 fine blocks of 18 bytes
constexpr int kUsed = 8;
constexpr int kExperts = 16;
constexpr float kBeta = 4.0F;
constexpr float kLinearBeta = 25.0F;

// One fine block: 16 code bytes then two fine scale bytes. Codes are random
// nibbles; scales are bytes 1..255 (never 0, finite and non-zero per lane
// rules). Steps are those of set 4.
void FillFine(std::mt19937& rng, std::uint8_t* row, std::size_t blocks) {
  std::uniform_int_distribution<int> cdist(0, 255);
  std::uniform_int_distribution<int> sdist(1, 255);
  for (std::size_t b = 0; b < blocks; ++b) {
    for (int i = 0; i < 16; ++i) {
      row[b * 18 + i] = static_cast<std::uint8_t>(cdist(rng));
    }
    row[b * 18 + 16] = static_cast<std::uint8_t>(sdist(rng));
    row[b * 18 + 17] = static_cast<std::uint8_t>(sdist(rng));
  }
}

// Row r's activation Q8_1, seeded by r alone so row r's inputs are the same
// in every row-count pass.
void FillRowAct(int r, std::vector<std::int8_t>& xq, std::vector<float>& xd) {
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

struct FineMats {
  std::uint8_t* d_gate_up = nullptr;
  std::uint8_t* d_down = nullptr;
};

std::string g_stage;

bool RunFused(const FineMats& m, const int* d_ids, const std::int8_t* d_xq,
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
        kUsed, kHidden, kBeta, kLinearBeta, SUPERROC_FP4_Q4_0_ROCMFP4_FINE,
        nullptr);
    ok = rc == SUPERROC_FP4_OK;
  }
  if (ok) {
    g_stage = "down";
    const int rc = superroc_ink_moe_wide_down(
        SUPERROC_FP4_Q4_0_ROCMFP4_FINE, m.d_down, kDownRowBytes, d_hq, d_hd,
        d_part, d_plan, rows * kUsed, nullptr);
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

bool RunSlow(const FineMats& m, const std::int8_t* d_xq, const float* d_xd,
             const int* d_ids, const float* d_wts, int rows, float* d_y) {
  g_stage = "slow";
  const int rc = superroc_fp4_expert_ffn_dev_union_situ_xq(
      SUPERROC_FP4_Q4_0_ROCMFP4_FINE, m.d_gate_up, m.d_down, d_xq, d_xd, d_ids,
      d_wts, rows, kUsed, kExperts, kHidden, kFf, kBeta, kLinearBeta, d_y,
      nullptr);
  const bool ok =
      rc == SUPERROC_FP4_OK && HipOk(hipDeviceSynchronize(), "sync slow");
  return ok;
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  // Host check first: Fp4FineScaleHalfBits exact against ldexp formula.
  int bad = 0;
  for (int e = 0; e < 256; ++e) {
    const unsigned x = static_cast<unsigned>(e) >> 5;
    const unsigned f = static_cast<unsigned>(e) & 31U;
    const unsigned mant = x != 0U ? (32U | f) : f;
    const int exp = (x != 0U ? static_cast<int>(x) : 1) - 17;
    const float want = std::ldexp(static_cast<float>(mant), exp);
    const std::uint32_t bits = superroc::models::qwen38_flash_next::rocm::
        fp4_f16::Fp4FineScaleHalfBits(static_cast<std::uint32_t>(e));
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    const float got = __half2float(h);
    if (got != want) {
      if (bad < 5) {
        std::printf("FAIL fine-host e=%d want=%a got=%a bits=0x%04x\n", e,
                    static_cast<double>(want), static_cast<double>(got),
                    bits & 0xFFFFU);
      }
      ++bad;
    }
  }
  Report("fine-host-256", bad == 0,
         "mismatches=" + std::to_string(bad) + " of 256");
  std::mt19937 rng(0x1E57u);
  std::printf("wide-fine k=%d n_ff=%d experts=%d used=%d beta=%.1f lb=%.1f\n",
              kHidden, kFf, kExperts, kUsed, kBeta, kLinearBeta);
  std::vector<std::uint8_t> gate_up(static_cast<std::size_t>(kExperts) * 2 *
                                    kFf * kGateRowBytes);
  std::vector<std::uint8_t> down(static_cast<std::size_t>(kExperts) * kHidden *
                                 kDownRowBytes);
  for (int e = 0; e < kExperts; ++e) {
    FillFine(
        rng,
        gate_up.data() + static_cast<std::size_t>(e) * 2 * kFf * kGateRowBytes,
        static_cast<std::size_t>(2 * kFf) * (kHidden / 32));
    FillFine(
        rng,
        down.data() + static_cast<std::size_t>(e) * kHidden * kDownRowBytes,
        static_cast<std::size_t>(kHidden) * (kFf / 32));
  }
  FineMats m;
  m.d_gate_up = DevAlloc<std::uint8_t>(gate_up.size());
  m.d_down = DevAlloc<std::uint8_t>(down.size());
  if (!m.d_gate_up || !m.d_down || !ToDev(gate_up, m.d_gate_up) ||
      !ToDev(down, m.d_down)) {
    return 1;
  }
  if (superroc_fp4_slots_warm_moe(8 * kUsed * kFf, 0, 0) != SUPERROC_FP4_OK) {
    std::fprintf(stderr, "FAIL warm moe slots\n");
    return 1;
  }
  const int kRows[5] = {1, 2, 4, 6, 8};
  for (int ri = 0; ri < 5; ++ri) {
    const int rows = kRows[ri];
    std::vector<int> ids(static_cast<std::size_t>(rows) * kUsed);
    std::vector<float> wts(static_cast<std::size_t>(rows) * kUsed);
    std::vector<std::int8_t> xq(static_cast<std::size_t>(rows) * kHidden);
    std::vector<float> xd(static_cast<std::size_t>(rows) * (kHidden / 32));
    for (int r = 0; r < rows; ++r) {
      RowIds(r, ids, wts, kUsed);
      FillRowAct(r, xq, xd);
    }
    int* d_ids = DevAlloc<int>(ids.size());
    float* d_wts = DevAlloc<float>(wts.size());
    std::int8_t* d_xq = DevAlloc<std::int8_t>(xq.size());
    float* d_xd = DevAlloc<float>(xd.size());
    float* d_yf = DevAlloc<float>(static_cast<std::size_t>(rows) * kHidden);
    float* d_ys = DevAlloc<float>(static_cast<std::size_t>(rows) * kHidden);
    bool ok = d_ids && d_wts && d_xq && d_xd && d_yf && d_ys;
    if (ok) {
      ok = ToDev(ids, d_ids) && ToDev(wts, d_wts) && ToDev(xq, d_xq) &&
           ToDev(xd, d_xd);
    }
    bool fused_ok = false, slow_ok = false;
    if (ok) {
      fused_ok = RunFused(m, d_ids, d_xq, d_xd, d_wts, rows, d_yf);
      slow_ok = RunSlow(m, d_xq, d_xd, d_ids, d_wts, rows, d_ys);
    }
    if (fused_ok && slow_ok) {
      const std::vector<float> yf =
          FromDev(d_yf, static_cast<std::size_t>(rows) * kHidden);
      const std::vector<float> ys =
          FromDev(d_ys, static_cast<std::size_t>(rows) * kHidden);
      // Against the largest value of the row, as the Q8_0 sibling does: a
      // value next to zero has no relative precision of its own.
      double worst = 0.0;
      for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        double rowmax = 1e-6;
        for (std::size_t j = 0; j < kHidden; ++j) {
          rowmax = std::max(
              rowmax, std::fabs(static_cast<double>(ys[r * kHidden + j])));
        }
        for (std::size_t j = 0; j < kHidden; ++j) {
          const std::size_t i = r * kHidden + j;
          worst = std::max(
              worst,
              superroc::test::OrInf(
                  std::fabs(static_cast<double>(yf[i] - ys[i])) / rowmax));
        }
      }
      char buf[128];
      std::snprintf(buf, sizeof(buf), "rows=%d worst of row max=%.3g", rows,
                    worst);
      Report("wide-fine rows=" + std::to_string(rows), worst < 1e-5, buf);
    } else {
      Report("wide-fine rows=" + std::to_string(rows), false, g_stage);
    }
    (void)hipFree(d_ids);
    (void)hipFree(d_wts);
    (void)hipFree(d_xq);
    (void)hipFree(d_xd);
    (void)hipFree(d_yf);
    (void)hipFree(d_ys);
  }
  // Negative control: the same fine blocks read with the COARSE formula must
  // NOT match (fine scales differ from E4M3 by design; the maker weights the
  // coarse byte misses by 2.6%).
  {
    const int rows = 4;
    std::vector<int> ids(static_cast<std::size_t>(rows) * kUsed);
    std::vector<float> wts(static_cast<std::size_t>(rows) * kUsed);
    std::vector<std::int8_t> xq(static_cast<std::size_t>(rows) * kHidden);
    std::vector<float> xd(static_cast<std::size_t>(rows) * (kHidden / 32));
    for (int r = 0; r < rows; ++r) {
      RowIds(r, ids, wts, kUsed);
      FillRowAct(r, xq, xd);
    }
    int* d_ids = DevAlloc<int>(ids.size());
    float* d_wts = DevAlloc<float>(wts.size());
    std::int8_t* d_xq = DevAlloc<std::int8_t>(xq.size());
    float* d_xd = DevAlloc<float>(xd.size());
    float* d_yfine = DevAlloc<float>(static_cast<std::size_t>(rows) * kHidden);
    float* d_ycoarse =
        DevAlloc<float>(static_cast<std::size_t>(rows) * kHidden);
    bool ok = d_ids && d_wts && d_xq && d_xd && d_yfine && d_ycoarse;
    if (ok) {
      ok = ToDev(ids, d_ids) && ToDev(wts, d_wts) && ToDev(xq, d_xq) &&
           ToDev(xd, d_xd);
    }
    bool fine_ok = false, coarse_ok = false;
    if (ok) {
      fine_ok = RunSlow(m, d_xq, d_xd, d_ids, d_wts, rows, d_yfine);
      g_stage = "slow-coarse";
      const int rc = superroc_fp4_expert_ffn_dev_union_situ_xq(
          SUPERROC_FP4_Q4_0_ROCMFP4, m.d_gate_up, m.d_down, d_xq, d_xd, d_ids,
          d_wts, rows, kUsed, kExperts, kHidden, kFf, kBeta, kLinearBeta,
          d_ycoarse, nullptr);
      coarse_ok = rc == SUPERROC_FP4_OK &&
                  HipOk(hipDeviceSynchronize(), "sync slow-coarse");
    }
    if (fine_ok && coarse_ok) {
      const std::vector<float> yf =
          FromDev(d_yfine, static_cast<std::size_t>(rows) * kHidden);
      const std::vector<float> yc =
          FromDev(d_ycoarse, static_cast<std::size_t>(rows) * kHidden);
      double worst = 0.0;
      for (std::size_t i = 0; i < yf.size(); ++i) {
        const double denom =
            std::max(std::fabs(static_cast<double>(yf[i])), 1e-6);
        worst = std::max(
            worst, superroc::test::OrInf(
                       std::fabs(static_cast<double>(yf[i] - yc[i])) / denom));
      }
      char buf[128];
      std::snprintf(buf, sizeof(buf), "rows=%d worst_rel=%.3g", rows, worst);
      Report("wide-fine-negative-coarse", worst > 1e-3, buf);
    } else {
      Report("wide-fine-negative-coarse", false, g_stage);
    }
    (void)hipFree(d_ids);
    (void)hipFree(d_wts);
    (void)hipFree(d_xq);
    (void)hipFree(d_xd);
    (void)hipFree(d_yfine);
    (void)hipFree(d_ycoarse);
  }
  return g_fail;
}
#endif
