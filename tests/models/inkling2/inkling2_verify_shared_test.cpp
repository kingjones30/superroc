// Verify-pass kernels against the paths they replace, bit for bit, on
// fixed-seed synthetic data (no model file):
//  - the plan-fed routed gate + up (superroc_ink_moe_wide_plan then
//    superroc_ink_moe_wide_gate_plan) against the self-planning gate + up
//    (superroc_ink_moe_wide_gate): hq and hd bytes, 1..8 rows, distinct
//    experts per row, an expert repeated across rows, and every row on
//    the same expert set; the self-planning kernel in its default form
//    (no pair table) and with SUPERROC_INK_MOE_GATE_LEAN=0 (a second CTest
//    entry), so both forms equal the plan-fed kernel and each other; eight
//    rows over 64 experts: 64 distinct, 64 pairs on one expert, drawn ids;
//  - the routed down (superroc_ink_moe_wide_down) against sums on the host,
//    one to eight pairs on an expert, and every pair against the same pair in
//    a pass of its own, bit for bit;
//  - the shared-tile rows attention (S2 and V6 forms) against one
//    LaunchInkling2DecodeAttentionV2 call per row at pos0 + r: out bytes,
//    2..8 rows, local (ring) and full-context visits, with and without the
//    gate epilogue. Rows whose split counts differ must be refused (no
//    launch), which is what sends production to the per-row path. The V6
//    form also runs over the int8 K/V shadow (both sides quantized by
//    LaunchInkling2FullKvQuantRows, the reference V2 calls and the shared
//    kernel on the shadow planes): the bytes must still match.
// The decode switches the production recipe sets are exported first.
// Exit 0 pass, 1 fail, 77 no HIP device.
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

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  std::cerr << "FAIL inkling2_verify_shared_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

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

template<typename T>
std::size_t DiffBytes(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size() || a.empty()) {
    return 1;
  }
  const auto* x = reinterpret_cast<const unsigned char*>(a.data());
  const auto* y = reinterpret_cast<const unsigned char*>(b.data());
  std::size_t diff = 0;
  for (std::size_t i = 0; i < a.size() * sizeof(T); ++i) {
    diff += x[i] != y[i] ? 1 : 0;
  }
  return diff;
}

// Optional float tolerance (read per comparison, not cached): when set and
// the attn byte compare fails, PASS requires out within atol of the
// reference AND the partials' m/o slots byte-identical — the exactness
// contract of the wave-per-row V6 form (only l's grouping moves).
float TestAtol() {
  const char* e = std::getenv("SUPERROC_INK_TEST_ATOL");
  if (e == nullptr || e[0] == '\0') {
    return 0.0F;
  }
  return static_cast<float>(std::atof(e));
}

// Optional float tolerance for the partials' o slots (read per comparison,
// not cached): the wave-per-row form keeps o bit-identical, so with this
// unset the tolerance mode below requires exactly that. The FUSED one-pass
// form rescales o online, so its runs set this too; m must stay
// byte-identical either way (order-free max of the same scores).
float TestPoAtol() {
  const char* e = std::getenv("SUPERROC_INK_TEST_POATOL");
  if (e == nullptr || e[0] == '\0') {
    return 0.0F;
  }
  return static_cast<float>(std::atof(e));
}

// ---- plan-fed gate + up ---------------------------------------------------

constexpr int kHidden = 2304;
constexpr int kFf = 1152;
constexpr std::size_t kRowBytes = 1296;  // one ROCmFP4 row of 2304 values
constexpr int kUsed = 8;
constexpr int kExperts = 16;
constexpr float kBeta = 4.0F;
constexpr float kLinearBeta = 25.0F;

void GateCase(std::mt19937& rng, const std::string& name, int rows,
              const std::vector<int>& ids, const std::uint8_t* d_w,
              int n_experts = kExperts) {
  std::uniform_int_distribution<int> qdist(-127, 127);
  std::uniform_real_distribution<float> sdist(0.001F, 0.02F);
  std::vector<std::int8_t> xq(static_cast<std::size_t>(rows) * kHidden);
  std::vector<float> xd(static_cast<std::size_t>(rows) * (kHidden / 32));
  for (auto& v : xq)
    v = static_cast<std::int8_t>(qdist(rng));
  for (auto& v : xd)
    v = sdist(rng);
  const std::size_t pairs = static_cast<std::size_t>(rows) * kUsed;
  const std::size_t hq_elems = pairs * kFf;
  const std::size_t hd_elems = pairs * (kFf / 32);
  int* d_ids = DevAlloc<int>(ids.size());
  int* d_plan = DevAlloc<int>(129 + 64 * 64);
  int* d_rc = DevAlloc<int>(1);
  std::int8_t* d_xq = DevAlloc<std::int8_t>(xq.size());
  float* d_xd = DevAlloc<float>(xd.size());
  std::int8_t* d_hq_a = DevAlloc<std::int8_t>(hq_elems);
  // Guard areas behind the outputs of the plan-fed kernel.
  constexpr std::size_t kGuard = 4096;
  std::int8_t* d_hq_b = DevAlloc<std::int8_t>(hq_elems + kGuard);
  float* d_hd_a = DevAlloc<float>(hd_elems);
  float* d_hd_b = DevAlloc<float>(hd_elems + kGuard);
  bool ok = d_ids && d_plan && d_rc && d_xq && d_xd && d_hq_a && d_hq_b &&
            d_hd_a && d_hd_b && ToDev(ids, d_ids) && ToDev(xq, d_xq) &&
            ToDev(xd, d_xd) &&
            ToDev(std::vector<std::int8_t>(hq_elems + kGuard, 0x5A), d_hq_b) &&
            ToDev(std::vector<float>(hd_elems + kGuard, -7.5F), d_hd_b);
  int rc_a = -1, rc_p = -1, rc_b = -1;
  if (ok) {
    rc_a = superroc_ink_moe_wide_gate(
        d_w, kRowBytes, d_ids, rows, d_xq, d_xd, d_hq_a, d_hd_a, kFf, kUsed,
        n_experts, kHidden, kBeta, kLinearBeta, d_rc, nullptr);
    rc_p = superroc_ink_moe_wide_plan(d_ids, rows, kUsed, n_experts, d_plan,
                                      d_rc, nullptr);
    rc_b = superroc_ink_moe_wide_gate_plan(
        d_w, kRowBytes, d_plan, rows, d_xq, d_xd, d_hq_b, d_hd_b, kFf, kUsed,
        kHidden, kBeta, kLinearBeta, SUPERROC_FP4_Q4_0_ROCMFP4, nullptr);
    ok = HipOk(hipDeviceSynchronize(), "sync gate");
  }
  std::size_t dq = 1, dd = 1;
  if (ok && rc_a == 0 && rc_p == 0 && rc_b == 0) {
    dq = DiffBytes(FromDev(d_hq_a, hq_elems), FromDev(d_hq_b, hq_elems));
    dd = DiffBytes(FromDev(d_hd_a, hd_elems), FromDev(d_hd_b, hd_elems));
    const std::vector<std::int8_t> hq = FromDev(d_hq_b, hq_elems + kGuard);
    const std::vector<float> hd = FromDev(d_hd_b, hd_elems + kGuard);
    for (std::size_t i = 0; i < kGuard; ++i) {
      dq += hq[hq_elems + i] != 0x5A;
      dd += hd[hd_elems + i] != -7.5F;
    }
  }
  Report("gate " + name + " rows=" + std::to_string(rows), dq == 0 && dd == 0,
         "rc=" + std::to_string(rc_a) + "/" + std::to_string(rc_p) + "/" +
             std::to_string(rc_b) + " hq diffbytes=" + std::to_string(dq) +
             " hd diffbytes=" + std::to_string(dd));
  (void)hipFree(d_ids);
  (void)hipFree(d_plan);
  (void)hipFree(d_rc);
  (void)hipFree(d_xq);
  (void)hipFree(d_xd);
  (void)hipFree(d_hq_a);
  (void)hipFree(d_hq_b);
  (void)hipFree(d_hd_a);
  (void)hipFree(d_hd_b);
}

void GateCases(std::mt19937& rng) {
  // Weight bytes kept below 0x78 so every scale byte decodes to a finite
  // value; the comparison is bit for bit either way.
  const std::size_t w_bytes =
      static_cast<std::size_t>(kExperts) * 2 * kFf * kRowBytes;
  std::vector<std::uint8_t> w(w_bytes);
  std::uniform_int_distribution<int> bdist(0, 0x77);
  for (auto& b : w)
    b = static_cast<std::uint8_t>(bdist(rng));
  std::uint8_t* d_w = DevAlloc<std::uint8_t>(w_bytes);
  if (d_w == nullptr || !ToDev(w, d_w)) {
    return;
  }
  for (int rows = 1; rows <= 8; ++rows) {
    // Distinct experts within each row, chosen at random.
    std::vector<int> ids;
    for (int r = 0; r < rows; ++r) {
      std::vector<int> pool(kExperts);
      for (int e = 0; e < kExperts; ++e)
        pool[e] = e;
      std::shuffle(pool.begin(), pool.end(), rng);
      ids.insert(ids.end(), pool.begin(), pool.begin() + kUsed);
    }
    GateCase(rng, "random", rows, ids, d_w);
    if (rows >= 2) {
      // One expert repeated in every row, the rest distinct.
      std::vector<int> rep = ids;
      for (int r = 0; r < rows; ++r) {
        bool has = false;
        for (int j = 0; j < kUsed; ++j)
          has = has || rep[r * kUsed + j] == 5;
        if (!has)
          rep[r * kUsed + (r % kUsed)] = 5;
      }
      GateCase(rng, "repeated", rows, rep, d_w);
      // Every row on the same expert set (in another order).
      std::vector<int> same;
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < kUsed; ++j)
          same.push_back((j * 3 + r) % kUsed);
      GateCase(rng, "same-set", rows, same, d_w);
    }
  }
  (void)hipFree(d_w);
  // Eight rows over 64 experts: every pair on its own expert (64 distinct),
  // all 64 pairs on one expert, and ids drawn with replacement.
  constexpr int kWide = 64;
  const std::size_t w64_bytes =
      static_cast<std::size_t>(kWide) * 2 * kFf * kRowBytes;
  std::vector<std::uint8_t> w64(w64_bytes);
  for (auto& b : w64)
    b = static_cast<std::uint8_t>(bdist(rng));
  std::uint8_t* d_w64 = DevAlloc<std::uint8_t>(w64_bytes);
  if (d_w64 == nullptr || !ToDev(w64, d_w64)) {
    return;
  }
  std::vector<int> disjoint(8 * kUsed), one(8 * kUsed, 3), drawn(8 * kUsed);
  std::uniform_int_distribution<int> edist(0, kWide - 1);
  for (int f = 0; f < 8 * kUsed; ++f) {
    disjoint[f] = (f * 37) % kWide;
    drawn[f] = edist(rng);
  }
  GateCase(rng, "64-distinct", 8, disjoint, d_w64, kWide);
  GateCase(rng, "64-pairs-one-expert", 8, one, d_w64, kWide);
  GateCase(rng, "drawn-with-replacement", 8, drawn, d_w64, kWide);
  (void)hipFree(d_w64);
}

// ---- routed down --------------------------------------------------------

constexpr std::size_t kDownRowBytes = 648;
constexpr int kDownExperts = 24;

// One output of the down step on the host: 36 blocks of 32 codes, one
// activation scale per block and one weight scale per half block.
float HostDown(const std::uint8_t* row, const std::int8_t* hq,
               const float* hd) {
  constexpr int kCodes[superroc::core::kFp4StepSetCount][16] = {
      {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10},
      {1, 3, 5, 7, 10, 12, 16, 20, -1, -3, -5, -7, -10, -12, -16, -20},
      {0, 1, 2, 3, 4, 5, 6, 8, 0, -1, -2, -3, -4, -5, -6, -8}};
  const int set = superroc::core::CurrentFp4Steps();
  const int* code = kCodes[set - 1];
  const auto scale = [set](std::uint8_t b) {
    const int ex = (b >> 3) & 15, m = b & 7;
    return std::ldexp(static_cast<float>(ex ? 8 | m : m),
                      (ex ? ex : 1) - (set == 1 ? 11 : 13));
  };
  double sum = 0;
  for (int b = 0; b < kFf / 32; ++b) {
    const std::uint8_t* w = row + 18 * b;
    int lo = 0, hi = 0;
    for (int j = 0; j < 16; ++j) {
      lo += code[w[j] & 15] * hq[32 * b + j];
      hi += code[w[j] >> 4] * hq[32 * b + 16 + j];
    }
    sum +=
        static_cast<double>(hd[b]) * (static_cast<double>(scale(w[16])) * lo +
                                      static_cast<double>(scale(w[17])) * hi);
  }
  return static_cast<float>(sum);
}

// Every pair's output next to the host's, and bit for bit the output the pair
// gets when it has the pass to itself, however many pairs share its expert.
void DownCases(std::mt19937& rng) {
  std::vector<std::uint8_t> w(kDownExperts * std::size_t{kHidden} *
                              kDownRowBytes);
  std::uniform_int_distribution<int> code(0, 255), scale(24, 71),
      act(-127, 127);
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = static_cast<std::uint8_t>(i % 18 < 16 ? code(rng) : scale(rng));
  std::uniform_real_distribution<float> step(0.001F, 0.02F);
  std::vector<std::int8_t> hq(std::size_t{64} * kFf);
  std::vector<float> hd(std::size_t{64} * (kFf / 32));
  for (auto& v : hq)
    v = static_cast<std::int8_t>(act(rng));
  for (auto& v : hd)
    v = step(rng);
  constexpr std::size_t kGuard = 4096;
  const std::size_t out = std::size_t{64} * kHidden;
  auto* d_w = DevAlloc<std::uint8_t>(w.size());
  auto* d_hq = DevAlloc<std::int8_t>(hq.size());
  auto* d_hd = DevAlloc<float>(hd.size());
  auto* d_out = DevAlloc<float>(out + kGuard);
  auto* d_plan = DevAlloc<int>(129 + 64 * 64);
  const bool ready = d_w && d_hq && d_hd && d_out && d_plan && ToDev(w, d_w) &&
                     ToDev(hq, d_hq) && ToDev(hd, d_hd);
  // Runs a pass over `experts` with their pairs and returns the output; what
  // no pair wrote keeps the fill value.
  const auto run = [&](const std::vector<int>& experts,
                       const std::vector<std::vector<int>>& pairs, int grid) {
    std::vector<int> plan(129 + 64 * 64, 0);
    plan[0] = static_cast<int>(experts.size());
    for (std::size_t d = 0; d < experts.size(); ++d) {
      plan[1 + d] = experts[d];
      plan[65 + d] = static_cast<int>(pairs[d].size());
      for (std::size_t c = 0; c < pairs[d].size(); ++c)
        plan[129 + d * 64 + c] = pairs[d][c];
    }
    const std::vector<float> fill(out + kGuard, -7.5F);
    if (!ToDev(plan, d_plan) || !ToDev(fill, d_out) ||
        superroc_ink_moe_wide_down(SUPERROC_FP4_Q4_0_ROCMFP4, d_w,
                                   kDownRowBytes, d_hq, d_hd, d_out, d_plan,
                                   grid, nullptr) != SUPERROC_FP4_OK ||
        !HipOk(hipDeviceSynchronize(), "sync down"))
      return std::vector<float>(out + kGuard, 0.F);
    return FromDev(d_out, out + kGuard);
  };
  // Grids of every kernel form: one row, up to four rows, more.
  for (const int grid : {8, 32, 64}) {
    bool host = ready, alone = ready, guard = ready;
    double worst = 0;
    std::vector<int> experts;
    std::vector<std::vector<int>> pairs;
    int next = 0;
    // One to eight pairs on an expert (one form takes four at a time).
    for (int d = 0; ready && d < 8 && next < grid; ++d) {
      experts.push_back((d * 5 + 3) % kDownExperts);
      pairs.emplace_back();
      const int count = grid == 8 ? 1 : std::min(d + 1, grid - next);
      for (int c = 0; c < count; ++c)
        pairs.back().push_back(next++);
    }
    if (ready) {
      const std::vector<float> all = run(experts, pairs, grid);
      for (std::size_t i = std::size_t(next) * kHidden; i < all.size(); ++i)
        guard = guard && all[i] == -7.5F;
      for (std::size_t d = 0; d < experts.size(); ++d) {
        for (const int f : pairs[d]) {
          const float* got = all.data() + std::size_t(f) * kHidden;
          const std::vector<float> one = run({experts[d]}, {{f}}, grid);
          alone =
              alone && std::memcmp(got, one.data() + std::size_t(f) * kHidden,
                                   kHidden * sizeof(float)) == 0;
          const std::uint8_t* rows =
              w.data() + experts[d] * std::size_t{kHidden} * kDownRowBytes;
          double err = 0, size = 0;
          for (int j = 0; j < kHidden; ++j) {
            const double want = HostDown(
                rows + j * kDownRowBytes, hq.data() + std::size_t(f) * kFf,
                hd.data() + std::size_t(f) * (kFf / 32));
            err = std::max(err, OrInf(std::abs(want - got[j])));
            size = std::max(size, std::abs(want));
          }
          worst = std::max(worst, OrInf(err / size));
        }
      }
      host = worst < 1e-5;
    }
    Report("down grid=" + std::to_string(grid), host && alone && guard,
           "worst=" + std::to_string(worst) + " alone=" +
               std::to_string(alone) + " guard=" + std::to_string(guard));
  }
  for (void* p : {static_cast<void*>(d_w), static_cast<void*>(d_hq),
                  static_cast<void*>(d_hd), static_cast<void*>(d_out),
                  static_cast<void*>(d_plan)})
    (void)hipFree(p);
}

// ---- shared-tile rows attention -----------------------------------------

constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKv = 8;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kExtent = 1024;
constexpr std::uint32_t kWindow = 1024;

enum class Form { kS2, kV6 };

void AttnCase(std::mt19937& rng, const std::string& name, Form form, bool ring,
              std::uint32_t plane_rows, std::uint32_t pos0, std::uint32_t rows,
              bool with_gate, bool expect_refused, bool kv8 = false) {
  const std::size_t qw = static_cast<std::size_t>(kHeads) * kDim;
  const std::size_t tw = static_cast<std::size_t>(kExtent + 1) * kHeads;
  const std::uint32_t scores_stride = plane_rows;
  const std::size_t sw = static_cast<std::size_t>(kHeads) * scores_stride;
  const std::size_t pw =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kDim);
  const std::size_t plane = static_cast<std::size_t>(kKv) * plane_rows * kDim;
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(qw * rows), table(tw * rows), gate(qw * rows);
  std::vector<__half> kh(plane), vh(plane);
  for (float& v : q)
    v = dist(rng);
  for (float& v : table)
    v = dist(rng);
  for (float& v : gate)
    v = dist(rng);
  for (__half& v : kh)
    v = __float2half(dist(rng));
  for (__half& v : vh)
    v = __float2half(dist(rng));
  float* d_q = DevAlloc<float>(q.size());
  float* d_t = DevAlloc<float>(table.size());
  float* d_g = DevAlloc<float>(gate.size());
  __half* d_k = DevAlloc<__half>(plane);
  __half* d_v = DevAlloc<__half>(plane);
  // KV8 arm: the int8 shadow of the planes plus the [head][row] scales,
  // quantized by the production catch-up kernel over the whole plane.
  std::int8_t* d_k8 = kv8 ? DevAlloc<std::int8_t>(plane) : nullptr;
  std::int8_t* d_v8 = kv8 ? DevAlloc<std::int8_t>(plane) : nullptr;
  const std::size_t scales = static_cast<std::size_t>(kKv) * plane_rows;
  float* d_k8s = kv8 ? DevAlloc<float>(scales) : nullptr;
  float* d_v8s = kv8 ? DevAlloc<float>(scales) : nullptr;
  float* d_sa = DevAlloc<float>(sw * rows);
  float* d_sb = DevAlloc<float>(sw * rows);
  float* d_oa = DevAlloc<float>(qw * rows);
  float* d_ob = DevAlloc<float>(qw * rows);
  float* d_pa = DevAlloc<float>(pw * rows);
  float* d_pb = DevAlloc<float>(pw * rows);
  bool ok = d_q && d_t && d_g && d_k && d_v && d_sa && d_sb && d_oa && d_ob &&
            d_pa && d_pb && (!kv8 || (d_k8 && d_v8 && d_k8s && d_v8s)) &&
            ToDev(q, d_q) && ToDev(table, d_t) && ToDev(gate, d_g) &&
            ToDev(kh, d_k) && ToDev(vh, d_v);
  bool ran = false;
  if (ok && kv8) {
    superroc::hip::LaunchInkling2FullKvQuantRows(d_k, d_v, d_k8, d_v8, d_k8s,
                                                 d_v8s, kKv, kDim, plane_rows,
                                                 0, plane_rows, nullptr);
    ok = HipOk(hipDeviceSynchronize(), "kv8 quant");
  }
  if (ok) {
    try {
      // Reference: one V2 call per row at its own position. The kv8 arm
      // hands both sides the same int8 shadow: the reference routes the
      // int8 V6 kernel, so the shared-rows kernel's int8 variant must
      // match it bit for bit.
      for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t pos = pos0 + r;
        const std::uint32_t n_cells =
            ring ? (pos + 1 < kWindow ? pos + 1 : kWindow)
                 : (pos + 1 < plane_rows ? pos + 1 : plane_rows);
        (void)superroc::hip::LaunchInkling2DecodeAttentionV2(
            d_q + r * qw, d_k, d_v, d_t + r * tw, d_sa + r * sw, scores_stride,
            d_oa + r * qw, d_pa + r * pw, kHeads, kKv, kDim, n_cells,
            plane_rows, ring ? 1U : 0U, pos, kExtent, nullptr,
            with_gate ? d_g + r * qw : nullptr, nullptr, nullptr,
            kv8 ? d_k8 : nullptr, kv8 ? d_v8 : nullptr, kv8 ? d_k8s : nullptr,
            kv8 ? d_v8s : nullptr);
      }
      const float* g = with_gate ? d_g : nullptr;
      if (form == Form::kS2) {
        ran = superroc::hip::LaunchInkling2DecodeAttentionS2SharedRows(
            d_q, qw, d_k, d_v, d_t, tw, d_sb, scores_stride, sw, d_ob, qw, d_pb,
            pw, kHeads, kKv, kDim, plane_rows, ring ? kWindow : plane_rows,
            pos0, kExtent, rows, nullptr, g, qw);
      } else {
        ran = superroc::hip::LaunchInkling2DecodeAttentionV6SharedRows(
            d_q, qw, d_k, d_v, d_t, tw, d_sb, scores_stride, sw, d_ob, qw, d_pb,
            pw, kHeads, kKv, kDim, plane_rows, pos0, kExtent, rows, nullptr, g,
            qw, kv8 ? d_k8 : nullptr, kv8 ? d_v8 : nullptr,
            kv8 ? d_k8s : nullptr, kv8 ? d_v8s : nullptr);
      }
    } catch (const std::exception& e) {
      std::cerr << "FAIL " << name << " threw: " << e.what() << "\n";
      ok = false;
    }
    ok = ok && HipOk(hipDeviceSynchronize(), "sync attn");
  }
  const std::string cas = "attn " + name + " rows=" + std::to_string(rows) +
                          " pos0=" + std::to_string(pos0) +
                          (with_gate ? " gate" : "");
  if (!ok) {
    Report(cas, false, "launch failed");
  } else if (expect_refused) {
    Report(cas, !ran, ran ? "launched (expected a refusal)" : "refused");
  } else if (!ran) {
    Report(cas, false, "refused (expected a launch)");
  } else {
    const std::vector<float> oa = FromDev(d_oa, qw * rows);
    const std::vector<float> ob = FromDev(d_ob, qw * rows);
    const std::size_t diff = DiffBytes(oa, ob);
    if (diff == 0) {
      Report(cas, true, "out diffbytes=0");
    } else if (TestAtol() <= 0.0F) {
      Report(cas, false, "out diffbytes=" + std::to_string(diff));
    } else {
      // Tolerance mode (SUPERROC_INK_TEST_ATOL): the wave-per-row form keeps
      // m and the o vectors bit-identical (same WMMA chains, order-free
      // max), so only the l slots of the partials may differ, by rounding;
      // out must sit within atol of the reference. The fused one-pass form
      // (SUPERROC_INK_TEST_POATOL set) additionally rescales o online, so
      // its o slots may differ too and must sit within poatol; m stays
      // byte-identical either way. Partials layout per (head, split):
      // [m, l, o x dim].
      float mx = 0.0F;
      for (std::size_t i = 0; i < oa.size(); ++i) {
        mx = std::max(mx, OrInf(std::fabs(oa[i] - ob[i])));
      }
      const std::vector<float> pa = FromDev(d_pa, pw * rows);
      const std::vector<float> pb = FromDev(d_pb, pw * rows);
      const std::size_t slot = static_cast<std::size_t>(kDim) + 2;
      std::size_t m_diff = 0;
      std::size_t o_diff = 0;
      std::size_t l_diff = 0;
      float o_maxabs = 0.0F;
      for (std::size_t i = 0; i < pa.size(); ++i) {
        if (pa[i] != pb[i]) {
          const std::size_t s = i % slot;
          if (s == 1) {
            ++l_diff;
          } else if (s == 0) {
            ++m_diff;
          } else {
            ++o_diff;
            o_maxabs = std::max(o_maxabs, OrInf(std::fabs(pa[i] - pb[i])));
          }
        }
      }
      const bool o_ok =
          o_diff == 0 || (TestPoAtol() > 0.0F && o_maxabs <= TestPoAtol());
      Report(cas, mx <= TestAtol() && m_diff == 0 && o_ok,
             "out diffbytes=" + std::to_string(diff) + " maxabs=" +
                 std::to_string(mx) + " m_diff=" + std::to_string(m_diff) +
                 " o_diff=" + std::to_string(o_diff) +
                 " o_maxabs=" + std::to_string(o_maxabs) +
                 " l_diff=" + std::to_string(l_diff));
    }
  }
  for (void* p : {static_cast<void*>(d_q), static_cast<void*>(d_t),
                  static_cast<void*>(d_g), static_cast<void*>(d_k),
                  static_cast<void*>(d_v), static_cast<void*>(d_k8),
                  static_cast<void*>(d_v8), static_cast<void*>(d_k8s),
                  static_cast<void*>(d_v8s), static_cast<void*>(d_sa),
                  static_cast<void*>(d_sb), static_cast<void*>(d_oa),
                  static_cast<void*>(d_ob), static_cast<void*>(d_pa),
                  static_cast<void*>(d_pb)}) {
    (void)hipFree(p);
  }
}

void AttnCases(std::mt19937& rng) {
  const std::uint32_t local_rows = kWindow + 2048;  // window + one chunk
  for (std::uint32_t rows = 2; rows <= 8; ++rows) {
    for (int g = 0; g < 2; ++g) {
      const bool gate = g == 1;
      // Local visit past the window: every row sees 1024 cells.
      AttnCase(rng, "s2-local", Form::kS2, true, local_rows, 5000, rows, gate,
               false);
      // Local visit inside the first window, ring not yet wrapped.
      AttnCase(rng, "s2-local-early", Form::kS2, true, local_rows, 200, rows,
               gate, false);
      // Full-context visit at or below 1024 cells.
      AttnCase(rng, "s2-full", Form::kS2, false, 4096, 101, rows, gate, false);
      // Full-context visit past 1024 cells.
      AttnCase(rng, "v6-full", Form::kV6, false, 4096, 2001, rows, gate, false);
      // Full-context visit past 1024 cells over the int8 shadow: the
      // reference V2 calls and the shared-rows kernel both read the
      // shadow, so the bytes must still match.
      AttnCase(rng, "v6-full-kv8", Form::kV6, false, 4096, 2001, rows, gate,
               false, true);
    }
  }
  // Rows whose split counts differ: the one-pass form serves them where the
  // window form cannot (S2), the ring-free form refuses them.
  const char* one_pass = std::getenv("SUPERROC_INK_WINDOW_ONEPASS");
  const bool refused = one_pass != nullptr && std::strcmp(one_pass, "0") == 0;
  AttnCase(rng, "s2-split-edge", Form::kS2, false, 4096, 62, 4, false, refused);
  AttnCase(rng, "v6-split-edge", Form::kV6, false, 8192, 2046, 4, false, true);
  AttnCase(rng, "s2-split-edge", Form::kS2, false, 4096, 62, 8, false, refused);
  AttnCase(rng, "v6-split-edge", Form::kV6, false, 8192, 2046, 8, false, true);
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "inkling2_verify_shared_test: no HIP device; skipping\n";
    return 77;
  }
  // The decode switches of the production recipe (read once on first use).
  (void)::setenv("SUPERROC_INK_DATTN_QKPAR", "1", 0);
  (void)::setenv("SUPERROC_INK_DATTN_SWZ", "1", 0);
  (void)::setenv("SUPERROC_INK_DECODE_KFAST", "1", 0);
  (void)::setenv("SUPERROC_INK_DATTN_COMBINE_WIDE", "1", 0);
  std::mt19937 rng(20261206);
  GateCases(rng);
  DownCases(rng);
  AttnCases(rng);
  std::cout << (g_fail == 0 ? "PASS" : "FAIL")
            << " inkling2-verify-shared-test\n";
  return g_fail == 0 ? 0 : 1;
}
#endif
