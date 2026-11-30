// QFOLD_ATTN unit check. The S4 attention producers (the S2 last-split
// epilogue and the wide combine) and the S6 head norm write the GENERIC Q8_1
// slot themselves, so their callers can skip the standalone quant launch.
// This test runs each producer on fixed-seed data, then runs the standalone
// superroc_fp4_quant_q8 kernel on the producer's float row and memcmp()s the
// two qs/ds slots byte for byte. The S6 case also memcmps RMSNormQ8Kernel's
// float output against RMSNormKernel's (the fold must not move the float).
// Exit 0 pass, 1 fail, 77 no HIP.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_qfold_attn_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

int g_fail = 0;

constexpr std::uint32_t kHeads = 24U;
constexpr std::uint32_t kKvHeads = 8U;
constexpr std::uint32_t kHeadDim = 128U;
constexpr std::uint32_t kAttn = kHeads * kHeadDim;
constexpr std::uint32_t kHidden = 2304U;
constexpr float kEps = 1e-6F;

// The GENERIC slot is the one the producers fold into; FFN_X is only the
// standalone quant's comparison target. Both stay on the default stream, so
// they live in the same slot set.
constexpr int kSlotFold = SUPERROC_FP4_Q8_SLOT_GENERIC;
constexpr int kSlotRef = SUPERROC_FP4_Q8_SLOT_FFN_X;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << " ("
            << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

void Report(const std::string& cas, bool pass, const std::string& numbers) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << ": " << numbers << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

// First differing byte of two host buffers, or -1 when identical.
long FirstDiff(const void* a, const void* b, std::size_t n) {
  const auto* pa = static_cast<const unsigned char*>(a);
  const auto* pb = static_cast<const unsigned char*>(b);
  for (std::size_t i = 0; i < n; ++i) {
    if (pa[i] != pb[i]) {
      return static_cast<long>(i);
    }
  }
  return -1;
}

// Copy a slot's qs/ds pair to host. Returns false on a HIP error.
bool ReadSlot(int slot, int k, std::vector<std::int8_t>& qs,
              std::vector<float>& ds) {
  int8_t* d_qs = nullptr;
  float* d_ds = nullptr;
  if (superroc_fp4_slot_map(slot, k, nullptr, &d_qs, &d_ds) != 0 ||
      d_qs == nullptr || d_ds == nullptr) {
    std::cerr << "FAIL slot_map slot=" << slot << " k=" << k << "\n";
    g_fail = 1;
    return false;
  }
  qs.assign(static_cast<std::size_t>(k), 0);
  ds.assign(static_cast<std::size_t>(k / 32), 0.0F);
  return HipOk(hipMemcpy(qs.data(), d_qs, static_cast<std::size_t>(k),
                         hipMemcpyDeviceToHost),
               "copy qs") &&
         HipOk(hipMemcpy(ds.data(), d_ds,
                         static_cast<std::size_t>(k / 32) * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ds");
}

// The S4 fold's bytes must equal the standalone quant of the same float row.
bool CheckSlots(const std::string& cas, int k) {
  std::vector<std::int8_t> qs_fold;
  std::vector<float> ds_fold;
  std::vector<std::int8_t> qs_ref;
  std::vector<float> ds_ref;
  if (!ReadSlot(kSlotFold, k, qs_fold, ds_fold) ||
      !ReadSlot(kSlotRef, k, qs_ref, ds_ref)) {
    return false;
  }
  const bool qsame =
      std::memcmp(qs_fold.data(), qs_ref.data(), qs_fold.size()) == 0;
  const bool dsame = std::memcmp(ds_fold.data(), ds_ref.data(),
                                 ds_fold.size() * sizeof(float)) == 0;
  const long qd =
      qsame ? -1 : FirstDiff(qs_fold.data(), qs_ref.data(), qs_fold.size());
  const long dd = dsame ? -1
                        : FirstDiff(ds_fold.data(), ds_ref.data(),
                                    ds_fold.size() * sizeof(float));
  char buf[160];
  std::snprintf(buf, sizeof(buf),
                "qs bytes=%zu first_diff=%ld; ds bytes=%zu first_diff=%ld",
                qs_fold.size(), qd, ds_fold.size() * sizeof(float), dd);
  const bool pass = qsame && dsame;
  Report(cas, pass, buf);
  return pass;
}

bool QuantStandalone(const float* d_x, int k) {
  const int rc = superroc_fp4_quant_q8(d_x, k, kSlotRef, nullptr);
  if (rc != 0) {
    std::cerr << "FAIL superroc_fp4_quant_q8 rc=" << rc << "\n";
    g_fail = 1;
    return false;
  }
  return true;
}

struct Buffers {
  float* q = nullptr;
  float* table = nullptr;
  float* scores = nullptr;
  float* out = nullptr;
  float* gate = nullptr;
  float* partials = nullptr;
  __half* kh = nullptr;
  __half* vh = nullptr;
};

void FreeBuffers(Buffers& b) {
  for (float* p : {b.q, b.table, b.scores, b.out, b.gate, b.partials}) {
    (void)hipFree(p);
  }
  (void)hipFree(b.kh);
  (void)hipFree(b.vh);
}

// One S4 producer case at (pos, plane_rows). `expect_s2` documents which
// producer the router should pick (the test's setenv below pins the knobs).
// Returns true when the launcher reported the fold AND the bytes matched.
bool RunS4Case(const std::string& cas, std::uint32_t pos,
               std::uint32_t plane_rows, bool expect_s2, std::mt19937& rng) {
  const std::uint32_t n_cells = pos + 1U;
  const std::uint32_t extent = plane_rows - 1U;
  const std::size_t plane_elems =
      static_cast<std::size_t>(kKvHeads) * plane_rows * kHeadDim;
  const std::size_t table_elems =
      static_cast<std::size_t>(extent + 1U) * kHeads;
  const std::size_t scores_elems =
      static_cast<std::size_t>(kHeads) * plane_rows;
  const std::size_t partials_elems =
      superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim);

  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> q(kAttn), table(table_elems), gate(kAttn);
  std::vector<__half> kh(plane_elems), vh(plane_elems);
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

  Buffers b;
  bool ok =
      HipOk(hipMalloc(&b.q, kAttn * sizeof(float)), "malloc q") &&
      HipOk(hipMalloc(&b.table, table_elems * sizeof(float)), "malloc table") &&
      HipOk(hipMalloc(&b.scores, scores_elems * sizeof(float)),
            "malloc scores") &&
      HipOk(hipMalloc(&b.out, kAttn * sizeof(float)), "malloc out") &&
      HipOk(hipMalloc(&b.gate, kAttn * sizeof(float)), "malloc gate") &&
      HipOk(hipMalloc(&b.partials, partials_elems * sizeof(float)),
            "malloc partials") &&
      HipOk(hipMalloc(&b.kh, plane_elems * sizeof(__half)), "malloc kh") &&
      HipOk(hipMalloc(&b.vh, plane_elems * sizeof(__half)), "malloc vh");
  if (ok) {
    ok = HipOk(hipMemcpy(b.q, q.data(), kAttn * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy q") &&
         HipOk(hipMemcpy(b.table, table.data(), table_elems * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy table") &&
         HipOk(hipMemcpy(b.gate, gate.data(), kAttn * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy gate") &&
         HipOk(hipMemcpy(b.kh, kh.data(), plane_elems * sizeof(__half),
                         hipMemcpyHostToDevice),
               "copy kh") &&
         HipOk(hipMemcpy(b.vh, vh.data(), plane_elems * sizeof(__half),
                         hipMemcpyHostToDevice),
               "copy vh");
  }
  bool folded = false;
  if (ok) {
    int8_t* fqs = nullptr;
    float* fds = nullptr;
    if (superroc_fp4_slot_map(kSlotFold, static_cast<int>(kAttn), nullptr, &fqs,
                              &fds) != 0 ||
        fqs == nullptr || fds == nullptr) {
      std::cerr << "FAIL " << cas << " slot_map\n";
      g_fail = 1;
      ok = false;
    }
    if (ok) {
      try {
        folded = superroc::hip::LaunchInkling2DecodeAttentionV2(
            b.q, b.kh, b.vh, b.table, b.scores, plane_rows, b.out, b.partials,
            kHeads, kKvHeads, kHeadDim, n_cells, plane_rows, 0U, pos, extent,
            nullptr, b.gate, fqs, fds);
      } catch (const std::exception& e) {
        std::cerr << "FAIL " << cas << " V2 threw: " << e.what() << "\n";
        g_fail = 1;
        ok = false;
      }
    }
    if (ok) {
      ok = HipOk(hipDeviceSynchronize(), "sync fold");
    }
    if (ok) {
      // The row of float bytes the producer just wrote.
      ok = QuantStandalone(b.out, static_cast<int>(kAttn)) &&
           HipOk(hipDeviceSynchronize(), "sync quant");
    }
  }
  if (ok) {
    const bool s2 = superroc::hip::Inkling2DattnV2UsesS2(n_cells, kHeadDim);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "n_cells=%u producer=%s folded=%d", n_cells,
                  s2 ? "S2" : "combine", folded ? 1 : 0);
    Report(cas + "-folded", folded && s2 == expect_s2, buf);
    CheckSlots(cas, static_cast<int>(kAttn));
  }
  FreeBuffers(b);
  return ok && folded;
}

bool RunS6Case(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> x(kHidden), w(kHidden);
  for (float& v : x)
    v = dist(rng);
  for (float& v : w)
    v = dist(rng) * 2.0F;

  float* d_x = nullptr;
  float* d_w = nullptr;
  float* d_ref = nullptr;
  float* d_q8 = nullptr;
  bool ok = HipOk(hipMalloc(&d_x, kHidden * sizeof(float)), "malloc x") &&
            HipOk(hipMalloc(&d_w, kHidden * sizeof(float)), "malloc w") &&
            HipOk(hipMalloc(&d_ref, kHidden * sizeof(float)), "malloc ref") &&
            HipOk(hipMalloc(&d_q8, kHidden * sizeof(float)), "malloc q8");
  int8_t* fqs = nullptr;
  float* fds = nullptr;
  ok = ok &&
       superroc_fp4_slot_map(kSlotFold, static_cast<int>(kHidden), nullptr,
                             &fqs, &fds) == 0 &&
       fqs != nullptr && fds != nullptr;
  if (ok) {
    ok = HipOk(hipMemcpy(d_x, x.data(), kHidden * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy x") &&
         HipOk(hipMemcpy(d_w, w.data(), kHidden * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy w");
  }
  std::vector<float> out_ref(kHidden), out_q8(kHidden);
  if (ok) {
    try {
      superroc::hip::LaunchRMSNorm(d_x, d_w, d_ref, kHidden, kEps, nullptr);
      superroc::hip::LaunchRMSNormQ8(d_x, d_w, d_q8, fqs, fds, kHidden, kEps,
                                     nullptr);
    } catch (const std::exception& e) {
      std::cerr << "FAIL S6 norm threw: " << e.what() << "\n";
      g_fail = 1;
      ok = false;
    }
  }
  if (ok) {
    ok = HipOk(hipDeviceSynchronize(), "sync norm") &&
         HipOk(hipMemcpy(out_ref.data(), d_ref, kHidden * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy ref") &&
         HipOk(hipMemcpy(out_q8.data(), d_q8, kHidden * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy q8 out");
  }
  if (ok) {
    const std::size_t fbytes =
        static_cast<std::size_t>(kHidden) * sizeof(float);
    const bool fsame = std::memcmp(out_ref.data(), out_q8.data(), fbytes) == 0;
    const long fd =
        fsame ? -1 : FirstDiff(out_ref.data(), out_q8.data(), fbytes);
    char buf[96];
    std::snprintf(buf, sizeof(buf), "float bytes=%zu first_diff=%ld", fbytes,
                  fd);
    Report("S6-norm-float", fsame, buf);
    ok = QuantStandalone(d_ref, static_cast<int>(kHidden)) &&
         HipOk(hipDeviceSynchronize(), "sync S6 quant");
  }
  if (ok) {
    CheckSlots("S6", static_cast<int>(kHidden));
  }
  (void)hipFree(d_x);
  (void)hipFree(d_w);
  (void)hipFree(d_ref);
  (void)hipFree(d_q8);
  return ok;
}

}  // namespace

int main() {
  // Pin the router knobs this check's producers need, regardless of the
  // caller's environment (all are read once, lazily, on first launch).
  (void)unsetenv("SUPERROC_INK_DATTN_PROBE");
  (void)unsetenv("SUPERROC_INK_DATTN_QKPAR");
  (void)unsetenv("SUPERROC_INK_DATTN_TILE64");
  (void)unsetenv("SUPERROC_INK_DATTN_S2");
  (void)unsetenv("SUPERROC_INK_DATTN_V5");
  (void)unsetenv("SUPERROC_INK_DATTN_V4");
  (void)unsetenv("SUPERROC_INK_DATTN_V6S");
  (void)unsetenv("SUPERROC_INK_DATTN_V6");
  // The wide combine is the S4 full-slot producer this check covers.
  (void)setenv("SUPERROC_INK_DATTN_COMBINE_WIDE", "1", 1);

  std::mt19937 rng(20261129U);
  // S4 S2 producer (swa slots): n_cells <= 1024.
  (void)RunS4Case("S4-S2", 63U, 1024U, /*expect_s2=*/true, rng);
  // S4 full-slot producer: n_cells > 1024 takes V6 + the wide combine.
  (void)RunS4Case("S4-combine", 2047U, 2048U, /*expect_s2=*/false, rng);
  // S6 head norm.
  (void)RunS6Case(rng);

  std::cout << (g_fail == 0 ? "PASS" : "FAIL") << " inkling2_qfold_attn_test\n";
  return g_fail == 0 ? 0 : 1;
}
#endif  // defined(ENGINE_ENABLE_HIP)
