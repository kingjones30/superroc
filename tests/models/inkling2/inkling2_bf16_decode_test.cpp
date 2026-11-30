// Exactness: the BF16-shadow decode path is bit-identical to F32.
// Random F32 weights rounded to BF16 at the real shapes (control count 4,
// hidden 2304, rank 64; router 128 x 2304), random x / cur / message: the F32
// (SUPERROC_INK_BF16=0) and BF16 (unset) variants of the fused control (all
// its outputs) and of the router GEMV give memcmp-identical results (0
// differing bytes). Also: the shadow builder returns nullptr for a tensor
// with one non-BF16 element. Exit 0 pass, 1 fail, 77 no HIP device.
//
// Every device buffer is allocated up front and lives until main returns:
// the shadow cache is keyed by device pointer, so freeing a weight buffer
// and reallocating the same address mid-run would alias a stale entry.
// (Production weights are never freed; the engine additionally rebuilds a
// cache entry whose recorded size no longer matches.)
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
#include "src/models/inkling2/hip/inkling2_bf16_shadow.hpp"
#include "src/models/inkling2/hip/inkling2_ctrl_fused.hpp"
#include "src/models/inkling2/hip/inkling2_router_fused.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_bf16_decode_test built without HIP\n";
  return 1;
}
#else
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

// Round every element down to its BF16 value (keep the high 16 bits).
void RoundToBf16(std::vector<float>* v) {
  for (float& x : *v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    bits &= 0xFFFF0000u;
    std::memcpy(&x, &bits, sizeof(bits));
  }
}

void Fill(std::mt19937& rng, std::vector<float>* v, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& x : *v) {
    x = dist(rng);
  }
}

// memcmp of two float buffers: 0 differing bytes, else the first difference.
void CompareBytes(const char* cas, const std::vector<float>& got,
                  const std::vector<float>& ref) {
  bool pass = got.size() == ref.size();
  std::size_t diff = 0;
  std::size_t first = 0;
  if (pass) {
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
        if (diff == 0) {
          first = i;
        }
        ++diff;
      }
    }
    pass = diff == 0;
  }
  char nums[256];
  if (pass) {
    std::snprintf(nums, sizeof(nums), "diffbytes=0/%zu", got.size() * 4);
  } else if (got.size() != ref.size()) {
    std::snprintf(nums, sizeof(nums), "size %zu vs %zu", got.size(),
                  ref.size());
  } else {
    std::uint32_t a = 0, b = 0;
    std::memcpy(&a, &got[first], 4);
    std::memcpy(&b, &ref[first], 4);
    std::snprintf(nums, sizeof(nums),
                  "diffbytes=%zu/%zu first=%zu got=%08x ref=%08x", diff * 4,
                  got.size() * 4, first, a, b);
  }
  Report(cas, pass, nums);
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

constexpr std::uint32_t kCount = 4;
constexpr std::uint32_t kHidden = 2304;
constexpr std::uint32_t kRank = 64;
constexpr float kCtrlEps = 1e-6F;
constexpr std::uint32_t kGateExperts = 128;
constexpr std::uint32_t kGateK = 2304;
constexpr std::uint32_t kGateUsed = 8;
constexpr float kGateScale = 8.0F;
constexpr float kGateNormEps = 1.0e-20F;
constexpr std::size_t kShadowN = 8192;

// All device buffers for the whole run. Nothing is freed until main
// returns, so no device address is ever recycled (see file comment).
struct AllBufs {
  // Shadow checks.
  std::vector<float> h_exact;
  DevMem d_exact;
  std::vector<float> h_poisoned;
  DevMem d_poisoned;
  DevMem d_exact2;
  // Control: per-control weights + vectors, shared outputs.
  std::vector<std::vector<float>> h_cur;
  std::vector<std::vector<float>> h_msg;
  std::vector<std::vector<float>> h_down;
  std::vector<std::vector<float>> h_gain;
  std::vector<std::vector<float>> h_forget;
  std::vector<DevMem> d_cur;
  std::vector<DevMem> d_msg;
  std::vector<DevMem> d_down;
  std::vector<DevMem> d_gain;
  std::vector<DevMem> d_forget;
  DevMem d_pair;
  DevMem d_gate;
  DevMem d_gain_o;
  DevMem d_forget_o;
  // Router cases (128x2304 products-first, 32x512 serial, 8x100 scalar).
  struct RouterCase {
    std::uint32_t n_expert = 0;
    std::uint32_t k = 0;
    std::uint32_t n_used = 0;
    std::string tag;
    std::vector<float> h_x;
    std::vector<float> h_gate;
    std::vector<float> h_bias;
    DevMem d_x;
    DevMem d_gate;
    DevMem d_bias;
    DevMem d_ids;
    DevMem d_w;
    RouterCase() = default;
    RouterCase(std::uint32_t ne, std::uint32_t kk, std::uint32_t nu,
               const char* t)
        : n_expert(ne),
          k(kk),
          n_used(nu),
          tag(t),
          h_x(kk),
          h_gate(static_cast<std::size_t>(ne) * kk),
          h_bias(ne),
          d_x(h_x.size() * sizeof(float)),
          d_gate(h_gate.size() * sizeof(float)),
          d_bias(h_bias.size() * sizeof(float)),
          d_ids(nu * sizeof(int)),
          d_w(nu * sizeof(float)) {}
  };
  std::vector<RouterCase> routers;

  AllBufs()
      : h_exact(kShadowN),
        d_exact(kShadowN * sizeof(float)),
        h_poisoned(kShadowN),
        d_poisoned(kShadowN * sizeof(float)),
        d_exact2(kShadowN * sizeof(float)),
        h_cur(kCount, std::vector<float>(kHidden)),
        h_msg(kCount, std::vector<float>(kHidden)),
        h_down(kCount, std::vector<float>(static_cast<std::size_t>(kRank) *
                                          kHidden * 2)),
        h_gain(kCount,
               std::vector<float>(static_cast<std::size_t>(kHidden) * kRank)),
        h_forget(kCount,
                 std::vector<float>(static_cast<std::size_t>(kHidden) * kRank)),
        d_pair(kHidden * sizeof(float)),
        d_gate(kRank * sizeof(float)),
        d_gain_o(kHidden * sizeof(float)),
        d_forget_o(kHidden * sizeof(float)) {
    d_cur.reserve(kCount);
    d_msg.reserve(kCount);
    d_down.reserve(kCount);
    d_gain.reserve(kCount);
    d_forget.reserve(kCount);
    for (std::uint32_t c = 0; c < kCount; ++c) {
      d_cur.emplace_back(kHidden * sizeof(float));
      d_msg.emplace_back(kHidden * sizeof(float));
      d_down.emplace_back(h_down[c].size() * sizeof(float));
      d_gain.emplace_back(h_gain[c].size() * sizeof(float));
      d_forget.emplace_back(h_forget[c].size() * sizeof(float));
    }
  }
};

void FillAll(std::mt19937& rng, AllBufs* b) {
  Fill(rng, &b->h_exact, -2.0F, 2.0F);
  RoundToBf16(&b->h_exact);
  CopyHtoD(b->d_exact.p, b->h_exact);
  b->h_poisoned = b->h_exact;
  {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &b->h_poisoned[kShadowN / 2], 4);
    bits |= 0x1u;
    if ((bits & 0xFFFFu) == 0u) {
      bits |= 0x2u;
    }
    std::memcpy(&b->h_poisoned[kShadowN / 2], &bits, 4);
  }
  CopyHtoD(b->d_poisoned.p, b->h_poisoned);
  CopyHtoD(b->d_exact2.p, b->h_exact);
  for (std::uint32_t c = 0; c < kCount; ++c) {
    Fill(rng, &b->h_cur[c], -2.0F, 2.0F);
    Fill(rng, &b->h_msg[c], -2.0F, 2.0F);
    Fill(rng, &b->h_down[c], -0.25F, 0.25F);
    Fill(rng, &b->h_gain[c], -0.25F, 0.25F);
    Fill(rng, &b->h_forget[c], -0.25F, 0.25F);
    RoundToBf16(&b->h_down[c]);
    RoundToBf16(&b->h_gain[c]);
    RoundToBf16(&b->h_forget[c]);
    CopyHtoD(b->d_msg[c].p, b->h_msg[c]);
    CopyHtoD(b->d_down[c].p, b->h_down[c]);
    CopyHtoD(b->d_gain[c].p, b->h_gain[c]);
    CopyHtoD(b->d_forget[c].p, b->h_forget[c]);
  }
  const std::uint32_t ns[] = {128, 32, 8};
  const std::uint32_t ks[] = {2304, 512, 100};
  const std::uint32_t us[] = {8, 4, 2};
  const char* tags[] = {"128x2304", "32x512", "8x100"};
  for (int t = 0; t < 3; ++t) {
    b->routers.emplace_back(ns[t], ks[t], us[t], tags[t]);
    AllBufs::RouterCase& rc = b->routers.back();
    Fill(rng, &rc.h_x, -2.0F, 2.0F);
    Fill(rng, &rc.h_gate, -2.0F, 2.0F);
    Fill(rng, &rc.h_bias, -1.0F, 1.0F);
    RoundToBf16(&rc.h_gate);
    CopyHtoD(rc.d_x.p, rc.h_x);
    CopyHtoD(rc.d_gate.p, rc.h_gate);
    CopyHtoD(rc.d_bias.p, rc.h_bias);
  }
}

void RunShadowBuilder(AllBufs* b) {
  (void)::unsetenv("SUPERROC_INK_BF16");
  const std::uint16_t* shadow =
      superroc::hip::Inkling2Bf16Shadow(b->d_exact.p, kShadowN, nullptr);
  Report("shadow exact", shadow != nullptr,
         shadow != nullptr ? "non-null" : "null");
  if (shadow != nullptr) {
    std::vector<std::uint16_t> got(kShadowN);
    if (HipOk(
            hipMemcpy(got.data(), const_cast<std::uint16_t*>(shadow),
                      kShadowN * sizeof(std::uint16_t), hipMemcpyDeviceToHost),
            "copy shadow")) {
      bool ok = true;
      std::size_t first = 0;
      for (std::size_t i = 0; i < kShadowN; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &b->h_exact[i], 4);
        if (got[i] != static_cast<std::uint16_t>(bits >> 16)) {
          ok = false;
          first = i;
          break;
        }
      }
      char nums[128];
      if (ok) {
        std::snprintf(nums, sizeof(nums), "all %zu match", kShadowN);
      } else {
        std::snprintf(nums, sizeof(nums), "first=%zu", first);
      }
      Report("shadow exact contents", ok, nums);
    }
  }
  const std::uint16_t* bad_shadow =
      superroc::hip::Inkling2Bf16Shadow(b->d_poisoned.p, kShadowN, nullptr);
  Report("shadow poisoned", bad_shadow == nullptr,
         bad_shadow == nullptr ? "null" : "non-null");
  if (::setenv("SUPERROC_INK_BF16", "0", 1) != 0) {
    Report("shadow setenv", false, "setenv failed");
    return;
  }
  const std::uint16_t* off_shadow =
      superroc::hip::Inkling2Bf16Shadow(b->d_exact2.p, kShadowN, nullptr);
  (void)::unsetenv("SUPERROC_INK_BF16");
  Report("shadow env-off", off_shadow == nullptr,
         off_shadow == nullptr ? "null" : "non-null");
}

void RunControl(AllBufs* b) {
  std::vector<const float*> down_p(kCount);
  std::vector<const float*> gain_p(kCount);
  std::vector<const float*> forget_p(kCount);
  std::vector<float*> cur_p(kCount);
  std::vector<const float*> msg_p(kCount);
  for (std::uint32_t c = 0; c < kCount; ++c) {
    down_p[c] = static_cast<const float*>(b->d_down[c].p);
    gain_p[c] = static_cast<const float*>(b->d_gain[c].p);
    forget_p[c] = static_cast<const float*>(b->d_forget[c].p);
    cur_p[c] = static_cast<float*>(b->d_cur[c].p);
    msg_p[c] = static_cast<const float*>(b->d_msg[c].p);
  }
  auto run_once = [&]() {
    for (std::uint32_t c = 0; c < kCount; ++c) {
      CopyHtoD(b->d_cur[c].p, b->h_cur[c]);
    }
    superroc::hip::LaunchInkling2ControlFused(
        down_p.data(), gain_p.data(), forget_p.data(), cur_p.data(),
        msg_p.data(), kCount, static_cast<float*>(b->d_pair.p),
        static_cast<float*>(b->d_gate.p), static_cast<float*>(b->d_gain_o.p),
        static_cast<float*>(b->d_forget_o.p), kRank, kHidden, kCtrlEps,
        nullptr);
    return HipOk(hipDeviceSynchronize(), "sync control");
  };
  std::vector<std::vector<float>> outs_on(kCount + 4);
  std::vector<std::vector<float>> outs_off(kCount + 4);
  (void)::unsetenv("SUPERROC_INK_BF16");
  if (!run_once()) {
    return;
  }
  for (std::uint32_t c = 0; c < kCount; ++c) {
    outs_on[c] = CopyDtoH(static_cast<const float*>(b->d_cur[c].p), kHidden);
  }
  outs_on[kCount] = CopyDtoH(static_cast<const float*>(b->d_pair.p), kHidden);
  outs_on[kCount + 1] = CopyDtoH(static_cast<const float*>(b->d_gate.p), kRank);
  outs_on[kCount + 2] =
      CopyDtoH(static_cast<const float*>(b->d_gain_o.p), kHidden);
  outs_on[kCount + 3] =
      CopyDtoH(static_cast<const float*>(b->d_forget_o.p), kHidden);
  if (::setenv("SUPERROC_INK_BF16", "0", 1) != 0) {
    Report("ctrl setenv", false, "setenv failed");
    return;
  }
  if (!run_once()) {
    return;
  }
  for (std::uint32_t c = 0; c < kCount; ++c) {
    outs_off[c] = CopyDtoH(static_cast<const float*>(b->d_cur[c].p), kHidden);
  }
  outs_off[kCount] = CopyDtoH(static_cast<const float*>(b->d_pair.p), kHidden);
  outs_off[kCount + 1] =
      CopyDtoH(static_cast<const float*>(b->d_gate.p), kRank);
  outs_off[kCount + 2] =
      CopyDtoH(static_cast<const float*>(b->d_gain_o.p), kHidden);
  outs_off[kCount + 3] =
      CopyDtoH(static_cast<const float*>(b->d_forget_o.p), kHidden);
  (void)::unsetenv("SUPERROC_INK_BF16");
  const char* names[] = {"ctrl cur0", "ctrl cur1", "ctrl cur2", "ctrl cur3",
                         "ctrl pair", "ctrl gate", "ctrl gain", "ctrl forget"};
  for (std::size_t i = 0; i < 8; ++i) {
    CompareBytes(names[i], outs_on[i], outs_off[i]);
  }
}

void RunRouter(AllBufs::RouterCase* rc) {
  auto run_once = [&]() {
    superroc::hip::LaunchInkling2MoeRouteFused(
        static_cast<const float*>(rc->d_x.p),
        static_cast<const float*>(rc->d_gate.p),
        static_cast<const float*>(rc->d_bias.p), static_cast<int*>(rc->d_ids.p),
        static_cast<float*>(rc->d_w.p), rc->k, rc->n_expert, rc->n_used,
        kGateScale, kGateNormEps, nullptr);
    return HipOk(hipDeviceSynchronize(), "sync router");
  };
  std::vector<int> ids_on(rc->n_used), ids_off(rc->n_used);
  std::vector<float> w_on(rc->n_used), w_off(rc->n_used);
  (void)::unsetenv("SUPERROC_INK_BF16");
  if (!run_once()) {
    return;
  }
  if (!HipOk(hipMemcpy(ids_on.data(), rc->d_ids.p, rc->n_used * sizeof(int),
                       hipMemcpyDeviceToHost),
             "copy ids on") ||
      !HipOk(hipMemcpy(w_on.data(), rc->d_w.p, rc->n_used * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy w on")) {
    return;
  }
  if (::setenv("SUPERROC_INK_BF16", "0", 1) != 0) {
    Report("router setenv", false, "setenv failed");
    return;
  }
  if (!run_once()) {
    return;
  }
  if (!HipOk(hipMemcpy(ids_off.data(), rc->d_ids.p, rc->n_used * sizeof(int),
                       hipMemcpyDeviceToHost),
             "copy ids off") ||
      !HipOk(hipMemcpy(w_off.data(), rc->d_w.p, rc->n_used * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy w off")) {
    return;
  }
  (void)::unsetenv("SUPERROC_INK_BF16");
  const bool ids_same =
      std::memcmp(ids_on.data(), ids_off.data(), rc->n_used * sizeof(int)) == 0;
  char nums[160];
  const std::size_t id_diff = ids_same ? 0 : rc->n_used * sizeof(int);
  std::snprintf(nums, sizeof(nums), "diffbytes=%zu/%zu", id_diff,
                rc->n_used * sizeof(int));
  Report(std::string("router ") + rc->tag + " ids", ids_same, nums);
  CompareBytes((std::string("router ") + rc->tag + " weights").c_str(), w_on,
               w_off);
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_bf16_decode_test: no HIP device; skipping\n";
    return 77;
  }
  std::mt19937 rng(20261125);
  AllBufs bufs;
  FillAll(rng, &bufs);
  RunShadowBuilder(&bufs);
  RunControl(&bufs);
  for (auto& rc : bufs.routers) {
    RunRouter(&rc);
  }
  if (g_fail == 0) {
    std::cout << "inkling2_bf16_decode_test ALL PASS\n";
  }
  return g_fail;
}
#endif
