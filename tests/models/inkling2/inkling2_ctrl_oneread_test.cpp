// The one-read control down (SUPERROC_INK_CTRL_ONEREAD) against the
// two-read matrix-unit kernel it replaces: same inputs, output buffers
// pre-filled with different bytes, gate_ranked [n][64] compared word for
// word; the rows past n must keep their fill bytes. Real shapes (hidden
// 2304, rank 64, down [64][4608]); n covers a partial 16-row block, exact
// blocks and a full 4096-row pass; one input set carries zeros, -0.0, huge
// values, +-inf and NaN rows. A last case sets SUPERROC_INK_CTRL_ONEREAD=1 and
// runs the production launcher. Also prints the time of both forms at n = 4096
// (alternating order, information only). Exit 0 pass, 1 fail, 77 no device.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_prefill.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::fprintf(stderr, "FAIL inkling2_ctrl_oneread_test built without HIP\n");
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kHidden = 2304;
constexpr std::uint32_t kRank = 64;
constexpr std::uint32_t kK2 = 2 * kHidden;
constexpr std::uint32_t kMaxN = 4096;
int g_fail = 0;

bool Ok(hipError_t e, const char* what) {
  if (e == hipSuccess) {
    return true;
  }
  std::printf("FAIL hip %s: %s\n", what, hipGetErrorString(e));
  g_fail = 1;
  return false;
}

std::uint64_t Fnv(const std::vector<std::uint32_t>& w) {
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint32_t x : w) {
    h = (h ^ x) * 1099511628211ULL;
  }
  return h;
}

// Runs one form (form 2 = the production launcher) on a buffer filled with
// `fill`; returns the first n rows, or an empty vector after a HIP error or
// when a row past n lost its fill bytes.
std::vector<std::uint32_t> Run(const float* d_cur, const float* d_msg,
                               const void* d_down16, float* d_out,
                               std::uint32_t n, int form, std::uint8_t fill) {
  const std::size_t words = static_cast<std::size_t>(kMaxN) * kRank;
  std::vector<std::uint32_t> all(words);
  if (!Ok(hipMemset(d_out, fill, words * 4), "memset")) {
    return {};
  }
  if (form == 2) {
    superroc::hip::LaunchPrefillControlDownMma(d_cur, d_msg, d_down16, d_out, n,
                                               kHidden, nullptr);
  } else {
    superroc::hip::LaunchPrefillControlDownMmaForm(
        d_cur, d_msg, d_down16, d_out, n, form == 1, nullptr);
  }
  if (!Ok(hipDeviceSynchronize(), "sync") ||
      !Ok(hipMemcpy(all.data(), d_out, words * 4, hipMemcpyDeviceToHost),
          "copy out")) {
    return {};
  }
  std::uint32_t canary = 0;
  std::memset(&canary, fill, 4);
  const std::size_t used = static_cast<std::size_t>(n) * kRank;
  for (std::size_t i = used; i < words; ++i) {
    if (all[i] != canary) {
      std::printf("FAIL form %d n %u: word %zu past the last row written\n",
                  form, n, i);
      g_fail = 1;
      return {};
    }
  }
  all.resize(used);
  return all;
}

// Word-for-word compare; an empty side (failed run) is a failure.
bool Same(const std::vector<std::uint32_t>& a,
          const std::vector<std::uint32_t>& b, const char* what, int set,
          std::uint32_t n) {
  const std::size_t want = static_cast<std::size_t>(n) * kRank;
  if (a.size() != want || b.size() != want) {
    std::printf("FAIL %s set %d n %u: a run failed\n", what, set, n);
    g_fail = 1;
    return false;
  }
  std::size_t diff = 0;
  std::size_t first = want;
  for (std::size_t i = 0; i < want; ++i) {
    if (a[i] != b[i]) {
      if (first == want) {
        first = i;
      }
      ++diff;
    }
  }
  if (diff != 0) {
    g_fail = 1;
    std::printf(
        "FAIL %s set %d n %u: %zu of %zu words differ, first %zu: "
        "%08x vs %08x\n",
        what, set, n, diff, want, first, a[first], b[first]);
    return false;
  }
  std::printf("PASS %s set %d n %u: %zu words identical, hash %016llx\n", what,
              set, n, want, static_cast<unsigned long long>(Fnv(a)));
  return true;
}

}  // namespace

int main() {
  int dev = 0;
  if (hipGetDeviceCount(&dev) != hipSuccess || dev == 0) {
    std::printf("SKIP no HIP device\n");
    return 77;
  }
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> act(-2.0F, 2.0F);
  std::uniform_real_distribution<float> wgt(-0.025F, 0.025F);
  std::vector<float> down(static_cast<std::size_t>(kRank) * kK2);
  for (float& x : down) {
    x = wgt(rng);
  }
  const std::size_t act_elems = static_cast<std::size_t>(kMaxN) * kHidden;
  float* d_cur = nullptr;
  float* d_msg = nullptr;
  float* d_down = nullptr;
  float* d_out = nullptr;
  if (!Ok(hipMalloc(&d_cur, act_elems * 4), "malloc cur") ||
      !Ok(hipMalloc(&d_msg, act_elems * 4), "malloc msg") ||
      !Ok(hipMalloc(&d_down, down.size() * 4), "malloc down") ||
      !Ok(hipMalloc(&d_out, static_cast<std::size_t>(kMaxN) * kRank * 4),
          "malloc out") ||
      !Ok(hipMemcpy(d_down, down.data(), down.size() * 4,
                    hipMemcpyHostToDevice),
          "copy down")) {
    return 1;
  }
  const void* d_down16 =
      superroc::hip::Inkling2CtrlWeightF16(d_down, down.size(), nullptr);
  if (d_down16 == nullptr || !Ok(hipDeviceSynchronize(), "f16 copy")) {
    std::printf("FAIL no F16 down copy\n");
    return 1;
  }
  int cases = 0;
  for (int set = 0; set < 2; ++set) {
    std::vector<float> cur(act_elems);
    std::vector<float> msg(act_elems);
    for (float& x : cur) {
      x = act(rng);
    }
    for (float& x : msg) {
      x = act(rng);
    }
    if (set == 1) {
      // Row 3: all +0; row 5: all -0.0; row 6: huge; row 9: one +inf in
      // cur; row 12: one NaN in msg; row 17: -inf in msg; scattered -0.0.
      for (std::uint32_t k = 0; k < kHidden; ++k) {
        cur[3 * kHidden + k] = 0.0F;
        msg[3 * kHidden + k] = 0.0F;
        cur[5 * kHidden + k] = -0.0F;
        msg[5 * kHidden + k] = -0.0F;
        cur[6 * kHidden + k] = 1.0e18F * act(rng);
      }
      cur[9 * kHidden + 100] = INFINITY;
      msg[12 * kHidden + 2000] = NAN;
      msg[17 * kHidden + 7] = -INFINITY;
      for (std::size_t i = 0; i < act_elems; i += 97) {
        cur[i] = -0.0F;
      }
    }
    if (!Ok(hipMemcpy(d_cur, cur.data(), act_elems * 4, hipMemcpyHostToDevice),
            "copy cur") ||
        !Ok(hipMemcpy(d_msg, msg.data(), act_elems * 4, hipMemcpyHostToDevice),
            "copy msg")) {
      return 1;
    }
    const std::uint32_t ns[] = {1, 2, 15, 16, 17, 37, 1000, 2048, 4093, 4096};
    for (std::uint32_t n : ns) {
      const auto a = Run(d_cur, d_msg, d_down16, d_out, n, 0, 0x5A);
      const auto b = Run(d_cur, d_msg, d_down16, d_out, n, 1, 0xC3);
      ++cases;
      (void)Same(a, b, "two-read vs one-read", set, n);
    }
    if (set == 1) {
      // The switch, end to end: the production launcher reads it once.
      setenv("SUPERROC_INK_CTRL_ONEREAD", "1", 1);
      for (std::uint32_t n : {37u, 4096u}) {
        const auto a = Run(d_cur, d_msg, d_down16, d_out, n, 0, 0x5A);
        const auto c = Run(d_cur, d_msg, d_down16, d_out, n, 2, 0x3C);
        ++cases;
        (void)Same(a, c, "two-read vs launcher with switch", set, n);
      }
    }
  }
  // Timing (information only): forms in the order two, one, one, two,
  // 20 launches each after 3 warm-up launches; mean per form.
  hipEvent_t e0;
  hipEvent_t e1;
  if (Ok(hipEventCreate(&e0), "event") && Ok(hipEventCreate(&e1), "event")) {
    const int order[] = {0, 1, 1, 0};
    float total[2] = {0.0F, 0.0F};
    for (int form : order) {
      for (int w = 0; w < 3; ++w) {
        superroc::hip::LaunchPrefillControlDownMmaForm(
            d_cur, d_msg, d_down16, d_out, kMaxN, form == 1, nullptr);
      }
      (void)hipEventRecord(e0, nullptr);
      for (int rep = 0; rep < 20; ++rep) {
        superroc::hip::LaunchPrefillControlDownMmaForm(
            d_cur, d_msg, d_down16, d_out, kMaxN, form == 1, nullptr);
      }
      (void)hipEventRecord(e1, nullptr);
      (void)hipEventSynchronize(e1);
      float ms = 0.0F;
      (void)hipEventElapsedTime(&ms, e0, e1);
      total[form] += ms;
    }
    std::printf("TIME two-read n 4096: %.1f us per launch\n",
                1000.0F * total[0] / 40.0F);
    std::printf("TIME one-read n 4096: %.1f us per launch\n",
                1000.0F * total[1] / 40.0F);
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
  }
  (void)hipFree(d_cur);
  (void)hipFree(d_msg);
  (void)hipFree(d_down);
  (void)hipFree(d_out);
  std::printf("%s %d cases\n", g_fail ? "FAIL" : "ALL PASS", cases);
  return g_fail;
}
#endif
