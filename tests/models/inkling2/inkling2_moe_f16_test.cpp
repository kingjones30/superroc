// F16 routed gate/up hook vs today's W8A8 gate/up inside the Inkling
// MoE (superroc_fp4_moe_prefill_situ vs _ex with InkMoeGateUpF16). No model
// file: fixed-seed random type-100 gate_up/down stacks in the merged layout,
// x in [-2,2], skewed routing (70 % of slots on 16 experts), n in
// {1,37,512,2048} at TR 16, 48, 64. PASS iff relL2(y_new, y_old) <= 1e-2 for
// every case (a wrong position map gives ~1). One line per case with relL2 and
// max abs. Plus the down hook (gate/up + InkMoeDownF16 vs the old int8 path,
// relL2 <= 1.2e-2 per case: the old path rounds the activations to 8 bits,
// which is 0.0095 to 0.0103 of the result, most with the third set of steps)
// and a direct weighted-gather check against a CPU loop (exact, bit for bit).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/inkling2/hip/inkling2_prefill.hpp"
#include "tests/testing/step_set.hpp"

namespace {

int g_failures = 0;

#define T_REQUIRE_HIP(e)                                     \
  do {                                                       \
    const hipError_t _e = (e);                               \
    if (_e != hipSuccess) {                                  \
      std::printf("FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                  hipGetErrorString(_e));                    \
      return 1;                                              \
    }                                                        \
  } while (0)

#define T_EXPECT(cond, msg)                                    \
  do {                                                         \
    if (!(cond)) {                                             \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
      ++g_failures;                                            \
      return 1;                                                \
    }                                                          \
  } while (0)

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

constexpr int kK = 2304;
constexpr int kNFf = 1152;
constexpr int kM2 = 2 * 1152;
constexpr int kNExpert = 128;
constexpr int kNUsed = 8;
constexpr int kQtype = SUPERROC_FP4_Q4_0_ROCMFP4;  // 100
constexpr float kBeta = 4.0f;
constexpr float kLb = 25.0f;
constexpr int kNMax = 2048;

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  const int n_expert = kNExpert;
  const std::size_t rb_gu = superroc_fp4_row_bytes(kQtype, kK);
  const std::size_t rb_dn = superroc_fp4_row_bytes(kQtype, kNFf);
  if (rb_gu == 0 || rb_dn == 0) {
    std::printf("FAIL row_bytes gu=%zu dn=%zu\n", rb_gu, rb_dn);
    return 1;
  }
  const std::size_t gu_bytes = static_cast<std::size_t>(n_expert) * kM2 * rb_gu;
  const std::size_t dn_bytes = static_cast<std::size_t>(n_expert) * kK * rb_dn;
  const std::size_t slots_max = static_cast<std::size_t>(kNMax) * kNUsed;
  const std::size_t x_max = static_cast<std::size_t>(kNMax) * kK;
  const std::size_t y_max = x_max;

  std::vector<std::uint8_t> gu_h(gu_bytes);
  std::vector<std::uint8_t> dn_h(dn_bytes);
  std::uint32_t seed = 0x9E3779B9u;
  for (std::uint8_t& b : gu_h) {
    b = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFFu);
  }
  for (std::uint8_t& b : dn_h) {
    b = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFFu);
  }
  // Sane scales: random code bytes carry arbitrary ue4m3 scales (up to 2400)
  // that saturate SITU and amplify int8-vs-F16 GU diffs ~15x, hiding map
  // errors behind saturation noise. Pin every 32-element block's two scales
  // to 0x10 (2^-6): |w| <= 10/64, GU O(1-10), SITU in its active regime, so
  // the test measures map correctness (a wrong map still gives relL2 ~ 1).
  // Type-100 block = 16 code bytes + 2 scale bytes (halves 0..15, 16..31).
  auto pin_scales = [&](std::vector<std::uint8_t>& w, std::size_t rows,
                        std::size_t blocks_per_row) {
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t b = 0; b < blocks_per_row; ++b) {
        std::uint8_t* blk = w.data() + (r * blocks_per_row + b) * 18u;
        blk[16] = 0x10;
        blk[17] = 0x10;
      }
    }
  };
  pin_scales(gu_h, static_cast<std::size_t>(n_expert) * kM2,
             static_cast<std::size_t>(kK) / 32);
  pin_scales(dn_h, static_cast<std::size_t>(n_expert) * kK,
             static_cast<std::size_t>(kNFf) / 32);

  std::uint8_t* d_gu = nullptr;
  std::uint8_t* d_dn = nullptr;
  int* d_ids = nullptr;
  float* d_wts = nullptr;
  float* d_x = nullptr;
  float* d_y_old = nullptr;
  float* d_y_new = nullptr;
  float* d_y_new2 = nullptr;
  float* d_y_pipe = nullptr;
  T_REQUIRE_HIP(hipMalloc(&d_gu, gu_bytes));
  T_REQUIRE_HIP(hipMalloc(&d_dn, dn_bytes));
  T_REQUIRE_HIP(hipMalloc(&d_ids, slots_max * sizeof(int)));
  T_REQUIRE_HIP(hipMalloc(&d_wts, slots_max * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_x, x_max * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_y_old, y_max * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_y_new, y_max * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_y_new2, y_max * sizeof(float)));
  T_REQUIRE_HIP(hipMalloc(&d_y_pipe, y_max * sizeof(float)));
  T_REQUIRE_HIP(hipMemcpy(d_gu, gu_h.data(), gu_bytes, hipMemcpyHostToDevice));
  T_REQUIRE_HIP(hipMemcpy(d_dn, dn_h.data(), dn_bytes, hipMemcpyHostToDevice));

  const int kNs[4] = {1, 37, 512, 2048};
  const std::uint32_t kTRs[3] = {16, 48, 64};
  // Weighted-gather unit check: kernel vs a CPU loop in the same order.
  // Exact equality is expected (same accumulation order, one thread per
  // element). One line per case.
  {
    const int kTs[3] = {1, 37, 512};
    const int kKs[3] = {32, 33, 2304};
    for (int ci = 0; ci < 3; ++ci) {
      for (int ki = 0; ki < 3; ++ki) {
        const int nt = kTs[ci];
        const int kk = kKs[ki];
        const std::size_t slots = static_cast<std::size_t>(nt) * kNUsed;
        std::vector<float> partials(slots * static_cast<std::size_t>(kk));
        std::vector<float> sw(slots);
        std::vector<int> tslot(slots);
        std::uint32_t rs = 0x51AB1u + static_cast<std::uint32_t>(ci * 7 + ki);
        for (float& v : partials) {
          v = static_cast<float>(static_cast<int>(NextRandom(&rs) & 0xFFFFu) -
                                 32768) /
              32768.0f * 2.0f;
        }
        for (float& v : sw) {
          v = static_cast<float>(NextRandom(&rs) & 0xFFFFFFu) / 16777216.0f;
        }
        for (int t = 0; t < nt; ++t) {
          for (int s = 0; s < kNUsed; ++s) {
            tslot[static_cast<std::size_t>(t) * kNUsed + s] = static_cast<int>(
                (static_cast<std::size_t>(t) * kNUsed + s) * 7 % slots);
          }
        }
        float* d_part = nullptr;
        float* d_sw = nullptr;
        int* d_slot = nullptr;
        float* d_yw = nullptr;
        T_REQUIRE_HIP(hipMalloc(
            &d_part, slots * static_cast<std::size_t>(kk) * sizeof(float)));
        T_REQUIRE_HIP(hipMalloc(&d_sw, slots * sizeof(float)));
        T_REQUIRE_HIP(hipMalloc(&d_slot, slots * sizeof(int)));
        T_REQUIRE_HIP(hipMalloc(
            &d_yw, static_cast<std::size_t>(nt) * kk * sizeof(float)));
        T_REQUIRE_HIP(
            hipMemcpy(d_part, partials.data(),
                      slots * static_cast<std::size_t>(kk) * sizeof(float),
                      hipMemcpyHostToDevice));
        T_REQUIRE_HIP(hipMemcpy(d_sw, sw.data(), slots * sizeof(float),
                                hipMemcpyHostToDevice));
        T_REQUIRE_HIP(hipMemcpy(d_slot, tslot.data(), slots * sizeof(int),
                                hipMemcpyHostToDevice));
        T_EXPECT(
            superroc_fp4_slot_gather_wsum(d_part, d_sw, d_slot, d_yw, kNUsed,
                                          kk, nt) == SUPERROC_FP4_OK,
            "wsum launch ok");
        std::vector<float> y_got(static_cast<std::size_t>(nt) * kk);
        T_REQUIRE_HIP(
            hipMemcpy(y_got.data(), d_yw,
                      static_cast<std::size_t>(nt) * kk * sizeof(float),
                      hipMemcpyDeviceToHost));
        std::vector<float> y_ref(static_cast<std::size_t>(nt) * kk, 0.0f);
        for (int t = 0; t < nt; ++t) {
          for (int r = 0; r < kk; ++r) {
            float a = 0.0f;
            for (int s = 0; s < kNUsed; ++s) {
              const int p = tslot[static_cast<std::size_t>(t) * kNUsed + s];
              a += sw[static_cast<std::size_t>(p)] *
                   partials[static_cast<std::size_t>(p) * kk + r];
            }
            y_ref[static_cast<std::size_t>(t) * kk + r] = a;
          }
        }
        const int diff =
            std::memcmp(y_got.data(), y_ref.data(),
                        static_cast<std::size_t>(nt) * kk * sizeof(float)) == 0
                ? 0
                : 1;
        std::printf("wsum tokens=%d k=%d %s\n", nt, kk,
                    diff == 0 ? "PASS" : "FAIL");
        if (diff != 0) {
          for (std::size_t i = 0; i < static_cast<std::size_t>(nt) * kk; ++i) {
            if (y_got[i] != y_ref[i]) {
              std::printf("  first diff i=%zu got=%.9g ref=%.9g\n", i, y_got[i],
                          y_ref[i]);
              break;
            }
          }
          ++g_failures;
        }
        T_REQUIRE_HIP(hipFree(d_part));
        T_REQUIRE_HIP(hipFree(d_sw));
        T_REQUIRE_HIP(hipFree(d_slot));
        T_REQUIRE_HIP(hipFree(d_yw));
      }
    }
  }

  std::vector<int> ids(slots_max);
  std::vector<float> wts(slots_max);
  std::vector<float> x(x_max);
  std::vector<float> y_old(y_max);
  std::vector<float> y_new(y_max);
  std::vector<float> y_new2(y_max);
  std::vector<float> y_pipe(y_max);

  for (int ni = 0; ni < 4; ++ni) {
    const int n = kNs[ni];
    const std::size_t slots = static_cast<std::size_t>(n) * kNUsed;
    std::uint32_t rs = 0x1A2B3Cu + static_cast<std::uint32_t>(n);
    for (std::size_t j = 0; j < slots; ++j) {
      const std::uint32_t r = NextRandom(&rs);
      ids[j] = (r % 100 < 70) ? static_cast<int>((r >> 8) % 16)
                              : static_cast<int>((r >> 8) % n_expert);
      wts[j] = static_cast<float>(NextRandom(&rs) & 0xFFFFFFu) / 16777216.0f;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(n) * kK; ++i) {
      x[i] = static_cast<float>(static_cast<int>(NextRandom(&rs) & 0xFFFFu) -
                                32768) /
             32768.0f * 2.0f;
    }
    T_REQUIRE_HIP(hipMemcpy(d_ids, ids.data(), slots * sizeof(int),
                            hipMemcpyHostToDevice));
    T_REQUIRE_HIP(hipMemcpy(d_wts, wts.data(), slots * sizeof(float),
                            hipMemcpyHostToDevice));
    T_REQUIRE_HIP(hipMemcpy(d_x, x.data(),
                            static_cast<std::size_t>(n) * kK * sizeof(float),
                            hipMemcpyHostToDevice));

    T_EXPECT(superroc_fp4_moe_prefill_situ(
                 kQtype, d_gu, d_dn, d_x, d_ids, d_wts, n, kNUsed, n_expert, kK,
                 kNFf, kBeta, kLb, d_y_old, nullptr) == SUPERROC_FP4_OK,
             "situ old ok");
    T_REQUIRE_HIP(hipDeviceSynchronize());
    T_REQUIRE_HIP(hipMemcpy(y_old.data(), d_y_old,
                            static_cast<std::size_t>(n) * kK * sizeof(float),
                            hipMemcpyDeviceToHost));

    for (int ti = 0; ti < 3; ++ti) {
      superroc::hip::InkMoeF16Ctx f16ctx;
      f16ctx.w = d_gu;
      f16ctx.type =
          superroc::models::qwen38_flash_next::rocm::WeightType::kQ4_0_ROCMFP4;
      f16ctx.tile_rows = kTRs[ti];
      f16ctx.w_down = d_dn;
      T_EXPECT(superroc_fp4_moe_prefill_situ_ex(
                   kQtype, d_gu, d_dn, d_x, d_ids, d_wts, n, kNUsed, n_expert,
                   kK, kNFf, kBeta, kLb, d_y_new, nullptr,
                   superroc::hip::InkMoeGateUpF16, &f16ctx, nullptr,
                   nullptr) == SUPERROC_FP4_OK,
               "situ _ex hook ok");
      T_REQUIRE_HIP(hipDeviceSynchronize());
      T_REQUIRE_HIP(hipMemcpy(y_new.data(), d_y_new,
                              static_cast<std::size_t>(n) * kK * sizeof(float),
                              hipMemcpyDeviceToHost));
      double num = 0.0, den = 0.0, max_abs = 0.0, max_old = 0.0;
      std::size_t arg_i = 0;
      const std::size_t count = static_cast<std::size_t>(n) * kK;
      for (std::size_t i = 0; i < count; ++i) {
        const double d =
            static_cast<double>(y_new[i]) - static_cast<double>(y_old[i]);
        num += d * d;
        den += static_cast<double>(y_old[i]) * static_cast<double>(y_old[i]);
        const double a = d >= 0 ? d : -d;
        if (a > max_abs) {
          max_abs = a;
          arg_i = i;
        }
        const double o = static_cast<double>(y_old[i]);
        if (o >= 0 ? o > max_old : -o > max_old)
          max_old = o >= 0 ? o : -o;
      }
      const double rel_l2 = den > 0 ? std::sqrt(num / den) : -1.0;
      const bool pass = rel_l2 >= 0 && rel_l2 <= 1e-2;
      std::printf(
          "case n=%d tr=%u relL2=%.6g maxabs=%.6g maxold=%.6g arg=(t%zu,r%zu) "
          "old=%.6g new=%.6g %s\n",
          n, kTRs[ti], rel_l2, max_abs, max_old, arg_i / kK, arg_i % kK,
          y_old[arg_i], y_new[arg_i], pass ? "PASS" : "FAIL");
      if (!pass)
        ++g_failures;

      // Gate/up hook + down hook vs the old int8 path.
      T_EXPECT(superroc_fp4_moe_prefill_situ_ex(
                   kQtype, d_gu, d_dn, d_x, d_ids, d_wts, n, kNUsed, n_expert,
                   kK, kNFf, kBeta, kLb, d_y_new2, nullptr,
                   superroc::hip::InkMoeGateUpF16, &f16ctx,
                   superroc::hip::InkMoeDownF16, &f16ctx) == SUPERROC_FP4_OK,
               "situ _ex both hooks ok");
      T_REQUIRE_HIP(hipDeviceSynchronize());
      T_REQUIRE_HIP(hipMemcpy(y_new2.data(), d_y_new2,
                              static_cast<std::size_t>(n) * kK * sizeof(float),
                              hipMemcpyDeviceToHost));
      double dnum = 0.0, dden = 0.0, dmax = 0.0;
      std::size_t darg = 0;
      for (std::size_t i = 0; i < count; ++i) {
        const double d =
            static_cast<double>(y_new2[i]) - static_cast<double>(y_old[i]);
        dnum += d * d;
        dden += static_cast<double>(y_old[i]) * static_cast<double>(y_old[i]);
        const double a = d >= 0 ? d : -d;
        if (a > dmax) {
          dmax = a;
          darg = i;
        }
      }
      const double drel = dden > 0 ? std::sqrt(dnum / dden) : -1.0;
      const bool dpass = drel >= 0 && drel <= 1.2e-2;
      std::printf(
          "down n=%d tr=%u relL2=%.6g maxabs=%.6g arg=(t%zu,r%zu) old=%.6g "
          "new=%.6g %s\n",
          n, kTRs[ti], drel, dmax, darg / kK, darg % kK, y_old[darg],
          y_new2[darg], dpass ? "PASS" : "FAIL");
      if (!dpass)
        ++g_failures;

      // Grouper-free pipeline (no int8 grouper) vs _ex with both hooks:
      // bit-identical.
      T_EXPECT(superroc::hip::InkMoeF16Pipeline(
                   d_gu, d_dn,
                   superroc::models::qwen38_flash_next::rocm::WeightType::
                       kQ4_0_ROCMFP4,
                   d_x, d_ids, d_wts, n, kNUsed, n_expert, kK, kNFf, kBeta, kLb,
                   d_y_pipe, nullptr) == SUPERROC_FP4_OK,
               "pipe ok");
      T_REQUIRE_HIP(hipDeviceSynchronize());
      T_REQUIRE_HIP(hipMemcpy(y_pipe.data(), d_y_pipe,
                              static_cast<std::size_t>(n) * kK * sizeof(float),
                              hipMemcpyDeviceToHost));
      std::size_t diffbytes = 0;
      std::size_t diffarg = 0;
      const std::size_t nbytes =
          static_cast<std::size_t>(n) * kK * sizeof(float);
      const auto* pb = reinterpret_cast<const unsigned char*>(y_pipe.data());
      const auto* nb = reinterpret_cast<const unsigned char*>(y_new2.data());
      for (std::size_t i = 0; i < nbytes; ++i) {
        if (pb[i] != nb[i]) {
          if (diffbytes == 0)
            diffarg = i;
          ++diffbytes;
        }
      }
      const bool ppass = diffbytes == 0;
      std::printf("pipe n=%d tr=%u diffbytes=%zu arg=%zu %s\n", n, kTRs[ti],
                  diffbytes, diffarg, ppass ? "PASS" : "FAIL");
      if (!ppass)
        ++g_failures;
    }
  }

  std::printf("%s inkling2-moe-f16-test\n", g_failures == 0 ? "PASS" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
