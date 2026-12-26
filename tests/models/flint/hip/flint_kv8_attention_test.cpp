// Flint int8 KV decode attention: contract + accuracy vs the fp32 reference.
// Exit 0 pass, 1 fail, 77 no HIP device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/flint/hip/flint_attention.hpp"
#include "tests/models/qwen/hip/support/device.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL flint_kv8_attention_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace {

constexpr std::uint32_t kHeads = 32;
constexpr std::uint32_t kKv = 4;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kMaxCtx = 4096;
constexpr std::uint32_t kLayer = 0;
constexpr std::uint32_t kSplits = 32;
constexpr float kTol = 0.05F;

int g_fail = 0;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << "\n";
  g_fail = 1;
  return false;
}

float MaxAbs(const float* got, const float* ref, std::size_t n) {
  float gap = 0.0F;
  for (std::size_t i = 0; i < n; ++i) {
    gap = std::max(gap, OrInf(std::fabs(got[i] - ref[i])));
  }
  return gap;
}

void Report(const std::string& cas, float gap) {
  const bool pass = gap <= kTol;
  std::cout << (pass ? "PASS " : "FAIL ") << cas << " max_abs=" << gap << "\n";
  if (!pass) {
    g_fail = 1;
  }
}

// Two kinds of int8 row whose quantization is exact in any float mode. A
// "unit" row holds integers in [-127, 127] with 127 at lane 100: scale 1, the
// int8 values are the inputs. A "wide" row holds multiples of 8 with 1016 at
// lane 0: scale 8, values input / 8. The quantizer reduces |x| into a shared
// array, every thread reads slot 0 (the row maximum) and the next row starts
// with thread 0 storing its own |x| into slot 0. A wave that read slot 0 late
// would see the other row's lane 0 (1016 after a unit row, a small value
// after a wide row) and quantize its lanes with that scale instead: round(x
// / 8) for a unit row, clipped values for a wide row.
float RowValue(bool wide, std::uint32_t row, std::uint32_t i) {
  if (wide) {
    return i == 0 ? 1016.0F
                  : 8.0F * static_cast<float>(
                               static_cast<int>((i * 53U + row * 7U) % 255U) -
                               127);
  }
  if (i == 100) {
    return 127.0F;
  }
  return static_cast<float>(static_cast<int>((i * 37U + row * 11U) % 255U) -
                            127);
}

std::int8_t RowInt8(bool wide, std::uint32_t row, std::uint32_t i) {
  const float x = RowValue(wide, row, i);
  return static_cast<std::int8_t>(wide ? x / 8.0F : x);
}

// One process, many launches of the KV int8 writers on rows built so that a
// late read of slot 0 changes the stored values; every launch is compared
// with the exact answer. Returns the number of wrong launches.
long RepeatKv8Rows(int launches) {
  constexpr std::uint32_t kRows = 16;
  constexpr std::uint32_t kRepeatKv = 64;
  const std::size_t plane =
      static_cast<std::size_t>(kRepeatKv) * kRows * kHeadDim;
  const std::size_t scale_plane = static_cast<std::size_t>(kRepeatKv) * kRows;
  // Write path: K head h is a unit row, V head h a wide row (K then V).
  std::vector<float> h_kv(2 * static_cast<std::size_t>(kRepeatKv) * kHeadDim);
  // Range path, head-major: unit and wide rows alternate along positions.
  std::vector<float> h_src(2 * plane);
  for (std::uint32_t h = 0; h < kRepeatKv; ++h) {
    for (std::uint32_t i = 0; i < kHeadDim; ++i) {
      h_kv[h * kHeadDim + i] = RowValue(false, h, i);
      h_kv[(kRepeatKv + h) * kHeadDim + i] = RowValue(true, h, i);
      for (std::uint32_t half = 0; half < 2; ++half) {
        for (std::uint32_t p = 0; p < kRows; ++p) {
          h_src[half * plane + (h * kRows + p) * kHeadDim + i] =
              RowValue((p + half) % 2 != 0, h * kRows + p, i);
        }
      }
    }
  }
  float *d_kv = nullptr, *d_src = nullptr, *d_scales = nullptr;
  std::int8_t* d_i8 = nullptr;
  if (!HipOk(hipMalloc(&d_kv, h_kv.size() * sizeof(float)), "malloc rows") ||
      !HipOk(hipMalloc(&d_src, h_src.size() * sizeof(float)), "malloc src") ||
      !HipOk(hipMalloc(&d_i8, 2 * plane), "malloc rows i8") ||
      !HipOk(hipMalloc(&d_scales, 2 * scale_plane * sizeof(float)),
             "malloc rows scales") ||
      !HipOk(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy rows") ||
      !HipOk(hipMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy src")) {
    return 1;
  }
  std::vector<std::int8_t> vals(2 * plane);
  std::vector<float> scales(2 * scale_plane);
  long wrong_write = 0;
  long wrong_range = 0;
  for (int launch = 0; launch < launches; ++launch) {
    const bool range = (launch % 2) != 0;
    const auto status =
        range ? superroc::hip::LaunchFlintKv8QuantRange(
                    d_src, d_i8, d_scales, /*layers=*/1, kRows, kRepeatKv,
                    kHeadDim, /*row_begin=*/0, /*valid_rows=*/kRows, nullptr)
              : superroc::hip::LaunchFlintWriteKvI8(
                    d_kv, d_kv + static_cast<std::size_t>(kRepeatKv) * kHeadDim,
                    d_i8, d_scales, /*layer=*/0, /*pos=*/0, kRows, kRepeatKv,
                    kHeadDim, plane, scale_plane, nullptr);
    if (!status.ok || !HipOk(hipDeviceSynchronize(), "sync rows") ||
        !HipOk(hipMemcpy(vals.data(), d_i8, vals.size(), hipMemcpyDeviceToHost),
               "copy rows i8") ||
        !HipOk(hipMemcpy(scales.data(), d_scales, scales.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "copy rows scales")) {
      return 1;
    }
    bool ok = true;
    for (std::uint32_t half = 0; half < 2 && ok; ++half) {
      for (std::uint32_t h = 0; h < kRepeatKv && ok; ++h) {
        for (std::uint32_t p = 0; p < (range ? kRows : 1U) && ok; ++p) {
          const bool wide = range ? (p + half) % 2 != 0 : half != 0;
          const std::uint32_t row = range ? h * kRows + p : h;
          const std::size_t token = static_cast<std::size_t>(p) * kRepeatKv + h;
          const float want = wide ? 8.0F : 1.0F;
          ok = std::fabs(scales[half * scale_plane + token] - want) <=
               1e-5F * want;
          for (std::uint32_t i = 0; i < kHeadDim && ok; ++i) {
            ok = vals[half * plane + token * kHeadDim + i] ==
                 RowInt8(wide, row, i);
          }
        }
      }
    }
    if (!ok) {
      ++(range ? wrong_range : wrong_write);
    }
  }
  hipFree(d_kv);
  hipFree(d_src);
  hipFree(d_i8);
  hipFree(d_scales);
  std::cout << ((wrong_write + wrong_range) == 0 ? "PASS " : "FAIL ")
            << "kv8-row-repeat launches=" << launches
            << " wrong_write=" << wrong_write << " wrong_range=" << wrong_range
            << "\n";
  return wrong_write + wrong_range;
}

// The row quantizer always launches kCombineBlock threads while each kernel's
// per-thread guard sends every thread with threadIdx.x >= head_dim back
// before the quantizer's barriers, and the reduction reads the whole
// kCombineBlock-wide shared array. Only the shipped 128-wide geometry keeps
// every launched thread inside the barriers, so the host audit must refuse
// every other width: launching one leaves threads waiting at a barrier part
// of the block never reaches, with an indeterminate scale behind it. The
// device-position writer is probed with the position at max_context, where
// every thread leaves before the first barrier: the audit verdict is
// observed without running the divergent barrier the narrow geometry would
// otherwise execute.
void PartialBlockGeometryIsRefused() {
  constexpr std::uint32_t kNarrow = kHeadDim / 2;
  constexpr std::uint32_t kRepeatKv = 2;
  constexpr std::uint32_t kRows = 4;
  const std::size_t plane =
      static_cast<std::size_t>(kRepeatKv) * kRows * kNarrow;
  const std::size_t scale_plane = static_cast<std::size_t>(kRepeatKv) * kRows;
  std::vector<float> h_kv(2 * static_cast<std::size_t>(kRepeatKv) * kNarrow);
  std::vector<float> h_src(2 * plane, 0.0F);
  float *d_kv = nullptr, *d_src = nullptr, *d_scales = nullptr;
  std::uint32_t* d_pos = nullptr;
  std::int8_t* d_i8 = nullptr;
  if (!HipOk(hipMalloc(&d_kv, h_kv.size() * sizeof(float)),
             "malloc narrow kv") ||
      !HipOk(hipMalloc(&d_src, h_src.size() * sizeof(float)),
             "malloc narrow src") ||
      !HipOk(hipMalloc(&d_i8, 2 * plane), "malloc narrow i8") ||
      !HipOk(hipMalloc(&d_scales, 2 * scale_plane * sizeof(float)),
             "malloc narrow scales") ||
      !HipOk(hipMalloc(&d_pos, sizeof(std::uint32_t)), "malloc narrow pos") ||
      !HipOk(hipMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy narrow src") ||
      !HipOk(hipMemcpy(d_pos, &kRows, sizeof(kRows), hipMemcpyHostToDevice),
             "copy narrow pos")) {
    return;
  }
  // Every buffer is sized and aligned for head_dim 64 and the position is
  // past max_context, so the only rule the narrow width can break is the
  // block-geometry rule itself.
  const auto devpos = superroc::hip::LaunchFlintWriteKvI8DevPos(
      d_kv, d_kv + static_cast<std::size_t>(kRepeatKv) * kNarrow, d_i8,
      d_scales, /*layer=*/0, d_pos, /*max_context=*/kRows, kRepeatKv, kNarrow,
      plane, scale_plane, nullptr);
  (void)HipOk(hipDeviceSynchronize(), "sync narrow probe");
  const bool pass = !devpos.ok;
  std::cout << (pass ? "PASS " : "FAIL ")
            << "narrow-geometry-refused head_dim=" << kNarrow
            << " ok=" << (devpos.ok ? 1 : 0)
            << " error=" << (devpos.error != nullptr ? devpos.error : "none")
            << "\n";
  if (!pass) {
    g_fail = 1;
  }
  hipFree(d_kv);
  hipFree(d_src);
  hipFree(d_i8);
  hipFree(d_scales);
  hipFree(d_pos);
}

}  // namespace

int main(int argc, char** argv) {
  const int gate = superroc::test::GateHipDevice(
      superroc::test::HipDeviceRequirement::kOptional,
      "flint_kv8_attention_test");
  if (gate != 0) {
    return gate;
  }

  std::mt19937 rng(20261127);
  std::uniform_real_distribution<float> qkv_dist(-2.0F, 2.0F);
  std::uniform_real_distribution<float> sink_dist(-2.0F, 2.0F);

  const std::size_t q_elems = static_cast<std::size_t>(kHeads) * kHeadDim;
  const std::size_t cache_elems =
      static_cast<std::size_t>(kKv) * kMaxCtx * kHeadDim;
  const std::size_t plane = cache_elems;
  const std::size_t scale_plane = static_cast<std::size_t>(kKv) * kMaxCtx;
  const std::size_t partial_elems =
      static_cast<std::size_t>(kHeads) * kSplits * (kHeadDim + 2U);
  std::vector<float> h_q(q_elems);
  std::vector<float> h_kv(2 * cache_elems);
  std::vector<float> h_sinks(kHeads);
  for (float& x : h_q) {
    x = qkv_dist(rng);
  }
  for (float& x : h_kv) {
    x = qkv_dist(rng);
  }
  // Row contracts: K head 0 row 7 is all zeros (-> scale 1, values 0);
  // K head 1 row 9 peaks at 1000.0 (-> scale 1000/127, peak value 127).
  std::fill(h_kv.begin() + (0 * kMaxCtx + 7) * kHeadDim,
            h_kv.begin() + (0 * kMaxCtx + 8) * kHeadDim, 0.0F);
  std::fill(h_kv.begin() + (1 * kMaxCtx + 9) * kHeadDim,
            h_kv.begin() + (1 * kMaxCtx + 10) * kHeadDim, 1.0F);
  h_kv[(1 * kMaxCtx + 9) * kHeadDim + 3] = 1000.0F;
  for (float& x : h_sinks) {
    x = sink_dist(rng);
  }

  float *d_q = nullptr, *d_kv = nullptr, *d_out = nullptr, *d_ref = nullptr,
        *d_sinks = nullptr, *d_partial = nullptr, *d_scales = nullptr;
  std::int8_t* d_i8 = nullptr;
  std::uint32_t* d_pos = nullptr;
  if (!HipOk(hipMalloc(&d_q, q_elems * sizeof(float)), "malloc q") ||
      !HipOk(hipMalloc(&d_kv, 2 * cache_elems * sizeof(float)), "malloc kv") ||
      !HipOk(hipMalloc(&d_i8, 2 * cache_elems * sizeof(std::int8_t)),
             "malloc i8") ||
      !HipOk(hipMalloc(&d_scales, 2 * scale_plane * sizeof(float)),
             "malloc scales") ||
      !HipOk(hipMalloc(&d_out, q_elems * sizeof(float)), "malloc out") ||
      !HipOk(hipMalloc(&d_ref, q_elems * sizeof(float)), "malloc ref") ||
      !HipOk(hipMalloc(&d_sinks, kHeads * sizeof(float)), "malloc sinks") ||
      !HipOk(hipMalloc(&d_partial, partial_elems * sizeof(float)),
             "malloc partial") ||
      !HipOk(hipMalloc(&d_pos, sizeof(std::uint32_t)), "malloc pos") ||
      !HipOk(hipMemcpy(d_q, h_q.data(), q_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy q") ||
      !HipOk(hipMemcpy(d_kv, h_kv.data(), 2 * cache_elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy kv") ||
      !HipOk(hipMemcpy(d_sinks, h_sinks.data(), kHeads * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy sinks")) {
    return 1;
  }
  const float* d_k = d_kv;
  const float* d_v = d_kv + plane;

  const auto qr = superroc::hip::LaunchFlintKv8QuantRange(
      d_kv, d_i8, d_scales, /*layers=*/1, kMaxCtx, kKv, kHeadDim,
      /*row_begin=*/0, /*valid_rows=*/kMaxCtx, nullptr);
  if (!qr.ok || !HipOk(hipDeviceSynchronize(), "sync quant")) {
    std::cerr << "FAIL quant range "
              << (qr.error != nullptr ? qr.error : "sync") << "\n";
    return 1;
  }

  // Contract: zero row -> scale 1, values 0.
  {
    std::vector<float> sc(1);
    std::vector<std::int8_t> vals(kHeadDim);
    const float* d_sc = d_scales + (0 * kMaxCtx + 7) * kKv + 0;
    const std::int8_t* d_vv = d_i8 + ((0 * kMaxCtx + 7) * kKv + 0) * kHeadDim;
    if (!HipOk(hipMemcpy(sc.data(), d_sc, sizeof(float), hipMemcpyDeviceToHost),
               "copy zero scale") ||
        !HipOk(hipMemcpy(vals.data(), d_vv, kHeadDim, hipMemcpyDeviceToHost),
               "copy zero vals")) {
      return 1;
    }
    bool vals_zero = true;
    for (std::int8_t v : vals) {
      vals_zero = vals_zero && (v == 0);
    }
    const bool pass = (sc[0] == 1.0F) && vals_zero;
    std::cout << (pass ? "PASS " : "FAIL ") << "zero-row scale=" << sc[0]
              << " allzero=" << vals_zero << "\n";
    if (!pass) {
      g_fail = 1;
    }
  }
  // Contract: peak row -> scale max/127, peak value 127.
  {
    std::vector<float> sc(1);
    std::vector<std::int8_t> vals(kHeadDim);
    const float* d_sc = d_scales + (0 * kMaxCtx + 9) * kKv + 1;
    const std::int8_t* d_vv = d_i8 + ((0 * kMaxCtx + 9) * kKv + 1) * kHeadDim;
    if (!HipOk(hipMemcpy(sc.data(), d_sc, sizeof(float), hipMemcpyDeviceToHost),
               "copy peak scale") ||
        !HipOk(hipMemcpy(vals.data(), d_vv, kHeadDim, hipMemcpyDeviceToHost),
               "copy peak vals")) {
      return 1;
    }
    int mx = -128;
    for (std::int8_t v : vals) {
      mx = std::max(mx, static_cast<int>(v));
    }
    const bool pass = std::fabs(sc[0] - 1000.0F / 127.0F) < 1e-4F && mx == 127;
    std::cout << (pass ? "PASS " : "FAIL ") << "peak-row scale=" << sc[0]
              << " maxval=" << mx << "\n";
    if (!pass) {
      g_fail = 1;
    }
  }

  const std::uint32_t kPos[] = {7, 100, 600, 1500};
  const std::uint32_t kWin[] = {0, 513};
  std::vector<float> got(q_elems);
  std::vector<float> ref(q_elems);
  for (std::uint32_t pos : kPos) {
    if (!HipOk(hipMemcpy(d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice),
               "copy pos")) {
      return 1;
    }
    for (std::uint32_t window : kWin) {
      for (int with_sinks = 0; with_sinks < 2; ++with_sinks) {
        const float* sinks = with_sinks ? d_sinks : nullptr;
        const auto i8 = superroc::hip::LaunchFlintDecodeAttentionI8(
            d_q, d_i8, d_scales, d_i8 + plane, d_scales + scale_plane, d_out,
            kLayer, d_pos, window, kMaxCtx, kHeads, kKv, kHeadDim, kSplits,
            d_partial, sinks, nullptr);
        const auto fp32 = superroc::hip::LaunchFlintDecodeAttention(
            d_q, d_k, d_v, d_ref, kLayer, d_pos, window, kMaxCtx, kHeads, kKv,
            kHeadDim, kSplits, d_partial, sinks, nullptr);
        if (!i8.ok || !fp32.ok || !HipOk(hipDeviceSynchronize(), "sync") ||
            !HipOk(hipMemcpy(got.data(), d_out, q_elems * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "copy got") ||
            !HipOk(hipMemcpy(ref.data(), d_ref, q_elems * sizeof(float),
                             hipMemcpyDeviceToHost),
                   "copy ref")) {
          std::cerr << "FAIL pos=" << pos << " window=" << window
                    << " sinks=" << with_sinks << " "
                    << (!i8.ok && i8.error != nullptr       ? i8.error
                        : !fp32.ok && fp32.error != nullptr ? fp32.error
                                                            : "copy")
                    << "\n";
          g_fail = 1;
          continue;
        }
        Report("pos=" + std::to_string(pos) + " window=" +
                   std::to_string(window) + (with_sinks ? " sinks" : " nosink"),
               MaxAbs(got.data(), ref.data(), q_elems));
      }
    }
  }

  // Optional argument: the number of launches of the row repeat check.
  const int launches = argc > 1 ? std::atoi(argv[1]) : 200;
  if (launches <= 0) {
    std::cerr << "usage: " << argv[0] << " [launches]\n";
    return 1;
  }
  if (RepeatKv8Rows(launches) != 0) {
    g_fail = 1;
  }
  PartialBlockGeometryIsRefused();

  hipFree(d_q);
  hipFree(d_kv);
  hipFree(d_i8);
  hipFree(d_scales);
  hipFree(d_out);
  hipFree(d_ref);
  hipFree(d_sinks);
  hipFree(d_partial);
  hipFree(d_pos);
  return g_fail;
}
#endif
