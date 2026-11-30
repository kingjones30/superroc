// R-row (1..8) short decode convolutions vs one single-row
// call per row, on synthetic data at the real shapes. No model file.
//
// Kernels: Inkling2Conv (K shape, static taps = SWA path and dynamic taps),
// Inkling2ConvKV (K+V fused, static and dynamic taps), Inkling2ConvResid
// (attn-out / ffn-out 2304 with residual, plus the block-start copy path),
// with the production aliasing (conv_out == x, out == x, add == out).
// Per case: one VerifyRows-style rows call vs one single-row call per row;
// memcmp of every output row, the final state segment and every per-row
// state — 0 differing bytes, else the first difference and exit 1. Timing
// (ConvKV dynamic, rows 8): 2 warm-up + 20 samples, median ms per call for
// single-row x 8 vs rows.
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
#include "src/models/inkling2/hip/inkling2_kernels.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_conv_rows_test built without HIP\n";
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

constexpr std::uint32_t kWidth = 4;
constexpr std::uint32_t kKv = 1024;
constexpr std::uint32_t kHeads = 8;
constexpr std::uint32_t kHeadCh = 128;
constexpr std::uint32_t kHidden = 2304;
// Production segment offsets (ConvSegK/V/AttnOut/FfnOut for kv_heads 8,
// head_dim 128, hidden 2304): 0 / 1024 / 2048 / 4352 channels.
constexpr std::uint32_t kSegK = 0;
constexpr std::uint32_t kSegV = 1024;
constexpr std::uint32_t kSegAttn = 2048;
constexpr std::uint32_t kSegFfn = 4352;
constexpr std::uint32_t kStateFloats = (4352 + 2304) * (4 - 1);

float InvStatic() {
  return 1.0F / std::sqrt(static_cast<float>(kWidth) + 1.0F);
}

float InvDynamic() {
  return 1.0F / std::sqrt(static_cast<float>(2 * kWidth) + 1.0F);
}

// One Conv case (K shape, seg 0, 1024 channels): rows sequential single-row
// calls with out == x (the production aliasing) vs one rows call on the
// same buffers. `dynamic` selects dynamic taps (tap != nullptr) vs the
// static SWA path (tap == nullptr).
bool RunConv(std::mt19937& rng, std::uint32_t rows, bool dynamic,
             bool capture = true) {
  const std::uint32_t channels = kKv;
  const std::uint32_t xs = channels;
  const std::uint32_t ts = kWidth * kHeads;
  const std::uint32_t seg = kSegK;
  const std::uint32_t seg_floats = channels * (kWidth - 1);
  const float inv = dynamic ? InvDynamic() : InvStatic();
  std::vector<float> h_x(rows * xs);
  std::vector<float> h_w(channels * kWidth);
  std::vector<float> h_tap(dynamic ? rows * ts : 0);
  std::vector<float> h_state(kStateFloats);
  Fill(rng, &h_x, -1.0F, 1.0F);
  Fill(rng, &h_w, -1.0F, 1.0F);
  if (dynamic) {
    Fill(rng, &h_tap, -0.5F, 0.5F);
  }
  Fill(rng, &h_state, -1.0F, 1.0F);
  DevMem d_x(h_x.size() * sizeof(float));
  DevMem d_w(h_w.size() * sizeof(float));
  DevMem d_tap(dynamic ? h_tap.size() * sizeof(float) : 16);
  DevMem d_state(h_state.size() * sizeof(float));
  DevMem d_rowst(rows * kStateFloats * sizeof(float));
  CopyHtoD(d_x.p, h_x);
  CopyHtoD(d_w.p, h_w);
  if (dynamic) {
    CopyHtoD(d_tap.p, h_tap);
  }
  const float* tap = dynamic ? static_cast<const float*>(d_tap.p) : nullptr;
  bool ok = true;
  try {
    // Reference: one single-row call per row; snapshot each output row and
    // the state segment as of that row.
    CopyHtoD(d_state.p, h_state);
    std::vector<float> ref_out(rows * channels);
    std::vector<float> ref_rowst(rows * seg_floats);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const float* xr = static_cast<const float*>(d_x.p) + r * xs;
      superroc::hip::LaunchInkling2Conv(
          xr, static_cast<float*>(d_state.p), seg,
          static_cast<const float*>(d_w.p),
          tap == nullptr ? nullptr : tap + static_cast<std::size_t>(r) * ts,
          kHeadCh, const_cast<float*>(xr), channels, kWidth, inv, nullptr);
      std::vector<float> got = CopyDtoH(xr, channels);
      std::memcpy(ref_out.data() + r * channels, got.data(),
                  channels * sizeof(float));
      if (capture) {
        std::vector<float> seg_now =
            CopyDtoH(static_cast<const float*>(d_state.p) + seg * (kWidth - 1),
                     seg_floats);
        std::memcpy(ref_rowst.data() + r * seg_floats, seg_now.data(),
                    seg_floats * sizeof(float));
      }
    }
    std::vector<float> ref_final = CopyDtoH(
        static_cast<const float*>(d_state.p) + seg * (kWidth - 1), seg_floats);
    // Rows: same buffers, per-row states captured.
    CopyHtoD(d_x.p, h_x);
    CopyHtoD(d_state.p, h_state);
    superroc::hip::LaunchInkling2ConvRows(
        static_cast<const float*>(d_x.p), xs, static_cast<float*>(d_state.p),
        seg, static_cast<const float*>(d_w.p), tap, ts, kHeadCh,
        static_cast<float*>(d_x.p), xs, channels, rows, kWidth, inv,
        capture ? static_cast<float*>(d_rowst.p) : nullptr,
        capture ? kStateFloats : 0, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync conv rows")) {
      return false;
    }
    std::vector<float> got_x = CopyDtoH(static_cast<float*>(d_x.p), h_x.size());
    std::vector<float> got_final = CopyDtoH(
        static_cast<const float*>(d_state.p) + seg * (kWidth - 1), seg_floats);
    std::vector<float> got_rowst =
        CopyDtoH(static_cast<float*>(d_rowst.p), rows * kStateFloats);
    char cas[128];
    for (std::uint32_t r = 0; r < rows; ++r) {
      std::snprintf(cas, sizeof(cas), "conv-rows %s rows=%u r=%u out",
                    dynamic ? "dyn" : "static", rows, r);
      ok &= CompareBytes(cas, got_x.data(), r * xs * sizeof(float),
                         ref_out.data() + r * channels,
                         channels * sizeof(float), true);
      if (capture) {
        std::snprintf(cas, sizeof(cas), "conv-rows %s rows=%u r=%u state",
                      dynamic ? "dyn" : "static", rows, r);
        ok &= CompareBytes(
            cas, got_rowst.data(),
            (r * kStateFloats + seg * (kWidth - 1)) * sizeof(float),
            ref_rowst.data() + r * seg_floats, seg_floats * sizeof(float),
            true);
      }
    }
    std::snprintf(cas, sizeof(cas), "conv-rows %s rows=%u final",
                  dynamic ? "dyn" : "static", rows);
    ok &= CompareBytes(cas, got_final.data(), 0, ref_final.data(),
                       seg_floats * sizeof(float), true);
  } catch (const std::exception& e) {
    Report(dynamic ? "conv-rows dyn throw" : "conv-rows static throw", false,
           e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

// One ConvKV case (fused K+V, segs 0/1024): rows sequential single-row
// calls vs one rows call. Static (both taps null, out halves alias the
// inputs) uses contiguous strides; dynamic uses padded strides and separate
// outputs to prove every stride.
bool RunConvKV(std::mt19937& rng, std::uint32_t rows, bool dynamic,
               bool capture = true) {
  const std::uint32_t kv = kKv;
  const std::uint32_t xs = dynamic ? kv + 32 : kv;
  const std::uint32_t os = dynamic ? kv + 16 : kv;
  const std::uint32_t ts = kWidth * kHeads + (dynamic ? 16 : 0);
  const std::uint32_t seg_floats = kv * (kWidth - 1);
  const float inv = dynamic ? InvDynamic() : InvStatic();
  std::vector<float> h_xk(rows * xs);
  std::vector<float> h_xv(rows * xs);
  std::vector<float> h_wk(kv * kWidth);
  std::vector<float> h_wv(kv * kWidth);
  std::vector<float> h_tapk(dynamic ? rows * ts : 0);
  std::vector<float> h_tapv(dynamic ? rows * ts : 0);
  std::vector<float> h_state(kStateFloats);
  Fill(rng, &h_xk, -1.0F, 1.0F);
  Fill(rng, &h_xv, -1.0F, 1.0F);
  Fill(rng, &h_wk, -1.0F, 1.0F);
  Fill(rng, &h_wv, -1.0F, 1.0F);
  if (dynamic) {
    Fill(rng, &h_tapk, -0.5F, 0.5F);
    Fill(rng, &h_tapv, -0.5F, 0.5F);
  }
  Fill(rng, &h_state, -1.0F, 1.0F);
  DevMem d_xk(h_xk.size() * sizeof(float));
  DevMem d_xv(h_xv.size() * sizeof(float));
  DevMem d_wk(h_wk.size() * sizeof(float));
  DevMem d_wv(h_wv.size() * sizeof(float));
  DevMem d_tapk(dynamic ? h_tapk.size() * sizeof(float) : 16);
  DevMem d_tapv(dynamic ? h_tapv.size() * sizeof(float) : 16);
  DevMem d_outk(dynamic ? rows * os * sizeof(float) : 16);
  DevMem d_outv(dynamic ? rows * os * sizeof(float) : 16);
  DevMem d_state(h_state.size() * sizeof(float));
  DevMem d_rowst(rows * kStateFloats * sizeof(float));
  CopyHtoD(d_xk.p, h_xk);
  CopyHtoD(d_xv.p, h_xv);
  CopyHtoD(d_wk.p, h_wk);
  CopyHtoD(d_wv.p, h_wv);
  if (dynamic) {
    CopyHtoD(d_tapk.p, h_tapk);
    CopyHtoD(d_tapv.p, h_tapv);
  }
  const float* tapk = dynamic ? static_cast<const float*>(d_tapk.p) : nullptr;
  const float* tapv = dynamic ? static_cast<const float*>(d_tapv.p) : nullptr;
  bool ok = true;
  try {
    CopyHtoD(d_state.p, h_state);
    std::vector<float> ref_outk(rows * kv);
    std::vector<float> ref_outv(rows * kv);
    std::vector<float> ref_rowst(rows * 2 * seg_floats);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const float* xkr = static_cast<const float*>(d_xk.p) + r * xs;
      const float* xvr = static_cast<const float*>(d_xv.p) + r * xs;
      float* outkr = dynamic ? static_cast<float*>(d_outk.p) + r * os
                             : const_cast<float*>(xkr);
      float* outvr = dynamic ? static_cast<float*>(d_outv.p) + r * os
                             : const_cast<float*>(xvr);
      superroc::hip::LaunchInkling2ConvKV(
          xkr, xvr, static_cast<float*>(d_state.p), kSegK, kSegV,
          static_cast<const float*>(d_wk.p), static_cast<const float*>(d_wv.p),
          tapk == nullptr ? nullptr : tapk + static_cast<std::size_t>(r) * ts,
          tapv == nullptr ? nullptr : tapv + static_cast<std::size_t>(r) * ts,
          kHeadCh, outkr, outvr, kv, kWidth, inv, nullptr);
      std::vector<float> gk = CopyDtoH(outkr, kv);
      std::vector<float> gv = CopyDtoH(outvr, kv);
      std::memcpy(ref_outk.data() + r * kv, gk.data(), kv * sizeof(float));
      std::memcpy(ref_outv.data() + r * kv, gv.data(), kv * sizeof(float));
      if (capture) {
        std::vector<float> sk = CopyDtoH(
            static_cast<const float*>(d_state.p) + kSegK * (kWidth - 1),
            seg_floats);
        std::vector<float> sv = CopyDtoH(
            static_cast<const float*>(d_state.p) + kSegV * (kWidth - 1),
            seg_floats);
        std::memcpy(ref_rowst.data() + r * 2 * seg_floats, sk.data(),
                    seg_floats * sizeof(float));
        std::memcpy(ref_rowst.data() + r * 2 * seg_floats + seg_floats,
                    sv.data(), seg_floats * sizeof(float));
      }
    }
    std::vector<float> ref_finalk =
        CopyDtoH(static_cast<const float*>(d_state.p) + kSegK * (kWidth - 1),
                 seg_floats);
    std::vector<float> ref_finalv =
        CopyDtoH(static_cast<const float*>(d_state.p) + kSegV * (kWidth - 1),
                 seg_floats);
    CopyHtoD(d_xk.p, h_xk);
    CopyHtoD(d_xv.p, h_xv);
    CopyHtoD(d_state.p, h_state);
    superroc::hip::LaunchInkling2ConvKVRows(
        static_cast<const float*>(d_xk.p), xs,
        static_cast<const float*>(d_xv.p), xs, static_cast<float*>(d_state.p),
        kSegK, kSegV, static_cast<const float*>(d_wk.p),
        static_cast<const float*>(d_wv.p), tapk, ts, tapv, ts, kHeadCh,
        dynamic ? static_cast<float*>(d_outk.p) : static_cast<float*>(d_xk.p),
        dynamic ? os : xs,
        dynamic ? static_cast<float*>(d_outv.p) : static_cast<float*>(d_xv.p),
        dynamic ? os : xs, kv, rows, kWidth, inv,
        capture ? static_cast<float*>(d_rowst.p) : nullptr,
        capture ? kStateFloats : 0, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync convkv rows")) {
      return false;
    }
    const std::vector<float> got_xk =
        CopyDtoH(static_cast<float*>(d_xk.p), h_xk.size());
    const std::vector<float> got_xv =
        CopyDtoH(static_cast<float*>(d_xv.p), h_xv.size());
    const std::vector<float> got_outk =
        dynamic ? CopyDtoH(static_cast<float*>(d_outk.p), rows * os) : got_xk;
    const std::vector<float> got_outv =
        dynamic ? CopyDtoH(static_cast<float*>(d_outv.p), rows * os) : got_xv;
    const std::uint32_t got_os = dynamic ? os : xs;
    std::vector<float> got_finalk =
        CopyDtoH(static_cast<const float*>(d_state.p) + kSegK * (kWidth - 1),
                 seg_floats);
    std::vector<float> got_finalv =
        CopyDtoH(static_cast<const float*>(d_state.p) + kSegV * (kWidth - 1),
                 seg_floats);
    std::vector<float> got_rowst =
        CopyDtoH(static_cast<float*>(d_rowst.p), rows * kStateFloats);
    char cas[128];
    for (std::uint32_t r = 0; r < rows; ++r) {
      std::snprintf(cas, sizeof(cas), "convkv-rows %s rows=%u r=%u outk",
                    dynamic ? "dyn" : "static", rows, r);
      ok &= CompareBytes(cas, got_outk.data(), r * got_os * sizeof(float),
                         ref_outk.data() + r * kv, kv * sizeof(float), true);
      std::snprintf(cas, sizeof(cas), "convkv-rows %s rows=%u r=%u outv",
                    dynamic ? "dyn" : "static", rows, r);
      ok &= CompareBytes(cas, got_outv.data(), r * got_os * sizeof(float),
                         ref_outv.data() + r * kv, kv * sizeof(float), true);
      if (capture) {
        std::snprintf(cas, sizeof(cas), "convkv-rows %s rows=%u r=%u statek",
                      dynamic ? "dyn" : "static", rows, r);
        ok &= CompareBytes(
            cas, got_rowst.data(),
            (r * kStateFloats + kSegK * (kWidth - 1)) * sizeof(float),
            ref_rowst.data() + r * 2 * seg_floats, seg_floats * sizeof(float),
            true);
        std::snprintf(cas, sizeof(cas), "convkv-rows %s rows=%u r=%u statev",
                      dynamic ? "dyn" : "static", rows, r);
        ok &= CompareBytes(
            cas, got_rowst.data(),
            (r * kStateFloats + kSegV * (kWidth - 1)) * sizeof(float),
            ref_rowst.data() + r * 2 * seg_floats + seg_floats,
            seg_floats * sizeof(float), true);
      }
    }
    std::snprintf(cas, sizeof(cas), "convkv-rows %s rows=%u finalk",
                  dynamic ? "dyn" : "static", rows);
    ok &= CompareBytes(cas, got_finalk.data(), 0, ref_finalk.data(),
                       seg_floats * sizeof(float), true);
    std::snprintf(cas, sizeof(cas), "convkv-rows %s rows=%u finalv",
                  dynamic ? "dyn" : "static", rows);
    ok &= CompareBytes(cas, got_finalv.data(), 0, ref_finalv.data(),
                       seg_floats * sizeof(float), true);
  } catch (const std::exception& e) {
    Report(dynamic ? "convkv-rows dyn throw" : "convkv-rows static throw",
           false, e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

// One ConvResid case (2304 channels): rows sequential single-row calls vs
// one rows call. Mode 0 mirrors the attn-out production call (do_add,
// conv_out == x, separate add/out, padded strides); mode 1 mirrors the
// ffn-out production call (do_add, conv_out == x, add == out); mode 2 is
// the block-start copy (no add, all buffers separate).
bool RunResid(std::mt19937& rng, std::uint32_t rows, std::uint32_t seg,
              int mode, bool capture = true) {
  const std::uint32_t channels = kHidden;
  const bool padded = mode == 0;
  const std::uint32_t xs = padded ? channels + 64 : channels;
  const std::uint32_t cs = padded ? channels + 64 : channels;
  const std::uint32_t as = padded ? channels + 32 : channels;
  const std::uint32_t os = padded ? channels + 64 : channels;
  const std::uint32_t seg_floats = channels * (kWidth - 1);
  const bool do_add = mode != 2;
  const float inv = InvStatic();
  std::vector<float> h_x(rows * xs);
  std::vector<float> h_w(channels * kWidth);
  std::vector<float> h_add(do_add ? rows * as : 0);
  std::vector<float> h_state(kStateFloats);
  Fill(rng, &h_x, -1.0F, 1.0F);
  Fill(rng, &h_w, -1.0F, 1.0F);
  if (do_add) {
    Fill(rng, &h_add, -2.0F, 2.0F);
  }
  Fill(rng, &h_state, -1.0F, 1.0F);
  DevMem d_x(h_x.size() * sizeof(float));
  DevMem d_w(h_w.size() * sizeof(float));
  // conv_out aliases x in modes 0/1 (production); separate in mode 2.
  DevMem d_conv(mode == 2 ? rows * cs * sizeof(float) : 16);
  DevMem d_add(do_add ? h_add.size() * sizeof(float) : 16);
  // out aliases add in mode 1 (production ffn-out); separate otherwise.
  DevMem d_out(mode == 1 ? 16 : rows * os * sizeof(float));
  DevMem d_state(h_state.size() * sizeof(float));
  DevMem d_rowst(rows * kStateFloats * sizeof(float));
  CopyHtoD(d_x.p, h_x);
  CopyHtoD(d_w.p, h_w);
  if (do_add) {
    CopyHtoD(d_add.p, h_add);
  }
  bool ok = true;
  const char* tag = mode == 0 ? "attn" : (mode == 1 ? "ffn" : "copy");
  try {
    CopyHtoD(d_state.p, h_state);
    if (mode == 2) {
      std::vector<float> zeros(rows * cs, 0.0F);
      CopyHtoD(d_conv.p, zeros);
    }
    std::vector<float> ref_conv(rows * channels);
    std::vector<float> ref_out(rows * channels);
    std::vector<float> ref_rowst(rows * seg_floats);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const float* xr = static_cast<const float*>(d_x.p) + r * xs;
      float* convr = mode == 2 ? static_cast<float*>(d_conv.p) + r * cs
                               : const_cast<float*>(xr);
      const float* addr =
          do_add ? static_cast<const float*>(d_add.p) + r * as : nullptr;
      float* outr = mode == 1 ? const_cast<float*>(addr)
                              : static_cast<float*>(d_out.p) + r * os;
      superroc::hip::LaunchInkling2ConvResid(
          xr, static_cast<float*>(d_state.p), seg,
          static_cast<const float*>(d_w.p), convr, channels, kWidth, inv,
          mode == 1 ? outr : addr, outr, do_add, nullptr);
      std::vector<float> gc = CopyDtoH(convr, channels);
      std::vector<float> go = CopyDtoH(outr, channels);
      std::memcpy(ref_conv.data() + r * channels, gc.data(),
                  channels * sizeof(float));
      std::memcpy(ref_out.data() + r * channels, go.data(),
                  channels * sizeof(float));
      if (capture) {
        std::vector<float> seg_now =
            CopyDtoH(static_cast<const float*>(d_state.p) + seg * (kWidth - 1),
                     seg_floats);
        std::memcpy(ref_rowst.data() + r * seg_floats, seg_now.data(),
                    seg_floats * sizeof(float));
      }
    }
    std::vector<float> ref_final = CopyDtoH(
        static_cast<const float*>(d_state.p) + seg * (kWidth - 1), seg_floats);
    // Rows call on the same layout.
    CopyHtoD(d_x.p, h_x);
    if (do_add) {
      CopyHtoD(d_add.p, h_add);
    }
    CopyHtoD(d_state.p, h_state);
    if (mode == 2) {
      std::vector<float> zeros(rows * cs, 0.0F);
      CopyHtoD(d_conv.p, zeros);
    }
    float* rows_conv =
        mode == 2 ? static_cast<float*>(d_conv.p) : static_cast<float*>(d_x.p);
    const std::uint32_t rows_cs = mode == 2 ? cs : xs;
    const float* rows_add =
        do_add ? static_cast<const float*>(d_add.p) : nullptr;
    float* rows_out =
        mode == 1 ? static_cast<float*>(d_add.p) : static_cast<float*>(d_out.p);
    const std::uint32_t rows_os = mode == 1 ? as : os;
    superroc::hip::LaunchInkling2ConvResidRows(
        static_cast<const float*>(d_x.p), xs, static_cast<float*>(d_state.p),
        seg, static_cast<const float*>(d_w.p), rows_conv, rows_cs, channels,
        rows, kWidth, inv, rows_add, as, rows_out, rows_os, do_add,
        capture ? static_cast<float*>(d_rowst.p) : nullptr,
        capture ? kStateFloats : 0, nullptr);
    if (!HipOk(hipDeviceSynchronize(), "sync resid rows")) {
      return false;
    }
    const std::vector<float> got_x =
        CopyDtoH(static_cast<float*>(d_x.p), h_x.size());
    const std::vector<float> got_conv =
        mode == 2 ? CopyDtoH(static_cast<float*>(d_conv.p), rows * cs) : got_x;
    const std::uint32_t got_cs = mode == 2 ? cs : xs;
    const std::vector<float> got_outv =
        mode == 1 ? CopyDtoH(static_cast<float*>(d_add.p), rows * as)
                  : CopyDtoH(static_cast<float*>(d_out.p), rows * os);
    const std::uint32_t got_os = mode == 1 ? as : os;
    std::vector<float> got_final = CopyDtoH(
        static_cast<const float*>(d_state.p) + seg * (kWidth - 1), seg_floats);
    std::vector<float> got_rowst =
        CopyDtoH(static_cast<float*>(d_rowst.p), rows * kStateFloats);
    char cas[128];
    for (std::uint32_t r = 0; r < rows; ++r) {
      std::snprintf(cas, sizeof(cas), "convresid-rows %s rows=%u r=%u conv",
                    tag, rows, r);
      ok &= CompareBytes(cas, got_conv.data(), r * got_cs * sizeof(float),
                         ref_conv.data() + r * channels,
                         channels * sizeof(float), true);
      std::snprintf(cas, sizeof(cas), "convresid-rows %s rows=%u r=%u out", tag,
                    rows, r);
      ok &= CompareBytes(cas, got_outv.data(), r * got_os * sizeof(float),
                         ref_out.data() + r * channels,
                         channels * sizeof(float), true);
      if (capture) {
        std::snprintf(cas, sizeof(cas), "convresid-rows %s rows=%u r=%u state",
                      tag, rows, r);
        ok &= CompareBytes(
            cas, got_rowst.data(),
            (r * kStateFloats + seg * (kWidth - 1)) * sizeof(float),
            ref_rowst.data() + r * seg_floats, seg_floats * sizeof(float),
            true);
      }
    }
    std::snprintf(cas, sizeof(cas), "convresid-rows %s rows=%u final", tag,
                  rows);
    ok &= CompareBytes(cas, got_final.data(), 0, ref_final.data(),
                       seg_floats * sizeof(float), true);
  } catch (const std::exception& e) {
    Report(std::string("convresid-rows ") + tag + " throw", false, e.what());
    return false;
  }
  ++g_cases;
  return ok;
}

double MedianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

// Timing on the fused production path (ConvKV dynamic, rows 8): 8
// single-row calls vs one rows call. 2 warm-up + 20 samples, median ms.
bool RunTime(std::mt19937& rng, double* single_ms, double* rows_ms) {
  constexpr std::uint32_t rows = 8;
  constexpr std::uint32_t kv = kKv;
  const std::uint32_t ts = kWidth * kHeads;
  const float inv = InvDynamic();
  std::vector<float> h_xk(rows * kv);
  std::vector<float> h_xv(rows * kv);
  std::vector<float> h_wk(kv * kWidth);
  std::vector<float> h_wv(kv * kWidth);
  std::vector<float> h_tapk(rows * ts);
  std::vector<float> h_tapv(rows * ts);
  std::vector<float> h_state(kStateFloats);
  Fill(rng, &h_xk, -1.0F, 1.0F);
  Fill(rng, &h_xv, -1.0F, 1.0F);
  Fill(rng, &h_wk, -1.0F, 1.0F);
  Fill(rng, &h_wv, -1.0F, 1.0F);
  Fill(rng, &h_tapk, -0.5F, 0.5F);
  Fill(rng, &h_tapv, -0.5F, 0.5F);
  Fill(rng, &h_state, -1.0F, 1.0F);
  DevMem d_xk(h_xk.size() * sizeof(float));
  DevMem d_xv(h_xv.size() * sizeof(float));
  DevMem d_wk(h_wk.size() * sizeof(float));
  DevMem d_wv(h_wv.size() * sizeof(float));
  DevMem d_tapk(h_tapk.size() * sizeof(float));
  DevMem d_tapv(h_tapv.size() * sizeof(float));
  DevMem d_outk(rows * kv * sizeof(float));
  DevMem d_outv(rows * kv * sizeof(float));
  DevMem d_state(h_state.size() * sizeof(float));
  CopyHtoD(d_xk.p, h_xk);
  CopyHtoD(d_xv.p, h_xv);
  CopyHtoD(d_wk.p, h_wk);
  CopyHtoD(d_wv.p, h_wv);
  CopyHtoD(d_tapk.p, h_tapk);
  CopyHtoD(d_tapv.p, h_tapv);
  CopyHtoD(d_state.p, h_state);
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  if (!HipOk(hipEventCreate(&start), "create start") ||
      !HipOk(hipEventCreate(&stop), "create stop")) {
    return false;
  }
  try {
    for (int i = 0; i < 2; ++i) {
      superroc::hip::LaunchInkling2ConvKVRows(
          static_cast<const float*>(d_xk.p), kv,
          static_cast<const float*>(d_xv.p), kv, static_cast<float*>(d_state.p),
          kSegK, kSegV, static_cast<const float*>(d_wk.p),
          static_cast<const float*>(d_wv.p),
          static_cast<const float*>(d_tapk.p), ts,
          static_cast<const float*>(d_tapv.p), ts, kHeadCh,
          static_cast<float*>(d_outk.p), kv, static_cast<float*>(d_outv.p), kv,
          kv, rows, kWidth, inv, nullptr, 0, nullptr);
      for (std::uint32_t r = 0; r < rows; ++r) {
        superroc::hip::LaunchInkling2ConvKV(
            static_cast<const float*>(d_xk.p) + r * kv,
            static_cast<const float*>(d_xv.p) + r * kv,
            static_cast<float*>(d_state.p), kSegK, kSegV,
            static_cast<const float*>(d_wk.p),
            static_cast<const float*>(d_wv.p),
            static_cast<const float*>(d_tapk.p) + r * ts,
            static_cast<const float*>(d_tapv.p) + r * ts, kHeadCh,
            static_cast<float*>(d_outk.p) + r * kv,
            static_cast<float*>(d_outv.p) + r * kv, kv, kWidth, inv, nullptr);
      }
    }
    if (!HipOk(hipDeviceSynchronize(), "sync warmup")) {
      return false;
    }
    std::vector<double> samples;
    samples.reserve(20);
    for (int i = 0; i < 20; ++i) {
      HipOk(hipEventRecord(start, nullptr), "record start");
      superroc::hip::LaunchInkling2ConvKVRows(
          static_cast<const float*>(d_xk.p), kv,
          static_cast<const float*>(d_xv.p), kv, static_cast<float*>(d_state.p),
          kSegK, kSegV, static_cast<const float*>(d_wk.p),
          static_cast<const float*>(d_wv.p),
          static_cast<const float*>(d_tapk.p), ts,
          static_cast<const float*>(d_tapv.p), ts, kHeadCh,
          static_cast<float*>(d_outk.p), kv, static_cast<float*>(d_outv.p), kv,
          kv, rows, kWidth, inv, nullptr, 0, nullptr);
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
        superroc::hip::LaunchInkling2ConvKV(
            static_cast<const float*>(d_xk.p) + r * kv,
            static_cast<const float*>(d_xv.p) + r * kv,
            static_cast<float*>(d_state.p), kSegK, kSegV,
            static_cast<const float*>(d_wk.p),
            static_cast<const float*>(d_wv.p),
            static_cast<const float*>(d_tapk.p) + r * ts,
            static_cast<const float*>(d_tapv.p) + r * ts, kHeadCh,
            static_cast<float*>(d_outk.p) + r * kv,
            static_cast<float*>(d_outv.p) + r * kv, kv, kWidth, inv, nullptr);
      }
      HipOk(hipEventRecord(stop, nullptr), "record stop");
      HipOk(hipEventSynchronize(stop), "sync stop");
      float ms = 0.0F;
      HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      samples.push_back(ms);
    }
    *single_ms = MedianMs(samples);
  } catch (const std::exception& e) {
    Report("conv-rows timing", false, e.what());
    return false;
  }
  HipOk(hipEventDestroy(start), "destroy start");
  HipOk(hipEventDestroy(stop), "destroy stop");
  std::cout << "CONV-ROWS time rows=8 single-x8=" << *single_ms
            << "ms rows=" << *rows_ms << "ms\n";
  return g_fail == 0;
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_conv_rows_test: no HIP device; skipping\n";
    return 77;
  }
  // Every rows launcher refuses rows outside 1..8.
  int refused = 0;
  try {
    superroc::hip::LaunchInkling2ConvRows(
        nullptr, 0, nullptr, 0, nullptr, nullptr, 0, kHeadCh, nullptr, 0, kKv,
        9, kWidth, InvStatic(), nullptr, 0, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2ConvRows(
        nullptr, 0, nullptr, 0, nullptr, nullptr, 0, kHeadCh, nullptr, 0, kKv,
        0, kWidth, InvStatic(), nullptr, 0, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2ConvKVRows(
        nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, nullptr, nullptr, 0,
        nullptr, 0, kHeadCh, nullptr, 0, nullptr, 0, kKv, 9, kWidth,
        InvDynamic(), nullptr, 0, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2ConvKVRows(
        nullptr, 0, nullptr, 0, nullptr, 0, 0, nullptr, nullptr, nullptr, 0,
        nullptr, 0, kHeadCh, nullptr, 0, nullptr, 0, kKv, 0, kWidth,
        InvDynamic(), nullptr, 0, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2ConvResidRows(
        nullptr, 0, nullptr, 0, nullptr, nullptr, 0, kHidden, 9, kWidth,
        InvStatic(), nullptr, 0, nullptr, 0, true, nullptr, 0, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  try {
    superroc::hip::LaunchInkling2ConvResidRows(
        nullptr, 0, nullptr, 0, nullptr, nullptr, 0, kHidden, 0, kWidth,
        InvStatic(), nullptr, 0, nullptr, 0, false, nullptr, 0, nullptr);
  } catch (const std::runtime_error&) {
    ++refused;
  }
  Report("conv-rows refused", refused == 6,
         refused == 6 ? "all threw" : "missing throw");
  std::mt19937 rng(20261128u);
  for (std::uint32_t r = 1; r <= 8; ++r) {
    RunConv(rng, r, false);
    RunConv(rng, r, true);
    RunConvKV(rng, r, false);
    RunConvKV(rng, r, true);
    RunResid(rng, r, kSegAttn, 0);
    RunResid(rng, r, kSegFfn, 1);
    RunResid(rng, r, kSegAttn, 2);
  }
  // row_state_out == nullptr: outputs and final state still exact.
  RunConv(rng, 8, true, false);
  RunConvKV(rng, 8, true, false);
  RunResid(rng, 8, kSegFfn, 1, false);
  double single_ms = 0.0;
  double rows_ms = 0.0;
  if (g_fail == 0) {
    RunTime(rng, &single_ms, &rows_ms);
  }
  std::cout << "CONV-ROWS-SUMMARY exact-cases=" << g_cases
            << " rows8 single-x8=" << single_ms << "ms rows=" << rows_ms
            << "ms\n";
  if (g_fail == 0) {
    std::cout << "INKLING2_CONV_ROWS ALL PASS\n";
  }
  return g_fail;
}
#endif
