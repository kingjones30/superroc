// R-row (1..8) fused control vs one single-row fused call
// per row, on synthetic weights at the real shapes. No model file.
//
// Shape: hidden 2304, rank 64, count 1..4. Weight kinds: F32 (one poisoned
// element, so the F32 kernels run) and BF16-shadow (rounded, so the
// widening kernels run); the test asserts the shadow builder's null/non-null
// answer to prove both instantiations ran. Strides: contiguous and padded.
// Per case: one LaunchInkling2ControlFusedRows call vs one
// LaunchInkling2ControlFused call per row; memcmp of every output (cur of
// every control, user pair/gate/gain/forget) — 0 differing bytes, else the
// first difference and exit 1. Timing (count 4, rows 8, BF16-shadow):
// 2 warm-up + 20 samples, median ms per call for single-row x 8 vs rows.
//
// Every device buffer is allocated up front per case and lives until main
// returns: the shadow cache is keyed by device pointer, so freeing a weight
// buffer and reallocating the same address mid-run would alias a stale
// entry.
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

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_ctrl_rows_test built without HIP\n";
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

void PoisonOne(std::vector<float>* v, std::size_t i) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &(*v)[i], 4);
  bits |= 0x1u;
  if ((bits & 0xFFFFu) == 0u) {
    bits |= 0x2u;
  }
  std::memcpy(&(*v)[i], &bits, 4);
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

// memcmp of one row slice (n floats at offset) of two buffers.
bool CompareRow(const char* cas, const std::vector<float>& got,
                std::size_t got_off, const std::vector<float>& ref,
                std::size_t n) {
  bool pass = got_off + n <= got.size() && n <= ref.size();
  std::size_t diff = 0;
  std::size_t first = 0;
  if (pass) {
    for (std::size_t i = 0; i < n; ++i) {
      if (std::memcmp(&got[got_off + i], &ref[i], sizeof(float)) != 0) {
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
    std::snprintf(nums, sizeof(nums), "diffbytes=0/%zu", n * 4);
  } else if (got_off + n > got.size() || n > ref.size()) {
    std::snprintf(nums, sizeof(nums), "size %zu+%zu vs %zu", got_off, n,
                  ref.size());
  } else {
    std::uint32_t a = 0, b = 0;
    std::memcpy(&a, &got[got_off + first], 4);
    std::memcpy(&b, &ref[first], 4);
    std::snprintf(nums, sizeof(nums),
                  "diffbytes=%zu/%zu first=%zu got=%a(0x%08x) ref=%a(0x%08x)",
                  diff * 4, n * 4, first, (double)got[got_off + first], a,
                  (double)ref[first], b);
  }
  Report(cas, pass, nums);
  return pass;
}

constexpr std::uint32_t kHidden = 2304;
constexpr std::uint32_t kRank = 64;
constexpr float kEps = 1e-6F;
constexpr std::uint32_t kMaxCount = 4;

struct CaseBufs {
  std::uint32_t count = 0;
  std::uint32_t rows = 0;
  std::uint32_t row_stride = 0;
  std::uint32_t pair_stride = 0;
  std::uint32_t gate_stride = 0;
  std::uint32_t out_stride = 0;
  std::vector<DevMem> d_down;
  std::vector<DevMem> d_gain;
  std::vector<DevMem> d_forget;
  std::vector<DevMem> d_cur;
  std::vector<DevMem> d_msg;
  DevMem d_upair;
  DevMem d_ugate;
  DevMem d_ugain;
  DevMem d_uforget;
  DevMem d_1cur;
  DevMem d_1msg;
  DevMem d_1pair;
  DevMem d_1gate;
  DevMem d_1gain;
  DevMem d_1forget;
  CaseBufs(std::uint32_t c, std::uint32_t r, bool padded)
      : count(c),
        rows(r),
        row_stride(padded ? kHidden + 64 : kHidden),
        pair_stride(padded ? 2 * kHidden + 128 : 2 * kHidden),
        gate_stride(padded ? kRank + 16 : kRank),
        out_stride(padded ? kHidden + 64 : kHidden),
        d_upair(static_cast<std::size_t>(r) * pair_stride * sizeof(float)),
        d_ugate(static_cast<std::size_t>(r) * gate_stride * sizeof(float)),
        d_ugain(static_cast<std::size_t>(r) * out_stride * sizeof(float)),
        d_uforget(static_cast<std::size_t>(r) * out_stride * sizeof(float)),
        d_1cur(kHidden * sizeof(float)),
        d_1msg(kHidden * sizeof(float)),
        d_1pair(2 * kHidden * sizeof(float)),
        d_1gate(kRank * sizeof(float)),
        d_1gain(kHidden * sizeof(float)),
        d_1forget(kHidden * sizeof(float)) {
    d_down.reserve(c);
    d_gain.reserve(c);
    d_forget.reserve(c);
    d_cur.reserve(c);
    d_msg.reserve(c);
    for (std::uint32_t i = 0; i < c; ++i) {
      d_down.emplace_back(static_cast<std::size_t>(kRank) * 2 * kHidden *
                          sizeof(float));
      d_gain.emplace_back(static_cast<std::size_t>(kHidden) * kRank *
                          sizeof(float));
      d_forget.emplace_back(static_cast<std::size_t>(kHidden) * kRank *
                            sizeof(float));
      d_cur.emplace_back(static_cast<std::size_t>(r) * row_stride *
                         sizeof(float));
      d_msg.emplace_back(static_cast<std::size_t>(r) * row_stride *
                         sizeof(float));
    }
  }
};

std::vector<CaseBufs> g_bufs;

bool RunCase(std::mt19937& rng, std::uint32_t count, std::uint32_t rows,
             bool bf16, bool padded) {
  g_bufs.emplace_back(count, rows, padded);
  CaseBufs& b = g_bufs.back();
  const char* wtag = bf16 ? "bf16" : "f32";
  const char* stag = padded ? "pad" : "cont";
  // Weights are shared across rows; cur/message have one row-block each.
  std::vector<std::vector<float>> h_down(count), h_gain(count), h_forget(count);
  std::vector<std::vector<float>> h_cur(count), h_msg(count);
  for (std::uint32_t c = 0; c < count; ++c) {
    h_down[c].resize(static_cast<std::size_t>(kRank) * 2 * kHidden);
    h_gain[c].resize(static_cast<std::size_t>(kHidden) * kRank);
    h_forget[c].resize(static_cast<std::size_t>(kHidden) * kRank);
    h_cur[c].resize(static_cast<std::size_t>(rows) * b.row_stride);
    h_msg[c].resize(static_cast<std::size_t>(rows) * b.row_stride);
    Fill(rng, &h_down[c], -0.25F, 0.25F);
    Fill(rng, &h_gain[c], -0.25F, 0.25F);
    Fill(rng, &h_forget[c], -0.25F, 0.25F);
    Fill(rng, &h_cur[c], -2.0F, 2.0F);
    Fill(rng, &h_msg[c], -2.0F, 2.0F);
    if (bf16) {
      RoundToBf16(&h_down[c]);
      RoundToBf16(&h_gain[c]);
      RoundToBf16(&h_forget[c]);
    }
    CopyHtoD(b.d_down[c].p, h_down[c]);
    CopyHtoD(b.d_gain[c].p, h_gain[c]);
    CopyHtoD(b.d_forget[c].p, h_forget[c]);
    CopyHtoD(b.d_cur[c].p, h_cur[c]);
    CopyHtoD(b.d_msg[c].p, h_msg[c]);
  }
  if (!bf16) {
    // One poisoned element keeps the whole batch on the F32 kernels.
    std::vector<float> poisoned = h_down[0];
    PoisonOne(&poisoned, 0);
    CopyHtoD(b.d_down[0].p, poisoned);
  }
  // Prove which kernel instantiation both legs will run.
  const std::uint16_t* shadow = superroc::hip::Inkling2Bf16Shadow(
      b.d_down[0].p, static_cast<std::size_t>(kRank) * 2 * kHidden, nullptr);
  const bool shadow_ok = bf16 ? (shadow != nullptr) : (shadow == nullptr);
  {
    char cas[128];
    std::snprintf(cas, sizeof(cas), "ctrl-rows %s %s count=%u shadow-%s", wtag,
                  stag, count, shadow_ok ? "ok" : "WRONG");
    Report(cas, shadow_ok, shadow_ok ? "as expected" : "wrong path");
    if (!shadow_ok) {
      return false;
    }
  }
  std::vector<const float*> down_p(count), gain_p(count), forget_p(count);
  std::vector<float*> cur_p(count);
  std::vector<const float*> msg_p(count);
  for (std::uint32_t c = 0; c < count; ++c) {
    down_p[c] = static_cast<const float*>(b.d_down[c].p);
    gain_p[c] = static_cast<const float*>(b.d_gain[c].p);
    forget_p[c] = static_cast<const float*>(b.d_forget[c].p);
    cur_p[c] = static_cast<float*>(b.d_cur[c].p);
    msg_p[c] = static_cast<const float*>(b.d_msg[c].p);
  }
  try {
    superroc::hip::LaunchInkling2ControlFusedRows(
        down_p.data(), gain_p.data(), forget_p.data(), cur_p.data(),
        msg_p.data(), count, static_cast<float*>(b.d_upair.p),
        static_cast<float*>(b.d_ugate.p), static_cast<float*>(b.d_ugain.p),
        static_cast<float*>(b.d_uforget.p), kRank, kHidden, kEps, rows,
        b.row_stride, b.pair_stride, b.gate_stride, b.out_stride, nullptr);
  } catch (const std::exception& e) {
    Report("ctrl-rows rows-launch", false, e.what());
    return false;
  }
  if (!HipOk(hipDeviceSynchronize(), "sync rows")) {
    return false;
  }
  std::vector<std::vector<float>> cur_got(count);
  for (std::uint32_t c = 0; c < count; ++c) {
    cur_got[c] = CopyDtoH(static_cast<const float*>(b.d_cur[c].p),
                          static_cast<std::size_t>(rows) * b.row_stride);
  }
  std::vector<float> upair_got =
      CopyDtoH(static_cast<const float*>(b.d_upair.p),
               static_cast<std::size_t>(rows) * b.pair_stride);
  std::vector<float> ugate_got =
      CopyDtoH(static_cast<const float*>(b.d_ugate.p),
               static_cast<std::size_t>(rows) * b.gate_stride);
  std::vector<float> ugain_got =
      CopyDtoH(static_cast<const float*>(b.d_ugain.p),
               static_cast<std::size_t>(rows) * b.out_stride);
  std::vector<float> uforget_got =
      CopyDtoH(static_cast<const float*>(b.d_uforget.p),
               static_cast<std::size_t>(rows) * b.out_stride);
  // Reference: one single-row call per row (cur restored first: the rows
  // leg updates it in place).
  bool ok = true;
  for (std::uint32_t r = 0; r < rows; ++r) {
    std::vector<const float*> down_1(count);
    std::vector<const float*> gain_1(count);
    std::vector<const float*> forget_1(count);
    std::vector<float*> cur_1(count);
    std::vector<const float*> msg_1(count);
    // Stage per-control rows: the single-row launcher needs one cur and one
    // message pointer per control, so copy row r of each control into the
    // case's row-block at row 0 and point at it.
    for (std::uint32_t c = 0; c < count; ++c) {
      down_1[c] = down_p[c];
      gain_1[c] = gain_p[c];
      forget_1[c] = forget_p[c];
      HIP_CHECK(hipMemcpy(
          static_cast<char*>(b.d_cur[c].p),
          h_cur[c].data() + static_cast<std::size_t>(r) * b.row_stride,
          kHidden * sizeof(float), hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(
          static_cast<char*>(b.d_msg[c].p),
          h_msg[c].data() + static_cast<std::size_t>(r) * b.row_stride,
          kHidden * sizeof(float), hipMemcpyHostToDevice));
      cur_1[c] = static_cast<float*>(b.d_cur[c].p);
      msg_1[c] = static_cast<const float*>(b.d_msg[c].p);
    }
    try {
      superroc::hip::LaunchInkling2ControlFused(
          down_1.data(), gain_1.data(), forget_1.data(), cur_1.data(),
          msg_1.data(), count, static_cast<float*>(b.d_1pair.p),
          static_cast<float*>(b.d_1gate.p), static_cast<float*>(b.d_1gain.p),
          static_cast<float*>(b.d_1forget.p), kRank, kHidden, kEps, nullptr);
    } catch (const std::exception& e) {
      Report("ctrl-rows single-launch", false, e.what());
      return false;
    }
    if (!HipOk(hipDeviceSynchronize(), "sync single")) {
      return false;
    }
    char cas[160];
    for (std::uint32_t c = 0; c < count; ++c) {
      std::vector<float> cur_1 =
          CopyDtoH(static_cast<const float*>(b.d_cur[c].p), kHidden);
      // Restore the rows leg's row for the next iteration's staging.
      HIP_CHECK(hipMemcpy(
          static_cast<char*>(b.d_cur[c].p),
          cur_got[c].data() + static_cast<std::size_t>(r) * b.row_stride,
          kHidden * sizeof(float), hipMemcpyHostToDevice));
      std::snprintf(cas, sizeof(cas), "ctrl-rows %s %s c=%u rows=%u r=%u cur",
                    wtag, stag, c, rows, r);
      ok &= CompareRow(cas, cur_got[c],
                       static_cast<std::size_t>(r) * b.row_stride, cur_1,
                       kHidden);
    }
    std::vector<float> pair_1 =
        CopyDtoH(static_cast<const float*>(b.d_1pair.p), 2 * kHidden);
    std::vector<float> gate_1 =
        CopyDtoH(static_cast<const float*>(b.d_1gate.p), kRank);
    std::vector<float> gain_1v =
        CopyDtoH(static_cast<const float*>(b.d_1gain.p), kHidden);
    std::vector<float> forget_1v =
        CopyDtoH(static_cast<const float*>(b.d_1forget.p), kHidden);
    std::snprintf(cas, sizeof(cas), "ctrl-rows %s %s rows=%u r=%u pair", wtag,
                  stag, rows, r);
    ok &=
        CompareRow(cas, upair_got, static_cast<std::size_t>(r) * b.pair_stride,
                   pair_1, 2 * kHidden);
    std::snprintf(cas, sizeof(cas), "ctrl-rows %s %s rows=%u r=%u gate", wtag,
                  stag, rows, r);
    ok &=
        CompareRow(cas, ugate_got, static_cast<std::size_t>(r) * b.gate_stride,
                   gate_1, kRank);
    std::snprintf(cas, sizeof(cas), "ctrl-rows %s %s rows=%u r=%u gain", wtag,
                  stag, rows, r);
    ok &= CompareRow(cas, ugain_got, static_cast<std::size_t>(r) * b.out_stride,
                     gain_1v, kHidden);
    std::snprintf(cas, sizeof(cas), "ctrl-rows %s %s rows=%u r=%u forget", wtag,
                  stag, rows, r);
    ok &=
        CompareRow(cas, uforget_got, static_cast<std::size_t>(r) * b.out_stride,
                   forget_1v, kHidden);
  }
  // Restore the rows leg's cur blocks (the reference staging overwrote row 0).
  for (std::uint32_t c = 0; c < count; ++c) {
    CopyHtoD(b.d_cur[c].p, cur_got[c]);
    CopyHtoD(b.d_msg[c].p, h_msg[c]);
  }
  ++g_cases;
  return ok;
}

double MedianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

// Timing at count 4, rows 8, BF16-shadow: 8 single-row calls vs one rows
// call. 2 warm-up + 20 samples, median ms per call.
bool RunTime(std::mt19937& rng, double* single_ms, double* rows_ms) {
  constexpr std::uint32_t count = 4;
  constexpr std::uint32_t rows = 8;
  g_bufs.emplace_back(count, rows, false);
  CaseBufs& b = g_bufs.back();
  std::vector<const float*> down_p(count), gain_p(count), forget_p(count);
  std::vector<float*> cur_p(count);
  std::vector<const float*> msg_p(count);
  std::vector<std::vector<float>> h_cur(count), h_msg(count);
  for (std::uint32_t c = 0; c < count; ++c) {
    std::vector<float> w(static_cast<std::size_t>(kRank) * 2 * kHidden);
    Fill(rng, &w, -0.25F, 0.25F);
    RoundToBf16(&w);
    CopyHtoD(b.d_down[c].p, w);
    w.assign(static_cast<std::size_t>(kHidden) * kRank, 0.0F);
    Fill(rng, &w, -0.25F, 0.25F);
    RoundToBf16(&w);
    CopyHtoD(b.d_gain[c].p, w);
    Fill(rng, &w, -0.25F, 0.25F);
    RoundToBf16(&w);
    CopyHtoD(b.d_forget[c].p, w);
    h_cur[c].resize(static_cast<std::size_t>(rows) * b.row_stride);
    h_msg[c].resize(static_cast<std::size_t>(rows) * b.row_stride);
    Fill(rng, &h_cur[c], -2.0F, 2.0F);
    Fill(rng, &h_msg[c], -2.0F, 2.0F);
    CopyHtoD(b.d_cur[c].p, h_cur[c]);
    CopyHtoD(b.d_msg[c].p, h_msg[c]);
    down_p[c] = static_cast<const float*>(b.d_down[c].p);
    gain_p[c] = static_cast<const float*>(b.d_gain[c].p);
    forget_p[c] = static_cast<const float*>(b.d_forget[c].p);
    cur_p[c] = static_cast<float*>(b.d_cur[c].p);
    msg_p[c] = static_cast<const float*>(b.d_msg[c].p);
  }
  std::vector<float*> cur_1(count);
  std::vector<const float*> msg_1(count);
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  if (!HipOk(hipEventCreate(&start), "create start") ||
      !HipOk(hipEventCreate(&stop), "create stop")) {
    return false;
  }
  try {
    for (int i = 0; i < 2; ++i) {
      for (std::uint32_t c = 0; c < count; ++c) {
        CopyHtoD(b.d_cur[c].p, h_cur[c]);
      }
      superroc::hip::LaunchInkling2ControlFusedRows(
          down_p.data(), gain_p.data(), forget_p.data(), cur_p.data(),
          msg_p.data(), count, static_cast<float*>(b.d_upair.p),
          static_cast<float*>(b.d_ugate.p), static_cast<float*>(b.d_ugain.p),
          static_cast<float*>(b.d_uforget.p), kRank, kHidden, kEps, rows,
          b.row_stride, b.pair_stride, b.gate_stride, b.out_stride, nullptr);
      for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < count; ++c) {
          HIP_CHECK(hipMemcpy(
              static_cast<char*>(b.d_cur[c].p),
              h_cur[c].data() + static_cast<std::size_t>(r) * b.row_stride,
              kHidden * sizeof(float), hipMemcpyHostToDevice));
          HIP_CHECK(hipMemcpy(
              static_cast<char*>(b.d_msg[c].p),
              h_msg[c].data() + static_cast<std::size_t>(r) * b.row_stride,
              kHidden * sizeof(float), hipMemcpyHostToDevice));
          cur_1[c] = static_cast<float*>(b.d_cur[c].p);
          msg_1[c] = static_cast<const float*>(b.d_msg[c].p);
        }
        superroc::hip::LaunchInkling2ControlFused(
            down_p.data(), gain_p.data(), forget_p.data(), cur_1.data(),
            msg_1.data(), count, static_cast<float*>(b.d_1pair.p),
            static_cast<float*>(b.d_1gate.p), static_cast<float*>(b.d_1gain.p),
            static_cast<float*>(b.d_1forget.p), kRank, kHidden, kEps, nullptr);
      }
    }
    if (!HipOk(hipDeviceSynchronize(), "sync warmup")) {
      return false;
    }
    std::vector<double> samples;
    samples.reserve(20);
    for (int i = 0; i < 20; ++i) {
      for (std::uint32_t c = 0; c < count; ++c) {
        CopyHtoD(b.d_cur[c].p, h_cur[c]);
      }
      HipOk(hipEventRecord(start, nullptr), "record start");
      superroc::hip::LaunchInkling2ControlFusedRows(
          down_p.data(), gain_p.data(), forget_p.data(), cur_p.data(),
          msg_p.data(), count, static_cast<float*>(b.d_upair.p),
          static_cast<float*>(b.d_ugate.p), static_cast<float*>(b.d_ugain.p),
          static_cast<float*>(b.d_uforget.p), kRank, kHidden, kEps, rows,
          b.row_stride, b.pair_stride, b.gate_stride, b.out_stride, nullptr);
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
        for (std::uint32_t c = 0; c < count; ++c) {
          HIP_CHECK(hipMemcpy(
              static_cast<char*>(b.d_cur[c].p),
              h_cur[c].data() + static_cast<std::size_t>(r) * b.row_stride,
              kHidden * sizeof(float), hipMemcpyHostToDevice));
          HIP_CHECK(hipMemcpy(
              static_cast<char*>(b.d_msg[c].p),
              h_msg[c].data() + static_cast<std::size_t>(r) * b.row_stride,
              kHidden * sizeof(float), hipMemcpyHostToDevice));
          cur_1[c] = static_cast<float*>(b.d_cur[c].p);
          msg_1[c] = static_cast<const float*>(b.d_msg[c].p);
        }
        superroc::hip::LaunchInkling2ControlFused(
            down_p.data(), gain_p.data(), forget_p.data(), cur_1.data(),
            msg_1.data(), count, static_cast<float*>(b.d_1pair.p),
            static_cast<float*>(b.d_1gate.p), static_cast<float*>(b.d_1gain.p),
            static_cast<float*>(b.d_1forget.p), kRank, kHidden, kEps, nullptr);
      }
      HipOk(hipEventRecord(stop, nullptr), "record stop");
      HipOk(hipEventSynchronize(stop), "sync stop");
      float ms = 0.0F;
      HipOk(hipEventElapsedTime(&ms, start, stop), "elapsed");
      samples.push_back(ms);
    }
    *single_ms = MedianMs(samples);
  } catch (const std::exception& e) {
    Report("ctrl-rows timing", false, e.what());
    return false;
  }
  HipOk(hipEventDestroy(start), "destroy start");
  HipOk(hipEventDestroy(stop), "destroy stop");
  std::cout << "CTRL-ROWS time rows=8 single-x8=" << *single_ms
            << "ms rows=" << *rows_ms << "ms\n";
  return g_fail == 0;
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_ctrl_rows_test: no HIP device; skipping\n";
    return 77;
  }
  (void)::unsetenv("SUPERROC_INK_BF16");
  (void)::unsetenv("SUPERROC_INK_CTRL_FUSED");
  bool threw = false;
  try {
    superroc::hip::LaunchInkling2ControlFusedRows(
        nullptr, nullptr, nullptr, nullptr, nullptr, 1, nullptr, nullptr,
        nullptr, nullptr, kRank, kHidden, kEps, 9, kHidden, 2 * kHidden, kRank,
        kHidden, nullptr);
  } catch (const std::runtime_error&) {
    threw = true;
  } catch (...) {
  }
  Report("ctrl-rows rows=9 refused", threw, threw ? "threw" : "no throw");
  std::mt19937 rng(20261127u);
  for (int w = 0; w < 2; ++w) {
    for (int s = 0; s < 2; ++s) {
      for (std::uint32_t c = 1; c <= 4; ++c) {
        for (std::uint32_t r = 1; r <= 8; ++r) {
          RunCase(rng, c, r, w == 1, s == 1);
        }
      }
    }
  }
  double single_ms = 0.0;
  double rows_ms = 0.0;
  if (g_fail == 0) {
    RunTime(rng, &single_ms, &rows_ms);
  }
  std::cout << "CTRL-ROWS-SUMMARY exact-cases=" << g_cases
            << " rows8 single-x8=" << single_ms << "ms rows=" << rows_ms
            << "ms\n";
  if (g_fail == 0) {
    std::cout << "INKLING2_CTRL_ROWS ALL PASS\n";
  }
  return g_fail;
}
#endif
