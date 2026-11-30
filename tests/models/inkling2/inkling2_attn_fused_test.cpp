// Fused attention kernels vs the separate launches, bit for bit.
// The prologue (LaunchInkling2AttnPrologue) vs clips + tau scalebys, the
// (LaunchInkling2RelNormKv) vs value norm + F16 kv write + relative table,
// and the V2 combine gate epilogue vs V2 + SigmoidMul. Random inputs, exact
// memcmp of every written buffer (q, k, v, planes, table, attn). Two cases:
// SWA (no tau) and full (tau = 1.0314, non-1 to exercise the post-scale).
// Exit 0 pass, 1 fail, 77 no HIP.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_decode_attention.hpp"
#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_attn_fused_test built without HIP\n";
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
constexpr std::uint32_t kRelDims = 16U;
constexpr std::uint32_t kExtent = 1024U;
constexpr std::uint32_t kAttn = kHeads * kHeadDim;
constexpr std::uint32_t kKv = kKvHeads * kHeadDim;
constexpr std::uint32_t kRel = kHeads * kRelDims;
constexpr std::uint32_t kTable = (kExtent + 1) * kHeads;
constexpr std::uint32_t kPlaneRows = 1024U;
constexpr std::uint32_t kPos = 512U;
constexpr std::uint32_t kCells = kPos + 1;
constexpr float kQkClip = 22.627F;
constexpr float kRelClip = 8.0F;
constexpr float kEps = 1e-6F;

void Report(const std::string& cas, bool pass) {
  std::cout << (pass ? "PASS " : "FAIL ") << cas << "\n";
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

struct Buffers {
  float *q = nullptr, *k = nullptr, *v = nullptr, *rel = nullptr;
  float *q_scale = nullptr, *rel_scale = nullptr, *bias = nullptr;
  float *sinks = nullptr, *table = nullptr, *scores = nullptr;
  float *attn = nullptr, *gate = nullptr, *partials = nullptr;
  __half* kh = nullptr;
  __half* vh = nullptr;
};

bool Alloc(Buffers& b) {
  bool ok = true;
  const auto af = [&](float** p, std::size_t n) {
    ok = ok && HipOk(hipMalloc(p, n * sizeof(float)), "malloc");
  };
  af(&b.q, kAttn);
  af(&b.k, kKv);
  af(&b.v, kKv);
  af(&b.rel, kRel);
  af(&b.q_scale, kAttn);
  af(&b.rel_scale, kRel);
  af(&b.bias, kExtent * kRelDims);
  af(&b.sinks, kHeads);
  af(&b.table, kTable);
  af(&b.scores, kHeads * kCells);
  af(&b.attn, kAttn);
  af(&b.gate, kAttn);
  af(&b.partials,
     superroc::hip::Inkling2DattnV2PartialsElements(kHeads, kHeadDim));
  ok = ok && HipOk(hipMalloc(&b.kh, static_cast<std::size_t>(kKvHeads) *
                                        kPlaneRows * kHeadDim * sizeof(__half)),
                   "malloc kh");
  ok = ok && HipOk(hipMalloc(&b.vh, static_cast<std::size_t>(kKvHeads) *
                                        kPlaneRows * kHeadDim * sizeof(__half)),
                   "malloc vh");
  return ok;
}

void Free(Buffers& b) {
  for (float* p : {b.q, b.k, b.v, b.rel, b.q_scale, b.rel_scale, b.bias,
                   b.sinks, b.table, b.scores, b.attn, b.gate, b.partials}) {
    (void)hipFree(p);
  }
  (void)hipFree(b.kh);
  (void)hipFree(b.vh);
}

// Fill the inputs (not the outputs) with fixed-seed random data.
void Fill(std::mt19937& rng, Buffers& b) {
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::uniform_real_distribution<float> pos(0.5F, 2.0F);
  std::vector<float> h;
  h.reserve(kTable);
  const auto put = [&](float* d, std::size_t n, bool positive) {
    h.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      h[i] = positive ? pos(rng) : dist(rng);
    }
    HipOk(hipMemcpy(d, h.data(), n * sizeof(float), hipMemcpyHostToDevice),
          "fill");
  };
  put(b.q, kAttn, false);
  put(b.k, kKv, false);
  put(b.v, kKv, false);
  put(b.rel, kRel, false);
  put(b.q_scale, kAttn, true);
  put(b.rel_scale, kRel, true);
  put(b.bias, kExtent * kRelDims, false);
  put(b.sinks, kHeads, false);
  put(b.gate, kAttn, false);
}

// One buffer, device to host, exact bytes.
bool Same(float* d, const std::vector<float>& ref, const char* what) {
  std::vector<float> h(ref.size());
  if (!HipOk(hipMemcpy(h.data(), d, h.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "readback")) {
    return false;
  }
  if (std::memcmp(h.data(), ref.data(), h.size() * sizeof(float)) != 0) {
    std::size_t bad = 0;
    for (std::size_t i = 0; i < h.size(); ++i) {
      if (h[i] != ref[i]) {
        bad = i;
        break;
      }
    }
    std::cerr << "FAIL mismatch " << what << " first at " << bad << " got "
              << h[bad] << " want " << ref[bad] << "\n";
    return false;
  }
  return true;
}

bool SameHalf(__half* d, const std::vector<__half>& ref, const char* what) {
  std::vector<__half> h(ref.size());
  if (!HipOk(hipMemcpy(h.data(), d, h.size() * sizeof(__half),
                       hipMemcpyDeviceToHost),
             "readback")) {
    return false;
  }
  if (std::memcmp(h.data(), ref.data(), h.size() * sizeof(__half)) != 0) {
    std::cerr << "FAIL mismatch " << what << "\n";
    return false;
  }
  return true;
}

std::vector<float> Get(float* d, std::size_t n) {
  std::vector<float> h(n);
  HipOk(hipMemcpy(h.data(), d, n * sizeof(float), hipMemcpyDeviceToHost),
        "readback");
  return h;
}

std::vector<__half> GetHalf(__half* d, std::size_t n) {
  std::vector<__half> h(n);
  HipOk(hipMemcpy(h.data(), d, n * sizeof(__half), hipMemcpyDeviceToHost),
        "readback");
  return h;
}

void RunCase(std::mt19937& rng, const std::string& name, bool full) {
  Buffers b;
  if (!Alloc(b)) {
    return;
  }
  const float tau = full ? 1.0314F : 1.0F;
  hipStream_t stream = nullptr;
  if (!HipOk(hipStreamCreate(&stream), "stream create")) {
    Free(b);
    return;
  }
  bool ok = true;
  try {
    // Reference: the separate launches on one copy of the inputs.
    const std::mt19937 saved = rng;
    Fill(rng, b);
    superroc::hip::LaunchInkling2L2Clip(b.q, b.q_scale, b.q, kHeads, kHeadDim,
                                        kQkClip, stream);
    superroc::hip::LaunchInkling2L2Clip(b.k, nullptr, b.k, kKvHeads, kHeadDim,
                                        kQkClip, stream);
    superroc::hip::LaunchInkling2PerHeadRmsNorm(b.v, b.v, kKvHeads, kHeadDim,
                                                kEps, stream);
    superroc::hip::LaunchInkling2L2Clip(b.rel, b.rel_scale, b.rel, kHeads,
                                        kRelDims, kRelClip, stream);
    if (full) {
      superroc::hip::LaunchInkling2ScaleBy(b.q, kAttn, tau, stream);
      superroc::hip::LaunchInkling2ScaleBy(b.rel, kRel, tau, stream);
    }
    superroc::hip::LaunchInkling2RelTable(b.bias, b.rel, b.sinks, b.table,
                                          kRelDims, kExtent, kHeads, stream);
    superroc::hip::LaunchInkling2KvWriteF16(b.k, b.v, b.kh, b.vh, kKvHeads,
                                            kHeadDim, kPlaneRows, kPos, stream);
    superroc::hip::LaunchInkling2DecodeAttentionV2(
        b.q, b.kh, b.vh, b.table, b.scores, kCells, b.attn, b.partials, kHeads,
        kKvHeads, kHeadDim, kCells, kPlaneRows, 1U, kPos, kExtent, stream,
        nullptr);
    superroc::hip::LaunchInkling2SigmoidMul(b.attn, b.gate, kAttn, stream);
    if (!HipOk(hipDeviceSynchronize(), "ref sync")) {
      ok = false;
    }
    const std::vector<float> q_ref = Get(b.q, kAttn);
    const std::vector<float> k_ref = Get(b.k, kKv);
    const std::vector<float> v_ref = Get(b.v, kKv);
    const std::vector<float> rel_ref = Get(b.rel, kRel);
    const std::vector<float> table_ref = Get(b.table, kTable);
    const std::vector<__half> kh_ref = GetHalf(
        b.kh, static_cast<std::size_t>(kKvHeads) * kPlaneRows * kHeadDim);
    const std::vector<__half> vh_ref = GetHalf(
        b.vh, static_cast<std::size_t>(kKvHeads) * kPlaneRows * kHeadDim);
    const std::vector<float> attn_ref = Get(b.attn, kAttn);

    // Fused: the same inputs (restored rng state), the fused prologue + V2 +
    // gate.
    rng = saved;
    Fill(rng, b);
    superroc::hip::LaunchInkling2AttnPrologue(
        b.q, b.q_scale, b.k, b.rel, b.rel_scale, kHeads, kKvHeads, kHeadDim,
        kRelDims, kQkClip, kRelClip, tau, full, stream);
    superroc::hip::LaunchInkling2RelNormKv(
        b.v, b.k, b.kh, b.vh, b.bias, b.rel, b.sinks, b.table, kKvHeads,
        kHeadDim, kRelDims, kExtent, kHeads, kPlaneRows, kPos, kEps, stream);
    superroc::hip::LaunchInkling2DecodeAttentionV2(
        b.q, b.kh, b.vh, b.table, b.scores, kCells, b.attn, b.partials, kHeads,
        kKvHeads, kHeadDim, kCells, kPlaneRows, 1U, kPos, kExtent, stream,
        b.gate);
    if (!HipOk(hipDeviceSynchronize(), "fused sync")) {
      ok = false;
    }
    ok = Same(b.q, q_ref, "q") && ok;
    ok = Same(b.k, k_ref, "k") && ok;
    ok = Same(b.v, v_ref, "v") && ok;
    ok = Same(b.rel, rel_ref, "rel") && ok;
    ok = Same(b.table, table_ref, "table") && ok;
    ok = SameHalf(b.kh, kh_ref, "kh") && ok;
    ok = SameHalf(b.vh, vh_ref, "vh") && ok;
    ok = Same(b.attn, attn_ref, "attn") && ok;
  } catch (const std::exception& e) {
    std::cerr << "FAIL " << name << " threw: " << e.what() << "\n";
    ok = false;
  }
  (void)hipStreamDestroy(stream);
  Free(b);
  Report(name + " (bitwise)", ok);
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_attn_fused_test: no HIP device; skipping\n";
    return 77;
  }
  std::mt19937 rng(20261122);
  RunCase(rng, "swa", false);
  RunCase(rng, "full", true);
  return g_fail;
}
#endif
