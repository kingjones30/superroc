// Per-kernel table of the Inkling 2 decode attention group at
// pos 512. Times each elementwise kernel around the attention call with the
// exact shapes the decode step uses (heads 24, kv_heads 8, head_dim 128,
// rel_dims 16, extent 1024, attn 3072, tau at pos 512), plus the q/k/v/rel
// buffer sizes per slot. hipEvent around one launch, 3 warmups + 20 timed.
// Launches/token come from src/models/inkling2/hip/inkling2_decode.hip:
// SWA slot x40: clips x3, reltable, kvwrite, dattn split+combine, sigm = 8;
// full slot x8: + tau scaleby x2 = 10; total 400 (352 before the gate GEMV:
// 40x7 + 8x9). Exit 0 prints the table, 1 on HIP failure, 77 no HIP.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/inkling2_kernels.hpp"
#include "src/models/inkling2/hip/inkling2_prefill_attention.hpp"

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_attn_group_bench built without HIP\n";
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
constexpr std::uint32_t kAttn = kHeads * kHeadDim;        // 3072
constexpr std::uint32_t kKv = kKvHeads * kHeadDim;        // 1024
constexpr std::uint32_t kRel = kHeads * kRelDims;         // 384
constexpr std::uint32_t kTable = (kExtent + 1) * kHeads;  // 24600
constexpr float kQkClip = 22.627F;
constexpr float kRelClip = 8.0F;
// tau = 1 + 0.1*log(max(1,(pos+1)/8192)) at pos 512: (513/8192) < 1 -> 1.0.
constexpr float kTau = 1.0F;
constexpr float kEps = 1e-6F;

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL hip " << what << " code=" << static_cast<int>(err) << " ("
            << hipGetErrorString(err) << ")\n";
  g_fail = 1;
  return false;
}

std::string F(double v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.6g", v);
  return b;
}

// Times `launch` (one kernel) with hipEvents: 3 warmups + 20 timed.
void Bench(const std::string& name, std::uint32_t launches_per_token,
           const std::function<void(hipStream_t)>& launch) {
  hipStream_t stream = nullptr;
  if (!HipOk(hipStreamCreate(&stream), "stream create")) {
    return;
  }
  try {
    for (int w = 0; w < 3; ++w) {
      launch(stream);
    }
    if (!HipOk(hipDeviceSynchronize(), "warmup sync")) {
      return;
    }
    hipEvent_t start = nullptr, stop = nullptr;
    if (!HipOk(hipEventCreate(&start), "event start") ||
        !HipOk(hipEventCreate(&stop), "event stop")) {
      return;
    }
    bool ok = HipOk(hipEventRecord(start, stream), "record start");
    constexpr int kReps = 20;
    for (int r = 0; ok && r < kReps; ++r) {
      launch(stream);
    }
    ok = ok && HipOk(hipEventRecord(stop, stream), "record stop") &&
         HipOk(hipEventSynchronize(stop), "sync stop");
    float total_ms = 0.0F;
    if (ok) {
      ok = HipOk(hipEventElapsedTime(&total_ms, start, stop), "elapsed");
    }
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
    if (ok) {
      const double us = static_cast<double>(total_ms) * 1000.0 / kReps;
      std::cout << "bench " << name << " us=" << F(us)
                << " launches_per_token=" << launches_per_token
                << " token_us=" << F(us * launches_per_token) << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL bench " << name << " threw: " << e.what() << "\n";
    g_fail = 1;
  }
  (void)hipStreamDestroy(stream);
}

float* DevFloat(std::size_t n) {
  float* p = nullptr;
  if (!HipOk(hipMalloc(&p, n * sizeof(float)), "malloc float")) {
    return nullptr;
  }
  if (!HipOk(hipMemset(p, 0, n * sizeof(float)), "memset float")) {
    (void)hipFree(p);
    return nullptr;
  }
  return p;
}

}  // namespace

int main() {
  int device_count = 0;
  const hipError_t status = hipGetDeviceCount(&device_count);
  if (status != hipSuccess || device_count == 0) {
    std::cout << "inkling2_attn_group_bench: no HIP device; skipping\n";
    return 77;
  }
  // Buffers sized like one decode slot's scratch at pos 512.
  float *q = DevFloat(kAttn), *k = DevFloat(kKv), *v = DevFloat(kKv),
        *rel = DevFloat(kRel), *table = DevFloat(kTable),
        *attn = DevFloat(kAttn), *gate = DevFloat(kAttn),
        *q_clip = DevFloat(kAttn), *k_clip = DevFloat(kKv),
        *rel_clip = DevFloat(kRel), *bias = DevFloat(kExtent * kRelDims),
        *sinks = DevFloat(kHeads);
  __half* kh = nullptr;
  __half* vh = nullptr;
  if (!HipOk(hipMalloc(&kh, static_cast<std::size_t>(kKvHeads) * 32768 *
                                kHeadDim * sizeof(__half)),
             "malloc kh") ||
      !HipOk(hipMalloc(&vh, static_cast<std::size_t>(kKvHeads) * 32768 *
                                kHeadDim * sizeof(__half)),
             "malloc vh")) {
    return 1;
  }
  if (q == nullptr || k == nullptr || v == nullptr || rel == nullptr ||
      table == nullptr || attn == nullptr || gate == nullptr ||
      q_clip == nullptr || rel_clip == nullptr || bias == nullptr ||
      sinks == nullptr) {
    return 1;
  }
  // k_clip unused (k launch passes nullptr scale) but kept for symmetry.
  (void)k_clip;
  std::cout << "shapes attn=" << kAttn << " kv=" << kKv << " rel=" << kRel
            << " table=" << kTable << " tau=" << F(kTau) << "\n";

  // Launches/token at pos 512 from inkling2_decode.hip: SWA x40, full x8.
  Bench("L2Clip_q heads=24x128+scale", 48, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2L2Clip(q, q_clip, q, kHeads, kHeadDim, kQkClip,
                                        s);
  });
  Bench("L2Clip_k kvheads=8x128", 48, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2L2Clip(k, nullptr, k, kKvHeads, kHeadDim,
                                        kQkClip, s);
  });
  Bench("PerHeadRmsNorm_v kvheads=8x128(norms_mix)", 48, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2PerHeadRmsNorm(v, v, kKvHeads, kHeadDim, kEps,
                                                s);
  });
  Bench("L2Clip_rel heads=24x16+scale", 48, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2L2Clip(rel, rel_clip, rel, kHeads, kRelDims,
                                        kRelClip, s);
  });
  Bench("ScaleBy_q_tau n=3072(full-only)", 8, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2ScaleBy(q, kAttn, kTau, s);
  });
  Bench("ScaleBy_rel_tau n=384(full-only)", 8, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2ScaleBy(rel, kRel, kTau, s);
  });
  Bench("RelTable 24x1025", 48, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2RelTable(bias, rel, sinks, table, kRelDims,
                                          kExtent, kHeads, s);
  });
  Bench("KvWriteF16 8x128 row512", 48, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2KvWriteF16(k, v, kh, vh, kKvHeads, kHeadDim,
                                            32768U, 512U, s);
  });
  Bench("SigmoidMul n=3072", 48, [&](hipStream_t s) {
    superroc::hip::LaunchInkling2SigmoidMul(attn, gate, kAttn, s);
  });

  (void)hipFree(q);
  (void)hipFree(k);
  (void)hipFree(v);
  (void)hipFree(rel);
  (void)hipFree(table);
  (void)hipFree(attn);
  (void)hipFree(gate);
  (void)hipFree(q_clip);
  (void)hipFree(k_clip);
  (void)hipFree(rel_clip);
  (void)hipFree(bias);
  (void)hipFree(sinks);
  (void)hipFree(kh);
  (void)hipFree(vh);
  return g_fail;
}
#endif
