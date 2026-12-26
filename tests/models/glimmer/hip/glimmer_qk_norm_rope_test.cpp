// The one-pass per-head RMS norm and rotation (LaunchGlimmerBatchedQkNormRope)
// must give the bytes of the two launches it replaces on the rotating layers
// of the prompt path. Exit 0 pass, 1 fail.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL glimmer_qk_norm_rope_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

#include "src/models/qwen/hip/ops/norm_residual.hpp"

namespace {

int Fail(const char* msg) {
  std::cerr << "FAIL " << msg << '\n';
  return 1;
}

bool HipOk(hipError_t err, const char* what) {
  if (err == hipSuccess) {
    return true;
  }
  std::cerr << "FAIL " << what << " hip " << static_cast<int>(err) << '\n';
  return false;
}

std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
float NextFloat() {
  rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
  const std::uint32_t u = static_cast<std::uint32_t>(rng >> 33);
  return (static_cast<float>(u & 0xFFFFU) / 32768.0F) - 1.0F;
}

int RunCase(std::uint32_t batch, std::uint32_t count, std::uint32_t rotary_dim,
            std::uint32_t start_pos, hipStream_t stream) {
  constexpr std::uint32_t kHeadDim = 128U;
  constexpr float kTheta = 10000.0F;
  constexpr float kEps = 1.0e-6F;
  const std::size_t elems = static_cast<std::size_t>(batch) * count * kHeadDim;
  std::vector<float> host_x(elems), host_w(kHeadDim);
  for (float& v : host_x) {
    v = NextFloat() * 3.0F;
  }
  for (float& v : host_w) {
    v = 1.0F + NextFloat() * 0.25F;
  }
  float* dx = nullptr;
  float* dw = nullptr;
  float* dref = nullptr;
  float* dfused = nullptr;
  if (!HipOk(hipMalloc(&dx, elems * sizeof(float)), "malloc x") ||
      !HipOk(hipMalloc(&dw, kHeadDim * sizeof(float)), "malloc w") ||
      !HipOk(hipMalloc(&dref, elems * sizeof(float)), "malloc ref") ||
      !HipOk(hipMalloc(&dfused, elems * sizeof(float)), "malloc fused")) {
    return 1;
  }
  auto cleanup = [&] {
    hipFree(dx);
    hipFree(dw);
    hipFree(dref);
    hipFree(dfused);
  };
  if (!HipOk(hipMemcpy(dx, host_x.data(), elems * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy x") ||
      !HipOk(hipMemcpy(dw, host_w.data(), kHeadDim * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy w") ||
      !HipOk(
          hipMemcpy(dref, dx, elems * sizeof(float), hipMemcpyDeviceToDevice),
          "seed ref") ||
      !HipOk(
          hipMemcpy(dfused, dx, elems * sizeof(float), hipMemcpyDeviceToDevice),
          "seed fused")) {
    cleanup();
    return 1;
  }
  // Reference: warp per-head norm, then the batched rope in place.
  superroc::hip::LaunchBatchedPerHeadRMSNormWarp(dref, dw, dref, batch, count,
                                                 kHeadDim, kEps, stream);
  if (!HipOk(hipGetLastError(), "warp norm")) {
    cleanup();
    return 1;
  }
  const auto rope = superroc::hip::LaunchGlimmerBatchedNormRope(
      dref, count, kHeadDim, rotary_dim, start_pos, batch, kTheta, stream);
  if (!rope.ok) {
    cleanup();
    return Fail("reference rope refused");
  }
  const auto fused = superroc::hip::LaunchGlimmerBatchedQkNormRope(
      dfused, dw, dfused, count, kHeadDim, rotary_dim, start_pos, batch, kTheta,
      kEps, stream);
  if (!fused.ok) {
    cleanup();
    return Fail("fused norm rope refused");
  }
  if (!HipOk(hipStreamSynchronize(stream), "sync")) {
    cleanup();
    return 1;
  }
  std::vector<float> ref(elems), got(elems);
  if (!HipOk(hipMemcpy(ref.data(), dref, elems * sizeof(float),
                       hipMemcpyDeviceToHost),
             "read ref") ||
      !HipOk(hipMemcpy(got.data(), dfused, elems * sizeof(float),
                       hipMemcpyDeviceToHost),
             "read fused")) {
    cleanup();
    return 1;
  }
  cleanup();
  // Equal bytes mean something only on real values: every head of every row
  // must be finite, not zero and different from the input.
  for (std::size_t at = 0; at < elems; at += kHeadDim) {
    float energy = 0.0F;
    bool changed = false;
    for (std::size_t i = at; i < at + kHeadDim; ++i) {
      energy += ref[i] * ref[i];
      changed |= ref[i] != host_x[i];
    }
    if (!std::isfinite(energy) || !(energy > 1.0F) || !changed) {
      return Fail("the reference holds no usable values");
    }
  }
  if (std::memcmp(ref.data(), got.data(), elems * sizeof(float)) != 0) {
    float gap = 0.0F;
    for (std::size_t i = 0; i < elems; ++i) {
      gap = std::max(gap, OrInf(std::fabs(ref[i] - got[i])));
    }
    std::cerr << "FAIL fused != sequential batch=" << batch
              << " count=" << count << " rotary=" << rotary_dim
              << " start=" << start_pos << " maxabs=" << gap << '\n';
    return 1;
  }
  return 0;
}

}  // namespace

int main() {
  hipStream_t stream = nullptr;
  if (!HipOk(hipStreamCreate(&stream), "create stream")) {
    return 1;
  }
  int rc = 0;
  // Q shape (32 heads), KV shape (2 heads), ragged and aligned batches,
  // a deep start position, and a partial rotary width.
  rc |= RunCase(1, 32, 128, 0, stream);
  rc |= RunCase(37, 32, 128, 5, stream);
  rc |= RunCase(2048, 32, 128, 0, stream);
  rc |= RunCase(738, 2, 128, 2048, stream);
  rc |= RunCase(2112, 2, 128, 28672, stream);
  rc |= RunCase(129, 32, 64, 999, stream);
  rc |= RunCase(65, 2, 2, 4096, stream);
  // Refusals: wrong head dim is impossible through this launcher's
  // fixed audit (head_dim is a parameter), so probe rotary edges.
  {
    float* d = nullptr;
    if (!HipOk(hipMalloc(&d, 128 * sizeof(float)), "malloc probe")) {
      return 1;
    }
    const auto odd = superroc::hip::LaunchGlimmerBatchedQkNormRope(
        d, nullptr, d, 1, 128, 63, 0, 1, 10000.0F, 1.0e-6F, stream);
    const auto wide = superroc::hip::LaunchGlimmerBatchedQkNormRope(
        d, nullptr, d, 1, 64, 64, 0, 1, 10000.0F, 1.0e-6F, stream);
    hipFree(d);
    if (odd.ok || wide.ok) {
      rc |= Fail("expected refusal for odd rotary / head_dim 64");
    }
  }
  hipStreamDestroy(stream);
  if (rc == 0) {
    std::cout << "QKNORMROPE-OK\n";
  }
  return rc;
}
#endif
