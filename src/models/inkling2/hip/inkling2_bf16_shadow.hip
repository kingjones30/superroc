// BF16 shadows for decode. One kernel per new pointer writes the high 16
// bits and raises a device flag when any low 16 bits are nonzero; one stream
// sync then decides cache-vs-free. Buffers live for the process.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling2/hip/inkling2_bf16_shadow.hpp"

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "src/core/hip/hip_utils.hpp"

namespace superroc::hip {
namespace {

std::mutex& ShadowMutex() {
  static std::mutex mutex;
  return mutex;
}

struct ShadowEntry {
  const std::uint16_t* ptr = nullptr;
  std::size_t n = 0;
  bool built = false;
};

std::unordered_map<const void*, ShadowEntry>& ShadowCache() {
  static std::unordered_map<const void*, ShadowEntry> cache;
  return cache;
}

// Read on every lookup (one getenv per shadow lookup, not per element): the
// only observable contract is =0 -> always nullptr, and the exactness test
// toggles it between its F32 and BF16 passes in one process.
bool Bf16ShadowsOff() {
  const char* env = std::getenv("SUPERROC_INK_BF16");
  return env != nullptr && std::strcmp(env, "0") == 0;
}

__global__ void InkBf16ConvertKernel(const float* in, std::uint16_t* out,
                                     std::size_t n, int* bad) {
  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = tid; i < n; i += stride) {
    const std::uint32_t bits = __float_as_uint(in[i]);
    out[i] = static_cast<std::uint16_t>(bits >> 16);
    if ((bits & 0xFFFFu) != 0u) {
      atomicOr(bad, 1);
    }
  }
}

}  // namespace

const std::uint16_t* Inkling2Bf16Shadow(const void* f32_dev, std::size_t n,
                                        hipStream_t stream) {
  if (f32_dev == nullptr || n == 0 || Bf16ShadowsOff()) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(ShadowMutex());
  auto& cache = ShadowCache();
  auto it = cache.find(f32_dev);
  if (it != cache.end()) {
    if (it->second.built && it->second.n == n) {
      return it->second.ptr;
    }
    // Same address, different size: the old input was freed and its address
    // reused. The stale buffer is always wrong, so drop it and rebuild.
    // (Production weights are never freed, so this only fires for recycled
    // test/scratch addresses.)
    if (it->second.built && it->second.ptr != nullptr) {
      HIP_CHECK(hipFree(const_cast<std::uint16_t*>(it->second.ptr)));
    }
    cache.erase(it);
  }
  std::uint16_t* out = nullptr;
  HIP_CHECK(hipMalloc(&out, n * sizeof(std::uint16_t)));
  int* bad = nullptr;
  HIP_CHECK(hipMalloc(&bad, sizeof(int)));
  HIP_CHECK(hipMemsetAsync(bad, 0, sizeof(int), stream));
  constexpr std::uint32_t kThreads = 256;
  std::uint32_t blocks = static_cast<std::uint32_t>((n + kThreads - 1) / kThreads);
  if (blocks == 0) {
    blocks = 1;
  }
  InkBf16ConvertKernel<<<blocks, kThreads, 0, stream>>>(
      static_cast<const float*>(f32_dev), out, n, bad);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(stream));
  int bad_h = 1;
  HIP_CHECK(hipMemcpy(&bad_h, bad, sizeof(int), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(bad));
  if (bad_h != 0) {
    HIP_CHECK(hipFree(out));
    cache[f32_dev] = {nullptr, n, true};
    return nullptr;
  }
  cache[f32_dev] = {out, n, true};
  return out;
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
