// Microseconds per DSA layer at decode width (one token) for contexts 1K,
// 8K and 32K with the KV cache filled with random data: the f16 append plus
// the attention over the whole causal context.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/dsa.hpp"

namespace nc = superroc::models::nemochonk::rocm;
namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
  }
}

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::uint16_t RandomHalf(std::uint32_t* state) {
  const std::uint32_t r = NextRandom(state);
  return static_cast<std::uint16_t>(((r & 1U) << 15) | ((12U + ((r >> 1) & 3U))
                                                        << 10) |
                                    ((r >> 8) & 0x3FFU));
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0f;
  }
  return values;
}

template <typename Fn>
double TimeUs(Fn&& launch, int iterations) {
  for (int i = 0; i < 5; ++i) {
    launch();
  }
  CheckHip(hipDeviceSynchronize(), "warmup sync");
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  CheckHip(hipEventCreate(&start), "event create");
  CheckHip(hipEventCreate(&stop), "event create");
  CheckHip(hipEventRecord(start), "event record");
  for (int i = 0; i < iterations; ++i) {
    launch();
  }
  CheckHip(hipEventRecord(stop), "event record");
  CheckHip(hipEventSynchronize(stop), "event sync");
  float ms = 0.0f;
  CheckHip(hipEventElapsedTime(&ms, start, stop), "event elapsed");
  CheckHip(hipEventDestroy(start), "event destroy");
  CheckHip(hipEventDestroy(stop), "event destroy");
  return static_cast<double>(ms) * 1000.0 / iterations;
}

}  // namespace

int main() {
  constexpr std::uint32_t kDim = nc::kDsaHeadDim;
  constexpr std::uint32_t kTokens = 1;
  std::uint32_t state = 0x2468ace0u;
  for (const std::uint32_t context : {1024U, 8192U, 32768U}) {
    std::vector<std::uint16_t> k_host(std::size_t{context} * kDim);
    std::vector<std::uint16_t> v_host(k_host.size());
    for (std::size_t i = 0; i < k_host.size(); ++i) {
      k_host[i] = RandomHalf(&state);
      v_host[i] = RandomHalf(&state);
    }
    const std::vector<float> k_new = MakeValues(std::size_t{kTokens} * kDim,
                                                state + 1);
    const std::vector<float> v_new = MakeValues(std::size_t{kTokens} * kDim,
                                                state + 2);
    const std::vector<float> q =
        MakeValues(std::size_t{kTokens} * nc::kDsaHeads * kDim, state + 3);

    std::uint16_t* dk = nullptr;
    std::uint16_t* dv = nullptr;
    float* dk_new = nullptr;
    float* dv_new = nullptr;
    float* dq = nullptr;
    float* dout = nullptr;
    CheckHip(hipMalloc(&dk, k_host.size() * sizeof(std::uint16_t)), "malloc");
    CheckHip(hipMalloc(&dv, v_host.size() * sizeof(std::uint16_t)), "malloc");
    CheckHip(hipMalloc(&dk_new, k_new.size() * sizeof(float)), "malloc");
    CheckHip(hipMalloc(&dv_new, v_new.size() * sizeof(float)), "malloc");
    CheckHip(hipMalloc(&dq, q.size() * sizeof(float)), "malloc");
    CheckHip(hipMalloc(&dout, q.size() * sizeof(float)), "malloc");
    CheckHip(hipMemcpy(dk, k_host.data(), k_host.size() * sizeof(std::uint16_t),
                       hipMemcpyHostToDevice),
             "copy");
    CheckHip(hipMemcpy(dv, v_host.data(), v_host.size() * sizeof(std::uint16_t),
                       hipMemcpyHostToDevice),
             "copy");
    CheckHip(hipMemcpy(dk_new, k_new.data(), k_new.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy");
    CheckHip(hipMemcpy(dv_new, v_new.data(), v_new.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy");
    CheckHip(hipMemcpy(dq, q.data(), q.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy");

    const std::uint32_t start_pos = context - kTokens;
    const int iterations = context >= 32768 ? 100 : (context >= 8192 ? 200 : 500);
    const double append_us = TimeUs(
        [&] {
          (void)nc::DsaKvAppend(dk_new, dv_new, reinterpret_cast<__half*>(dk),
                                reinterpret_cast<__half*>(dv), kTokens,
                                start_pos, nullptr);
        },
        iterations);
    const double attn_us = TimeUs(
        [&] {
          (void)nc::DsaAttention(dq, reinterpret_cast<const __half*>(dk),
                                 reinterpret_cast<const __half*>(dv), dout,
                                 kTokens, start_pos, context, nullptr, nullptr,
                                 0, nullptr);
        },
        iterations);
    std::printf(
        "dsa decode ctx=%u: append %.1f us, attention %.1f us, layer %.1f us\n",
        context, append_us, attn_us, append_us + attn_us);

    // The path the model takes above a 2048-token context: indexer score and
    // select, then the attention over the chosen 2048 keys.
    if (context > nc::kDsaTopK) {
      constexpr std::uint32_t kIdim = nc::kDsaIndexerDim;
      std::vector<std::uint16_t> key_host(std::size_t{context} * kIdim);
      for (std::uint16_t& h : key_host) {
        h = RandomHalf(&state);
      }
      const std::vector<float> q_index =
          MakeValues(std::size_t{nc::kDsaIndexerHeads} * kIdim, state + 4);
      const std::vector<float> q_weights =
          MakeValues(nc::kDsaIndexerHeads, state + 5);
      std::uint16_t* dkey = nullptr;
      float* dqi = nullptr;
      float* dwi = nullptr;
      std::int32_t* dids = nullptr;
      std::int32_t* dcount = nullptr;
      CheckHip(hipMalloc(&dkey, key_host.size() * sizeof(std::uint16_t)),
               "malloc");
      CheckHip(hipMalloc(&dqi, q_index.size() * sizeof(float)), "malloc");
      CheckHip(hipMalloc(&dwi, q_weights.size() * sizeof(float)), "malloc");
      CheckHip(hipMalloc(&dids, std::size_t{nc::kDsaTopK} * sizeof(std::int32_t)),
               "malloc");
      CheckHip(hipMalloc(&dcount, sizeof(std::int32_t)), "malloc");
      CheckHip(hipMemcpy(dkey, key_host.data(),
                         key_host.size() * sizeof(std::uint16_t),
                         hipMemcpyHostToDevice),
               "copy key cache");
      CheckHip(hipMemcpy(dqi, q_index.data(), q_index.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy index q");
      CheckHip(hipMemcpy(dwi, q_weights.data(),
                         q_weights.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "copy index weights");
      const double indexer_us = TimeUs(
          [&] {
            (void)nc::DsaIndexerTopK(dqi, dwi,
                                     reinterpret_cast<const __half*>(dkey),
                                     kTokens, start_pos, context, dids, dcount,
                                     nullptr);
          },
          iterations);
      const double path_attn_us = TimeUs(
          [&] {
            (void)nc::DsaAttention(dq, reinterpret_cast<const __half*>(dk),
                                   reinterpret_cast<const __half*>(dv), dout,
                                   kTokens, start_pos, context, dids, dcount,
                                   nc::kDsaTopK, nullptr);
          },
          iterations);
      std::printf(
          "dsa model path ctx=%u: indexer %.1f us, attention %.1f us, path "
          "%.1f us\n",
          context, indexer_us, path_attn_us, indexer_us + path_attn_us);
      (void)hipFree(dkey);
      (void)hipFree(dqi);
      (void)hipFree(dwi);
      (void)hipFree(dids);
      (void)hipFree(dcount);
    }
    (void)hipFree(dk);
    (void)hipFree(dv);
    (void)hipFree(dk_new);
    (void)hipFree(dv_new);
    (void)hipFree(dq);
    (void)hipFree(dout);
  }
  return 0;
}
