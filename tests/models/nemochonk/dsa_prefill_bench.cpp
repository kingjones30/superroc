// Microseconds per DSA PREFILL layer: dense causal attention over 2048
// tokens (context 2048), and the sparse pipeline (indexer keys, scores,
// top-2048, gather attention) for 2048 new tokens on top of 6144 cached.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/dsa.hpp"
#include "src/models/nemochonk/kernels/rocm/dsa_prefill.hpp"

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

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0f;
  }
  return values;
}

template<typename Fn>
double TimeUs(Fn&& launch, int iterations) {
  for (int i = 0; i < 3; ++i) {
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
  constexpr std::uint32_t kIdim = nc::kDsaIndexerDim;
  constexpr std::uint32_t kCtx = 8192;
  constexpr std::uint32_t kTokens = 2048;
  constexpr std::uint32_t kStart = kCtx - kTokens;

  const std::vector<float> q = MakeValues(
      std::size_t{kTokens} * nc::kDsaHeads * kDim, 0xfeed0001u, 1.0f);
  const std::vector<float> kf =
      MakeValues(std::size_t{kCtx} * kDim, 0xfeed0002u, 1.0f);
  const std::vector<float> vf =
      MakeValues(std::size_t{kCtx} * kDim, 0xfeed0003u, 1.0f);
  const std::vector<float> k_proj =
      MakeValues(std::size_t{kCtx} * kIdim, 0xfeed0004u, 1.0f);
  const std::vector<float> norm_w = MakeValues(kIdim, 0xfeed0005u, 1.0f);
  const std::vector<float> norm_b = MakeValues(kIdim, 0xfeed0006u, 1.0f);
  const std::vector<float> q_index = MakeValues(
      std::size_t{kTokens} * nc::kDsaIndexerHeads * kIdim, 0xfeed0007u, 1.0f);
  const std::vector<float> w_index = MakeValues(
      std::size_t{kTokens} * nc::kDsaIndexerHeads, 0xfeed0008u, 1.0f);

  float* dq = nullptr;
  __half* dk = nullptr;
  __half* dv = nullptr;
  __half* dkey = nullptr;
  float* dproj = nullptr;
  float* dnw = nullptr;
  float* dnb = nullptr;
  float* dq_index = nullptr;
  float* dw_index = nullptr;
  float* dscores = nullptr;
  float* dout = nullptr;
  std::int32_t* dids = nullptr;
  std::int32_t* dcount = nullptr;
  CheckHip(hipMalloc(&dq, q.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dk, std::size_t{kCtx} * kDim * sizeof(__half)), "malloc");
  CheckHip(hipMalloc(&dv, std::size_t{kCtx} * kDim * sizeof(__half)), "malloc");
  CheckHip(hipMalloc(&dkey, std::size_t{kCtx} * kIdim * sizeof(__half)),
           "malloc");
  CheckHip(hipMalloc(&dproj, k_proj.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dnw, norm_w.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dnb, norm_b.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dq_index, q_index.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dw_index, w_index.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dscores, std::size_t{kTokens} * kCtx * sizeof(float)),
           "malloc");
  CheckHip(hipMalloc(&dout, q.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dids, std::size_t{kTokens} * nc::kDsaTopK *
                                sizeof(std::int32_t)),
           "malloc");
  CheckHip(hipMalloc(&dcount, kTokens * sizeof(std::int32_t)), "malloc");
  CheckHip(
      hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice),
      "copy");
  CheckHip(hipMemcpy(dproj, k_proj.data(), k_proj.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dnw, norm_w.data(), norm_w.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dnb, norm_b.data(), norm_b.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dq_index, q_index.data(), q_index.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dw_index, w_index.data(), w_index.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  // kf/vf are float; the caches are __half: convert on the host instead.
  {
    std::vector<__half> kh(kf.size());
    std::vector<__half> vh(vf.size());
    for (std::size_t i = 0; i < kh.size(); ++i) {
      kh[i] = __float2half_rn(kf[i]);
      vh[i] = __float2half_rn(vf[i]);
    }
    CheckHip(hipMemcpy(dk, kh.data(), kh.size() * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy k cache");
    CheckHip(hipMemcpy(dv, vh.data(), vh.size() * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy v cache");
  }

  CheckHip(hipDeviceSynchronize(), "sync setup");
  (void)nc::DsaIndexerKey(dproj, dnw, dnb, dkey, kCtx, 0, 1e-6f, nullptr);
  CheckHip(hipDeviceSynchronize(), "sync key init");

  const double dense_us = TimeUs(
      [&] {
        (void)nc::DsaPrefillAttentionDense(dq, dk, dv, dout, 2048, 0, 2048,
                                           nullptr);
      },
      10);
  CheckHip(hipDeviceSynchronize(), "sync dense");

  const double keys_us = TimeUs(
      [&] {
        (void)nc::DsaIndexerKey(dproj, dnw, dnb, dkey, kTokens, kStart, 1e-6f,
                                nullptr);
      },
      10);
  const double scores_us = TimeUs(
      [&] {
        (void)nc::DsaPrefillIndexerScores(dq_index, dw_index, dkey, dscores,
                                          kTokens, kStart, kCtx, nullptr);
      },
      10);
  const double topk_us = TimeUs(
      [&] {
        (void)nc::DsaPrefillIndexerTopk(dscores, dids, dcount, kTokens, kStart,
                                        kCtx, nullptr);
      },
      10);
  const double sparse_us = TimeUs(
      [&] {
        (void)nc::DsaPrefillAttentionSparse(dq, dk, dv, dids, dcount, dout,
                                            kTokens, kStart, kCtx, nullptr);
      },
      10);
  CheckHip(hipDeviceSynchronize(), "sync sparse");
  std::printf(
      "dsa_prefill dense 2048: %.1f us | sparse (2048 on 6144): keys %.1f + "
      "scores %.1f + topk %.1f + attention %.1f = %.1f us\n",
      dense_us, keys_us, scores_us, topk_us, sparse_us,
      keys_us + scores_us + topk_us + sparse_us);
  const double dense512_us = TimeUs(
      [&] {
        (void)nc::DsaPrefillAttentionDense(dq, dk, dv, dout, 512, 0, 512,
                                           nullptr);
      },
      10);
  std::printf("dsa_prefill dense 512: %.1f us\n", dense512_us);
  // Sparse 2048-on-30720 (context 32768).
  {
    constexpr std::uint32_t kCtx32 = 32768;
    constexpr std::uint32_t kStart32 = kCtx32 - kTokens;
    const std::vector<float> kf32 =
        MakeValues(std::size_t{kCtx32} * kDim, 0xfeed1002u, 1.0f);
    const std::vector<float> vf32 =
        MakeValues(std::size_t{kCtx32} * kDim, 0xfeed1003u, 1.0f);
    const std::vector<float> kproj32 =
        MakeValues(std::size_t{kCtx32} * kIdim, 0xfeed1004u, 1.0f);
    __half* dk32 = nullptr;
    __half* dv32 = nullptr;
    __half* dkey32 = nullptr;
    float* dproj32 = nullptr;
    float* dscores32 = nullptr;
    CheckHip(hipMalloc(&dk32, std::size_t{kCtx32} * kDim * sizeof(__half)),
             "malloc32");
    CheckHip(hipMalloc(&dv32, std::size_t{kCtx32} * kDim * sizeof(__half)),
             "malloc32");
    CheckHip(hipMalloc(&dkey32, std::size_t{kCtx32} * kIdim * sizeof(__half)),
             "malloc32");
    CheckHip(hipMalloc(&dproj32, kproj32.size() * sizeof(float)), "malloc32");
    CheckHip(
        hipMalloc(&dscores32, std::size_t{kTokens} * kCtx32 * sizeof(float)),
        "malloc32");
    std::vector<__half> kh32(kf32.size());
    std::vector<__half> vh32(vf32.size());
    for (std::size_t i = 0; i < kh32.size(); ++i) {
      kh32[i] = __float2half_rn(kf32[i]);
      vh32[i] = __float2half_rn(vf32[i]);
    }
    CheckHip(hipMemcpy(dk32, kh32.data(), kh32.size() * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy32");
    CheckHip(hipMemcpy(dv32, vh32.data(), vh32.size() * sizeof(__half),
                       hipMemcpyHostToDevice),
             "copy32");
    CheckHip(hipMemcpy(dproj32, kproj32.data(), kproj32.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy32");
    CheckHip(hipDeviceSynchronize(), "sync32 setup");
    (void)nc::DsaIndexerKey(dproj32, dnw, dnb, dkey32, kCtx32, 0, 1e-6f,
                            nullptr);
    CheckHip(hipDeviceSynchronize(), "sync32 keys");
    const double scores32_us = TimeUs(
        [&] {
          (void)nc::DsaPrefillIndexerScores(dq_index, dw_index, dkey32,
                                            dscores32, kTokens, kStart32,
                                            kCtx32, nullptr);
        },
        5);
    const double topk32_us = TimeUs(
        [&] {
          (void)nc::DsaPrefillIndexerTopk(dscores32, dids, dcount, kTokens,
                                          kStart32, kCtx32, nullptr);
        },
        5);
    const double sparse32_us = TimeUs(
        [&] {
          (void)nc::DsaPrefillAttentionSparse(dq, dk32, dv32, dids, dcount,
                                              dout, kTokens, kStart32, kCtx32,
                                              nullptr);
        },
        5);
    CheckHip(hipDeviceSynchronize(), "sync32 sparse");
    std::printf(
        "dsa_prefill sparse (2048 on 30720): scores %.1f + topk %.1f + "
        "attention %.1f = %.1f us\n",
        scores32_us, topk32_us, sparse32_us,
        scores32_us + topk32_us + sparse32_us);
    (void)hipFree(dk32);
    (void)hipFree(dv32);
    (void)hipFree(dkey32);
    (void)hipFree(dproj32);
    (void)hipFree(dscores32);
  }

  (void)hipFree(dq);
  (void)hipFree(dk);
  (void)hipFree(dv);
  (void)hipFree(dkey);
  (void)hipFree(dproj);
  (void)hipFree(dnw);
  (void)hipFree(dnb);
  (void)hipFree(dq_index);
  (void)hipFree(dw_index);
  (void)hipFree(dscores);
  (void)hipFree(dout);
  (void)hipFree(dids);
  (void)hipFree(dcount);
  return 0;
}
