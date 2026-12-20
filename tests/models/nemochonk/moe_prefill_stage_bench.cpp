// Per-STAGE microseconds of the latent-MoE PREFILL pipeline at
// T = 512, 2048 and 4096, real-size random MXFP4 weights for all 512
// experts: router GEMM + top-10, sort, activation quantise, grouped up
// GEMM, grouped down GEMM, combine. Same data as moe_prefill_bench.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/moe.hpp"
#include "src/models/nemochonk/kernels/rocm/moe_prefill.hpp"

namespace nc = superroc::models::nemochonk::rocm;
namespace {

constexpr float kRmsEps = 1e-5f;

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

std::vector<std::uint32_t> FillMxfp4(std::uint32_t seed, std::size_t bytes) {
  std::vector<std::uint32_t> storage(bytes / sizeof(std::uint32_t));
  std::uint32_t state = seed;
  for (std::uint32_t& word : storage) {
    word = NextRandom(&state);
  }
  auto* data = reinterpret_cast<std::uint8_t*>(storage.data());
  const std::size_t blocks = bytes / 17;
  for (std::size_t b = 0; b < blocks; ++b) {
    data[b * 17] = static_cast<std::uint8_t>(120 + (b % 8));
  }
  return storage;
}

template <typename Fn>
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
  constexpr std::uint32_t kMaxTokens = 4096;
  constexpr std::size_t kExperts = nc::kMoeExperts;
  const std::size_t up_bytes = kExperts * nc::kMoeUpExpertBytes;
  const std::size_t down_bytes = kExperts * nc::kMoeDownExpertBytes;
  const std::vector<std::uint32_t> up_words = FillMxfp4(0xabc12345u, up_bytes);
  const std::vector<std::uint32_t> down_words =
      FillMxfp4(0xabc12346u, down_bytes);

  std::uint8_t* dup = nullptr;
  std::uint8_t* ddown = nullptr;
  CheckHip(hipMalloc(&dup, up_bytes), "malloc up");
  CheckHip(hipMalloc(&ddown, down_bytes), "malloc down");
  CheckHip(hipMemcpy(dup, up_words.data(), up_bytes, hipMemcpyHostToDevice),
           "copy up");
  CheckHip(hipMemcpy(ddown, down_words.data(), down_bytes,
                     hipMemcpyHostToDevice), "copy down");

  const std::vector<float> sc = MakeValues(
      std::size_t{kMaxTokens} * nc::kMoeRouterIn, 0xabc12347u, 1.0f);
  const std::vector<float> gate =
      MakeValues(kExperts * nc::kMoeRouterIn, 0xabc12348u, 0.05f);
  const std::vector<float> bias = MakeValues(kExperts, 0xabc12349u, 0.5f);
  const std::vector<float> z = MakeValues(
      std::size_t{kMaxTokens} * nc::kMoeLatent, 0xabc1234au, 0.5f);
  const std::vector<float> norm = MakeValues(nc::kMoeLatent, 0xabc1234bu, 1.0f);

  float* dsc = nullptr;
  float* dgate = nullptr;
  float* dbias = nullptr;
  std::uint16_t* dgate_f16 = nullptr;
  float* dz = nullptr;
  float* dnorm = nullptr;
  float* dout = nullptr;
  void* dwork = nullptr;
  CheckHip(hipMalloc(&dsc, sc.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dgate, gate.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dbias, bias.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dgate_f16, gate.size() * sizeof(std::uint16_t)),
           "malloc");
  CheckHip(hipMalloc(&dz, z.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dnorm, norm.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dout, std::size_t{kMaxTokens} * nc::kMoeLatent *
                               sizeof(float)), "malloc");
  const std::size_t work_bytes = nc::MoePrefillWorkBytes(kMaxTokens);
  CheckHip(hipMalloc(&dwork, work_bytes), "malloc work");
  CheckHip(hipMemcpy(dsc, sc.data(), sc.size() * sizeof(float),
                     hipMemcpyHostToDevice), "copy");
  CheckHip(hipMemcpy(dgate, gate.data(), gate.size() * sizeof(float),
                     hipMemcpyHostToDevice), "copy");
  CheckHip(hipMemcpy(dbias, bias.data(), bias.size() * sizeof(float),
                     hipMemcpyHostToDevice), "copy");
  if (!nc::MoePrefillGateToF16(dgate, dgate_f16, nullptr)) {
    std::fprintf(stderr, "gate f16 round failed\n");
    return 2;
  }
  CheckHip(hipDeviceSynchronize(), "sync gate f16");
  CheckHip(hipMemcpy(dz, z.data(), z.size() * sizeof(float),
                     hipMemcpyHostToDevice), "copy");
  CheckHip(hipMemcpy(dnorm, norm.data(), norm.size() * sizeof(float),
                     hipMemcpyHostToDevice), "copy");

  for (const std::uint32_t tokens : {512U, 2048U, 4096U}) {
    const nc::MoePrefillWork w = nc::MoePrefillMakeWork(dwork, tokens);
    // Bring the pipeline's scratch to a steady state once, so every timed
    // stage runs on the same device state the full layer would see.
    (void)nc::MoePrefill(dsc, dgate_f16, dbias, dz, dup, ddown, dnorm, dout,
                         tokens, kRmsEps, dwork, work_bytes, nullptr);
    CheckHip(hipDeviceSynchronize(), "warmup sync");
    const double router_us = TimeUs(
        [&] {
          (void)nc::MoePrefillRouter(dsc, dgate_f16, dbias, w.logits,
                                     w.ids, w.weights, tokens, nullptr);
        },
        10);
    const double gemm_us = TimeUs(
        [&] {
          (void)nc::MoePrefillRouterGemm(dsc, dgate_f16, w.logits, tokens,
                                         nullptr);
        },
        10);
    if (!nc::MoePrefillResetFallbacks(nullptr)) {
      std::fprintf(stderr, "fallback reset failed\n");
      return 2;
    }
    const double topk_us = TimeUs(
        [&] {
          (void)nc::MoePrefillTopk(dsc, dgate_f16, dbias, w.logits, w.ids,
                                   w.weights, tokens, nullptr);
        },
        10);
    const std::uint32_t fallbacks = nc::MoePrefillReadFallbacks();
    const double sort_us = TimeUs(
        [&] {
          (void)nc::MoePrefillSort(w.ids, tokens, w, nullptr);
        },
        10);
    const double quant_us = TimeUs(
        [&] {
          (void)nc::MoePrefillQuant(dz, w, tokens, nullptr);
        },
        10);
    const double up_us = TimeUs(
        [&] {
          (void)nc::MoePrefillExpertsUp(dup, w, tokens, nullptr);
        },
        10);
    const double down_us = TimeUs(
        [&] {
          (void)nc::MoePrefillExpertsDown(ddown, w, tokens, nullptr);
        },
        10);
    const double combine_us = TimeUs(
        [&] {
          (void)nc::MoePrefillCombine(w, dnorm, dout, tokens, kRmsEps,
                                      nullptr);
        },
        10);
    std::printf(
        "moe_prefill stages T=%u: router %.1f us, sort %.1f us, quant %.1f"
        " us, up %.1f us, down %.1f us, combine %.1f us, sum %.1f us\n",
        tokens, router_us, sort_us, quant_us, up_us, down_us, combine_us,
        router_us + sort_us + quant_us + up_us + down_us + combine_us);
    std::printf(
        "moe_prefill router split T=%u: gemm %.1f us, topk %.1f us, fallback"
        " tokens %u over 10 topk launches\n",
        tokens, gemm_us, topk_us, fallbacks);
  }

  (void)hipFree(dup);
  (void)hipFree(ddown);
  (void)hipFree(dsc);
  (void)hipFree(dgate);
  (void)hipFree(dgate_f16);
  (void)hipFree(dbias);
  (void)hipFree(dz);
  (void)hipFree(dnorm);
  (void)hipFree(dout);
  (void)hipFree(dwork);
  return 0;
}
