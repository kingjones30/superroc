// Microseconds per MoE layer (router + routed experts) at T = 1, 4 and 512
// with real-size random MXFP4 weights for all 512 experts.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/moe.hpp"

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

/// Random block bytes with a tame E8M0 scale (2^-7..2^0) in every block.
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
                     hipMemcpyHostToDevice),
           "copy down");

  const std::uint32_t max_tokens = 512;
  const std::vector<float> sc =
      MakeValues(std::size_t{max_tokens} * nc::kMoeRouterIn, 0xabc12347u,
                 1.0f);
  const std::vector<float> gate =
      MakeValues(kExperts * nc::kMoeRouterIn, 0xabc12348u, 0.05f);
  const std::vector<float> bias =
      MakeValues(kExperts, 0xabc12349u, 0.5f);
  const std::vector<float> z =
      MakeValues(std::size_t{max_tokens} * nc::kMoeLatent, 0xabc1234au, 0.5f);
  const std::vector<float> norm =
      MakeValues(nc::kMoeLatent, 0xabc1234bu, 1.0f);

  float* dsc = nullptr;
  float* dgate = nullptr;
  float* dbias = nullptr;
  std::int32_t* dids = nullptr;
  float* dweights = nullptr;
  float* dz = nullptr;
  float* dnorm = nullptr;
  float* dout = nullptr;
  CheckHip(hipMalloc(&dsc, sc.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dgate, gate.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dbias, bias.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dids, std::size_t{max_tokens} * nc::kMoeTopK *
                                sizeof(std::int32_t)),
           "malloc");
  CheckHip(hipMalloc(&dweights, std::size_t{max_tokens} * nc::kMoeTopK *
                                    sizeof(float)),
           "malloc");
  CheckHip(hipMalloc(&dz, z.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dnorm, norm.size() * sizeof(float)), "malloc");
  CheckHip(hipMalloc(&dout, std::size_t{max_tokens} * nc::kMoeLatent *
                                sizeof(float)),
           "malloc");
  CheckHip(hipMemcpy(dsc, sc.data(), sc.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dgate, gate.data(), gate.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dbias, bias.data(), bias.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dz, z.data(), z.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");
  CheckHip(hipMemcpy(dnorm, norm.data(), norm.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy");

  for (const std::uint32_t tokens : {1U, 4U, 512U}) {
    const int iterations = tokens >= 512 ? 10 : (tokens >= 4 ? 100 : 200);
    const double router_us = TimeUs(
        [&] {
          (void)nc::MoeRouter(dsc, dgate, dbias, dids, dweights, tokens,
                              nullptr);
        },
        iterations);
    CheckHip(hipDeviceSynchronize(), "sync router");
    const double routed_us = TimeUs(
        [&] {
          (void)nc::MoeRouted(dz, dids, dweights, dup, ddown, dnorm, dout,
                              tokens, kRmsEps, nullptr);
        },
        iterations);
    std::printf(
        "moe T=%u: router %.1f us, routed %.1f us, layer %.1f us\n", tokens,
        router_us, routed_us, router_us + routed_us);
  }

  (void)hipFree(dup);
  (void)hipFree(ddown);
  (void)hipFree(dsc);
  (void)hipFree(dgate);
  (void)hipFree(dbias);
  (void)hipFree(dids);
  (void)hipFree(dweights);
  (void)hipFree(dz);
  (void)hipFree(dnorm);
  (void)hipFree(dout);
  return 0;
}
