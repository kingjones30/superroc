#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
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
            32768.0F;
  }
  return values;
}

std::vector<std::uint8_t> MakeQ8Weights(std::size_t blocks,
                                        std::uint32_t seed) {
  std::vector<std::uint8_t> weights(blocks * 34);
  for (std::size_t block = 0; block < blocks; ++block) {
    const __half scale = __float2half_rn(
        static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F);
    std::memcpy(weights.data() + block * 34, &scale, sizeof(scale));
    for (std::size_t j = 0; j < 32; ++j) {
      weights[block * 34 + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
    }
  }
  return weights;
}

std::vector<std::uint8_t> MakeQ8Input(int tokens, std::uint32_t seed) {
  std::vector<std::uint8_t> input(static_cast<std::size_t>(tokens) * 16 * 36,
                                  0x5A);
  for (int t = 0; t < tokens; ++t) {
    for (int b = 0; b < 8; ++b) {
      auto* block = input.data() + (static_cast<std::size_t>(t) * 16 + b) * 36;
      const float d = static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F;
      const __half hd = __float2half_rn(d);
      int sum = 0;
      for (int j = 0; j < 32; ++j) {
        const int code = static_cast<int>(NextRandom(&seed) % 255) - 127;
        block[4 + j] = static_cast<std::uint8_t>(code);
        sum += code;
      }
      const __half hs = __float2half_rn(d * static_cast<float>(sum));
      std::memcpy(block, &hd, 2);
      std::memcpy(block + 2, &hs, 2);
    }
  }
  return input;
}

template<typename T>
void Upload(HipBuffer<T>* destination, const std::vector<T>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
void Fill(HipBuffer<T>* destination, T value) {
  std::vector<T> host(destination->size(), value);
  Upload(destination, host);
}

template<typename T>
std::vector<T> Download(HipBuffer<T>* source) {
  std::vector<T> values(source->size());
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

bool Same(const char* name, const void* want, const void* got,
          std::size_t bytes, int seed, int tokens) {
  if (std::memcmp(want, got, bytes) == 0)
    return true;
  const auto* w = static_cast<const std::uint8_t*>(want);
  const auto* g = static_cast<const std::uint8_t*>(got);
  std::size_t at = 0;
  while (at < bytes && w[at] == g[at])
    ++at;
  std::fprintf(stderr, "%s seed %d tokens %d differs at byte %zu (%u vs %u)\n",
               name, seed, tokens, at, at < bytes ? w[at] : 0,
               at < bytes ? g[at] : 0);
  return false;
}

void Sync() {
  CheckHip(hipDeviceSynchronize(), "sync");
}

int CheckDown() {
  int cases = 0, failures = 0;
  HipBuffer<unsigned> arrivals(8);
  CheckHip(hipMemset(arrivals.get(), 0, arrivals.bytes()), "memset");
  for (int seed = 1; seed <= 20; ++seed) {
    const auto weights = MakeQ8Weights(256 * 256, 0xD000U + seed);
    HipBuffer<std::uint8_t> d_weights(weights.size());
    Upload(&d_weights, weights);
    for (int tokens = 1; tokens <= 8; ++tokens) {
      const auto xn = MakeValues(static_cast<std::size_t>(tokens) * 8192,
                                 0xA000U + seed * 16 + tokens, 1.0F);
      HipBuffer<float> d_xn(xn.size());
      Upload(&d_xn, xn);
      HipBuffer<std::uint8_t> d_input(qfn_mmq_q8_1_bytes(8, 8192));
      if (qfn_mmq_quantize_q8_1(d_xn.get(), d_input.get(), tokens, 8192,
                                nullptr) != 0)
        throw std::runtime_error("quantize down input");
      HipBuffer<float> lo_old(static_cast<std::size_t>(tokens) * 256);
      HipBuffer<float> lo_new(lo_old.size());
      HipBuffer<std::uint8_t> loq_old(qfn_mmq_q8_1_bytes(tokens, 256));
      HipBuffer<std::uint8_t> loq_new(loq_old.size());
      Fill(&lo_old, 7.0F);
      Fill(&lo_new, 7.0F);
      Fill<std::uint8_t>(&loq_old, 0xA5);
      Fill<std::uint8_t>(&loq_new, 0xA5);
      if (qfn_mmq_q8_0_dense_vec_preq(d_weights.get(), nullptr, d_input.get(),
                                      lo_old.get(), 256, tokens, 8192,
                                      nullptr) != 0)
        throw std::runtime_error("old down dense");
      if (!q::SiluScaleQ8_1(lo_old.get(), 0.25F, tokens, 256, 512,
                            loq_old.get(), nullptr))
        throw std::runtime_error("old silu");
      if (qfn_mmq_fuse_down_preq(d_weights.get(), d_input.get(), lo_new.get(),
                                 loq_new.get(), arrivals.get(), tokens,
                                 nullptr) != 0)
        throw std::runtime_error("fused down");
      Sync();
      const auto want_lo = Download(&lo_old);
      const auto got_lo = Download(&lo_new);
      const auto want_q = Download(&loq_old);
      const auto got_q = Download(&loq_new);
      ++cases;
      if (!Same("down lo", want_lo.data(), got_lo.data(), want_lo.size() * 4,
                seed, tokens))
        ++failures;
      if (!Same("down lo_q8_1", want_q.data(), got_q.data(), want_q.size(),
                seed, tokens))
        ++failures;
    }
  }
  std::printf("down: %d cases, %d failures\n", cases, failures);
  return failures;
}

template<typename Launch>
hipGraphExec_t Capture(Launch&& launch, hipStream_t stream) {
  hipGraph_t graph = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "begin capture");
  launch(stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "end capture");
  hipGraphExec_t exec = nullptr;
  CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "instantiate");
  CheckHip(hipGraphDestroy(graph), "destroy graph");
  return exec;
}

double BenchMedian(hipGraphExec_t exec, hipStream_t stream) {
  for (int i = 0; i < 3; ++i)
    CheckHip(hipGraphLaunch(exec, stream), "warm graph");
  Sync();
  std::vector<hipEvent_t> starts(200), ends(200);
  for (int i = 0; i < 200; ++i) {
    CheckHip(hipEventCreate(&starts[i]), "event");
    CheckHip(hipEventCreate(&ends[i]), "event");
    CheckHip(hipEventRecord(starts[i], stream), "event record");
    CheckHip(hipGraphLaunch(exec, stream), "graph launch");
    CheckHip(hipEventRecord(ends[i], stream), "event record");
  }
  Sync();
  std::vector<double> times;
  for (int i = 0; i < 200; ++i) {
    float ms = 0;
    CheckHip(hipEventElapsedTime(&ms, starts[i], ends[i]), "elapsed");
    times.push_back(ms * 1000.0);
    (void)hipEventDestroy(starts[i]);
    (void)hipEventDestroy(ends[i]);
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void Bench() {
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreate(&stream), "stream");
  HipBuffer<unsigned> arrivals_down(8);
  CheckHip(hipMemset(arrivals_down.get(), 0, arrivals_down.bytes()), "memset");
  const auto down_weights = MakeQ8Weights(256 * 256, 0xD001U);
  HipBuffer<std::uint8_t> d_down(down_weights.size());
  Upload(&d_down, down_weights);
  for (int tokens : {1, 2, 4, 8}) {
    const auto xn = MakeValues(static_cast<std::size_t>(tokens) * 8192,
                               0xA001U + tokens, 1.0F);
    HipBuffer<float> d_xn(xn.size());
    Upload(&d_xn, xn);
    HipBuffer<std::uint8_t> d_input(qfn_mmq_q8_1_bytes(8, 8192));
    if (qfn_mmq_quantize_q8_1(d_xn.get(), d_input.get(), tokens, 8192,
                              nullptr) != 0)
      throw std::runtime_error("quantize bench");
    HipBuffer<float> lo(static_cast<std::size_t>(tokens) * 256);
    HipBuffer<std::uint8_t> loq(qfn_mmq_q8_1_bytes(tokens, 256));
    Sync();
    auto old_down = Capture(
        [&](hipStream_t s) {
          (void)qfn_mmq_q8_0_dense_vec_preq(d_down.get(), nullptr,
                                            d_input.get(), lo.get(), 256,
                                            tokens, 8192, s);
          (void)q::SiluScaleQ8_1(lo.get(), 0.25F, tokens, 256, 512, loq.get(),
                                 s);
        },
        stream);
    auto new_down = Capture(
        [&](hipStream_t s) {
          (void)qfn_mmq_fuse_down_preq(d_down.get(), d_input.get(), lo.get(),
                                       loq.get(), arrivals_down.get(), tokens,
                                       s);
        },
        stream);
    const double down_old = BenchMedian(old_down, stream);
    const double down_new = BenchMedian(new_down, stream);
    std::printf("down bench rows %d old %.3f us new %.3f us\n", tokens,
                down_old, down_new);
    (void)hipGraphExecDestroy(old_down);
    (void)hipGraphExecDestroy(new_down);
  }
  (void)hipStreamDestroy(stream);
}

/// Two inputs take turns on one output buffer for many launches: a last
/// block that reads a neighbour's rows too early finds the other input's.
int Soak(int rounds) {
  constexpr int kRing = 256;
  int total = 0;
  HipBuffer<unsigned> arrivals(8);
  CheckHip(hipMemset(arrivals.get(), 0, arrivals.bytes()), "memset");
  const auto weights = MakeQ8Weights(256 * 256, 0xD0A1U);
  HipBuffer<std::uint8_t> d_weights(weights.size());
  Upload(&d_weights, weights);
  for (int tokens = 1; tokens <= 8; ++tokens) {
    HipBuffer<std::uint8_t> input_a(qfn_mmq_q8_1_bytes(8, 8192));
    HipBuffer<std::uint8_t> input_b(input_a.size());
    std::uint8_t* inputs[2] = {input_a.get(), input_b.get()};
    for (int w = 0; w < 2; ++w) {
      const auto xn = MakeValues(static_cast<std::size_t>(tokens) * 8192,
                                 0xB000U + tokens * 2 + w, 1.0F);
      HipBuffer<float> d_xn(xn.size());
      Upload(&d_xn, xn);
      if (qfn_mmq_quantize_q8_1(d_xn.get(), inputs[w], tokens, 8192, nullptr) !=
          0)
        throw std::runtime_error("quantize soak input");
      Sync();
    }
    HipBuffer<float> lo(static_cast<std::size_t>(tokens) * 256);
    HipBuffer<std::uint8_t> loq(qfn_mmq_q8_1_bytes(tokens, 256));
    const std::size_t bytes = lo.bytes() + loq.bytes();
    HipBuffer<std::uint8_t> ring(bytes * kRing);
    const auto run = [&](int w, int slot) {
      if (qfn_mmq_fuse_down_preq(d_weights.get(), inputs[w], lo.get(),
                                 loq.get(), arrivals.get(), tokens,
                                 nullptr) != 0)
        throw std::runtime_error("fused down soak");
      std::uint8_t* to = ring.get() + bytes * slot;
      CheckHip(hipMemcpyAsync(to, lo.get(), lo.bytes(), hipMemcpyDeviceToDevice,
                              nullptr),
               "ring");
      CheckHip(hipMemcpyAsync(to + lo.bytes(), loq.get(), loq.bytes(),
                              hipMemcpyDeviceToDevice, nullptr),
               "ring");
    };
    run(0, 0);
    run(1, 1);
    Sync();
    const auto want = Download(&ring);
    int bad = 0;
    for (int r = 0; r < rounds; ++r) {
      for (int i = 0; i < kRing; ++i)
        run(i & 1, i);
      Sync();
      const auto got = Download(&ring);
      for (int i = 0; i < kRing; ++i)
        bad += std::memcmp(got.data() + bytes * i,
                           want.data() + bytes * (i & 1), bytes) != 0;
    }
    std::printf("soak down rows %d: %d launches %d wrong\n", tokens,
                rounds * kRing, bad);
    std::fflush(stdout);
    total += bad;
  }
  return total;
}

}  // namespace

int main(int argc, char** argv) {
  (void)setenv("SUPERROC_Q4_DECODE88", "1", 1);
  try {
    const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    if (bench) {
      Bench();
      return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "soak") == 0)
      return Soak(argc > 2 ? std::atoi(argv[2]) : 40) == 0 ? 0 : 1;
    const int failures = CheckDown();
    std::printf("fused_mixer_ops: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "fused_mixer_ops: %s\n", error.what());
    return 1;
  }
}
