// Median of 20 launches after 3 warm ones: band prompt attention.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/hy4_flash/kernels/rocm/band.hpp"
#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

namespace hy = superroc::models::hy4_flash::rocm;

namespace {

char g_win[160] = "";
char g_full[160] = "";

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(error));
    std::exit(2);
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
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

void FillHalf(std::vector<__half>* out, std::uint32_t seed) {
  for (__half& value : *out) {
    const float x = static_cast<float>(
                        static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                    65536.0F;
    value = __float2half_rn(x);
  }
}

void FillFloat(std::vector<float>* out, std::uint32_t seed) {
  for (float& value : *out) {
    value = static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            65536.0F;
  }
}

float MedianMs(std::vector<float> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

template<typename Launch>
float TimeLaunch(Launch launch) {
  for (int i = 0; i < 3; ++i) {
    launch();
  }
  CheckHip(hipDeviceSynchronize(), "warm");
  hipEvent_t begin{};
  hipEvent_t end{};
  CheckHip(hipEventCreate(&begin), "event");
  CheckHip(hipEventCreate(&end), "event");
  std::vector<float> ms(20);
  for (int i = 0; i < 20; ++i) {
    CheckHip(hipEventRecord(begin, nullptr), "record");
    launch();
    CheckHip(hipEventRecord(end, nullptr), "record");
    CheckHip(hipEventSynchronize(end), "sync");
    CheckHip(hipEventElapsedTime(&ms[static_cast<std::size_t>(i)], begin, end),
             "elapsed");
  }
  CheckHip(hipEventDestroy(begin), "event");
  CheckHip(hipEventDestroy(end), "event");
  return MedianMs(ms);
}

bool TimeCase(bool window, std::uint32_t heads, std::uint32_t start,
              std::uint32_t tokens, std::uint32_t seed, const char* tag) {
  const std::uint32_t cache_rows = start + tokens;
  std::vector<__half> query(static_cast<std::size_t>(tokens) * heads *
                            hy::kMlaRow);
  std::vector<__half> cache(static_cast<std::size_t>(cache_rows) * hy::kMlaRow);
  std::vector<float> sinks(heads);
  FillHalf(&query, seed);
  FillHalf(&cache, seed + 1);
  FillFloat(&sinks, seed + 2);
  HipBuffer<__half> dq(query.size());
  HipBuffer<__half> dc(cache.size());
  HipBuffer<float> ds(sinks.size());
  HipBuffer<__half> dl(static_cast<std::size_t>(tokens) * heads *
                       hy::kMlaLatent);
  HipBuffer<unsigned char> dw(hy::MlaBandWorkBytes(tokens, heads));
  CheckHip(hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
           "q");
  CheckHip(hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
           "c");
  CheckHip(hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
           "s");
  bool ok = true;
  const int win = window ? 1 : 0;
  const float all = TimeLaunch([&]() {
    if (!hy::MlaBandAttend(dq.get(), dc.get(), ds.get(), heads, start, tokens,
                           win, dw.get(), dl.get(), nullptr)) {
      ok = false;
    }
  });
  const float score = TimeLaunch([&]() {
    if (!hy::MlaBandLaunchScore(dq.get(), dc.get(), heads, start, tokens, win,
                                dw.get(), nullptr)) {
      ok = false;
    }
  });
  if (!hy::MlaBandLaunchScore(dq.get(), dc.get(), heads, start, tokens, win,
                              dw.get(), nullptr)) {
    ok = false;
  }
  const float stats = TimeLaunch([&]() {
    if (!hy::MlaBandLaunchStats(ds.get(), heads, start, tokens, win, dw.get(),
                                nullptr)) {
      ok = false;
    }
  });
  if (!hy::MlaBandLaunchStats(ds.get(), heads, start, tokens, win, dw.get(),
                              nullptr)) {
    ok = false;
  }
  const float value = TimeLaunch([&]() {
    if (!hy::MlaBandLaunchValue(dc.get(), heads, start, tokens, win, dw.get(),
                                dl.get(), nullptr)) {
      ok = false;
    }
  });
  std::printf("%s all %.3f ms score %.3f ms stats %.3f ms value %.3f ms\n", tag,
              all, score, stats, value);
  if (window) {
    std::snprintf(g_win, sizeof(g_win),
                  "window all %.3f score %.3f stats %.3f value %.3f", all,
                  score, stats, value);
  } else {
    std::snprintf(g_full, sizeof(g_full),
                  "full all %.3f score %.3f stats %.3f value %.3f", all, score,
                  stats, value);
  }
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  ok = TimeCase(true, 64, 512, 2048, 41,
                "window 2048 tokens start 512 heads 64") &&
       ok;
  ok = TimeCase(false, 32, 0, 2048, 31,
                "no window 2048 tokens start 0 heads 32") &&
       ok;
  std::printf("band time: %s | %s | %s\n", ok ? "PASS" : "FAIL", g_win, g_full);
  return ok ? 0 : 1;
}
