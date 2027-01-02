// One-launch times of Hy4 latent attention. Median of 20 after 3 warmups.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/hy4_flash/kernels/rocm/mla.hpp"

namespace hy = superroc::models::hy4_flash::rocm;

namespace {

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

}  // namespace

int main() {
  bool ok = true;

  {
    const std::uint32_t heads = 64;
    const std::uint32_t start = 5000;
    const std::uint32_t tokens = 1;
    const std::uint32_t cache_rows = start + tokens;
    std::vector<float> query(static_cast<std::size_t>(tokens) * heads *
                             hy::kMlaRow);
    std::vector<__half> cache(static_cast<std::size_t>(cache_rows) *
                              hy::kMlaRow);
    std::vector<float> sinks(heads);
    FillFloat(&query, 11);
    FillHalf(&cache, 12);
    FillFloat(&sinks, 13);
    HipBuffer<float> dq(query.size());
    HipBuffer<__half> dc(cache.size());
    HipBuffer<float> ds(sinks.size());
    HipBuffer<float> dl(static_cast<std::size_t>(tokens) * heads *
                        hy::kMlaLatent);
    CheckHip(
        hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
        "q");
    CheckHip(
        hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
        "c");
    CheckHip(
        hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
        "s");
    const float ms = TimeLaunch([&]() {
      if (!hy::MlaAttendWindow(dq.get(), dc.get(), ds.get(), heads, start,
                               tokens, dl.get(), nullptr)) {
        ok = false;
      }
    });
    std::printf("window 1 token position 5000: %.3f us\n", ms * 1000.0f);
  }

  {
    const std::uint32_t heads = 32;
    const std::uint32_t tokens = 1;
    const std::uint32_t rows = 2048;
    std::vector<float> query(static_cast<std::size_t>(tokens) * heads *
                             hy::kMlaRow);
    std::vector<__half> cache(static_cast<std::size_t>(rows) * hy::kMlaRow);
    std::vector<float> sinks(heads);
    std::vector<std::int32_t> index(static_cast<std::size_t>(tokens) *
                                    hy::kMlaListWidth);
    std::vector<std::int32_t> counts(tokens, static_cast<std::int32_t>(rows));
    FillFloat(&query, 21);
    FillHalf(&cache, 22);
    FillFloat(&sinks, 23);
    for (std::uint32_t i = 0; i < rows; ++i) {
      index[i] = static_cast<std::int32_t>(i);
    }
    HipBuffer<float> dq(query.size());
    HipBuffer<__half> dc(cache.size());
    HipBuffer<float> ds(sinks.size());
    HipBuffer<float> dl(static_cast<std::size_t>(tokens) * heads *
                        hy::kMlaLatent);
    HipBuffer<std::int32_t> di(index.size());
    HipBuffer<std::int32_t> dn(counts.size());
    CheckHip(
        hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
        "q");
    CheckHip(
        hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
        "c");
    CheckHip(
        hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
        "s");
    CheckHip(
        hipMemcpy(di.get(), index.data(), di.bytes(), hipMemcpyHostToDevice),
        "i");
    CheckHip(
        hipMemcpy(dn.get(), counts.data(), dn.bytes(), hipMemcpyHostToDevice),
        "n");
    const float ms = TimeLaunch([&]() {
      if (!hy::MlaAttendRows(dq.get(), dc.get(), ds.get(), heads, di.get(),
                             dn.get(), 0, tokens, dl.get(), nullptr)) {
        ok = false;
      }
    });
    std::printf("list 1 token 2048 rows: %.3f us\n", ms * 1000.0f);
  }

  {
    const std::uint32_t heads = 32;
    const std::uint32_t start = 0;
    const std::uint32_t tokens = 2048;
    const std::uint32_t cache_rows = start + tokens;
    std::vector<float> query(static_cast<std::size_t>(tokens) * heads *
                             hy::kMlaRow);
    std::vector<__half> cache(static_cast<std::size_t>(cache_rows) *
                              hy::kMlaRow);
    std::vector<float> sinks(heads);
    FillFloat(&query, 31);
    FillHalf(&cache, 32);
    FillFloat(&sinks, 33);
    HipBuffer<float> dq(query.size());
    HipBuffer<__half> dc(cache.size());
    HipBuffer<float> ds(sinks.size());
    HipBuffer<float> dl(static_cast<std::size_t>(tokens) * heads *
                        hy::kMlaLatent);
    CheckHip(
        hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
        "q");
    CheckHip(
        hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
        "c");
    CheckHip(
        hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
        "s");
    const float ms = TimeLaunch([&]() {
      if (!hy::MlaAttendRows(dq.get(), dc.get(), ds.get(), heads, nullptr,
                             nullptr, start, tokens, dl.get(), nullptr)) {
        ok = false;
      }
    });
    std::printf("no list 2048 tokens from 0 heads 32: %.3f ms\n", ms);
  }

  {
    const std::uint32_t heads = 64;
    const std::uint32_t start = 512;
    const std::uint32_t tokens = 2048;
    const std::uint32_t cache_rows = start + tokens;
    std::vector<float> query(static_cast<std::size_t>(tokens) * heads *
                             hy::kMlaRow);
    std::vector<__half> cache(static_cast<std::size_t>(cache_rows) *
                              hy::kMlaRow);
    std::vector<float> sinks(heads);
    FillFloat(&query, 41);
    FillHalf(&cache, 42);
    FillFloat(&sinks, 43);
    HipBuffer<float> dq(query.size());
    HipBuffer<__half> dc(cache.size());
    HipBuffer<float> ds(sinks.size());
    HipBuffer<float> dl(static_cast<std::size_t>(tokens) * heads *
                        hy::kMlaLatent);
    CheckHip(
        hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
        "q");
    CheckHip(
        hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
        "c");
    CheckHip(
        hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
        "s");
    const float ms = TimeLaunch([&]() {
      if (!hy::MlaAttendWindow(dq.get(), dc.get(), ds.get(), heads, start,
                               tokens, dl.get(), nullptr)) {
        ok = false;
      }
    });
    std::printf("window 2048 tokens start 512 heads 64: %.3f ms\n", ms);
  }

  {
    const std::uint32_t heads = 32;
    const std::uint32_t tokens = 2048;
    const std::uint32_t rows = 2048;
    std::vector<float> query(static_cast<std::size_t>(tokens) * heads *
                             hy::kMlaRow);
    std::vector<__half> cache(static_cast<std::size_t>(rows) * hy::kMlaRow);
    std::vector<float> sinks(heads);
    std::vector<std::int32_t> index(static_cast<std::size_t>(tokens) *
                                    hy::kMlaListWidth);
    std::vector<std::int32_t> counts(tokens, static_cast<std::int32_t>(rows));
    FillFloat(&query, 51);
    FillHalf(&cache, 52);
    FillFloat(&sinks, 53);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      for (std::uint32_t i = 0; i < rows; ++i) {
        index[static_cast<std::size_t>(t) * hy::kMlaListWidth + i] =
            static_cast<std::int32_t>(i);
      }
    }
    HipBuffer<float> dq(query.size());
    HipBuffer<__half> dc(cache.size());
    HipBuffer<float> ds(sinks.size());
    HipBuffer<float> dl(static_cast<std::size_t>(tokens) * heads *
                        hy::kMlaLatent);
    HipBuffer<std::int32_t> di(index.size());
    HipBuffer<std::int32_t> dn(counts.size());
    CheckHip(
        hipMemcpy(dq.get(), query.data(), dq.bytes(), hipMemcpyHostToDevice),
        "q");
    CheckHip(
        hipMemcpy(dc.get(), cache.data(), dc.bytes(), hipMemcpyHostToDevice),
        "c");
    CheckHip(
        hipMemcpy(ds.get(), sinks.data(), ds.bytes(), hipMemcpyHostToDevice),
        "s");
    CheckHip(
        hipMemcpy(di.get(), index.data(), di.bytes(), hipMemcpyHostToDevice),
        "i");
    CheckHip(
        hipMemcpy(dn.get(), counts.data(), dn.bytes(), hipMemcpyHostToDevice),
        "n");
    const float ms = TimeLaunch([&]() {
      if (!hy::MlaAttendRows(dq.get(), dc.get(), ds.get(), heads, di.get(),
                             dn.get(), 0, tokens, dl.get(), nullptr)) {
        ok = false;
      }
    });
    std::printf("list 2048 tokens: %.3f ms\n", ms);
  }

  std::printf("mla time: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
