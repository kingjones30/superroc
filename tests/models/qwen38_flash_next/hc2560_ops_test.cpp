// The deferring combine of the 2560-wide profile's prompt pass
// (HcCombineVec2560) against the kernel it replaces: every byte of the F16
// norm, its tiled Q8 codes and scales, the stream weights and the inject
// partials, and the residual stays as it was. `--bench` times both over a
// whole prompt pass.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace q = superroc::models::qwen38_flash_next::rocm;
namespace {

constexpr std::size_t kHidden = 2560;
constexpr std::size_t kStreams = 4;
constexpr std::size_t kHc = kStreams * kHidden;
constexpr std::size_t kParts = 3;
constexpr float kEps = 1e-6F;

void Check(hipError_t error, const char* what) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(error));
}

template<typename T>
class Buffer {
public:
  explicit Buffer(std::size_t count) : count_(count) {
    void* p = nullptr;
    Check(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
    data_ = static_cast<T*>(p);
  }
  ~Buffer() { (void)hipFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&&) = delete;
  Buffer& operator=(Buffer&&) = delete;

  T* get() const { return data_; }
  std::size_t count() const { return count_; }
  void Fill(int byte) {
    Check(hipMemset(data_, byte, count_ * sizeof(T)), "hipMemset");
  }
  void Put(const std::vector<T>& v) {
    Check(
        hipMemcpy(data_, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
        "upload");
  }
  std::vector<T> Take(std::size_t count) const {
    std::vector<T> v(count);
    Check(hipMemcpy(v.data(), data_, count * sizeof(T), hipMemcpyDeviceToHost),
          "download");
    return v;
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

struct Random {
  std::uint64_t state;
  std::uint32_t Next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(state >> 32);
  }
  /// Finite, never zero, magnitudes over two decades like model activations.
  float Value(float scale) {
    const std::uint32_t r = Next();
    const float m = std::exp2(static_cast<float>(r & 0xffffU) / 9362.0F - 5.0F);
    return ((r & 0x10000U) != 0 ? -m : m) * scale * 0.5F;
  }
};

/// Inputs for `rows` tokens.
struct Inputs {
  explicit Inputs(std::size_t rows)
      : res(rows * kHc),
        block(rows * kHidden),
        logits(rows * kStreams * kParts),
        gamma(kHc),
        inject_w(kStreams * kHc) {
    Random rng{0x9E3779B97F4A7C15ULL};
    const auto fill = [&](Buffer<float>& b, float scale) {
      // A row pattern of 256 tokens repeats: the bench needs no more.
      const std::size_t some =
          std::min<std::size_t>(rows, 256) * (b.count() / rows);
      std::vector<float> v(b.count());
      for (std::size_t i = 0; i < v.size(); ++i)
        v[i] = i < some ? rng.Value(scale) : v[i - some];
      b.Put(v);
    };
    const auto fill_all = [&](Buffer<float>& b, float scale) {
      std::vector<float> v(b.count());
      for (float& x : v)
        x = rng.Value(scale);
      b.Put(v);
    };
    fill(res, 3.0F);
    fill(block, 1.0F);
    fill(logits, 0.7F);
    fill_all(gamma, 1.0F);
    fill_all(inject_w, 0.02F);
  }
  Buffer<float> res;
  Buffer<float> block;
  Buffer<float> logits;
  Buffer<float> gamma;
  Buffer<float> inject_w;
};

struct Outputs {
  explicit Outputs(std::size_t rows)
      : res(rows * kHc),
        xn(rows * kHc),
        q8(q::Q8TiledBytes(rows, kHc)),
        stream_w(rows * kStreams),
        inject(rows * kStreams * kParts) {}
  Buffer<float> res;
  Buffer<__half> xn;
  Buffer<std::uint8_t> q8;
  Buffer<float> stream_w;
  Buffer<float> inject;
};

/// `in_place`: the logits stand where the inject partials go, as in the pass.
void Run(const Inputs& in, const Outputs& out, bool fast, std::size_t first,
         std::size_t rows, bool in_place, hipStream_t stream) {
  const auto n = static_cast<std::uint32_t>(rows);
  const float* const block = in.block.get() + first * kHidden;
  const float* const logits =
      in_place ? out.inject.get() : in.logits.get() + first * kStreams * kParts;
  const bool ok =
      fast ? q::HcCombineVec2560(out.res.get(), block, logits, kParts,
                                 in.gamma.get(), out.xn.get(), out.q8.get(), n,
                                 kHidden, kEps, stream, out.stream_w.get(),
                                 out.inject.get(), in.inject_w.get())
           : q::HcCombineF16(
                 out.res.get(), block, logits, kParts, in.gamma.get(),
                 out.xn.get(), out.q8.get(), n, kHidden, kStreams, kEps, stream,
                 out.stream_w.get(), out.inject.get(), in.inject_w.get());
  if (!ok)
    throw std::runtime_error("a combine declined a covered shape");
}

template<typename T>
std::size_t Different(const Buffer<T>& a, const Buffer<T>& b,
                      std::size_t count) {
  const auto x = a.Take(count);
  const auto y = b.Take(count);
  std::size_t n = 0;
  for (std::size_t i = 0; i < count; ++i)
    n += std::memcmp(&x[i], &y[i], sizeof(T)) != 0 ? 1 : 0;
  return n;
}

/// Shares of non-zero, finite values: a comparison of empty rows is no test.
bool Alive(const Buffer<__half>& b, std::size_t count) {
  std::size_t live = 0;
  for (const __half h : b.Take(count)) {
    const float v = __half2float(h);
    if (!std::isfinite(v))
      return false;
    live += v != 0.0F ? 1 : 0;
  }
  return live * 10 >= count * 9;
}

/// Both combines with a space behind each norm row: the packed rows, and
/// nothing written into the space.
int CompareSpaced() {
  constexpr std::size_t kRows = 333;
  constexpr std::size_t kPitch = kHc + 128;
  const Inputs in(kRows);
  int bad = 0;
  for (const bool defer : {true, false}) {
    Outputs packed(kRows);
    Outputs spaced(kRows);
    Buffer<__half> rows(kRows * kPitch);
    rows.Fill(0x5a);
    for (const bool spread : {false, true}) {
      Outputs& out = spread ? spaced : packed;
      out.q8.Fill(0x5a);
      out.stream_w.Fill(0x5a);
      out.inject.Fill(0x5a);
      Check(hipMemcpy(out.res.get(), in.res.get(), kRows * kHc * sizeof(float),
                      hipMemcpyDeviceToDevice),
            "residual");
      const bool deferred = q::HcCombineF16(
          out.res.get(), in.block.get(), in.logits.get(), kParts,
          in.gamma.get(), spread ? rows.get() : out.xn.get(), out.q8.get(),
          kRows, kHidden, kStreams, kEps, nullptr,
          defer ? out.stream_w.get() : nullptr, out.inject.get(),
          defer ? in.inject_w.get() : nullptr, spread ? kPitch : 0);
      bad += deferred != defer ? 1 : 0;
    }
    Check(hipDeviceSynchronize(), "synchronize");
    const auto want = packed.xn.Take(kRows * kHc);
    const auto got = rows.Take(kRows * kPitch);
    std::size_t wrong = 0;
    for (std::size_t t = 0; t < kRows; ++t) {
      wrong += std::memcmp(&got[t * kPitch], &want[t * kHc],
                           kHc * sizeof(__half)) != 0
                   ? 1
                   : 0;
      std::uint8_t space[(kPitch - kHc) * sizeof(__half)];
      std::memcpy(space, &got[t * kPitch + kHc], sizeof(space));
      for (const std::uint8_t byte : space)
        wrong += byte != 0x5a ? 1 : 0;
    }
    wrong += Different(packed.res, spaced.res, kRows * kHc);
    wrong += Different(packed.q8, spaced.q8, q::Q8TiledBytes(kRows, kHc));
    std::printf("spaced norm rows, defer=%d: %zu wrong\n", defer ? 1 : 0,
                wrong);
    bad += wrong != 0 || !Alive(packed.xn, kRows * kHc) ? 1 : 0;
  }
  return bad;
}

int Compare(int cases) {
  constexpr std::size_t kRows = 640;
  const Inputs in(kRows);
  Outputs old_out(kRows);
  Outputs new_out(kRows);
  Random rng{7};
  int bad = 0;
  for (int i = 0; i < cases; ++i) {
    const std::size_t rows =
        i < 4 ? std::size_t{1} + 211 * i : 1 + (rng.Next() % 600);
    const std::size_t first = rng.Next() % (kRows - rows + 1);
    const bool in_place = (i & 1) == 0;
    for (Outputs* out : {&old_out, &new_out}) {
      out->xn.Fill(0x5a);
      out->q8.Fill(0x5a);
      out->stream_w.Fill(0x5a);
      Check(hipMemcpy(out->res.get(), in.res.get() + first * kHc,
                      rows * kHc * sizeof(float), hipMemcpyDeviceToDevice),
            "residual");
      Check(hipMemcpy(out->inject.get(),
                      in.logits.get() + first * kStreams * kParts,
                      rows * kStreams * kParts * sizeof(float),
                      hipMemcpyDeviceToDevice),
            "logits");
      Run(in, *out, out == &new_out, first, rows, in_place, nullptr);
    }
    Check(hipDeviceSynchronize(), "synchronize");
    const std::size_t res = Different(old_out.res, new_out.res, rows * kHc);
    const std::size_t xn = Different(old_out.xn, new_out.xn, rows * kHc);
    const std::size_t q8 =
        Different(old_out.q8, new_out.q8, q::Q8TiledBytes(rows, kHc));
    const std::size_t sw =
        Different(old_out.stream_w, new_out.stream_w, rows * kStreams);
    const std::size_t inject =
        Different(old_out.inject, new_out.inject, rows * kStreams * kParts);
    const bool alive = Alive(old_out.xn, rows * kHc);
    if (res + xn + q8 + sw + inject != 0 || !alive) {
      if (++bad <= 12)
        std::printf(
            "HC2560 rows %zu at %zu in place %d: different res %zu norm %zu "
            "q8 %zu weights %zu inject %zu alive %d\n",
            rows, first, in_place, res, xn, q8, sw, inject, alive);
    }
  }
  std::printf("HC2560 %d comparisons, %d differ\n", cases, bad);
  return bad == 0 ? 0 : 1;
}

int Bench() {
  hipStream_t stream = nullptr;
  Check(hipStreamCreate(&stream), "stream");
  hipEvent_t begin = nullptr;
  hipEvent_t end = nullptr;
  Check(hipEventCreate(&begin), "event");
  Check(hipEventCreate(&end), "event");
  constexpr std::size_t kRows = 8192;
  const Inputs in(kRows);
  Outputs out(kRows);
  out.res.Fill(0);
  for (const std::size_t rows : {std::size_t{2130}, std::size_t{8192}}) {
    std::vector<float> ms[2];
    for (int round = 0; round < 21; ++round) {
      for (int k = 0; k < 2; ++k) {
        const int fast = (round & 1) != 0 ? 1 - k : k;
        Check(hipEventRecord(begin, stream), "record");
        Run(in, out, fast != 0, 0, rows, false, stream);
        Check(hipEventRecord(end, stream), "record");
        Check(hipStreamSynchronize(stream), "wait");
        float t = 0.0F;
        Check(hipEventElapsedTime(&t, begin, end), "elapsed");
        if (round > 0)
          ms[fast].push_back(t);
      }
    }
    // Bytes a token moves, without the weight tables: the residual, the
    // block, the F16 norm and its Q8 codes with their scales.
    const double bytes =
        static_cast<double>(rows) * kHidden * (16 + 4 + 8 + 4 + 0.5);
    for (int fast = 0; fast < 2; ++fast) {
      std::sort(ms[fast].begin(), ms[fast].end());
      const float mid = ms[fast][ms[fast].size() / 2];
      std::printf("BENCH rows %zu %s median %.3f ms (%.3f to %.3f) %.0f GB/s\n",
                  rows, fast != 0 ? "new" : "old", mid, ms[fast].front(),
                  ms[fast].back(), bytes / mid * 1e-6);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    // The kernels under comparison; the switch is read once, at first use.
    (void)setenv("SUPERROC_FN_PF_COMBINE_2560", "0", 1);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
      return Bench();
    return CompareSpaced() +
           Compare(argc > 1 ? std::max(1, std::atoi(argv[1])) : 24);
  } catch (const std::exception& e) {
    std::printf("HC2560 failed: %s\n", e.what());
    return 1;
  }
}
