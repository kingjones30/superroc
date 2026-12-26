// Glimmer two-stage output head against its whole head: the best token and
// the kept values match the full rows for scale != 1 with a cap and with no
// cap, for one row and for eight rows.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/split_head.hpp"
#include "src/core/hip/split_head_host.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/testing/kept_row.hpp"
#include "tests/testing/step_set.hpp"

namespace sh = superroc::hip::split_head;
using superroc::core::GgmlType;

namespace {

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Random {
  std::uint64_t state;
  std::uint32_t operator()() {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<std::uint32_t>(z >> 32);
  }
  float Normal() {
    double sum = 0.0;
    for (int i = 0; i < 12; ++i)
      sum += (*this)() / 4294967296.0;
    return static_cast<float>(sum - 6.0);
  }
};

template <typename T>
class Buffer {
 public:
  explicit Buffer(std::size_t count) : count_(count) {
    Require(hipMalloc(&data_, std::max<std::size_t>(1, count) * sizeof(T)) ==
                    hipSuccess,
            "device allocation");
  }
  ~Buffer() { (void)hipFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Write(const T* host, std::size_t count) {
    Require(hipMemcpy(data_, host, count * sizeof(T), hipMemcpyHostToDevice) ==
                hipSuccess,
            "upload");
  }
  [[nodiscard]] std::vector<T> Read(std::size_t count = 0) const {
    std::vector<T> host(count == 0 ? count_ : count);
    Require(hipMemcpy(host.data(), data_, host.size() * sizeof(T),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "download");
    return host;
  }
  [[nodiscard]] T* data() const { return data_; }

 private:
  T* data_{nullptr};
  std::size_t count_;
};

std::vector<std::uint8_t> MakeHead(GgmlType type, int rows, int width,
                                   Random& random) {
  const std::size_t count = static_cast<std::size_t>(rows) * width;
  const auto half = [](float v) { return __float2half(v); };
  const auto normal8 = [&](float size) {
    return static_cast<std::int8_t>(
        std::clamp(std::lround(size * random.Normal()), -127L, 127L));
  };
  std::vector<std::uint8_t> head;
  const auto blocks = [&](std::size_t values, std::size_t bytes, auto fill) {
    head.resize(count / values * bytes);
    for (auto& byte : head)
      byte = static_cast<std::uint8_t>(random());
    for (std::size_t b = 0; b < count / values; ++b)
      fill(head.data() + b * bytes);
  };
  const auto scale = [&] { return 0.001F * (1.0F + 0.125F * (random() % 8)); };
  switch (type) {
    case GgmlType::kQ8_0:
      blocks(32, 34, [&](std::uint8_t* p) {
        const __half d = half(scale());
        std::memcpy(p, &d, 2);
        for (int i = 0; i < 32; ++i)
          p[2 + i] = static_cast<std::uint8_t>(normal8(40.0F));
      });
      break;
    case GgmlType::kQ6_K:
      blocks(256, 210, [&](std::uint8_t* p) {
        for (int s = 0; s < 16; ++s)
          p[192 + s] = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(20 + random() % 41));
        const __half d = half(scale() / 30.0F);
        std::memcpy(p + 208, &d, 2);
      });
      break;
    case GgmlType::kQ5_K:
    case GgmlType::kQ4_K:
      // Six-bit scales and minimums; the minimum moves the codes' centre near
      // zero as a quantizer does.
      blocks(256, type == GgmlType::kQ5_K ? 176 : 144, [&](std::uint8_t* p) {
        const float middle = type == GgmlType::kQ5_K ? 15.0F : 7.0F;
        const float d = scale() / 30.0F;
        const __half pair[2] = {half(d), half(d * middle)};
        std::memcpy(p, pair, 4);
        // Equal scales and minimums of 32 in all eight sub-blocks.
        for (int i = 0; i < 8; ++i)
          p[4 + i] = 32;
        for (int i = 8; i < 12; ++i)
          p[4 + i] = 0;
        for (int i = 0; i < 4; ++i) {
          p[4 + i] |= 2 << 6;
          p[4 + i + 4] |= 2 << 6;
        }
      });
      break;
    default:
      throw std::runtime_error("no head of this format");
  }
  return head;
}

/// One row of the head as floats.
std::vector<float> HeadRow(const std::vector<std::uint8_t>& head, GgmlType type,
                           int rows, int width, int row) {
  const std::size_t bytes = head.size() / static_cast<std::size_t>(rows);
  const void* at = head.data() + static_cast<std::size_t>(row) * bytes;
  std::vector<float> values(static_cast<std::size_t>(width));
  switch (type) {
    case GgmlType::kQ8_0:
      superroc::quant::DequantizeQ8_0(at, values.data(), values.size());
      break;
    case GgmlType::kQ6_K:
      superroc::quant::DequantizeQ6_K(at, values.data(), values.size());
      break;
    case GgmlType::kQ5_K:
      superroc::quant::DequantizeQ5_K(at, values.data(), values.size());
      break;
    case GgmlType::kQ4_K:
      superroc::quant::DequantizeQ4_K(at, values.data(), values.size());
      break;
    default:
      throw std::runtime_error("no head of this format");
  }
  return values;
}

void CheckOne(GgmlType type, int width, float scale, float cap,
              const std::string& what) {
  constexpr int kRows = 4096;
  Random random{static_cast<std::uint64_t>(width) * 3 + 11};
  auto bytes = MakeHead(type, kRows, width, random);
  Buffer<std::uint8_t> head(bytes.size());
  head.Write(bytes.data(), bytes.size());
  std::string log;
  auto code = superroc::hip::GlimmerSplitHeadRows(head.data(), type, kRows,
                                                  width, scale, cap);
  Require(code != nullptr, what + ": no rows for this head");
  sh::HeadOptions options;
  options.name = "glimmer";
  options.inputs = sh::kMaxInputs;
  auto two = sh::Head::Create(std::move(code), head.data(), type, kRows, width,
                              options, nullptr, &log);
  std::cout << what << ": " << log << '\n';
  Require(two != nullptr, what + " stays whole");
  Buffer<float> x(static_cast<std::size_t>(sh::kMaxInputs) * width);
  Buffer<float> logits(static_cast<std::size_t>(sh::kMaxInputs) * kRows);
  Buffer<std::uint32_t> token(sh::kMaxInputs);
  for (const int n : {1, 8}) {
    std::vector<float> h(static_cast<std::size_t>(n) * width);
    // Noise plus the direction of one row, as a model that is fairly sure has
    // it: the first stage leaves nearly equal scores to the whole head.
    for (int t = 0; t < n; ++t) {
      const auto w = HeadRow(bytes, type, kRows, width, (4 + 7 * t) % kRows);
      double norm = 0.0;
      for (const float v : w)
        norm += static_cast<double>(v) * v;
      const double sure = 9.0 / std::sqrt(norm);
      for (int c = 0; c < width; ++c)
        h[static_cast<std::size_t>(t) * width + c] =
            random.Normal() + static_cast<float>(sure * w[c]);
    }
    x.Write(h.data(), h.size());
    Require(two->Launch(x.data(), n, 0.0F, true, token.data(), nullptr) &&
                hipStreamSynchronize(nullptr) == hipSuccess,
            what + ": pass");
    Require(!two->open(), what + ": open pass");
    Require(two->Full(x.data(), logits.data(), n, nullptr) &&
                hipStreamSynchronize(nullptr) == hipSuccess,
            what + ": full pass");
    const auto full = logits.Read(static_cast<std::size_t>(n) * kRows);
    const auto best = token.Read(n);
    for (int t = 0; t < n; ++t) {
      const float* row = full.data() + static_cast<std::size_t>(t) * kRows;
      const auto argmax = static_cast<std::uint32_t>(
          std::max_element(row, row + kRows) - row);
      superroc::sampling::PartialLogitRow kept;
      two->Read(t, kRows, &kept);
      Require(best[t] == argmax && two->Best(t) == argmax && kept.complete,
              what + ": best token");
      Require(superroc::testing::KeptMatches(
                  kept, std::span<const float>(row, kRows)),
              what + ": kept values");
    }
    std::cout << what << " n=" << n << " best=" << best.front() << '\n';
  }
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP: no HIP device\n";
    return 77;
  }
  try {
    constexpr float kScale = 1.5F;
    for (const auto& [type, width] :
         std::vector<std::pair<GgmlType, int>>{{GgmlType::kQ8_0, 2048},
                                               {GgmlType::kQ6_K, 2048},
                                               {GgmlType::kQ5_K, 1024},
                                               {GgmlType::kQ4_K, 1024}}) {
      CheckOne(type, width, kScale, 30.0F,
               "glimmer cap=30 scale=1.5 " +
                   std::string(superroc::core::ToString(type)));
      CheckOne(type, width, kScale, 0.0F,
               "glimmer cap=0 scale=1.5 " +
                   std::string(superroc::core::ToString(type)));
    }
  } catch (const std::exception& error) {
    std::cerr << "FAILED: " << error.what() << '\n';
    return 1;
  }
  std::cout << "glimmer split head tests passed\n";
  return 0;
}
