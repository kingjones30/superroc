// The dense projections of a prompt pass as unpacked half panels, at row counts
// a real prompt has. A pass of 3,378 or 4,248 rows is no multiple of the token
// tile; the partial last tile must give the bytes of the general kernel, store
// nothing past its own rows, and take nothing from the rows behind them.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "src/models/nemochonk/kernels/rocm/glue.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "tests/testing/or_inf.hpp"
#include "tests/testing/step_set.hpp"

namespace {

constexpr auto kType = superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
constexpr std::size_t kGuardRows = 256;
constexpr std::size_t kFirstTile = 256;
/// Rounding of a sum of 3,072 or 6,144 products taken in another order.
constexpr double kRounding = 1e-4;
constexpr std::uint32_t kUntouched = 0x7F7F7F7FU;
/// The model's feed-forward clamp, scaled to the size of the values here so
/// that rows below, inside and beyond it occur.
constexpr float kReluLimit = 16.0F;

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
  ~HipBuffer() { (void)hipFree(data_); }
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

/// 32 weights in 17 bytes: random codes, then a scale byte of a normal small
/// number, so that every product is finite and no output row is empty.
std::vector<std::uint8_t> MakeWeights(unsigned rows, unsigned cols,
                                      std::uint32_t seed) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows) * cols / 32 *
                                  17);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const std::uint32_t v = NextRandom(&seed);
    bytes[i] = static_cast<std::uint8_t>(
        i % 17 == 16 ? (4 + (v >> 8) % 3) * 16 + (v & 15U) : v & 255U);
  }
  return bytes;
}

bool RunShape(unsigned rows, unsigned cols,
              const std::vector<unsigned>& batches) {
  unsigned top = 0;
  for (const unsigned batch : batches)
    top = batch > top ? batch : top;
  const std::vector<std::uint8_t> host_weights =
      MakeWeights(rows, cols, rows * 31 + cols);
  HipBuffer<std::uint8_t> weights(host_weights.size());
  HipBuffer<std::uint16_t> panel(static_cast<std::size_t>(rows) * cols);
  HipBuffer<std::uint16_t> input((top + kGuardRows) * cols);
  HipBuffer<float> output((top + kGuardRows) * rows);
  HipBuffer<std::uint16_t> halves(static_cast<std::size_t>(top) * rows);
  CheckHip(hipMemcpy(weights.get(), host_weights.data(), weights.bytes(),
                     hipMemcpyHostToDevice),
           "weights");
  if (!superroc::hip::PackDensePanel(weights.get(), panel.get(), rows, cols)) {
    std::fprintf(stderr, "%ux%u: the panel was refused\n", rows, cols);
    return false;
  }
  std::uint32_t seed = 9001;
  std::vector<std::uint16_t> live(static_cast<std::size_t>(top) * cols);
  for (std::uint16_t& value : live) {
    // A half between 2^-3 and 2^2, either sign.
    const std::uint32_t v = NextRandom(&seed);
    value = static_cast<std::uint16_t>(
        ((v & 1U) << 15) | ((12U + (v >> 1) % 5U) << 10) | ((v >> 8) & 1023U));
  }

  bool ok = true;
  double worst = 0.0;
  for (const unsigned batch : batches) {
    // The rows behind the prompt are NaN: one read of them shows.
    CheckHip(hipMemsetD16(reinterpret_cast<hipDeviceptr_t>(input.get()), 0x7E00,
                          input.bytes() / 2),
             "guard rows");
    CheckHip(hipMemcpy(input.get(), live.data(),
                       static_cast<std::size_t>(batch) * cols * 2,
                       hipMemcpyHostToDevice),
             "input");
    const std::size_t count = static_cast<std::size_t>(batch) * rows;
    std::vector<float> want(count);
    std::vector<float> got(count + kGuardRows * rows);
    superroc::hip::LaunchBatchedQuantGEMMFp16(kType, weights.get(), input.get(),
                                              output.get(), batch, rows, cols,
                                              nullptr);
    CheckHip(hipMemcpy(want.data(), output.get(), count * sizeof(float),
                       hipMemcpyDeviceToHost),
             "general kernel");
    CheckHip(hipMemset(output.get(), kUntouched & 255U, output.bytes()),
             "clear");
    if (!superroc::hip::DensePanelGemm(panel.get(), input.get(), output.get(),
                                       batch, rows, cols, nullptr, true)) {
      std::fprintf(stderr, "%ux%u, %u rows: no launch on the panel\n", rows,
                   cols, batch);
      ok = false;
      continue;
    }
    CheckHip(hipMemcpy(got.data(), output.get(), got.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "panel kernel");

    std::size_t empty = 0;
    for (const float value : want)
      empty += !std::isfinite(value) || value == 0.0F;
    if (empty > count / 1000) {
      std::fprintf(stderr, "%ux%u, %u rows: %zu empty reference values\n", rows,
                   cols, batch, empty);
      ok = false;
    }
    // Large tiles of the general kernel start their sums at columns of their
    // own, the panel always at the first: the first tile has the same bytes,
    // the others the rounding of another order. Its size follows the values of
    // the row, so it is judged against their root mean square.
    for (std::size_t row = 0; row < batch; ++row) {
      const float* w = &want[row * rows];
      const float* g = &got[row * rows];
      double square = 0.0;
      for (unsigned i = 0; i < rows; ++i)
        square += static_cast<double>(w[i]) * w[i];
      const double limit = kRounding * std::sqrt(square / rows);
      unsigned at = 0;
      while (at < rows &&
             std::fabs(static_cast<double>(g[at]) - w[at]) <= limit)
        ++at;
      if (at < rows || (row < kFirstTile &&
                        std::memcmp(w, g, kFirstTile * sizeof(float)) != 0)) {
        std::fprintf(stderr,
                     "%ux%u, %u rows: row %zu, value %u: %.9g, not %.9g within "
                     "%.3g\n",
                     rows, cols, batch, row, at < rows ? at : 0,
                     g[at < rows ? at : 0], w[at < rows ? at : 0], limit);
        ok = false;
        break;
      }
      for (unsigned i = 0; i < rows; ++i)
        worst = std::max(
            worst,
            superroc::test::OrInf(std::fabs(static_cast<double>(g[i]) - w[i]) /
                                  (limit / kRounding)));
    }
    for (std::size_t i = count; i < got.size(); ++i) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &got[i], sizeof(bits));
      if (bits != kUntouched) {
        std::fprintf(stderr, "%ux%u, %u rows: stored past the last row\n", rows,
                     cols, batch);
        ok = false;
        break;
      }
    }

    // The activation in the store step: the floats above and the activation
    // kernel after them. It stores halves, and floats nowhere.
    std::vector<std::uint16_t> act(count);
    std::vector<std::uint16_t> fused(count + kGuardRows);
    if (!superroc::models::nemochonk::rocm::ClampedSquaredReluToFp16(
            output.get(), reinterpret_cast<__half*>(halves.get()), count,
            kReluLimit, nullptr))
      return false;
    CheckHip(
        hipMemcpy(act.data(), halves.get(), count * 2, hipMemcpyDeviceToHost),
        "activation");
    CheckHip(hipMemset(output.get(), kUntouched & 255U, output.bytes()),
             "clear");
    if (!superroc::hip::DensePanelGemm(panel.get(), input.get(), output.get(),
                                       batch, rows, cols, nullptr, true,
                                       kReluLimit))
      return false;
    CheckHip(hipMemcpy(fused.data(), output.get(), fused.size() * 2,
                       hipMemcpyDeviceToHost),
             "fused activation");
    std::size_t zeros = 0;
    for (const std::uint16_t value : act)
      zeros += value == 0;
    if (zeros < count / 4 || zeros > count / 4 * 3 ||
        std::memcmp(act.data(), fused.data(), count * 2) != 0) {
      std::fprintf(stderr, "%ux%u, %u rows: the fused activation differs\n",
                   rows, cols, batch);
      ok = false;
    }
    for (std::size_t i = count; i < fused.size(); ++i)
      if (fused[i] != (kUntouched & 0xFFFFU)) {
        std::fprintf(stderr, "%ux%u, %u rows: a half past the last row\n", rows,
                     cols, batch);
        ok = false;
        break;
      }
  }
  std::printf("%ux%u: largest difference %.2e of a row's root mean square\n",
              rows, cols, worst);
  return ok;
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("no device");
    return 77;
  }
  // One row over and one row short of a tile, the two short prompts of the
  // published table, and whole tiles as the control.
  const std::vector<unsigned> batches = {1024, 1025, 1500, 3378,
                                         4095, 4096, 4097, 4248};
  bool ok = true;
  // One shape per tile form: 4 x 4 waves, 8 x 2 waves and the square tile.
  ok &= RunShape(3072, 3072, batches);
  ok &= RunShape(1536, 3072, batches);
  ok &= RunShape(3072, 6144, batches);
  std::puts(ok ? "dense panels: the same values at every row count" : "FAILED");
  return ok ? 0 : 1;
}
