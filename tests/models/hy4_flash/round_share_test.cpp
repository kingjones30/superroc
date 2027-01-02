// One rounding for all matrices that read the same input: rounding the same
// rows twice must give the same bytes as rounding once and reusing them, so
// the shared path of the engine matches the old re-rounding bit for bit.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/qwen/hip/ops/gemm.hpp"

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

std::vector<float> MakeInput(std::size_t count, std::uint32_t seed) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

bool NonZeroBytes(const std::vector<std::uint8_t>& v) {
  for (std::uint8_t b : v) {
    if (b != 0) {
      return true;
    }
  }
  return false;
}

// Old path (round twice) against the new one (round once, reuse the bytes):
// identical inputs round to identical bytes. `fault` perturbs the reused
// input, so the comparison must fail.
bool RunShare(std::uint32_t rows, std::size_t cols, std::uint32_t seed,
              bool fault) {
  std::printf("round share rows=%u cols=%zu%s\n", rows, cols,
              fault ? " fault" : "");
  std::fflush(stdout);
  const std::vector<float> x = MakeInput((std::size_t)rows * cols, seed);
  std::vector<float> x_new = x;
  if (fault) {
    x_new[0] += 1.0F;
  }
  const std::size_t bytes = superroc::hip::QuantizedActivationBytes(rows, cols);
  if (bytes == 0) {
    std::printf("round share rows=%u: no quantized size\n", rows);
    return false;
  }
  std::vector<std::uint8_t> first(bytes);
  std::vector<std::uint8_t> second(bytes);
  std::vector<std::uint8_t> shared(bytes);
  void *dx = nullptr, *da = nullptr, *db = nullptr, *dc = nullptr;
  CheckHip(hipMalloc(&dx, x.size() * 4), "x");
  CheckHip(hipMalloc(&da, bytes), "a");
  CheckHip(hipMalloc(&db, bytes), "b");
  CheckHip(hipMalloc(&dc, bytes), "c");
  CheckHip(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "x");
  superroc::hip::LaunchQuantizeActivationQ8_1FromFp32(
      static_cast<const float*>(dx), da, rows, cols, nullptr);
  CheckHip(hipGetLastError(), "round first");
  CheckHip(hipDeviceSynchronize(), "sync first");
  superroc::hip::LaunchQuantizeActivationQ8_1FromFp32(
      static_cast<const float*>(dx), db, rows, cols, nullptr);
  CheckHip(hipGetLastError(), "round second");
  CheckHip(hipDeviceSynchronize(), "sync second");
  CheckHip(hipMemcpy(dx, x_new.data(), x_new.size() * 4, hipMemcpyHostToDevice),
           "x new");
  CheckHip(hipDeviceSynchronize(), "sync x new");
  superroc::hip::LaunchQuantizeActivationQ8_1FromFp32(
      static_cast<const float*>(dx), dc, rows, cols, nullptr);
  CheckHip(hipGetLastError(), "round shared");
  CheckHip(hipDeviceSynchronize(), "sync shared");
  CheckHip(hipMemcpy(first.data(), da, bytes, hipMemcpyDeviceToHost), "ra");
  CheckHip(hipMemcpy(second.data(), db, bytes, hipMemcpyDeviceToHost), "rb");
  CheckHip(hipMemcpy(shared.data(), dc, bytes, hipMemcpyDeviceToHost), "rc");
  (void)hipFree(dx);
  (void)hipFree(da);
  (void)hipFree(db);
  (void)hipFree(dc);
  if (!NonZeroBytes(first)) {
    std::printf("round share rows=%u: rounding is all zero\n", rows);
    return false;
  }
  if (std::memcmp(first.data(), second.data(), bytes) != 0) {
    std::printf("round share rows=%u: two roundings differ\n", rows);
    return false;
  }
  const bool same = std::memcmp(first.data(), shared.data(), bytes) == 0;
  std::printf("round share rows=%u: shared %s\n", rows,
              same ? "identical" : "differs");
  return same;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* fault = argc > 1 ? argv[1] : "";
  if (std::strcmp(fault, "faultshare") == 0) {
    const bool pass = RunShare(512, 1024, 0x3c3c3c3cU, true);
    std::printf("round share test fault share: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  }
  bool ok = true;
  ok = RunShare(64, 1024, 0x1a1a1a1aU, false) && ok;
  ok = RunShare(2048, 1024, 0x2b2b2b2bU, false) && ok;
  std::printf("round share test: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
