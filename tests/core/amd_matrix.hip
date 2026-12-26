// Same tiny known-answer test for every supported ISA. No weights/network.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "src/core/amd/target.hpp"
#include "src/core/amd/wmma.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#ifndef SR_TEST_WAVE
#define SR_TEST_WAVE 32
#endif
constexpr int wave = SR_TEST_WAVE, slots = 256 / wave;
using I = int __attribute__((ext_vector_type(slots)));
using F = float __attribute__((ext_vector_type(8)));
using I4 = int __attribute__((ext_vector_type(4)));
using I2 = int __attribute__((ext_vector_type(2)));
using H = _Float16 __attribute__((ext_vector_type(16)));
using B = short __attribute__((ext_vector_type(16)));
constexpr int cases = wave == 32 ? 4 : 1;
__host__ __device__ int left(int r, int k) {
  return (r * 7 + k * 3 + r * k) % 15 - 7;
}
__host__ __device__ int right(int k, int c) {
  return (k * 5 + c * 2 + k * c) % 13 - 6;
}
__host__ __device__ int bias(int r, int c) {
  return 17 * r - c - 3;
}
// The second block accumulates a padded 13x29 times 29x11 product
// across two K tiles. Exercise signed minima and fractional operands.
__host__ __device__ int operand(bool lhs, int pos, int k, bool tail, int bits) {
  if (!tail)
    return lhs ? left(pos, k) : right(k, pos);
  if (pos >= (lhs ? 13 : 11) || k >= 29)
    return 0;
  const int value =
      lhs ? pos * 57 + k * 23 + pos * k : pos * 33 + k * 47 + pos * k + 1;
  return (value % (1 << bits)) - (1 << (bits - 1));
}
__global__ void check_matrix(int* out) {
  unsigned l = threadIdx.x, col = l % 16;
  bool tail = blockIdx.x != 0;
  out += blockIdx.x * 256 * cases;
  I v{};
  F h{};
  for (int i = 0; i < slots; ++i) {
    v[i] = bias(i * (wave / 16) + l / 16, col);
    h[i] = v[i];
  }
#if SR_TEST_WAVE == 32
  I w = v;
  F z = h;
#endif
  for (int base = 0; base < (tail ? 29 : 16); base += 16) {
    I4 a{}, b{};
    I2 a4{}, b4{};
    H ah{}, bh{};
    B ab{}, bb{};
    for (int k = 0; k < 16; ++k) {
      const int x = operand(true, col, k + base, tail, 8);
      const int y = operand(false, col, k + base, tail, 8);
      const int u = operand(true, col, k + base, tail, 4);
      const int t = operand(false, col, k + base, tail, 4);
      a[k / 4] |= (unsigned(x) & 255u) << (8 * (k % 4));
      b[k / 4] |= (unsigned(y) & 255u) << (8 * (k % 4));
      a4[k / 8] |= (unsigned(u) & 15u) << (4 * (k % 8));
      b4[k / 8] |= (unsigned(t) & 15u) << (4 * (k % 8));
      float scale = tail ? 0.25f : 1.0f;
      ah[k] = u * scale;
      bh[k] = t * scale;
      ab[k] = __float_as_uint(u * scale) >> 16;
      bb[k] = __float_as_uint(t * scale) >> 16;
    }
#if SR_TEST_WAVE == 64
    v = SR_WMMA_I8_64(true, a, true, b, v, true);
#else
    v = SR_WMMA_I8(true, a, true, b, v, true);
    w = SR_WMMA_I4(true, a4, true, b4, w, false);
    h = SR_WMMA_F16(ah, bh, h);
    z = SR_WMMA_BF16(ab, bb, z);
#endif
  }
  for (int i = 0; i < slots; ++i) {
    auto idx = 16 * (i * (wave / 16) + l / 16) + col;
    out[idx] = v[i];
#if SR_TEST_WAVE == 32
    out[256 + idx] = w[i];
    out[512 + idx] = __float_as_uint(h[i]);
    out[768 + idx] = __float_as_uint(z[i]);
#endif
  }
}
#define CHECK(x)                                                         \
  do {                                                                   \
    auto e = (x);                                                        \
    if (e != hipSuccess) {                                               \
      std::fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e)); \
      return 1;                                                          \
    }                                                                    \
  } while (0)
int main() {
  hipDeviceProp_t p{};
  CHECK(hipGetDeviceProperties(&p, 0));
  if (!superroc::amd::Matches(p.gcnArchName)) {
    std::fprintf(stderr, "Target mismatch: built=%s visible=%s\n",
                 SUPERROC_COMPILED_TARGET, p.gcnArchName);
    return 2;
  }
  std::vector<int> host(cases * 512);
  int* out = nullptr;
  CHECK(hipMalloc(&out, host.size() * sizeof(int)));
  CHECK(hipMemset(out, 0xaa, host.size() * sizeof(int)));
  check_matrix<<<2, wave>>>(out);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy(host.data(), out, host.size() * sizeof(int),
                  hipMemcpyDeviceToHost));
  CHECK(hipFree(out));
  float max_error = 0;
  for (int i = 0; i < cases * 512; ++i) {
    int r = i % 256 / 16, c = i % 16;
    bool tail = i >= cases * 256;
    int op = i / 256 % cases;
    int bits = op == 0 ? 8 : 4;
    long long sum = 0;
    for (int k = 0; k < (tail ? 29 : 16); ++k)
      sum += operand(true, r, k, tail, bits) * operand(false, c, k, tail, bits);
    const int v = bias(r, c) + int(sum);
    if (op >= 2) {
      // Reference spacing is at least 1/16, well above the rounding bound.
      const double expected = bias(r, c) + double(sum) / (tail ? 16 : 1);
      float got = __builtin_bit_cast(float, host[i]);
      float error = std::fabs(got - float(expected));
      if (OrInf(error) > max_error)
        max_error = OrInf(error);
      if (error <= 1.0f / 1024)
        continue;  // NaN and infinity also fail.
      std::fprintf(stderr,
                   "FAIL case=%d row=%d col=%d expected=%.9g got=%.9g\n",
                   i / 256, r, c, expected, got);
      return 1;
    }
    if (host[i] != v) {
      std::fprintf(stderr,
                   "FAIL wave=%d case=%d row=%d col=%d expected=%d got=%d\n",
                   wave, i / 256, r, c, v, host[i]);
      return 1;
    }
  }
  std::printf(
      "PASS target=%s wave=%d checked=%d integrated=%d max_abs_error=%.9g\n",
      p.gcnArchName, wave, cases * 512, p.integrated, max_error);
}
