// Bit-identity of the register-resident Q8_0 lane kernel against the
// staged kernels it replaces: Q8_0 weights (34-byte blocks) times half
// activations, float and half outputs, plus the residual epilogue. The
// reference is today's chain (LaunchBatchedQuantGEMMFp16* with
// SUPERROC_Q8_LANE=0, which runs HalfPrefillGemmKernel one for one); the
// lane side runs with the switch unset. Random finite blocks, scales from
// 1e-5 to 0.1, a few denormal scales and products mixed in. With the
// argument "time": median microseconds of both kernels over 9 launches
// after 2 warm ones, for the prompt shapes at 4,096 rows.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen/hip/kernels/q8_lane_gemm.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"

#define HIP_REQUIRE(expr)                                                     \
  do {                                                                        \
    const hipError_t err_ = (expr);                                           \
    if (err_ != hipSuccess) {                                                 \
      std::cerr << "HIP error " << hipGetErrorString(err_) << " at line "     \
                << __LINE__ << "\n";                                          \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    std::exit(1);
  }
}

struct DeviceBuf {
  void* p = nullptr;
  explicit DeviceBuf(std::size_t bytes) { HIP_REQUIRE(hipMalloc(&p, bytes)); }
  ~DeviceBuf() {
    const hipError_t e = hipFree(p);
    (void)e;
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};

std::uint64_t NextRand(std::uint64_t* state) {
  *state += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = *state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Float to half bits, round to nearest even, denormals kept. Host inputs
// here are finite and small, so the inf and overflow arms never trigger.
std::uint16_t FloatToHalfBits(float f) {
  std::uint32_t x;
  std::memcpy(&x, &f, 4);
  const std::uint32_t sign = (x >> 16) & 0x8000U;
  const int exp = static_cast<int>((x >> 23) & 0xFFU) - 112;
  std::uint32_t mant = x & 0x7FFFFFU;
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant |= 0x800000U;
    const int shift = 14 - exp;
    std::uint32_t half = mant >> shift;
    const std::uint32_t rem = mant & ((1U << shift) - 1U);
    const std::uint32_t halfway = 1U << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1U))) ++half;
    return static_cast<std::uint16_t>(sign | half);
  }
  std::uint32_t half = sign | (static_cast<std::uint32_t>(exp) << 10) |
                       (mant >> 13);
  const std::uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (half & 1U))) ++half;
  return static_cast<std::uint16_t>(half);
}

struct Shape {
  std::size_t m, k, batch;
};

bool LaneTakes(const Shape& s) {
  return s.batch >= (s.m < 1536 ? 1024 : 128);
}

void FillWeights(std::vector<std::uint8_t>* w, const Shape& s,
                 std::uint64_t seed) {
  const std::size_t blocks = s.m * (s.k / 32);
  w->assign(blocks * 34, 0);
  std::uint64_t state = seed;
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w->data() + b * 34;
    std::uint16_t d;
    if (b % 997 == 13) {
      // A denormal scale: products with small q stay denormal.
      d = static_cast<std::uint16_t>(1 + (b / 997) % 24);
    } else if (b % 991 == 7) {
      d = 0x0400;  // Smallest normal scale.
    } else {
      const double u = static_cast<double>(NextRand(&state) >> 11) *
                       (1.0 / 9007199254740992.0);
      const float scale =
          static_cast<float>(1e-5 * std::exp(u * std::log(10000.0)));
      d = FloatToHalfBits(scale);
    }
    std::memcpy(blk, &d, 2);
    for (int i = 0; i < 32; ++i) {
      blk[2 + i] = static_cast<std::uint8_t>(NextRand(&state) & 0xFFU);
    }
  }
}

void FillActs(std::vector<std::uint16_t>* x, const Shape& s,
              std::uint64_t seed) {
  x->assign(s.batch * s.k, 0);
  std::uint64_t state = seed;
  for (std::size_t i = 0; i < x->size(); ++i) {
    const double u = static_cast<double>(NextRand(&state) >> 11) *
                     (1.0 / 9007199254740992.0);
    (*x)[i] = FloatToHalfBits(static_cast<float>(u * 4.0 - 2.0));
  }
}

using superroc::core::GgmlType;

bool RunOne(const Shape& s, bool half_out) {
  std::vector<std::uint8_t> w;
  std::vector<std::uint16_t> x;
  FillWeights(&w, s, 0x5EED + s.m * 131 + s.k * 17 + s.batch);
  FillActs(&x, s, 0xAC75 + s.m * 7 + s.batch);
  DeviceBuf dw(w.size()), dx(x.size() * 2);
  const std::size_t y_bytes = s.batch * s.m * (half_out ? 2 : 4);
  DeviceBuf d_ref(y_bytes), d_got(y_bytes);
  HIP_REQUIRE(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(dx.p, x.data(), x.size() * 2, hipMemcpyHostToDevice));

  // Reference: today's staged kernels, switch off (read on every call).
  setenv("SUPERROC_Q8_LANE", "0", 1);
  if (half_out) {
    superroc::hip::LaunchBatchedQuantGEMMFp16Half(
        GgmlType::kQ8_0, dw.p, dx.p, static_cast<__half*>(d_ref.p), s.batch,
        s.m, s.k, nullptr);
  } else {
    superroc::hip::LaunchBatchedQuantGEMMFp16(GgmlType::kQ8_0, dw.p, dx.p,
                                              static_cast<float*>(d_ref.p),
                                              s.batch, s.m, s.k, nullptr);
  }
  HIP_REQUIRE(hipDeviceSynchronize());

  // Lane kernel: switch unset (on).
  unsetenv("SUPERROC_Q8_LANE");
  const bool taken = superroc::hip::TryQ8LaneGemm(
      GgmlType::kQ8_0, dw.p, dx.p, static_cast<float*>(d_got.p), half_out,
      s.batch, s.m, s.k, nullptr);
  Expect(taken == LaneTakes(s), "lane taking condition");
  if (!taken) return true;
  HIP_REQUIRE(hipDeviceSynchronize());

  std::vector<std::uint8_t> ref(y_bytes), got(y_bytes);
  HIP_REQUIRE(hipMemcpy(ref.data(), d_ref.p, y_bytes, hipMemcpyDeviceToHost));
  HIP_REQUIRE(hipMemcpy(got.data(), d_got.p, y_bytes, hipMemcpyDeviceToHost));
  return std::memcmp(ref.data(), got.data(), y_bytes) == 0;
}

bool RunResidual(const Shape& s) {
  std::vector<std::uint8_t> w;
  std::vector<std::uint16_t> x;
  FillWeights(&w, s, 0xEE5 + s.m);
  FillActs(&x, s, 0xEE5 + s.batch);
  std::vector<float> base(s.batch * s.m);
  std::uint64_t state = 0xBA5E;
  for (auto& v : base) {
    const double u = static_cast<double>(NextRand(&state) >> 11) *
                     (1.0 / 9007199254740992.0);
    v = static_cast<float>(u * 2.0 - 1.0);
  }
  DeviceBuf dw(w.size()), dx(x.size() * 2);
  const std::size_t y_bytes = base.size() * 4;
  DeviceBuf d_ref(y_bytes), d_got(y_bytes);
  HIP_REQUIRE(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(dx.p, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(d_ref.p, base.data(), y_bytes, hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(d_got.p, base.data(), y_bytes, hipMemcpyHostToDevice));

  setenv("SUPERROC_Q8_LANE", "0", 1);
  superroc::hip::LaunchBatchedQuantGEMMResidualFp16(
      GgmlType::kQ8_0, dw.p, dx.p, static_cast<float*>(d_ref.p), s.batch, s.m,
      s.k, nullptr);
  HIP_REQUIRE(hipDeviceSynchronize());

  unsetenv("SUPERROC_Q8_LANE");
  const bool taken = superroc::hip::TryQ8LaneGemmResidual(
      GgmlType::kQ8_0, dw.p, dx.p, static_cast<float*>(d_got.p), s.batch, s.m,
      s.k, nullptr);
  Expect(taken == LaneTakes(s), "residual lane taking condition");
  if (!taken) return true;
  HIP_REQUIRE(hipDeviceSynchronize());

  std::vector<float> ref(base.size()), got(base.size());
  HIP_REQUIRE(hipMemcpy(ref.data(), d_ref.p, y_bytes, hipMemcpyDeviceToHost));
  HIP_REQUIRE(hipMemcpy(got.data(), d_got.p, y_bytes, hipMemcpyDeviceToHost));
  return std::memcmp(ref.data(), got.data(), y_bytes) == 0;
}

double TimeOne(const Shape& s, bool lane) {
  std::vector<std::uint8_t> w;
  std::vector<std::uint16_t> x;
  FillWeights(&w, s, 0x71E);
  FillActs(&x, s, 0x71E + 1);
  DeviceBuf dw(w.size()), dx(x.size() * 2), dy(s.batch * s.m * 4);
  HIP_REQUIRE(hipMemcpy(dw.p, w.data(), w.size(), hipMemcpyHostToDevice));
  HIP_REQUIRE(hipMemcpy(dx.p, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  const auto launch = [&] {
    if (lane) {
      unsetenv("SUPERROC_Q8_LANE");
      Expect(superroc::hip::TryQ8LaneGemm(GgmlType::kQ8_0, dw.p, dx.p,
                                          static_cast<float*>(dy.p), false,
                                          s.batch, s.m, s.k, nullptr),
             "lane launch in timing");
    } else {
      setenv("SUPERROC_Q8_LANE", "0", 1);
      superroc::hip::LaunchBatchedQuantGEMMFp16(GgmlType::kQ8_0, dw.p, dx.p,
                                                static_cast<float*>(dy.p),
                                                s.batch, s.m, s.k, nullptr);
    }
  };
  launch();
  launch();
  HIP_REQUIRE(hipDeviceSynchronize());
  hipEvent_t begin, end;
  HIP_REQUIRE(hipEventCreate(&begin));
  HIP_REQUIRE(hipEventCreate(&end));
  float ms[9];
  for (int i = 0; i < 9; ++i) {
    HIP_REQUIRE(hipEventRecord(begin, nullptr));
    launch();
    HIP_REQUIRE(hipEventRecord(end, nullptr));
    HIP_REQUIRE(hipEventSynchronize(end));
    HIP_REQUIRE(hipEventElapsedTime(&ms[i], begin, end));
  }
  HIP_REQUIRE(hipEventDestroy(begin));
  HIP_REQUIRE(hipEventDestroy(end));
  // Median of 9.
  for (int i = 0; i < 9; ++i)
    for (int j = i + 1; j < 9; ++j)
      if (ms[j] < ms[i]) std::swap(ms[i], ms[j]);
  return ms[4] * 1000.0;
}

int main(int argc, char** argv) {
  hipDeviceProp_t props{};
  if (hipGetDeviceProperties(&props, 0) != hipSuccess ||
      std::strncmp(props.gcnArchName, "gfx1151", 7) != 0) {
    std::cout << "SKIP: needs a gfx1151 device\n";
    return 77;
  }
  const bool timing = argc > 1 && std::strcmp(argv[1], "time") == 0;
  if (timing) {
    // The four prompt shapes (m, k), each at 4,096 rows (tokens).
    const Shape shapes[] = {{4096, 2048, 4096},
                            {2048, 4096, 4096},
                            {1024, 2048, 4096},
                            {512, 2048, 4096}};
    for (const Shape& s : shapes) {
      const double staged = TimeOne(s, false);
      const double lane = TimeOne(s, true);
      std::printf("batch=%zu m=%zu k=%zu staged_us=%.1f lane_us=%.1f\n",
                  s.batch, s.m, s.k, staged, lane);
    }
    return 0;
  }
  const std::size_t ms[] = {256, 512, 1024, 2048, 4096};
  const std::size_t ks[] = {2048, 4096};
  const std::size_t batches[] = {128, 1000, 1024, 4096, 200};
  int passed = 0, total = 0;
  for (std::size_t m : ms)
    for (std::size_t k : ks)
      for (std::size_t batch : batches)
        for (bool half_out : {false, true}) {
          const Shape s{m, k, batch};
          ++total;
          passed += RunOne(s, half_out) ? 1 : 0;
        }
  ++total;
  passed += RunResidual(Shape{1024, 2048, 1024}) ? 1 : 0;
  std::cout << "Q8_LANE_GEMM passed=" << passed << "/" << total << "\n";
  Expect(passed == total, "bit identity and taking conditions");
  return 0;
}

