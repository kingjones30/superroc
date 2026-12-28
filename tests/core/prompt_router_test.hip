// The prompt router on the matrix unit against sums in doubles of the same
// rounded factors, for every shape and for rows that end inside a tile.
//   prompt_router_test [--bench ROWS,ROWS,... [PLACE OF THE FIRST ROW]]
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/core/hip/prompt_router.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_group.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

#define CHECK_HIP(x)                                           \
  do {                                                         \
    const hipError_t e = (x);                                  \
    if (e != hipSuccess) {                                     \
      std::printf("FAIL: %s: %s\n", #x, hipGetErrorString(e)); \
      std::exit(1);                                            \
    }                                                          \
  } while (0)

struct Buffer {
  explicit Buffer(std::size_t n) : size(n) {
    CHECK_HIP(hipMalloc(&p, n * sizeof(float)));
  }
  explicit Buffer(const std::vector<float>& v) : Buffer(v.size()) {
    CHECK_HIP(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
  }
  ~Buffer() { (void)hipFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  std::vector<float> Get() const {
    std::vector<float> v(size);
    CHECK_HIP(hipMemcpy(v.data(), p, size * 4, hipMemcpyDeviceToHost));
    return v;
  }
  float* p{nullptr};
  std::size_t size;
};

std::vector<float> Values(std::size_t n, float width, unsigned seed) {
  std::mt19937 random(seed);
  std::normal_distribution<float> normal(0.F, width);
  std::vector<float> v(n);
  for (auto& x : v)
    x = normal(random);
  return v;
}

bool Check(int experts, int columns, int rows, float width,
           long long position) {
  const auto x = Values(std::size_t(rows) * columns, width, 1);
  const auto gate = Values(std::size_t(experts) * columns, 0.03F, 2);
  constexpr float kGuard = -7.5F;
  std::vector<float> guarded(std::size_t(rows + 1) * experts, kGuard);
  const Buffer d_x(x), d_gate(gate), out(guarded);
  if (!superroc::hip::TryLaunchPromptRouter(d_x.p, d_gate.p, columns, experts,
                                            rows, out.p, nullptr, position)) {
    std::printf("FAIL: %d experts, %d columns, %d rows: not launched\n",
                experts, columns, rows);
    return false;
  }
  CHECK_HIP(hipGetLastError());
  const auto got = out.Get();
  const auto half = [](float v) {
    return static_cast<double>(
        __half2float(__float2half_rn(std::clamp(v, -65504.F, 65504.F))));
  };
  double worst = 0;
  // Every expert of some rows and every row of some experts.
  for (int t = 0; t < rows; ++t) {
    for (int e = 0; e < experts; ++e) {
      if (t % 61 != 0 && t != rows - 1 && (t * 7 + e) % 97 != 0)
        continue;
      double sum = 0, size = 0;
      for (int i = 0; i < columns; ++i) {
        const double term = half(x[std::size_t(t) * columns + i]) *
                            half(gate[std::size_t(e) * columns + i]);
        sum += term;
        size += std::fabs(term);
      }
      const double off =
          std::fabs(got[std::size_t(t) * experts + e] - sum) / size;
      worst = std::max(worst, superroc::test::OrInf(off));
    }
  }
  const bool kept = std::all_of(got.end() - experts, got.end(),
                                [&](float v) { return v == kGuard; });
  const bool good = worst < 2e-6 && kept;
  std::printf(
      "%s: %d experts, %d columns, %d rows at %lld: error %.1e of the terms%s\n",
      good ? "ok" : "FAIL", experts, columns, rows, position, worst,
      kept ? "" : ", wrote past the last row");
  return good;
}

// The logits of a row are the same bits wherever the pass starts that reads it:
// a prompt read on from a kept state must give what a whole one gives.
// The first pass itself starts `kAt` rows into its text.
bool CheckStart(int experts, int columns, int rows, int cut) {
  constexpr int kAt = 777;
  const Buffer x(Values(std::size_t(rows) * columns, 1.F, 3)),
      gate(Values(std::size_t(experts) * columns, 0.03F, 4)),
      whole(std::size_t(rows) * experts), rest(std::size_t(rows) * experts);
  if (superroc_fp4_route_logits_gemm_launch(x.p, gate.p, columns, experts, rows,
                                            whole.p, nullptr, kAt) != 0 ||
      superroc_fp4_route_logits_gemm_launch(
          x.p + std::size_t(cut) * columns, gate.p, columns, experts,
          rows - cut, rest.p, nullptr, kAt + cut) != 0)
    return false;
  const std::vector<float> a = whole.Get(), b = rest.Get();
  const std::size_t values = std::size_t(rows - cut) * experts;
  std::size_t other = 0;
  for (std::size_t i = 0; i < values; ++i)
    other += std::memcmp(&a[std::size_t(cut) * experts + i], &b[i],
                         sizeof(float)) != 0;
  std::printf(
      "%s: %d experts, %d columns, %d rows read from row %d: %zu of %zu values "
      "are other bits\n",
      other == 0 ? "ok" : "FAIL", experts, columns, rows, cut, other, values);
  return other == 0;
}

long long bench_at = -1;  // the place of the first row, --bench ROWS PLACE

void Bench(const std::string& list) {
  for (std::size_t at = 0; at < list.size();) {
    const int rows = std::atoi(list.c_str() + at);
    at = list.find(',', at);
    at = at == std::string::npos ? list.size() : at + 1;
    for (const auto [experts, columns] :
         {std::pair{512, 2048}, std::pair{256, 2048}, std::pair{128, 2816},
          std::pair{64, 2048}}) {
      const Buffer x(Values(std::size_t(rows) * columns, 1.F, 1)),
          gate(Values(std::size_t(experts) * columns, 0.03F, 2)),
          out(std::size_t(rows) * experts);
      // One long queue: between short bursts the clock of the GPU falls.
      const auto run = [&](int launches) {
        const auto start = std::chrono::steady_clock::now();
        for (int k = 0; k < launches; ++k) {
          if (superroc_fp4_route_logits_gemm_launch(
                  x.p, gate.p, columns, experts, rows, out.p, nullptr,
                  bench_at) != 0)
            std::exit(1);
        }
        CHECK_HIP(hipDeviceSynchronize());
        return std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - start)
                   .count() /
               launches;
      };
      const double first = run(50);
      const int launches = std::clamp(static_cast<int>(2e5 / first), 50, 4000);
      (void)run(launches / 2);
      const double time = run(launches);
      std::printf("%4d experts, %4d columns, %5d rows: %7.1f us\n", experts,
                  columns, rows, time);
    }
  }
}

// One launch after another on factors that no launch before has touched, as in
// a model: `many` layers with a gate of their own; the rows written just
// before.
void Cold(int rows, int many, std::size_t apart) {
  constexpr int kE = 256, kC = 2048;
  const std::size_t gate_floats = apart > 0 ? apart / 4 : std::size_t(kE) * kC;
  const Buffer gates(gate_floats * many);
  CHECK_HIP(hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(gates.p), 0x3c23d70a,
                         gate_floats * many));
  const Buffer x(Values(std::size_t(rows) * kC, 1.F, 1)), out(rows * kE),
      other(std::size_t(rows) * kC);
  for (int mode = 0; mode < 4; ++mode) {
    const bool own_gate = mode & 1, fresh_rows = mode & 2;
    double total = 0;
    for (int round = 0; round < 6; ++round) {
      hipEvent_t from[64], to[64];
      for (int l = 0; l < many; ++l) {
        CHECK_HIP(hipEventCreate(&from[l]));
        CHECK_HIP(hipEventCreate(&to[l]));
        if (fresh_rows)
          CHECK_HIP(
              hipMemcpyDtoDAsync(reinterpret_cast<hipDeviceptr_t>(x.p),
                                 reinterpret_cast<hipDeviceptr_t>(other.p),
                                 std::size_t(rows) * kC * 4, nullptr));
        CHECK_HIP(hipEventRecord(from[l], nullptr));
        if (superroc_fp4_route_logits_gemm_launch(
                x.p, gates.p + (own_gate ? l * gate_floats : 0), kC, kE, rows,
                out.p, nullptr) != 0)
          std::exit(1);
        CHECK_HIP(hipEventRecord(to[l], nullptr));
      }
      CHECK_HIP(hipDeviceSynchronize());
      for (int l = 0; l < many; ++l) {
        float ms = 0;
        CHECK_HIP(hipEventElapsedTime(&ms, from[l], to[l]));
        if (round > 0)
          total += ms;
        (void)hipEventDestroy(from[l]);
        (void)hipEventDestroy(to[l]);
      }
    }
    std::printf("%d rows, gate %s, rows %s, gates %zu KB apart: %7.1f us\n",
                rows, own_gate ? "of its own" : "the same  ",
                fresh_rows ? "just written" : "the same    ",
                gate_floats * 4 / 1024, total * 1000 / 5 / many);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  if (argc > 2 && std::string(argv[1]) == "--cold") {
    Cold(std::atoi(argv[2]), 40, 0);
    Cold(std::atoi(argv[2]), 40, 64 << 20);
    return 0;
  }
  if (argc > 2 && std::string(argv[1]) == "--bench") {
    if (argc > 3)
      bench_at = std::atoll(argv[3]);
    Bench(argv[2]);
    return 0;
  }
  bool good = true;
  for (const auto [experts, columns] :
       {std::pair{256, 2048}, std::pair{512, 2560}, std::pair{128, 2816},
        std::pair{64, 2048}, std::pair{256, 128}}) {
    for (const int rows : {1, 32, 63, 257, 384, 700, 1025}) {
      if (rows >= 384 || experts < 256) {
        for (const long long position : {-1, 0, 200, 5000})
          good &= Check(experts, columns, rows, 1.F, position);
      }
    }
  }
  for (const auto [experts, columns] :
       {std::pair{512, 2560}, std::pair{256, 2048}, std::pair{128, 2816},
        std::pair{64, 2048}}) {
    for (const int cut : {1, 100, 256, 300, 600, experts < 256 ? 1095 : 700})
      good &= CheckStart(experts, columns, 1100, cut);
  }
  // Values past the range of a half stay finite.
  good &= Check(256, 2048, 400, 60000.F, 300);
  std::printf("prompt router: %s\n", good ? "PASS" : "FAIL");
  return good ? 0 : 1;
}
