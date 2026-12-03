// raon1_router_batch_test — unit gate for the one-launch router of the
// prompt pass (SUPERROC_RAON1_PF_ROUTER_BATCH=1): ids and weights byte for
// byte against inkling2's rows launcher, which the prompt pass dispatches
// eight rows at a time today, over Raon's shape and a spread of others
// (including ties, the k = 2304 register-tile path and the k < 128 serial
// dot), then a micro-benchmark of one prompt chunk: the eight-row dispatch
// against the single launch.
//
// usage: raon1_router_batch_test [bench]

#include "src/models/raon1/raon1_router_batch.hpp"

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

#include "src/models/inkling2/hip/inkling2_router_fused.hpp"

namespace {

namespace qh = ::superroc::hip;
namespace rk = ::superroc::models::raon1::gpu;

int failures = 0;

struct Dev {
  void* p = nullptr;
  Dev() = default;
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() {
    if (p != nullptr) {
      hipFree(p);
    }
  }
  void Alloc(std::size_t bytes) {
    if (hipMalloc(&p, bytes) != hipSuccess) {
      p = nullptr;
      std::fprintf(stderr, "hipMalloc %zu failed\n", bytes);
      std::exit(2);
    }
  }
};

struct Shape {
  std::uint32_t k;
  std::uint32_t n_expert;
  std::uint32_t n_used;
};

// Rows of random inputs; every seventh gate row is a copy of the row before
// it so the top-k meets ties, and some scores sit near each other.
void Fill(std::vector<float>& x, std::vector<float>& gate,
          std::vector<float>& bias, std::uint32_t rows, const Shape& s,
          std::uint32_t seed, bool bf16) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ux(-1.5F, 1.5F);
  std::uniform_real_distribution<float> ug(-0.08F, 0.08F);
  std::uniform_real_distribution<float> ub(-0.02F, 0.02F);
  x.resize(static_cast<std::size_t>(rows) * s.k);
  gate.resize(static_cast<std::size_t>(s.n_expert) * s.k);
  bias.resize(s.n_expert);
  for (auto& v : x) {
    v = ux(rng);
  }
  for (std::uint32_t e = 0; e < s.n_expert; ++e) {
    float* row = gate.data() + static_cast<std::size_t>(e) * s.k;
    for (std::uint32_t i = 0; i < s.k; ++i) {
      row[i] = ug(rng);
    }
    if (e % 7 == 3 && e > 0) {
      // An exact tie with the previous expert on every token.
      std::memcpy(row, gate.data() + static_cast<std::size_t>(e - 1) * s.k,
                  s.k * sizeof(float));
    }
    bias[e] = ub(rng);
    if (e % 7 == 3 && e > 0) {
      bias[e] = bias[e - 1] + 0.001F;  // a near tie once the bias is added
    }
  }
  if (bf16) {
    // BF16-exact gate values, as Raon's F32 router matrix is in the file:
    // the rows launcher then takes its BF16-shadow kernel (the engine's
    // path), which widens to these same floats.
    for (auto& v : gate) {
      std::uint32_t bits;
      std::memcpy(&bits, &v, sizeof(bits));
      bits &= 0xffff0000u;
      std::memcpy(&v, &bits, sizeof(bits));
    }
  }
}

// One shape at one row count: the rows launcher eight rows at a time (the
// prompt pass's dispatch) against router_batch, ids and weights bytewise.
bool Check(std::uint32_t rows, const Shape& s, std::uint32_t seed, bool bf16) {
  std::vector<float> hx, hgate, hbias;
  Fill(hx, hgate, hbias, rows, s, seed, bf16);
  Dev x, gate, bias, ids_ref, w_ref, ids_new, w_new;
  x.Alloc(hx.size() * sizeof(float));
  gate.Alloc(hgate.size() * sizeof(float));
  bias.Alloc(hbias.size() * sizeof(float));
  const std::size_t out = static_cast<std::size_t>(rows) * s.n_used;
  ids_ref.Alloc(out * sizeof(int));
  w_ref.Alloc(out * sizeof(float));
  ids_new.Alloc(out * sizeof(int));
  w_new.Alloc(out * sizeof(float));
  hipMemcpy(x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(gate.p, hgate.data(), hgate.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipMemcpy(bias.p, hbias.data(), hbias.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipStream_t stream = nullptr;
  bool ref_ok = true;
  for (std::uint32_t g = 0; g < rows && ref_ok; g += 8) {
    const std::uint32_t r = rows - g < 8 ? rows - g : 8;
    try {
      qh::LaunchInkling2RouterFusedRows(
          static_cast<const float*>(x.p) + static_cast<std::size_t>(g) * s.k,
          static_cast<const float*>(gate.p), static_cast<const float*>(bias.p),
          static_cast<int*>(ids_ref.p) + static_cast<std::size_t>(g) * s.n_used,
          static_cast<float*>(w_ref.p) + static_cast<std::size_t>(g) * s.n_used,
          s.k, s.n_expert, s.n_used, 1.0F, 1e-20F, r, s.k, s.n_used, stream);
    } catch (const std::exception& e) {
      std::printf("ROWS_LAUNCH_THROW k %u E %u K %u rows %u: %s\n", s.k,
                  s.n_expert, s.n_used, r, e.what());
      ref_ok = false;
    }
  }
  bool new_ok = true;
  try {
    rk::router_batch(
        static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
        static_cast<const float*>(bias.p), static_cast<int*>(ids_new.p),
        static_cast<float*>(w_new.p), s.k, s.n_expert, s.n_used, 1.0F, 1e-20F,
        rows, s.k, s.n_used, stream);
  } catch (const std::exception& e) {
    std::printf("BATCH_LAUNCH_THROW k %u E %u K %u rows %u: %s\n", s.k,
                s.n_expert, s.n_used, rows, e.what());
    new_ok = false;
  }
  if (hipStreamSynchronize(stream) != hipSuccess || !ref_ok || !new_ok) {
    std::printf("FAIL k %u E %u K %u rows %u (launch)\n", s.k, s.n_expert,
                s.n_used, rows);
    return false;
  }
  std::vector<int> ri(out), ni(out);
  std::vector<float> rw(out), nw(out);
  hipMemcpy(ri.data(), ids_ref.p, out * sizeof(int), hipMemcpyDeviceToHost);
  hipMemcpy(rw.data(), w_ref.p, out * sizeof(float), hipMemcpyDeviceToHost);
  hipMemcpy(ni.data(), ids_new.p, out * sizeof(int), hipMemcpyDeviceToHost);
  hipMemcpy(nw.data(), w_new.p, out * sizeof(float), hipMemcpyDeviceToHost);
  std::size_t id_diff = 0, w_diff = 0, first = out;
  for (std::size_t i = 0; i < out; ++i) {
    if (ri[i] != ni[i]) {
      ++id_diff;
      first = std::min(first, i);
    }
    if (std::memcmp(&rw[i], &nw[i], sizeof(float)) != 0) {
      ++w_diff;
      first = std::min(first, i);
    }
  }
  std::printf(
      "%s k %u E %u K %u rows %u%s: id_diff %zu w_bit_diff %zu%s\n",
      id_diff == 0 && w_diff == 0 ? "PASS" : "FAIL", s.k, s.n_expert, s.n_used,
      rows, bf16 ? " bf16" : "", id_diff, w_diff,
      first < out ? (" first slot " + std::to_string(first)).c_str() : "");
  if (id_diff != 0 || w_diff != 0) {
    const std::size_t i = first;
    const std::uint32_t r = static_cast<std::uint32_t>(i / s.n_used);
    const std::uint32_t u = static_cast<std::uint32_t>(i % s.n_used);
    std::printf("  row %u slot %u: ref ids", r, u);
    for (std::uint32_t j = 0; j < s.n_used; ++j) {
      std::printf(" %d", ri[r * s.n_used + j]);
    }
    std::printf(" w");
    for (std::uint32_t j = 0; j < s.n_used; ++j) {
      std::printf(" %.9g", rw[r * s.n_used + j]);
    }
    std::printf("\n  new ids");
    for (std::uint32_t j = 0; j < s.n_used; ++j) {
      std::printf(" %d", ni[r * s.n_used + j]);
    }
    std::printf(" w");
    for (std::uint32_t j = 0; j < s.n_used; ++j) {
      std::printf(" %.9g", nw[r * s.n_used + j]);
    }
    std::printf("\n");
  }
  return id_diff == 0 && w_diff == 0;
}

// One prompt chunk of `rows` tokens at Raon's shape: the eight-row dispatch
// (two launches per eight rows) against the single launch, us per pass over
// 20 timed passes after 3 warmups.
void Bench(std::uint32_t rows) {
  const Shape s{2560, 128, 6};
  std::vector<float> hx, hgate, hbias;
  Fill(hx, hgate, hbias, rows, s, 7, true);
  Dev x, gate, bias, ids, w;
  x.Alloc(hx.size() * sizeof(float));
  gate.Alloc(hgate.size() * sizeof(float));
  bias.Alloc(hbias.size() * sizeof(float));
  ids.Alloc(static_cast<std::size_t>(rows) * s.n_used * sizeof(int));
  w.Alloc(static_cast<std::size_t>(rows) * s.n_used * sizeof(float));
  hipMemcpy(x.p, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(gate.p, hgate.data(), hgate.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipMemcpy(bias.p, hbias.data(), hbias.size() * sizeof(float),
            hipMemcpyHostToDevice);
  hipStream_t stream = nullptr;
  const int reps = 20;
  for (int arm = 0; arm < 2; ++arm) {
    for (int i = 0; i < 3; ++i) {
      if (arm == 0) {
        for (std::uint32_t g = 0; g < rows; g += 8) {
          const std::uint32_t r = rows - g < 8 ? rows - g : 8;
          qh::LaunchInkling2RouterFusedRows(
              static_cast<const float*>(x.p) +
                  static_cast<std::size_t>(g) * s.k,
              static_cast<const float*>(gate.p),
              static_cast<const float*>(bias.p),
              static_cast<int*>(ids.p) + static_cast<std::size_t>(g) * s.n_used,
              static_cast<float*>(w.p) + static_cast<std::size_t>(g) * s.n_used,
              s.k, s.n_expert, s.n_used, 1.0F, 1e-20F, r, s.k, s.n_used,
              stream);
        }
      } else {
        rk::router_batch(
            static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
            static_cast<const float*>(bias.p), static_cast<int*>(ids.p),
            static_cast<float*>(w.p), s.k, s.n_expert, s.n_used, 1.0F, 1e-20F,
            rows, s.k, s.n_used, stream);
      }
    }
    hipStreamSynchronize(stream);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
      if (arm == 0) {
        for (std::uint32_t g = 0; g < rows; g += 8) {
          const std::uint32_t r = rows - g < 8 ? rows - g : 8;
          qh::LaunchInkling2RouterFusedRows(
              static_cast<const float*>(x.p) +
                  static_cast<std::size_t>(g) * s.k,
              static_cast<const float*>(gate.p),
              static_cast<const float*>(bias.p),
              static_cast<int*>(ids.p) + static_cast<std::size_t>(g) * s.n_used,
              static_cast<float*>(w.p) + static_cast<std::size_t>(g) * s.n_used,
              s.k, s.n_expert, s.n_used, 1.0F, 1e-20F, r, s.k, s.n_used,
              stream);
        }
      } else {
        rk::router_batch(
            static_cast<const float*>(x.p), static_cast<const float*>(gate.p),
            static_cast<const float*>(bias.p), static_cast<int*>(ids.p),
            static_cast<float*>(w.p), s.k, s.n_expert, s.n_used, 1.0F, 1e-20F,
            rows, s.k, s.n_used, stream);
      }
    }
    hipStreamSynchronize(stream);
    const auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
    std::printf(
        "BENCH rows %u %s: %.1f us per pass (%d reps)\n", rows,
        arm == 0 ? "rows8 (2 launches per 8 rows)" : "router_batch (1 launch)",
        us, reps);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (hipFree(nullptr) != hipSuccess) {
    std::printf("NO_DEVICE\n");
    return 2;
  }
  // Raon's shape first, then the register-tile k (2304), other multiples of
  // 128 (4 / 2 / 1 groups per step), the serial dot (k < 128), a non-multiple
  // of 32 experts and k used values on both sides of 8.
  const std::vector<Shape> shapes = {
      {2560, 128, 6}, {2304, 128, 8}, {2304, 128, 6}, {1024, 64, 4},
      {1280, 64, 8},  {2048, 100, 6}, {384, 48, 5},   {640, 32, 2},
      {1152, 128, 8}, {256, 16, 3},   {96, 16, 4},    {2304, 256, 8},
      {2560, 7, 6},   {2560, 129, 6}};
  const std::vector<std::uint32_t> row_counts = {1, 2, 7, 8, 9, 16, 33, 517};
  int checks = 0;
  for (const Shape& s : shapes) {
    for (std::uint32_t rows : row_counts) {
      if (rows == 517 && s.n_expert > 128) {
        continue;  // keep the big tables' runs short
      }
      // Every second check runs the reference on its BF16-shadow kernel.
      if (!Check(rows, s, 1000 + checks, (checks % 2) == 1)) {
        ++failures;
      }
      ++checks;
    }
  }
  if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
    Bench(64);
    Bench(512);
    Bench(2048);
  }
  std::printf("ROUTER_BATCH_UNIT %s (%d checks, %d failures)\n",
              failures == 0 ? "ALL PASS" : "FAIL", checks, failures);
  return failures == 0 ? 0 : 1;
}
