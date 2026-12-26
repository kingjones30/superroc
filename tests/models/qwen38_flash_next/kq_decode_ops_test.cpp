// K-quant down projections of the narrow (generation) expert path: every row
// width of the vector kernel must return the bits of the two-row kernel.
// With the argument "bench" it prints the time per launch instead.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

// Test hook of mmvq.hip.cpp: rows per wave, 0 = the default.
namespace qfn_mmq {
void mmvq_kq_down_rows(int rows);
void mmvq_kq_down_sort(bool on);
}  // namespace qfn_mmq

namespace {

struct Type {
  const char* name;
  int id;
  std::size_t block;     // bytes per 256 weights
  std::size_t scale_at;  // where the block's F16 scales start
};

// GGML type ids and superblock sizes.
constexpr Type kTypes[] = {
    {"Q4_K", 12, 144, 0}, {"Q5_K", 13, 176, 0}, {"Q6_K", 14, 210, 208}};

bool Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
  }
  return e == hipSuccess;
}

template<typename T>
T* Device(const std::vector<T>& v) {
  void* p = nullptr;
  if (!Check(hipMalloc(&p, v.size() * sizeof(T)), "malloc") ||
      !Check(
          hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
          "copy")) {
    std::exit(1);
  }
  return static_cast<T*>(p);
}

// Random weight bits with finite, small scales.
std::vector<std::uint8_t> Weights(const Type& t, std::size_t blocks,
                                  std::mt19937* rng) {
  std::vector<std::uint8_t> w(blocks * t.block);
  for (auto& b : w)
    b = static_cast<std::uint8_t>((*rng)());
  for (std::size_t i = 0; i < blocks; ++i) {
    const std::uint16_t d =
        0x0C00U + static_cast<std::uint16_t>((*rng)() & 0x3FFU);
    std::memcpy(&w[i * t.block + t.scale_at], &d, 2);
    if (t.id != 14)
      std::memcpy(&w[i * t.block + 2], &d, 2);
  }
  return w;
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
  constexpr int kRows = 2048;
  constexpr int kCols = 512;
  constexpr int kExperts = 256;
  constexpr int kPicks = 16;  // expert choices the benchmark walks through
  std::mt19937 rng(7);
  int failures = 0;
  int cases = 0;
  for (const Type& t : kTypes) {
    const std::size_t blocks = std::size_t{kExperts} * kRows * kCols / 256;
    auto* w = Device(Weights(t, blocks, &rng));
    for (int tokens : {1, 2, 3, 4, 5, 6, 8}) {
      const int slots = tokens * 8;
      std::vector<float> x(static_cast<std::size_t>(slots) * kCols);
      std::normal_distribution<float> normal(0.0F, 1.0F);
      for (auto& v : x)
        v = normal(rng);
      // Neighbouring tokens share experts: slots draw from a pool 60 % as wide.
      std::vector<std::int32_t> ids(static_cast<std::size_t>(slots) * kPicks);
      for (int p = 0; p < kPicks; ++p) {
        const std::uint32_t base = rng();
        for (int s = 0; s < slots; ++s) {
          ids[p * slots + s] = static_cast<std::int32_t>(
              (base + 7 * (rng() % (slots * 6 / 10 + 1))) % kExperts);
        }
      }
      ids[slots / 2] = -1;  // an inactive slot writes zeroes
      auto* xd = Device(x);
      auto* idsd = Device(ids);
      std::vector<float> want;
      for (int mode : {2, 102, 104, 4, 108, 8, 116, 0}) {
        const int width = mode % 100;  // 1xx = expert order

        std::vector<float> got(static_cast<std::size_t>(slots) * kRows, 7.0F);
        auto* out = Device(got);
        qfn_mmq::mmvq_kq_down_rows(width);
        qfn_mmq::mmvq_kq_down_sort(mode == 0 || mode > 100);
        const int reps = bench ? 200 : 1;
        int rc = 0;
        (void)hipDeviceSynchronize();
        const auto a = std::chrono::steady_clock::now();
        for (int r = 0; r < reps && rc == 0; ++r) {
          rc = qfn_mmq_moe_vec(t.id, w, xd, idsd + r % kPicks * slots, out,
                               kRows, kCols, slots, kExperts, 1, nullptr);
        }
        (void)hipDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - a)
                              .count() /
                          reps;
        if (rc != 0 || !Check(hipMemcpy(got.data(), out, got.size() * 4,
                                        hipMemcpyDeviceToHost),
                              "read")) {
          std::fprintf(stderr, "%s tokens %d width %d failed rc=%d\n", t.name,
                       tokens, mode, rc);
          return 1;
        }
        if (mode == 2)
          want = got;
        ++cases;
        if (!bench &&
            std::memcmp(want.data(), got.data(), got.size() * 4) != 0) {
          ++failures;
          std::fprintf(stderr, "%s tokens %d width %d differs from width 2\n",
                       t.name, tokens, mode);
        }
        if (bench && mode != 0) {
          // Weight bytes of the experts a launch touches, each counted once.
          std::size_t experts = 0;
          for (int p = 0; p < kPicks; ++p) {
            std::set<std::int32_t> seen(ids.begin() + p * slots,
                                        ids.begin() + (p + 1) * slots);
            seen.erase(-1);
            experts += seen.size();
          }
          const double bytes = static_cast<double>(experts) / kPicks * kRows *
                               kCols / 256 * static_cast<double>(t.block);
          std::printf(
              "%s tokens %d width %3d %8.1f us  %4.1f experts %6.1f GB/s\n",
              t.name, tokens, mode, us, static_cast<double>(experts) / kPicks,
              bytes / us / 1e3);
        }
        (void)hipFree(out);
      }
      (void)hipFree(xd);
      (void)hipFree(idsd);
    }
    (void)hipFree(w);
  }
  qfn_mmq::mmvq_kq_down_rows(0);
  std::printf("kq_decode_ops: %d cases, %d failures\n", cases, failures);
  return failures == 0 ? 0 : 1;
}
