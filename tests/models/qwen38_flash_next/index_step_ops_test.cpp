// The indexer step of a narrow batch in one launch: query norm and rotary, key
// store and block pooling must leave what the four launches leave, bit for
// bit, and touch nothing else.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen/vision/rope.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace {

namespace q = superroc::models::qwen38_flash_next::rocm;
using superroc::models::qwen::vision::DeviceRope;

constexpr std::uint32_t kHeads = 4;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kRotary = 64;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kRing = 4096;
constexpr std::uint32_t kBlocks = 2600;
constexpr std::size_t kGuard = 256;
constexpr float kTheta = 1e7F;
constexpr float kEps = 1e-6F;

void CheckHip(hipError_t error, const char* what) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(error));
}

std::vector<void*> pointers;

template<class T>
T* Upload(const std::vector<T>& host) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(T)), "allocate");
  pointers.push_back(p);
  CheckHip(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "upload");
  return static_cast<T*>(p);
}

/// The buffer's bits; NaN-safe to compare.
template<class T>
std::vector<unsigned char> Bytes(const T* p, std::size_t count) {
  std::vector<unsigned char> host(count * sizeof(T));
  CheckHip(hipMemcpy(host.data(), p, host.size(), hipMemcpyDeviceToHost),
           "download");
  return host;
}

std::vector<float> Floats(std::uint64_t& state, std::size_t n, float scale) {
  std::vector<float> out(n);
  for (auto& v : out) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    v = scale * (static_cast<float>(state & 0xffffU) - 32767.5F) / 32768.F;
  }
  return out;
}

void Run(std::uint32_t rows, std::uint32_t start, std::uint32_t backlog,
         bool images, std::uint32_t extra_grid) {
  std::uint64_t state = 0x9E3779B97F4A7C15ULL ^ (std::uint64_t{start} << 20) ^
                        (rows * 977U + backlog);
  const std::uint32_t first = start / kRatio - backlog;
  const std::uint32_t grid = (start + rows) / kRatio - first + extra_grid;
  const auto* pos = Upload(std::vector<std::uint32_t>{start, first});
  const auto keys = Floats(state, std::size_t{rows} * kDim, 3.F);
  const auto queries =
      Floats(state, std::size_t{rows} * kHeads * kDim + 2 * kGuard, 2.F);
  const auto ring = Floats(state, std::size_t{kRing} * kDim + 2 * kGuard, 3.F);
  std::vector<__half> pooled(std::size_t{kBlocks} * kDim + 2 * kGuard);
  for (std::size_t i = 0; i < pooled.size(); ++i)
    pooled[i] = __float2half(static_cast<float>(i % 1021) * 0.01F);
  auto gamma = [&] {
    auto g = Floats(state, kDim, 0.25F);
    for (auto& v : g)
      v += 1.F;
    return Upload(g);
  };
  const auto* q_gamma = gamma();
  const auto* k_gamma = gamma();
  const auto* k = Upload(keys);
  const DeviceRope* rope = nullptr;
  if (images) {
    std::vector<std::int32_t> positions(64 * 3);
    for (std::size_t i = 0; i < positions.size(); ++i)
      positions[i] = static_cast<std::int32_t>(i / 5 + i % 3);
    rope =
        Upload(std::vector<DeviceRope>{DeviceRope{Upload(positions), 64, -37}});
  }
  std::vector<std::vector<unsigned char>> left[2];
  for (int joined = 0; joined < 2; ++joined) {
    auto* q_all = Upload(queries);
    auto* ring_all = Upload(ring);
    auto* pool_all = Upload(pooled);
    auto* q_rows = q_all + kGuard;
    auto* raw = ring_all + kGuard;
    auto* blocks = pool_all + kGuard;
    if (joined != 0) {
      if (!q::IndexStep(q_rows, q_gamma, kHeads, k, raw, k_gamma, blocks,
                        pos + 1, pos, rows, grid, kRatio, kDim, kRotary, kTheta,
                        kEps, kRing, nullptr, rope))
        throw std::runtime_error("index step refused");
    } else {
      q::StoreRows(k, raw, rows, kDim, pos, kRing, nullptr);
      q::RmsNormRows(q_rows, q_gamma, q_rows, rows * kHeads, kDim, 1, kEps,
                     nullptr);
      q::Rope(q_rows, rows, kHeads, kDim, kRotary, pos, kTheta, nullptr, rope);
      q::PoolIndexerBlocks(raw, k_gamma, blocks, pos + 1, pos, rows, grid,
                           kRatio, kDim, kRotary, kTheta, kEps, kRing, nullptr,
                           rope);
    }
    CheckHip(hipDeviceSynchronize(), "run");
    left[joined] = {Bytes(q_all, queries.size()), Bytes(ring_all, ring.size()),
                    Bytes(pool_all, pooled.size())};
    if (left[joined][0] == Bytes(Upload(queries), queries.size()))
      throw std::runtime_error("the queries were not written");
  }
  const char* names[] = {"queries", "stored keys", "pooled blocks"};
  for (int i = 0; i < 3; ++i) {
    if (left[0][i] != left[1][i])
      throw std::runtime_error(std::string(names[i]) +
                               " differ: " + std::to_string(rows) +
                               " rows at " + std::to_string(start));
  }
  for (void* p : pointers)
    CheckHip(hipFree(p), "free");
  pointers.clear();
}

}  // namespace

int main() {
  try {
    for (std::uint32_t rows = 1; rows <= 8; ++rows) {
      for (const std::uint32_t start :
           {2047U, 2048U, 3718U, 4093U, 4095U, 8190U, 10001U}) {
        Run(rows, start, 0, rows % 3 == 0, 0);
        Run(rows, start, 0, false, 2);  // a replayed pass's fixed grid
      }
      // The first pass behind the budget pools everything before it.
      Run(rows, 2044 + rows, (2044 + rows) / kRatio, false, 0);
    }
  } catch (const std::exception& e) {
    std::cerr << "index step: " << e.what() << '\n';
    return 1;
  }
  std::cout << "index step: ok\n";
  return 0;
}
