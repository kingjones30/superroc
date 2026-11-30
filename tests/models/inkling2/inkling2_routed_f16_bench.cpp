// Times the routed F16 expert GEMMs of one Inkling 2 Mini layer on the
// model's real shapes (128 experts, top-8, hidden 2304, expert FF 1152,
// ROCmFP4 type 100 weights): the paired gate/up GEMM with the fused SITU
// epilogue and the down GEMM, over a skewed synthetic routing. Every tile
// width / row-tile / register-weight combination the launcher accepts is
// timed on identical inputs and prints its output hash, so bit-identical
// variants are visible at a glance. A mixed map (128-row tiles for the
// full 128-row chunks of a bucket, 64-row tiles for the remainder) is
// timed as two launches.
//
// inkling2_routed_f16_bench [reps] [tokens]
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace {

namespace q = superroc::models::qwen38_flash_next::rocm;

constexpr std::uint32_t kExperts = 128;
constexpr std::uint32_t kUsed = 8;
constexpr std::uint32_t kHidden = 2304;
constexpr std::uint32_t kFf = 1152;
constexpr std::size_t kBlockBytes = 18;  // type 100: 32 elements per block
constexpr std::size_t kGuRowBytes = (kHidden / 32) * kBlockBytes;
constexpr std::size_t kDnRowBytes = (kFf / 32) * kBlockBytes;
constexpr float kSituBeta = 4.0f;
constexpr float kSituLb = 25.0f;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "hipMemcpy");
  return static_cast<T*>(p);
}

template<typename T>
T* Alloc(std::size_t count) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
  CheckHip(hipMemset(p, 0, count * sizeof(T)), "hipMemset");
  return static_cast<T*>(p);
}

template<typename T>
std::uint64_t Hash(const T* device, std::size_t count) {
  std::vector<std::uint8_t> host(count * sizeof(T));
  CheckHip(hipMemcpy(host.data(), device, host.size(), hipMemcpyDeviceToHost),
           "hipMemcpy");
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint8_t c : host)
    h = (h ^ c) * 1099511628211ULL;
  return h;
}

/// Random FP4 code bytes with finite, well-scaled UE4M3 scale bytes.
std::vector<std::uint8_t> MakeWeights(std::size_t total_bytes,
                                      std::uint32_t seed) {
  std::vector<std::uint8_t> w(total_bytes);
  for (std::size_t i = 0; i < w.size(); i += 4) {
    const std::uint32_t r = Next(&seed);
    std::memcpy(&w[i], &r, std::min<std::size_t>(4, w.size() - i));
  }
  for (std::size_t b = 0; b < total_bytes / kBlockBytes; ++b) {
    w[b * kBlockBytes + 16] =
        static_cast<std::uint8_t>(0x30u | (Next(&seed) & 0x3Fu));
    w[b * kBlockBytes + 17] =
        static_cast<std::uint8_t>(0x30u | (Next(&seed) & 0x3Fu));
  }
  return w;
}

template<typename F>
float Median(int reps, F&& run) {
  hipEvent_t a;
  hipEvent_t b;
  CheckHip(hipEventCreate(&a), "event");
  CheckHip(hipEventCreate(&b), "event");
  std::vector<float> ms;
  for (int r = 0; r < reps; ++r) {
    CheckHip(hipEventRecord(a), "record");
    run();
    CheckHip(hipEventRecord(b), "record");
    CheckHip(hipEventSynchronize(b), "sync");
    float t = 0.0F;
    CheckHip(hipEventElapsedTime(&t, a, b), "elapsed");
    ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

/// Synthetic skewed routing: expert e has weight 1 / (rank + 16).
std::vector<std::uint32_t> SkewedCounts(std::uint32_t tokens) {
  std::uint32_t seed = 0x9E3779B9U;
  std::vector<std::uint32_t> rank(kExperts);
  std::iota(rank.begin(), rank.end(), 0U);
  for (std::uint32_t i = kExperts - 1; i > 0; --i)
    std::swap(rank[i], rank[Next(&seed) % (i + 1)]);
  std::vector<double> cdf(kExperts);
  double sum = 0.0;
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    sum += 1.0 / (rank[e] + 16.0);
    cdf[e] = sum;
  }
  std::vector<std::uint32_t> counts(kExperts, 0);
  std::vector<std::uint32_t> row;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    row.clear();
    while (row.size() < kUsed) {
      const double x = sum * (Next(&seed) / 4294967296.0);
      const auto e = static_cast<std::uint32_t>(
          std::lower_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
      if (std::find(row.begin(), row.end(), e) == row.end())
        row.push_back(e);
    }
    for (std::uint32_t e : row)
      ++counts[e];
  }
  return counts;
}

std::vector<std::int32_t> UniformTiles(const std::vector<std::uint32_t>& counts,
                                       std::uint32_t tr) {
  std::vector<std::int32_t> tiles;
  for (std::uint32_t e = 0; e < kExperts; ++e)
    for (std::uint32_t j = 0; j < (counts[e] + tr - 1) / tr; ++j)
      tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
  return tiles;
}

/// 128-row tiles for the full chunks of a bucket (a 65..127 row remainder
/// takes one last 128-row tile), 64-row tiles for everything else.
void MixedTiles(const std::vector<std::uint32_t>& counts,
                std::vector<std::int32_t>* tiles128,
                std::vector<std::int32_t>* tiles64) {
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    const std::uint32_t rows = counts[e];
    if (rows == 0)
      continue;
    if (rows <= 64) {
      tiles64->push_back(static_cast<std::int32_t>(e));
      continue;
    }
    std::uint32_t n128 = rows / 128;
    std::uint32_t rem = rows % 128;
    if (rem > 64) {
      ++n128;
      rem = 0;
    }
    for (std::uint32_t j = 0; j < n128; ++j)
      tiles128->push_back(static_cast<std::int32_t>(e | (j << 16)));
    if (rem != 0)
      tiles64->push_back(static_cast<std::int32_t>(e | ((2 * n128) << 16)));
  }
}

struct Layer {
  std::uint32_t tokens = 0;
  std::uint32_t slots = 0;
  std::int32_t* bounds = nullptr;
  std::int32_t* rows_token = nullptr;
  std::int32_t* rows_slot = nullptr;
  const void* gate_up = nullptr;  // [expert][2 * kFf][kHidden]
  const void* down = nullptr;     // [expert][kHidden][kFf]
  __half* x = nullptr;            // [tokens][kHidden]
  __half* h16 = nullptr;          // [slots][kFf]
  float* f32_out = nullptr;       // [slots][max(kHidden, 2 * kFf)]
};

void PrintResult(const char* what, const std::string& cfg, std::uint32_t tiles,
                 float ms, double flops, double weight_bytes,
                 std::uint64_t hash, bool ok) {
  if (!ok) {
    std::printf("%-6s %-28s tiles %4u  REJECTED\n", what, cfg.c_str(), tiles);
    return;
  }
  std::printf(
      "%-6s %-28s tiles %4u  %8.3f ms  %6.2f TFLOP/s  %6.1f GB/s  "
      "%016llx\n",
      what, cfg.c_str(), tiles, ms, flops / ms / 1e9, weight_bytes / ms / 1e6,
      static_cast<unsigned long long>(hash));
}

void BenchPair(const Layer& l, const std::vector<std::int32_t>& tiles_h, int bn,
               int reps, const std::string& cfg) {
  auto* d_tiles = Upload(tiles_h);
  const auto* w_up = static_cast<const std::uint8_t*>(l.gate_up) +
                     static_cast<std::size_t>(kFf) * kGuRowBytes;
  const auto run = [&] {
    return q::RoutedGatedF16Gemm(
        l.gate_up, w_up, q::WeightType::kQ4_0_ROCMFP4, l.x, d_tiles,
        static_cast<std::uint32_t>(tiles_h.size()), l.bounds, l.rows_token,
        l.rows_slot, l.h16, kFf, kHidden, nullptr, 1, bn, true, kSituBeta,
        kSituLb, 2 * std::size_t{kFf});
  };
  const bool ok = run();
  CheckHip(hipDeviceSynchronize(), "pair run");
  const std::uint64_t hash =
      ok ? Hash(l.h16, static_cast<std::size_t>(l.slots) * kFf) : 0;
  const float ms = ok ? Median(reps, [&] { (void)run(); }) : 0.0F;
  const double flops = 2.0 * l.slots * (2.0 * kFf) * kHidden;
  const double wbytes =
      static_cast<double>(tiles_h.size()) * 2.0 * kFf * kGuRowBytes;
  PrintResult("pair", cfg, static_cast<std::uint32_t>(tiles_h.size()), ms,
              flops, wbytes, hash, ok);
  CheckHip(hipFree(d_tiles), "hipFree");
}

void BenchDown(const Layer& l, const std::vector<std::int32_t>& tiles_h,
               std::uint32_t tr, int bm, bool reg, int reps,
               const std::string& cfg) {
  auto* d_tiles = Upload(tiles_h);
  const auto run = [&] {
    return q::RoutedF16Gemm(l.down, q::WeightType::kQ4_0_ROCMFP4, l.h16,
                            d_tiles, static_cast<std::uint32_t>(tiles_h.size()),
                            tr, l.bounds, l.rows_slot, l.rows_slot, nullptr,
                            l.f32_out, nullptr, kHidden, kFf, nullptr, 1, bm,
                            reg);
  };
  const bool ok = run();
  CheckHip(hipDeviceSynchronize(), "down run");
  const std::uint64_t hash =
      ok ? Hash(l.f32_out, static_cast<std::size_t>(l.slots) * kHidden) : 0;
  const float ms = ok ? Median(reps, [&] { (void)run(); }) : 0.0F;
  const double flops = 2.0 * l.slots * kHidden * kFf;
  const double wbytes =
      static_cast<double>(tiles_h.size()) * kHidden * kDnRowBytes;
  PrintResult("down", cfg, static_cast<std::uint32_t>(tiles_h.size()), ms,
              flops, wbytes, hash, ok);
  CheckHip(hipFree(d_tiles), "hipFree");
}

void BenchMixed(const Layer& l, const std::vector<std::int32_t>& tiles128_h,
                const std::vector<std::int32_t>& tiles64_h, int down_bm,
                bool down_reg, int reps) {
  auto* d128 = Upload(tiles128_h);
  auto* d64 = Upload(tiles64_h);
  const auto* w_up = static_cast<const std::uint8_t*>(l.gate_up) +
                     static_cast<std::size_t>(kFf) * kGuRowBytes;
  const std::uint32_t n128 = static_cast<std::uint32_t>(tiles128_h.size());
  const std::uint32_t n64 = static_cast<std::uint32_t>(tiles64_h.size());
  const auto pair = [&] {
    bool ok = true;
    if (n128 != 0)
      ok = q::RoutedGatedF16Gemm(l.gate_up, w_up, q::WeightType::kQ4_0_ROCMFP4,
                                 l.x, d128, n128, l.bounds, l.rows_token,
                                 l.rows_slot, l.h16, kFf, kHidden, nullptr, 1,
                                 128, true, kSituBeta, kSituLb,
                                 2 * std::size_t{kFf}) &&
           ok;
    if (n64 != 0)
      ok = q::RoutedGatedF16Gemm(l.gate_up, w_up, q::WeightType::kQ4_0_ROCMFP4,
                                 l.x, d64, n64, l.bounds, l.rows_token,
                                 l.rows_slot, l.h16, kFf, kHidden, nullptr, 1,
                                 64, true, kSituBeta, kSituLb,
                                 2 * std::size_t{kFf}) &&
           ok;
    return ok;
  };
  const auto down = [&] {
    bool ok = true;
    if (n128 != 0)
      ok = q::RoutedF16Gemm(l.down, q::WeightType::kQ4_0_ROCMFP4, l.h16, d128,
                            n128, 128, l.bounds, l.rows_slot, l.rows_slot,
                            nullptr, l.f32_out, nullptr, kHidden, kFf, nullptr,
                            1, down_bm, down_reg) &&
           ok;
    if (n64 != 0)
      ok = q::RoutedF16Gemm(l.down, q::WeightType::kQ4_0_ROCMFP4, l.h16, d64,
                            n64, 64, l.bounds, l.rows_slot, l.rows_slot,
                            nullptr, l.f32_out, nullptr, kHidden, kFf, nullptr,
                            1, down_bm, down_reg) &&
           ok;
    return ok;
  };
  const std::string cfg =
      "mixed128+64 bm=" + std::to_string(down_bm) + (down_reg ? " reg" : "");
  // Down first: it reads h16 as the caller left it (the fixed bench
  // input), so its hash compares with the uniform down lines; the pair
  // run reads x and may then overwrite h16.
  const bool okd = down();
  CheckHip(hipDeviceSynchronize(), "mixed down");
  const std::uint64_t hd =
      okd ? Hash(l.f32_out, static_cast<std::size_t>(l.slots) * kHidden) : 0;
  const float msd = okd ? Median(reps, [&] { (void)down(); }) : 0.0F;
  PrintResult("down", cfg, n128 + n64, msd, 2.0 * l.slots * kHidden * kFf,
              static_cast<double>(n128 + n64) * kHidden * kDnRowBytes, hd, okd);
  const bool okp = pair();
  CheckHip(hipDeviceSynchronize(), "mixed pair");
  const std::uint64_t hp =
      okp ? Hash(l.h16, static_cast<std::size_t>(l.slots) * kFf) : 0;
  const float msp = okp ? Median(reps, [&] { (void)pair(); }) : 0.0F;
  PrintResult(
      "pair", cfg, n128 + n64, msp, 2.0 * l.slots * (2.0 * kFf) * kHidden,
      static_cast<double>(n128 + n64) * 2.0 * kFf * kGuRowBytes, hp, okp);
  CheckHip(hipFree(d128), "hipFree");
  CheckHip(hipFree(d64), "hipFree");
}

void BenchPairPacked(const Layer& l, const void* packed_gate,
                     const void* packed_up,
                     const std::vector<std::int32_t>& tiles_h, int bn, int bm,
                     int reps, const std::string& cfg) {
  auto* d_tiles = Upload(tiles_h);
  const auto run = [&] {
    return q::RoutedGatedF16GemmPacked(
        packed_gate, packed_up, q::WeightType::kQ4_0_ROCMFP4, l.x, d_tiles,
        static_cast<std::uint32_t>(tiles_h.size()), l.bounds, l.rows_token,
        l.rows_slot, l.h16, kFf, kHidden, nullptr, bn, true, kSituBeta, kSituLb,
        bm);
  };
  const bool ok = run();
  CheckHip(hipDeviceSynchronize(), "packed pair run");
  const std::uint64_t hash =
      ok ? Hash(l.h16, static_cast<std::size_t>(l.slots) * kFf) : 0;
  const float ms = ok ? Median(reps, [&] { (void)run(); }) : 0.0F;
  const double flops = 2.0 * l.slots * (2.0 * kFf) * kHidden;
  const double wbytes =
      static_cast<double>(tiles_h.size()) * 2.0 * kFf * kGuRowBytes;
  PrintResult("pair", cfg, static_cast<std::uint32_t>(tiles_h.size()), ms,
              flops, wbytes, hash, ok);
  CheckHip(hipFree(d_tiles), "hipFree");
}

void BenchDownPacked(const Layer& l, const void* packed,
                     const std::vector<std::int32_t>& tiles_h, std::uint32_t tr,
                     int bm, int reps, const std::string& cfg) {
  auto* d_tiles = Upload(tiles_h);
  const auto run = [&] {
    return q::RoutedF16GemmPacked(
        packed, q::WeightType::kQ4_0_ROCMFP4, l.h16, d_tiles,
        static_cast<std::uint32_t>(tiles_h.size()), tr, l.bounds, l.rows_slot,
        l.rows_slot, nullptr, l.f32_out, nullptr, kHidden, kFf, nullptr, bm);
  };
  const bool ok = run();
  CheckHip(hipDeviceSynchronize(), "packed down run");
  const std::uint64_t hash =
      ok ? Hash(l.f32_out, static_cast<std::size_t>(l.slots) * kHidden) : 0;
  const float ms = ok ? Median(reps, [&] { (void)run(); }) : 0.0F;
  const double flops = 2.0 * l.slots * kHidden * kFf;
  const double wbytes =
      static_cast<double>(tiles_h.size()) * kHidden * kDnRowBytes;
  PrintResult("down", cfg, static_cast<std::uint32_t>(tiles_h.size()), ms,
              flops, wbytes, hash, ok);
  CheckHip(hipFree(d_tiles), "hipFree");
}

}  // namespace

int main(int argc, char** argv) try {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
  const std::uint32_t tokens =
      argc > 2 ? static_cast<std::uint32_t>(std::atoi(argv[2])) : 2048;
  const std::uint32_t slots = tokens * kUsed;
  const auto counts = SkewedCounts(tokens);
  std::uint32_t active = 0;
  std::uint32_t lo = tokens * kUsed;
  std::uint32_t hi = 0;
  std::size_t padded16 = 0;
  for (std::uint32_t c : counts) {
    active += c != 0;
    if (c != 0) {
      lo = std::min(lo, c);
      hi = std::max(hi, c);
    }
    padded16 += (c + 15) / 16 * 16;
  }
  std::printf(
      "tokens %u slots %u active %u bucket min %u max %u mean %.1f "
      "pad16 waste %.2f%%\n",
      tokens, slots, active, lo, hi, static_cast<double>(slots) / kExperts,
      100.0 * static_cast<double>(padded16 - slots) /
          static_cast<double>(padded16));
  // Expert e takes the next counts[e] tokens cyclically, so every token
  // receives kUsed distinct experts.
  std::vector<std::int32_t> ids(slots);
  std::vector<std::uint32_t> filled(tokens, 0);
  std::uint32_t cursor = 0;
  for (std::uint32_t e = 0; e < kExperts; ++e)
    for (std::uint32_t i = 0; i < counts[e]; ++i) {
      const std::uint32_t t = cursor++ % tokens;
      ids[std::size_t{t} * kUsed + filled[t]++] = static_cast<std::int32_t>(e);
    }
  const std::size_t compact = q::RoutedCompactRows(slots, kExperts);
  auto* d_ids = Upload(ids);
  auto* d_counts = Upload(counts);
  auto* d_bounds = Alloc<std::int32_t>(kExperts + 1);
  auto* d_cursors = Alloc<std::int32_t>(kExperts);
  auto* d_rows_token = Alloc<std::int32_t>(compact);
  auto* d_rows_slot = Alloc<std::int32_t>(compact);
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, tokens, kUsed, kExperts, nullptr);
  std::uint32_t seed = 0x12345678U;
  std::vector<__half> x(std::size_t{tokens} * kHidden);
  for (auto& v : x)
    v = __float2half(
        static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F);
  std::vector<__half> hsrc(std::size_t{slots} * kFf);
  for (auto& v : hsrc)
    v = __float2half(
        static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F);
  const std::size_t gu_bytes = std::size_t{kExperts} * (2 * kFf) * kGuRowBytes;
  const std::size_t dn_bytes = std::size_t{kExperts} * kHidden * kDnRowBytes;
  auto* d_gu = Upload(MakeWeights(gu_bytes, 11U));
  auto* d_dn = Upload(MakeWeights(dn_bytes, 22U));
  Layer layer;
  layer.tokens = tokens;
  layer.slots = slots;
  layer.bounds = d_bounds;
  layer.rows_token = d_rows_token;
  layer.rows_slot = d_rows_slot;
  layer.gate_up = d_gu;
  layer.down = d_dn;
  layer.x = Upload(x);
  layer.h16 = Alloc<__half>(std::size_t{slots} * kFf);
  layer.f32_out = Alloc<float>(std::size_t{slots} * kHidden);
  CheckHip(hipDeviceSynchronize(), "setup");
  const auto t64 = UniformTiles(counts, 64);
  const auto t128 = UniformTiles(counts, 128);
  const auto t48 = UniformTiles(counts, 48);
  std::vector<std::int32_t> mix128;
  std::vector<std::int32_t> mix64;
  MixedTiles(counts, &mix128, &mix64);
  std::printf("tiles: tr48 %zu tr64 %zu tr128 %zu mixed %zu+%zu\n", t48.size(),
              t64.size(), t128.size(), mix128.size(), mix64.size());
  BenchPair(layer, t64, 64, reps, "bn=64");
  BenchPair(layer, t128, 128, reps, "bn=128");
  BenchPair(layer, t48, 48, reps, "bn=48");
  // The down GEMM consumes h16 as the pair runs left it; restore the same
  // input for every down config (values do not affect timing, hashes do
  // compare across configs).
  CheckHip(hipMemcpy(layer.h16, hsrc.data(),
                     std::size_t{slots} * kFf * sizeof(__half),
                     hipMemcpyHostToDevice),
           "hipMemcpy");
  BenchDown(layer, t64, 64, 128, false, reps, "tr=64 bm=128 lds");
  BenchDown(layer, t64, 64, 128, true, reps, "tr=64 bm=128 reg");
  BenchDown(layer, t128, 128, 128, false, reps, "tr=128 bm=128 lds");
  BenchDown(layer, t128, 128, 128, true, reps, "tr=128 bm=128 reg");
  BenchDown(layer, t64, 64, 256, false, reps, "tr=64 bm=256 lds");
  BenchDown(layer, t128, 128, 256, false, reps, "tr=128 bm=256 lds");
  BenchDown(layer, t128, 128, 256, true, reps, "tr=128 bm=256 reg");
  BenchDown(layer, t48, 48, 128, false, reps, "tr=48 bm=128 lds");
  BenchMixed(layer, mix128, mix64, 128, false, reps);
  BenchMixed(layer, mix128, mix64, 128, true, reps);
  // Packed layout: pack the three tensors once (timed), then the same
  // GEMMs over the packed copies. Hashes must match the row-major lines.
  void* pk_gate = nullptr;
  void* pk_up = nullptr;
  void* pk_down = nullptr;
  {
    hipEvent_t a;
    hipEvent_t b;
    CheckHip(hipEventCreate(&a), "event");
    CheckHip(hipEventCreate(&b), "event");
    CheckHip(hipEventRecord(a), "record");
    pk_gate = q::RoutedF16PackFp4(d_gu, q::WeightType::kQ4_0_ROCMFP4, kExperts,
                                  2ULL * kFf, 0, kFf, kHidden, 1, nullptr);
    pk_up = q::RoutedF16PackFp4(d_gu, q::WeightType::kQ4_0_ROCMFP4, kExperts,
                                2ULL * kFf, kFf, kFf, kHidden, 1, nullptr);
    pk_down = q::RoutedF16PackFp4(d_dn, q::WeightType::kQ4_0_ROCMFP4, kExperts,
                                  kHidden, 0, kHidden, kFf, 1, nullptr);
    CheckHip(hipEventRecord(b), "record");
    CheckHip(hipEventSynchronize(b), "sync");
    float ms = 0.0F;
    CheckHip(hipEventElapsedTime(&ms, a, b), "elapsed");
    const std::size_t pk_bytes =
        2 * q::RoutedF16PackedFp4Bytes(kExperts, kFf, kHidden) +
        q::RoutedF16PackedFp4Bytes(kExperts, kHidden, kFf);
    std::printf("pack gate+up+down %.3f ms, %zu bytes (source %zu)\n", ms,
                pk_bytes, gu_bytes + dn_bytes);
    if (pk_gate == nullptr || pk_up == nullptr || pk_down == nullptr)
      throw std::runtime_error("packed repack rejected");
  }
  BenchPairPacked(layer, pk_gate, pk_up, t64, 64, 128, reps,
                  "bn=64 bm=128 packed");
  BenchPairPacked(layer, pk_gate, pk_up, t128, 128, 128, reps,
                  "bn=128 bm=128 packed");
  BenchPairPacked(layer, pk_gate, pk_up, t64, 64, 256, reps,
                  "bn=64 bm=256 packed");
  BenchPairPacked(layer, pk_gate, pk_up, t128, 128, 256, reps,
                  "bn=128 bm=256 packed");
  CheckHip(hipMemcpy(layer.h16, hsrc.data(),
                     std::size_t{slots} * kFf * sizeof(__half),
                     hipMemcpyHostToDevice),
           "hipMemcpy");
  BenchDownPacked(layer, pk_down, t64, 64, 128, reps, "tr=64 bm=128 packed");
  BenchDownPacked(layer, pk_down, t128, 128, 128, reps, "tr=128 bm=128 packed");
  BenchDownPacked(layer, pk_down, t128, 128, 256, reps, "tr=128 bm=256 packed");
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
