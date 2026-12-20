// Projection GEMV speed tool: one launch per model projection shape (Q8_0
// and single-scale 4-bit type 101), plus the fused launches (GDP input
// projections, DSA input projections, MoE latent_down + up_shexp). Event
// timed with rotating weight buffers so a launch streams from memory instead
// of hitting the cache of the previous one. GB/s counts the weight bytes the
// launch must read. Only timings are printed.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/nemochonk/kernels/rocm/gemv.hpp"

namespace rocm = superroc::models::nemochonk::rocm;
using superroc::core::GgmlType;

namespace {

constexpr std::size_t kRotateBudget = 512ULL * 1024ULL * 1024ULL;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    CheckHip(hipMemset(allocation, 0x3C, bytes()), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }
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

std::size_t BlockBytes(GgmlType type) {
  return type == GgmlType::kQ8_0 ? 34 : 17;
}

std::uint64_t MatrixBytes(GgmlType type, std::uint64_t rows,
                          std::uint64_t cols) {
  return rows * (cols / 32) * BlockBytes(type);
}

const char* TypeName(GgmlType type) {
  return type == GgmlType::kQ8_0 ? "q8_0" : "rocmfp4";
}

struct Shape {
  const char* name;
  std::uint64_t rows;
  std::uint64_t cols;
};

int Iterations(std::uint64_t rows, std::uint64_t cols) {
  const std::uint64_t work = rows * cols;
  if (work >= 50ULL * 1000ULL * 1000ULL) {
    return 10;
  }
  if (work >= 5ULL * 1000ULL * 1000ULL) {
    return 30;
  }
  if (work >= 500ULL * 1000ULL) {
    return 300;
  }
  return 1000;
}

// Runs one matrix (shapes.size() == 1) or a fused group through
// NcGemvLaunch `iters` times over rotating weight copies.
void RunTimed(
    const std::string& label, GgmlType type,
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>& shapes,
    int iters) {
  const std::size_t count = shapes.size();
  std::uint64_t max_rows = 0;
  std::uint64_t max_cols = 0;
  std::vector<std::uint64_t> offsets(count, 0);
  std::uint64_t group_bytes = 0;
  for (std::size_t i = 0; i < count; ++i) {
    offsets[i] = group_bytes;
    group_bytes += MatrixBytes(type, shapes[i].first, shapes[i].second);
    max_rows = std::max(max_rows, shapes[i].first);
    max_cols = std::max(max_cols, shapes[i].second);
  }
  const std::size_t rotations =
      static_cast<std::size_t>(std::max<std::uint64_t>(
          1, std::min<std::uint64_t>(64, kRotateBudget / group_bytes)));
  HipBuffer<std::uint8_t> weights(static_cast<std::size_t>(group_bytes) *
                                  rotations);
  HipBuffer<float> x(static_cast<std::size_t>(max_cols));
  CheckHip(hipMemset(x.get(), 0, x.bytes()), "hipMemset x");
  HipBuffer<float> y(static_cast<std::size_t>(max_rows) *
                     static_cast<std::size_t>(count));
  CheckHip(hipMemset(y.get(), 0, y.bytes()), "hipMemset y");

  std::vector<rocm::NcGemvMatrix> mats(count);
  auto set_rotation = [&](std::size_t rot) {
    std::uint8_t* base =
        weights.get() + static_cast<std::size_t>(group_bytes) * rot;
    for (std::size_t i = 0; i < count; ++i) {
      mats[i].weights = base + offsets[i];
      mats[i].x = x.get();
      mats[i].y = y.get() + static_cast<std::size_t>(i) *
                                static_cast<std::size_t>(shapes[i].first);
      mats[i].rows = shapes[i].first;
      mats[i].cols = shapes[i].second;
      mats[i].type = type;
    }
  };

  const int warmup = 3;
  for (int i = 0; i < warmup; ++i) {
    set_rotation(static_cast<std::size_t>(i) % rotations);
    if (!rocm::NcGemvLaunch(mats.data(), static_cast<std::uint32_t>(count),
                            nullptr)) {
      throw std::runtime_error(label + ": launch returned false");
    }
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  CheckHip(hipEventRecord(start), "hipEventRecord");
  for (int i = 0; i < iters; ++i) {
    set_rotation(static_cast<std::size_t>(i) % rotations);
    if (!rocm::NcGemvLaunch(mats.data(), static_cast<std::uint32_t>(count),
                            nullptr)) {
      throw std::runtime_error(label + ": launch returned false");
    }
  }
  CheckHip(hipEventRecord(stop), "hipEventRecord");
  CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
  float elapsed_ms = 0.0F;
  CheckHip(hipEventElapsedTime(&elapsed_ms, start, stop),
           "hipEventElapsedTime");
  CheckHip(hipEventDestroy(start), "hipEventDestroy");
  CheckHip(hipEventDestroy(stop), "hipEventDestroy");

  const double us = static_cast<double>(elapsed_ms) * 1000.0 / iters;
  const double bytes = static_cast<double>(group_bytes) * iters;
  const double gbs = bytes / (static_cast<double>(elapsed_ms) * 1e6);
  std::printf("%-7s %-14s n=%-2zu MB=%8.3f us=%10.2f GB/s=%8.1f rot=%zu\n",
              TypeName(type), label.c_str(), count,
              static_cast<double>(group_bytes) / 1e6, us, gbs, rotations);
  std::fflush(stdout);
}

}  // namespace

int main() {
  try {
    const std::vector<Shape> shapes = {
        {"head", 262144, 3072},         {"gdp_k", 9216, 3072},
        {"dense_up", 12288, 3072},      {"dense_down", 3072, 12288},
        {"gdp_v", 4608, 3072},          {"proj_4096", 4096, 3072},
        {"proj_down_4096", 3072, 4096}, {"gdp_q", 3072, 3072},
        {"gdp_gate", 1536, 3072},       {"gdp_out", 3072, 1536},
        {"latent_up", 3072, 768},       {"latent_down", 768, 3072},
        {"dsa_kv", 256, 3072},          {"idx_k", 128, 3072},
        {"dsa_qb", 512, 3072},          {"ssm_beta", 72, 3072},
        {"ssm_alpha", 24, 3072},        {"eh_proj", 3072, 6144},
    };
    for (GgmlType type : {GgmlType::kQ8_0, GgmlType::kQ4_0_ROCMFP4_FAST}) {
      for (const Shape& s : shapes) {
        RunTimed(s.name, type, {{s.rows, s.cols}}, Iterations(s.rows, s.cols));
      }
      // GDP input projections share x: attn_q, attn_k, attn_v, ssm_alpha,
      // ssm_beta, attn_gate.
      RunTimed("fused_gdp6", type,
               {{3072, 3072},
                {9216, 3072},
                {4608, 3072},
                {24, 3072},
                {72, 3072},
                {1536, 3072}},
               30);
      // DSA input projections share x: attn_q, attn_k, attn_v,
      // indexer_attn_k.
      RunTimed("fused_dsa4", type,
               {{4096, 3072}, {256, 3072}, {256, 3072}, {128, 3072}}, 60);
      // MoE latent_down + up_shexp (different inputs, independent).
      RunTimed("fused_moe2", type, {{768, 3072}, {4096, 3072}}, 60);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL nemochonk.gemv_bench: %s\n", error.what());
    return 1;
  }
  return 0;
}
