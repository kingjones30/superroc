// Nine to 64 rows of a check pass in one launch. Every product must give each
// row the bits of the eight-row calls a single request makes, and write
// nothing outside its own rows.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/q4_dense69.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include "tests/testing/step_set.hpp"

namespace {

namespace q = superroc::models::qwen38_flash_next::rocm;

// Every width up to four rows for each of eight requests, then some more:
// requests join, end and draft at their own pace, so any of them occurs.
constexpr int kRows[] = {9,  10, 11, 12, 13, 14, 15, 16, 17, 18,
                         19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                         29, 30, 31, 32, 33, 40, 41, 48, 57, 64};
constexpr int kMaxRows = 64;
constexpr int kTypeQ8 = 8;
constexpr int kTypeQ6K = 14;
constexpr std::size_t kGuard = 64;

void CheckHip(hipError_t error, const char* what) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(error));
}

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

struct Random {
  std::uint64_t state;
  std::uint64_t Next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  }
  float Uniform(float scale) {
    return scale * (static_cast<float>(Next() & 0xffffU) - 32767.5F) / 32768.F;
  }
};

/// Device memory for one check, freed with it.
class Pool {
public:
  ~Pool() {
    (void)hipDeviceSynchronize();
    for (void* p : pointers_)
      (void)hipFree(p);
  }
  void* Allocate(std::size_t bytes) {
    void* p = nullptr;
    CheckHip(hipMalloc(&p, bytes), "allocate");
    pointers_.push_back(p);
    return p;
  }
  template<class T>
  T* Upload(const std::vector<T>& host) {
    const auto bytes = host.size() * sizeof(T);
    auto* p = static_cast<T*>(Allocate(bytes));
    CheckHip(hipMemcpy(p, host.data(), bytes, hipMemcpyHostToDevice), "upload");
    return p;
  }

private:
  std::vector<void*> pointers_;
};

std::vector<float> Input(Random& random, std::size_t count) {
  std::vector<float> x(count);
  for (auto& v : x)
    v = random.Uniform(1.7F);
  return x;
}

/// FP4 blocks with any code and a scale byte of a finite, non-zero value.
std::vector<std::uint8_t> Fp4Weights(Random& random, std::size_t blocks,
                                     int block_bytes) {
  std::vector<std::uint8_t> w(blocks * block_bytes);
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* p = w.data() + b * block_bytes;
    const std::uint64_t codes[] = {random.Next(), random.Next()};
    std::memcpy(p, codes, 16);
    for (int i = 16; i < block_bytes; ++i)
      p[i] = static_cast<std::uint8_t>(10 + random.Next() % 94);
  }
  return w;
}

std::vector<std::uint8_t> Q8Weights(Random& random, std::size_t blocks) {
  std::vector<std::uint8_t> w(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* p = w.data() + b * 34;
    const __half d = __float2half(0.001F + 0.0001F * (random.Next() % 97));
    std::memcpy(p, &d, 2);
    for (int i = 0; i < 4; ++i) {
      const auto codes = random.Next();
      std::memcpy(p + 2 + 8 * i, &codes, 8);
    }
  }
  return w;
}

std::vector<std::uint8_t> Q6Weights(Random& random, std::size_t blocks) {
  std::vector<std::uint8_t> w(blocks * 210);
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* p = w.data() + b * 210;
    for (int i = 0; i < 26; ++i) {
      const auto codes = random.Next();
      std::memcpy(p + 8 * i, &codes, 8);
    }
    const __half d = __float2half(0.0002F + 0.00001F * (random.Next() % 97));
    std::memcpy(p + 208, &d, 2);
  }
  return w;
}

/// Runs both forms into guarded buffers and compares every bit.
template<class Reference, class Batched>
void Compare(const std::string& name, std::size_t values, float* expected,
             float* actual, hipStream_t stream, Reference&& reference,
             Batched&& batched) {
  const auto count = values + 2 * kGuard;
  const auto bytes = count * sizeof(float);
  CheckHip(hipMemsetAsync(expected, 0xff, bytes, stream), "clear");
  CheckHip(hipMemsetAsync(actual, 0xff, bytes, stream), "clear");
  reference(expected + kGuard);
  batched(actual + kGuard);
  CheckHip(hipStreamSynchronize(stream), "synchronize");
  std::vector<float> a(count), b(count);
  CheckHip(hipMemcpy(a.data(), expected, bytes, hipMemcpyDeviceToHost), "read");
  CheckHip(hipMemcpy(b.data(), actual, bytes, hipMemcpyDeviceToHost), "read");
  std::size_t zero = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const bool inside = i >= kGuard && i < kGuard + values;
    if (inside) {
      Require(std::isfinite(a[i]), name + ": reference is not finite");
      zero += a[i] == 0.F;
    }
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      std::fprintf(stderr, "%s: value %zu of %zu: %a against %a\n",
                   name.c_str(), i - kGuard, values, static_cast<double>(a[i]),
                   static_cast<double>(b[i]));
      throw std::runtime_error(name + ": bits differ");
    }
  }
  Require(zero < values / 8 + 8, name + ": reference is mostly zero");
}

void CheckFp4(hipStream_t stream) {
  struct Shape {
    int type, n, k;
  };
  constexpr int dual = SUPERROC_FP4_Q4_0_ROCMFP4;
  constexpr int fast = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  Random random{0x51A7E001};
  for (const auto& [type, n, k] :
       {Shape{dual, 512, 2048}, Shape{dual, 8192, 2048},
        Shape{fast, 2048, 4096}, Shape{fast, 257, 2048},
        Shape{fast, 18432, 2560}}) {
    Pool pool;
    const auto* w = pool.Upload(
        Fp4Weights(random, std::size_t(n) * (k / 32), type == dual ? 18 : 17));
    const auto* x = pool.Upload(Input(random, std::size_t(kMaxRows) * k));
    auto* scratch = pool.Allocate(std::size_t(kMaxRows) * (k + k / 8));
    const auto bytes = (std::size_t(kMaxRows) * n + 2 * kGuard) * sizeof(float);
    auto* expected = static_cast<float*>(pool.Allocate(bytes));
    auto* actual = static_cast<float*>(pool.Allocate(bytes));
    for (const int rows : kRows) {
      Compare(
          "FP4 type " + std::to_string(type) + " " + std::to_string(n) + "x" +
              std::to_string(k) + " rows " + std::to_string(rows),
          std::size_t(rows) * n, expected, actual, stream,
          [&](float* y) {
            for (int r = 0; r < rows; r += 8)
              Require(superroc_fp4_gemv_m(type, w, x + std::size_t(r) * k,
                                          y + std::size_t(r) * n, k, n,
                                          std::min(8, rows - r),
                                          stream) == SUPERROC_FP4_OK,
                      "FP4 reference launch");
          },
          [&](float* y) {
            const std::int8_t* xq = nullptr;
            const float* xd = nullptr;
            Require(
                superroc_fp4_quant_tiles(x, rows, k, scratch, stream, &xq,
                                         &xd) == SUPERROC_FP4_OK &&
                    superroc_fp4_gemv_q8_tiles(type, w, xq, xd, y, k, n, rows,
                                               stream) == SUPERROC_FP4_OK,
                "FP4 batched launch");
          });
    }
    const std::int8_t* xq = nullptr;
    const float* xd = nullptr;
    for (const int rows : {8, 65})
      Require(superroc_fp4_quant_tiles(x, rows, k, scratch, stream, &xq, &xd) ==
                      SUPERROC_FP4_ERR_ARG &&
                  superroc_fp4_gemv_q8_tiles(
                      type, w, static_cast<const std::int8_t*>(scratch), x,
                      actual, k, n, rows, stream) == SUPERROC_FP4_ERR_ARG,
              "FP4 width outside 9..64 accepted");
  }
}

void CheckPackedInput(hipStream_t stream) {
  constexpr int k = 2048, qkv = 8192, gate = 4096, ab = 64;
  namespace pack = superroc::core::q4dense69;
  Random random{0x51A7E002};
  Pool pool;
  const auto raw = Fp4Weights(random, pack::kBlocks, 18);
  std::vector<std::uint8_t> packed(pack::kBytes);
  pack::Pack(packed.data(), raw.data(), raw.data() + pack::kQkv * 18);
  std::vector<__half> half(std::size_t(ab) * k);
  for (auto& v : half)
    v = __float2half(random.Uniform(0.042F));
  const auto* w = pool.Upload(packed);
  const auto* f = pool.Upload(half);
  const auto* x = pool.Upload(Input(random, std::size_t(kMaxRows) * k));
  auto* scratch =
      static_cast<float*>(pool.Allocate(std::size_t(kMaxRows) * 576 * 4));
  constexpr int width = qkv + gate + ab;
  const auto bytes =
      (std::size_t(kMaxRows) * width + 2 * kGuard) * sizeof(float);
  auto* expected = static_cast<float*>(pool.Allocate(bytes));
  auto* actual = static_cast<float*>(pool.Allocate(bytes));
  for (const int rows : kRows) {
    const auto at = std::size_t(rows);
    Compare(
        "packed input rows " + std::to_string(rows), at * width, expected,
        actual, stream,
        [&](float* y) {
          for (int r = 0; r < rows; r += 8) {
            const int n = std::min(8, rows - r);
            const std::int8_t* xq = nullptr;
            const float* xd = nullptr;
            Require(superroc_fp4_quant_m(x + std::size_t(r) * k, n, k, stream,
                                         &xq, &xd) == SUPERROC_FP4_OK &&
                        superroc_fp4_q4_dense69(
                            w, xq, xd, y + std::size_t(r) * qkv,
                            y + at * qkv + std::size_t(r) * gate, f,
                            x + std::size_t(r) * k,
                            y + at * (qkv + gate) + std::size_t(r) * ab, n,
                            stream) == SUPERROC_FP4_OK,
                    "packed reference launch");
          }
        },
        [&](float* y) {
          Require(superroc_fp4_q4_dense129(w, x, scratch, y, y + at * qkv, f,
                                           y + at * (qkv + gate), rows,
                                           stream) == SUPERROC_FP4_OK,
                  "packed batched launch");
        });
  }
  for (const int rows : {8, kMaxRows + 1})
    Require(superroc_fp4_q4_dense129(w, x, scratch, actual, actual, f, actual,
                                     rows, stream) == SUPERROC_FP4_ERR_ARG,
            "packed input width outside 9..64 accepted");
}

void CheckQ8(hipStream_t stream) {
  struct Shape {
    int m, k;
    bool gated;
  };
  Random random{0x51A7E003};
  for (const auto& [m, k, gated] :
       {Shape{256, 8192, false}, Shape{8192, 256, false},
        Shape{257, 2048, false}, Shape{512, 2048, true},
        Shape{2048, 512, false}, Shape{640, 2560, true}}) {
    Pool pool;
    const auto blocks = std::size_t(m) * (k / 32);
    const auto* w = pool.Upload(Q8Weights(random, blocks));
    const auto* g = gated ? pool.Upload(Q8Weights(random, blocks)) : nullptr;
    const auto* x = pool.Upload(Input(random, std::size_t(kMaxRows) * k));
    auto* xq = pool.Allocate(qfn_mmq_q8_1_bytes(kMaxRows, k));
    const auto bytes = (std::size_t(kMaxRows) * m + 2 * kGuard) * sizeof(float);
    auto* expected = static_cast<float*>(pool.Allocate(bytes));
    auto* actual = static_cast<float*>(pool.Allocate(bytes));
    for (const int rows : kRows) {
      Require(qfn_mmq_quantize_q8_1(x, xq, rows, k, stream) == 0, "quantize");
      Compare(
          "Q8 " + std::to_string(m) + "x" + std::to_string(k) +
              (gated ? " gated" : "") + " rows " + std::to_string(rows),
          std::size_t(rows) * m, expected, actual, stream,
          [&](float* y) {
            for (int r = 0; r < rows; r += 8)
              Require(qfn_mmq_q8_0_dense_vec_preq(
                          w, g,
                          static_cast<const std::uint8_t*>(xq) +
                              qfn_mmq_q8_1_bytes(r, k),
                          y + std::size_t(r) * m, m, std::min(8, rows - r), k,
                          stream) == 0,
                      "Q8 reference launch");
          },
          [&](float* y) {
            Require(qfn_mmq_dense_tiles_preq(kTypeQ8, w, g, xq, y, m, rows, k,
                                             stream) == 0,
                    "Q8 batched launch");
          });
    }
    for (const int rows : {8, 65})
      Require(qfn_mmq_dense_tiles_preq(kTypeQ8, w, g, xq, actual, m, rows, k,
                                       stream) != 0,
              "Q8 width outside 9..64 accepted");
  }
}

void CheckHead(hipStream_t stream) {
  constexpr int m = 248320, k = 2048;
  Random random{0x51A7E004};
  Pool pool;
  const auto* w = pool.Upload(Q6Weights(random, std::size_t(m) * (k / 256)));
  const auto* x = pool.Upload(Input(random, std::size_t(kMaxRows) * k));
  auto* xq = pool.Allocate(qfn_mmq_q8_1_bytes(kMaxRows, k));
  const auto bytes = (std::size_t(kMaxRows) * m + 2 * kGuard) * sizeof(float);
  auto* expected = static_cast<float*>(pool.Allocate(bytes));
  auto* actual = static_cast<float*>(pool.Allocate(bytes));
  for (const int rows : kRows) {
    Require(qfn_mmq_quantize_q8_1(x, xq, rows, k, stream) == 0, "quantize");
    Compare(
        "vocabulary rows " + std::to_string(rows), std::size_t(rows) * m,
        expected, actual, stream,
        [&](float* y) {
          for (int r = 0; r < rows; r += 8)
            Require(qfn_mmq_q6_K_dense_vec_preq(
                        w,
                        static_cast<const std::uint8_t*>(xq) +
                            qfn_mmq_q8_1_bytes(r, k),
                        y + std::size_t(r) * m, m, std::min(8, rows - r), k,
                        stream) == 0,
                    "vocabulary reference launch");
        },
        [&](float* y) {
          Require(qfn_mmq_dense_tiles_preq(kTypeQ6K, w, nullptr, xq, y, m, rows,
                                           k, stream) == 0,
                  "vocabulary batched launch");
        });
  }
  for (const int rows : {8, kMaxRows + 1})
    Require(qfn_mmq_dense_tiles_preq(kTypeQ6K, w, nullptr, xq, actual, m, rows,
                                     k, stream) != 0,
            "vocabulary width outside 9..64 accepted");
}

void CheckExperts(hipStream_t stream) {
  constexpr int k = 2048, ff = 512, experts = 256, used = 8, group = 2;
  constexpr int fast = SUPERROC_FP4_Q4_0_ROCMFP4_FAST;
  constexpr int max_rows = kMaxRows, plan_rows = 32;
  constexpr std::size_t blocks = std::size_t(experts) * ff * k / 32;
  Random random{0x51A7E005};
  Pool pool;
  void* w[3];
  for (int i = 0; i < 3; ++i) {
    w[i] = pool.Upload(Fp4Weights(random, blocks, 17));
    Require(superroc_fp4_group_rows(
                w[i], fast, std::size_t(experts) * (i == 2 ? k : ff),
                i == 2 ? ff : k, group, stream) == SUPERROC_FP4_OK,
            "group expert rows");
  }
  const auto* x = pool.Upload(Input(random, std::size_t(max_rows) * k));
  auto* hidden =
      static_cast<float*>(pool.Allocate(std::size_t(plan_rows) * 4096 * 4));
  auto* scratch =
      static_cast<float*>(pool.Allocate(std::size_t(plan_rows) * 4096 * 4));
  auto* partial =
      static_cast<float*>(pool.Allocate(std::size_t(plan_rows) * 16384 * 4));
  const auto bytes = (std::size_t(max_rows) * k + 2 * kGuard) * sizeof(float);
  auto* expected = static_cast<float*>(pool.Allocate(bytes));
  auto* actual = static_cast<float*>(pool.Allocate(bytes));
  // A narrow pool of experts gives many shared reads, the full one few.
  for (const unsigned range : {12U, 60U, 256U}) {
    std::vector<int> ids;
    std::vector<float> gains;
    for (int t = 0; t < max_rows; ++t) {
      std::vector<int> row;
      while (row.size() < used) {
        const int id = static_cast<int>(random.Next() % range);
        if (std::find(row.begin(), row.end(), id) == row.end())
          row.push_back(id);
      }
      ids.insert(ids.end(), row.begin(), row.end());
      for (int s = 0; s < used; ++s)
        gains.push_back(0.02F + 0.001F * (random.Next() % 200));
    }
    const auto* di = pool.Upload(ids);
    const auto* dg = pool.Upload(gains);
    for (const int rows : kRows) {
      Compare(
          "experts of " + std::to_string(range) + " rows " +
              std::to_string(rows),
          std::size_t(rows) * k, expected, actual, stream,
          [&](float* y) {
            for (int r = 0; r < rows; r += 8)
              Require(superroc_fp4_expert_ffn_grouped(
                          fast, w[0], w[1], w[2], x + std::size_t(r) * k,
                          di + r * used, dg + r * used, std::min(8, rows - r),
                          used, experts, k, ff, 0.F, y + std::size_t(r) * k,
                          nullptr, nullptr, group, stream) == SUPERROC_FP4_OK,
                      "expert reference launch");
          },
          [&](float* y) {
            // One plan holds 32 rows, so a longer pass takes two of them.
            const int split = rows <= plan_rows ? rows : (rows + 1) / 2;
            for (int first = 0; first < rows; first += split) {
              const int count = std::min(split, rows - first);
              Require(superroc_fp4_q4_batch_expert128(
                          w[0], w[1], w[2], x + std::size_t(first) * k,
                          di + first * used, dg + first * used, count, hidden,
                          scratch, partial, stream) == SUPERROC_FP4_OK,
                      "expert batched launch");
              CheckHip(hipMemcpyAsync(y + std::size_t(first) * k, hidden,
                                      std::size_t(count) * k * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream),
                       "copy expert output");
            }
          });
    }
    Require(superroc_fp4_q4_batch_expert128(w[0], w[1], w[2], x, di, dg,
                                            plan_rows + 1, hidden, scratch,
                                            partial, stream) != SUPERROC_FP4_OK,
            "an expert plan of more than 32 rows accepted");
  }
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  // The head and expert forms a single request of this family runs.
  (void)setenv("SUPERROC_Q4_HEAD68", "3", 1);
  (void)setenv("SUPERROC_Q4_WIDE65", "3", 1);
  (void)setenv("SUPERROC_Q4_VERIFY83", "2", 1);
  (void)setenv("SUPERROC_Q4_DECODE88", "1", 1);
  try {
    int devices = 0;
    CheckHip(hipGetDeviceCount(&devices), "count devices");
    Require(devices > 0, "no device");
    Require(qfn_mmq_init(0) == 0, "initialise projections");
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    CheckFp4(stream);
    std::puts("FP4 projections: same bits");
    CheckPackedInput(stream);
    std::puts("packed input projection: same bits");
    CheckQ8(stream);
    std::puts("Q8 projections: same bits");
    CheckExperts(stream);
    std::puts("routed experts: same bits");
    CheckHead(stream);
    std::puts("vocabulary projection: same bits");
    CheckHip(hipStreamDestroy(stream), "stream");
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
