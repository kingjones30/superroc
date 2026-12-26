// Union SITU: distinct-expert MoE vs batch_situ and vs per-row
// situ, on synthetic weights at the real Inkling shapes. No model file.
//
// Weights: fixed-seed random FP4 nibbles with block scale 2^-6 (byte 0x10;
// random-byte scales saturate SITU). x uniform in [-2, 2].
// Rows R in {1, 2, 3, 5, 8}; routings (i) every row distinct experts,
// (ii) heavy overlap (all rows share 6 of 8 experts), (iii) random
// distinct-within-row. y compared by memcmp: union vs batch_situ always, and
// for R = 1 and 8 also vs per-row situ. Any differing byte prints the first
// (r, c) and both values and fails.
// Timing (type 100, R = 1/2/4/8, routings ii/iii): 2 warm-up + 20 samples,
// median ms per call for per-row-situ x R, batch_situ and union_situ, plus
// union effective GB/s = distinct experts x 4.5 MB / union time.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/step_set.hpp"

namespace {

int g_failures = 0;

#define UNION_REQUIRE_HIP(e)                                          \
  do {                                                                \
    const hipError_t _e = (e);                                        \
    if (_e != hipSuccess) {                                           \
      std::fprintf(stderr, "FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(_e));                            \
      ++g_failures;                                                   \
      return 1;                                                       \
    }                                                                 \
  } while (0)

#define UNION_EXPECT(cond, msg)                                         \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
      ++g_failures;                                                     \
      return 1;                                                         \
    }                                                                   \
  } while (0)

constexpr int kK = 2304;
constexpr int kNFf = 1152;
constexpr int kExpertRows = 2 * 1152;
constexpr int kNExpert = 128;
constexpr int kNUsed = 8;
constexpr float kBeta = 4.0f;
constexpr float kLb = 25.0f;

std::uint64_t SplitMix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

double UnitOpen(std::uint64_t& s) {
  return (static_cast<double>(SplitMix(s) >> 11) + 0.5) / 9007199254740992.0;
}

int TypeSize(int qtype) {
  if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
    return 18;
  if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4_FAST)
    return 17;
  return 34;  // Q8_0
}

// Synthetic expert stack: random FP4 nibbles, scale byte 0x10 = 2^-6
// (ue4m3: exp=2, man=0 -> 2^(2-8)); Q8_0: scale f16 0x2400 = 2^-6 plus
// random int8 codes.
void FillWeights(std::vector<std::uint8_t>& buf, int qtype,
                 std::uint64_t seed) {
  std::uint64_t s = seed;
  const int tsz = TypeSize(qtype);
  const std::size_t nblk = buf.size() / static_cast<std::size_t>(tsz);
  for (std::size_t b = 0; b < nblk; ++b) {
    std::uint8_t* blk = buf.data() + b * static_cast<std::size_t>(tsz);
    if (qtype == SUPERROC_FP4_Q8_0) {
      blk[0] = 0x00;
      blk[1] = 0x24;  // f16 2^-6
      for (int i = 0; i < 32; ++i) {
        blk[2 + i] = static_cast<std::uint8_t>(SplitMix(s) & 0xFFULL);
      }
      continue;
    }
    for (int i = 0; i < 16; ++i) {
      blk[i] = static_cast<std::uint8_t>(SplitMix(s) & 0xFFULL);
    }
    blk[16] = 0x10;
    if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
      blk[17] = 0x10;
  }
}

void FillX(std::vector<float>& v, std::uint64_t seed) {
  std::uint64_t s = seed;
  for (std::size_t i = 0; i < v.size(); ++i) {
    v[i] = static_cast<float>(UnitOpen(s) * 4.0 - 2.0);
  }
}

void FillW(std::vector<float>& v, std::uint64_t seed) {
  std::uint64_t s = seed;
  for (std::size_t i = 0; i < v.size(); ++i) {
    v[i] = static_cast<float>(0.5 + UnitOpen(s));
  }
}

// Routing (i): every row distinct experts. (ii): slots 0..5 shared by all
// rows, slots 6..7 distinct per row. (iii): random distinct-within-row.
void FillIds(std::vector<int>& ids, int rows, int routing, std::uint64_t seed) {
  std::uint64_t s = seed;
  for (int t = 0; t < rows; ++t) {
    int* row = ids.data() + static_cast<std::size_t>(t) * kNUsed;
    if (routing == 0) {
      for (int i = 0; i < kNUsed; ++i) {
        row[i] = (t * kNUsed + i) % kNExpert;
      }
    } else if (routing == 1) {
      const int shared[6] = {3, 11, 23, 45, 67, 89};
      for (int i = 0; i < 6; ++i)
        row[i] = shared[i];
      row[6] = 100 + 2 * t;
      row[7] = 101 + 2 * t;
    } else {
      int got = 0;
      while (got < kNUsed) {
        const int c = static_cast<int>(SplitMix(s) % kNExpert);
        bool dup = false;
        for (int i = 0; i < got; ++i) {
          if (row[i] == c) {
            dup = true;
            break;
          }
        }
        if (!dup)
          row[got++] = c;
      }
    }
  }
}

int DistinctExperts(const std::vector<int>& ids) {
  std::vector<int> v = ids;
  std::sort(v.begin(), v.end());
  return static_cast<int>(std::unique(v.begin(), v.end()) - v.begin());
}

struct DeviceBuf {
  void* p = nullptr;
  explicit DeviceBuf(std::size_t bytes) {
    if (hipMalloc(&p, bytes) != hipSuccess)
      p = nullptr;
  }
  ~DeviceBuf() {
    if (p != nullptr)
      (void)hipFree(p);
  }
  float* f32() { return static_cast<float*>(p); }
  int* i32() { return static_cast<int*>(p); }
};

int RunCase(int qtype, int rows, int routing) {
  const std::size_t rb_k =
      static_cast<std::size_t>(TypeSize(qtype)) * (kK / 32);
  const std::size_t rb_ff =
      static_cast<std::size_t>(TypeSize(qtype)) * (kNFf / 32);
  std::vector<std::uint8_t> gu(static_cast<std::size_t>(kNExpert) *
                               kExpertRows * rb_k);
  std::vector<std::uint8_t> dn(static_cast<std::size_t>(kNExpert) * kK * rb_ff);
  FillWeights(gu, qtype, 0x9E3779B900000000ULL + (std::uint64_t)qtype);
  FillWeights(dn, qtype, 0x94D049BB00000000ULL + (std::uint64_t)qtype);
  std::vector<float> x(static_cast<std::size_t>(rows) * kK);
  std::vector<int> ids(static_cast<std::size_t>(rows) * kNUsed);
  std::vector<float> w(static_cast<std::size_t>(rows) * kNUsed);
  FillX(x, 0x12345678ULL + (std::uint64_t)(rows * 16 + routing));
  FillIds(ids, rows, routing,
          0xABCDEF00ULL + (std::uint64_t)(rows * 16 + routing));
  FillW(w, 0x0BADF00DULL + (std::uint64_t)(rows * 16 + routing));

  DeviceBuf d_gu(gu.size());
  DeviceBuf d_dn(dn.size());
  DeviceBuf d_x(x.size() * sizeof(float));
  DeviceBuf d_ids(ids.size() * sizeof(int));
  DeviceBuf d_w(w.size() * sizeof(float));
  DeviceBuf d_yb(x.size() * sizeof(float));
  DeviceBuf d_yu(x.size() * sizeof(float));
  DeviceBuf d_y1(kK * sizeof(float));
  UNION_EXPECT(d_gu.p && d_dn.p && d_x.p && d_ids.p && d_w.p && d_yb.p &&
                   d_yu.p && d_y1.p,
               "alloc case");
  UNION_REQUIRE_HIP(
      hipMemcpy(d_gu.p, gu.data(), gu.size(), hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(
      hipMemcpy(d_dn.p, dn.data(), dn.size(), hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(hipMemcpy(d_x.p, x.data(), x.size() * sizeof(float),
                              hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(hipMemcpy(d_ids.p, ids.data(), ids.size() * sizeof(int),
                              hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(hipMemcpy(d_w.p, w.data(), w.size() * sizeof(float),
                              hipMemcpyHostToDevice));

  UNION_EXPECT(
      superroc_fp4_expert_ffn_dev_batch_situ(
          qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(), rows,
          kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_yb.f32(), nullptr, 1) == 0,
      "batch_situ ok");
  UNION_EXPECT(
      superroc_fp4_expert_ffn_dev_union_situ(
          qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(), rows,
          kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_yu.f32(), nullptr, 1) == 0,
      "union_situ ok");
  UNION_REQUIRE_HIP(hipDeviceSynchronize());
  std::vector<float> y_b(x.size());
  std::vector<float> y_u(x.size());
  UNION_REQUIRE_HIP(hipMemcpy(y_b.data(), d_yb.p, y_b.size() * sizeof(float),
                              hipMemcpyDeviceToHost));
  UNION_REQUIRE_HIP(hipMemcpy(y_u.data(), d_yu.p, y_u.size() * sizeof(float),
                              hipMemcpyDeviceToHost));
  std::size_t diff = 0;
  std::size_t first = 0;
  for (std::size_t i = 0; i < y_b.size(); ++i) {
    if (std::memcmp(&y_b[i], &y_u[i], sizeof(float)) != 0) {
      if (diff == 0)
        first = i;
      ++diff;
    }
  }
  std::printf(
      "UNION exact qtype=%d rows=%d routing=%d union-vs-batch diff=%zu/%zu",
      qtype, rows, routing, diff, y_b.size());
  if (diff != 0) {
    std::uint32_t ab = 0;
    std::uint32_t ub = 0;
    std::memcpy(&ab, &y_b[first], 4);
    std::memcpy(&ub, &y_u[first], 4);
    std::printf(" first=(r=%zu,c=%zu) batch=%a(0x%08x) union=%a(0x%08x)",
                first / kK, first % kK, (double)y_b[first], ab,
                (double)y_u[first], ub);
  }
  std::printf("\n");
  std::fflush(stdout);
  UNION_EXPECT(diff == 0, "union bit-identical to batch");

  // R = 1 and 8: also compare against one per-row situ call per row.
  if (rows == 1 || rows == 8) {
    std::vector<float> y_ref(x.size());
    for (int t = 0; t < rows; ++t) {
      UNION_EXPECT(
          superroc_fp4_expert_ffn_dev_situ(
              qtype, d_gu.p, d_dn.p,
              d_x.f32() + static_cast<std::size_t>(t) * kK,
              d_ids.i32() + static_cast<std::size_t>(t) * kNUsed,
              d_w.f32() + static_cast<std::size_t>(t) * kNUsed, kNUsed,
              kNExpert, kK, kNFf, kBeta, kLb, d_y1.f32(), nullptr) == 0,
          "per-row situ ok");
      UNION_REQUIRE_HIP(hipDeviceSynchronize());
      UNION_REQUIRE_HIP(
          hipMemcpy(y_ref.data() + static_cast<std::size_t>(t) * kK, d_y1.p,
                    kK * sizeof(float), hipMemcpyDeviceToHost));
    }
    diff = 0;
    first = 0;
    for (std::size_t i = 0; i < y_ref.size(); ++i) {
      if (std::memcmp(&y_ref[i], &y_u[i], sizeof(float)) != 0) {
        if (diff == 0)
          first = i;
        ++diff;
      }
    }
    std::printf(
        "UNION exact qtype=%d rows=%d routing=%d union-vs-perrow diff=%zu/%zu",
        qtype, rows, routing, diff, y_ref.size());
    if (diff != 0) {
      std::uint32_t ab = 0;
      std::uint32_t ub = 0;
      std::memcpy(&ab, &y_ref[first], 4);
      std::memcpy(&ub, &y_u[first], 4);
      std::printf(" first=(r=%zu,c=%zu) perrow=%a(0x%08x) union=%a(0x%08x)",
                  first / kK, first % kK, (double)y_ref[first], ab,
                  (double)y_u[first], ub);
    }
    std::printf("\n");
    std::fflush(stdout);
    UNION_EXPECT(diff == 0, "union bit-identical to per-row");
  }
  return 0;
}

double MedianMs(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

// Timing at one (rows, routing), type 100: per-row situ x rows, batch_situ,
// union_situ. 2 warm-up + 20 samples, median ms per call. Prints the line the
// STATUS report needs, including union effective GB/s = D x 4.5 MB / time.
int RunTime(int rows, int routing, double* per_row_ms, double* batch_ms,
            double* union_ms, double* gbps) {
  const int qtype = SUPERROC_FP4_Q4_0_ROCMFP4;
  const std::size_t rb_k =
      static_cast<std::size_t>(TypeSize(qtype)) * (kK / 32);
  const std::size_t rb_ff =
      static_cast<std::size_t>(TypeSize(qtype)) * (kNFf / 32);
  std::vector<std::uint8_t> gu(static_cast<std::size_t>(kNExpert) *
                               kExpertRows * rb_k);
  std::vector<std::uint8_t> dn(static_cast<std::size_t>(kNExpert) * kK * rb_ff);
  FillWeights(gu, qtype, 0x9E3779B900000000ULL + (std::uint64_t)qtype);
  FillWeights(dn, qtype, 0x94D049BB00000000ULL + (std::uint64_t)qtype);
  std::vector<float> x(static_cast<std::size_t>(rows) * kK);
  std::vector<int> ids(static_cast<std::size_t>(rows) * kNUsed);
  std::vector<float> w(static_cast<std::size_t>(rows) * kNUsed);
  FillX(x, 0x12345678ULL + (std::uint64_t)(rows * 16 + routing));
  FillIds(ids, rows, routing,
          0xABCDEF00ULL + (std::uint64_t)(rows * 16 + routing));
  FillW(w, 0x0BADF00DULL + (std::uint64_t)(rows * 16 + routing));
  const int distinct = DistinctExperts(ids);

  DeviceBuf d_gu(gu.size());
  DeviceBuf d_dn(dn.size());
  DeviceBuf d_x(x.size() * sizeof(float));
  DeviceBuf d_ids(ids.size() * sizeof(int));
  DeviceBuf d_w(w.size() * sizeof(float));
  DeviceBuf d_y(x.size() * sizeof(float));
  UNION_EXPECT(d_gu.p && d_dn.p && d_x.p && d_ids.p && d_w.p && d_y.p,
               "alloc time");
  UNION_REQUIRE_HIP(
      hipMemcpy(d_gu.p, gu.data(), gu.size(), hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(
      hipMemcpy(d_dn.p, dn.data(), dn.size(), hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(hipMemcpy(d_x.p, x.data(), x.size() * sizeof(float),
                              hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(hipMemcpy(d_ids.p, ids.data(), ids.size() * sizeof(int),
                              hipMemcpyHostToDevice));
  UNION_REQUIRE_HIP(hipMemcpy(d_w.p, w.data(), w.size() * sizeof(float),
                              hipMemcpyHostToDevice));

  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  UNION_REQUIRE_HIP(hipEventCreate(&start));
  UNION_REQUIRE_HIP(hipEventCreate(&stop));
  std::vector<double> samples;
  samples.reserve(20);

  // Per-row situ x rows.
  for (int i = 0; i < 2; ++i) {
    for (int t = 0; t < rows; ++t) {
      UNION_EXPECT(superroc_fp4_expert_ffn_dev_situ(
                       qtype, d_gu.p, d_dn.p,
                       d_x.f32() + static_cast<std::size_t>(t) * kK,
                       d_ids.i32() + static_cast<std::size_t>(t) * kNUsed,
                       d_w.f32() + static_cast<std::size_t>(t) * kNUsed, kNUsed,
                       kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr) == 0,
                   "time per-row warmup ok");
    }
  }
  UNION_REQUIRE_HIP(hipDeviceSynchronize());
  samples.clear();
  for (int i = 0; i < 20; ++i) {
    UNION_REQUIRE_HIP(hipEventRecord(start, nullptr));
    for (int t = 0; t < rows; ++t) {
      UNION_EXPECT(superroc_fp4_expert_ffn_dev_situ(
                       qtype, d_gu.p, d_dn.p,
                       d_x.f32() + static_cast<std::size_t>(t) * kK,
                       d_ids.i32() + static_cast<std::size_t>(t) * kNUsed,
                       d_w.f32() + static_cast<std::size_t>(t) * kNUsed, kNUsed,
                       kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr) == 0,
                   "time per-row ok");
    }
    UNION_REQUIRE_HIP(hipEventRecord(stop, nullptr));
    UNION_REQUIRE_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    UNION_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
    samples.push_back(ms);
  }
  *per_row_ms = MedianMs(samples);

  // batch_situ.
  for (int i = 0; i < 2; ++i) {
    UNION_EXPECT(
        superroc_fp4_expert_ffn_dev_batch_situ(
            qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(), rows,
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr, 1) == 0,
        "time batch warmup ok");
  }
  UNION_REQUIRE_HIP(hipDeviceSynchronize());
  samples.clear();
  for (int i = 0; i < 20; ++i) {
    UNION_REQUIRE_HIP(hipEventRecord(start, nullptr));
    UNION_EXPECT(
        superroc_fp4_expert_ffn_dev_batch_situ(
            qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(), rows,
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr, 1) == 0,
        "time batch ok");
    UNION_REQUIRE_HIP(hipEventRecord(stop, nullptr));
    UNION_REQUIRE_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    UNION_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
    samples.push_back(ms);
  }
  *batch_ms = MedianMs(samples);

  // union_situ.
  for (int i = 0; i < 2; ++i) {
    UNION_EXPECT(
        superroc_fp4_expert_ffn_dev_union_situ(
            qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(), rows,
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr, 1) == 0,
        "time union warmup ok");
  }
  UNION_REQUIRE_HIP(hipDeviceSynchronize());
  samples.clear();
  for (int i = 0; i < 20; ++i) {
    UNION_REQUIRE_HIP(hipEventRecord(start, nullptr));
    UNION_EXPECT(
        superroc_fp4_expert_ffn_dev_union_situ(
            qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(), rows,
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr, 1) == 0,
        "time union ok");
    UNION_REQUIRE_HIP(hipEventRecord(stop, nullptr));
    UNION_REQUIRE_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    UNION_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
    samples.push_back(ms);
  }
  *union_ms = MedianMs(samples);
  *gbps = (distinct * 4.5e6) / (*union_ms / 1e3) / 1e9;

  UNION_REQUIRE_HIP(hipEventDestroy(start));
  UNION_REQUIRE_HIP(hipEventDestroy(stop));
  std::printf(
      "UNION time rows=%d routing=%d distinct=%d per-row=%.3fms batch=%.3fms "
      "union=%.3fms union-GB/s=%.1f\n",
      rows, routing, distinct, *per_row_ms, *batch_ms, *union_ms, *gbps);
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  DeviceBuf tiny(1024);
  UNION_EXPECT(tiny.p != nullptr, "alloc tiny");
  UNION_EXPECT(
      superroc_fp4_expert_ffn_dev_union_situ(
          2, tiny.p, tiny.p, tiny.f32(), tiny.i32(), tiny.f32(), 1, kNUsed,
          kNExpert, kK, kNFf, kBeta, kLb, tiny.f32(), nullptr, 1) == 1,
      "bad qtype refused");
  UNION_EXPECT(superroc_fp4_expert_ffn_dev_union_situ(
                   SUPERROC_FP4_Q4_0_ROCMFP4, tiny.p, tiny.p, tiny.f32(),
                   tiny.i32(), tiny.f32(), 9, kNUsed, kNExpert, kK, kNFf, kBeta,
                   kLb, tiny.f32(), nullptr, 1) == 1,
               "rows=9 refused");
  UNION_EXPECT(superroc_fp4_expert_ffn_dev_union_situ(
                   SUPERROC_FP4_Q4_0_ROCMFP4, nullptr, tiny.p, tiny.f32(),
                   tiny.i32(), tiny.f32(), 1, kNUsed, kNExpert, kK, kNFf, kBeta,
                   kLb, tiny.f32(), nullptr, 1) == 1,
               "null gate_up refused");
  // Production warms the MoE slots at load (model_loader.cpp); batch and
  // union refuse while moe_rc is missing, so warm once for the max shape
  // (8 rows x 8 slots x 1152) before the first real call.
  UNION_EXPECT(
      superroc_fp4_slots_warm_moe(8 * kNUsed * kNFf, 0, 0) == SUPERROC_FP4_OK,
      "warm moe");

  const int qtypes[3] = {SUPERROC_FP4_Q4_0_ROCMFP4,
                         SUPERROC_FP4_Q4_0_ROCMFP4_FAST, SUPERROC_FP4_Q8_0};
  const int rows_list[5] = {1, 2, 3, 5, 8};
  int cases = 0;
  for (int qi = 0; qi < 3; ++qi) {
    for (int ri = 0; ri < 5; ++ri) {
      for (int g = 0; g < 3; ++g) {
        // Q8_0: one routing at R=8 is enough (same code paths, same order).
        if (qtypes[qi] == SUPERROC_FP4_Q8_0 &&
            !(rows_list[ri] == 8 && g == 2)) {
          continue;
        }
        if (RunCase(qtypes[qi], rows_list[ri], g) != 0)
          return 1;
        ++cases;
      }
    }
  }

  const int time_rows[4] = {1, 2, 4, 8};
  double pr8o = 0.0, ba8o = 0.0, un8o = 0.0, gb8o = 0.0;
  double pr8r = 0.0, ba8r = 0.0, un8r = 0.0, gb8r = 0.0;
  for (int ri = 0; ri < 4; ++ri) {
    for (int g = 1; g <= 2; ++g) {
      double pr = 0.0, ba = 0.0, un = 0.0, gb = 0.0;
      if (RunTime(time_rows[ri], g, &pr, &ba, &un, &gb) != 0)
        return 1;
      if (time_rows[ri] == 8 && g == 1) {
        pr8o = pr;
        ba8o = ba;
        un8o = un;
        gb8o = gb;
      }
      if (time_rows[ri] == 8 && g == 2) {
        pr8r = pr;
        ba8r = ba;
        un8r = un;
        gb8r = gb;
      }
    }
  }
  std::printf(
      "UNION-SUMMARY exact-cases=%d R=8ms per-row=%.3f batch=%.3f union=%.3f "
      "(overlap) / %.3f %.3f %.3f (random); union-GB/s=%.1f/%.1f\n",
      cases, pr8o, ba8o, un8o, pr8r, ba8r, un8r, gb8o, gb8r);
  std::fflush(stdout);
  if (g_failures != 0)
    return 1;
  std::printf("SITU-UNION-OK\n");
  return 0;
}
