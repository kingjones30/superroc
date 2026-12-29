// DenseFp5Rows, DenseFp5Pair, DenseFp5Group and DenseFp5Prompt against the
// same products on the host, at the Qwen3.8 27B shapes (hidden 5120,
// feed-forward 17408, attention 6144, SSM inner 6144). The group of three
// different widths runs against three single calls, bit for bit; one Q8_0
// row alone runs against the same row in a pass of eight, bit for bit.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>
#include <vector>

#include "src/core/rocm_fp4/fp5_block.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/qwen/hip/dense_fp5.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/testing/or_inf.hpp"

namespace {

#define HIP_OK(call)                              \
  do {                                            \
    const hipError_t e_hip_ok_ = (call);          \
    if (e_hip_ok_ != hipSuccess) {                \
      std::printf("HIP FATAL %d: %s\n", __LINE__, \
                  hipGetErrorString(e_hip_ok_));  \
      std::fflush(stdout);                        \
      std::exit(1);                               \
    }                                             \
  } while (0)

// From tests/models/qwen/hip/attention/kv_storage_ops_test.cpp: the 27B
// config (hidden 5120, intermediate 17408, 24 heads and 4 KV heads of 256,
// SSM inner 6144, rank 48, 16 groups of 128). The packed query holds Q|gate.
constexpr std::size_t kHidden = 5120;
constexpr std::size_t kIntermediate = 17408;
constexpr std::size_t kAttention = 6144;
constexpr std::size_t kQProjection = 12288;
constexpr std::size_t kQkv = 10240;
constexpr std::size_t kBlock = superroc::core::kFp5BlockBytes;

std::uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
std::uint64_t Next() {
  g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return g_rng >> 11;
}

struct Dev {
  void* p = nullptr;
  explicit Dev(std::size_t n) { HIP_OK(hipMalloc(&p, n + 64)); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { (void)hipFree(p); }
  template<typename T>
  T* As() const {
    return static_cast<T*>(p);
  }
};

template<typename T>
void Up(const Dev& d, const std::vector<T>& v) {
  HIP_OK(hipMemcpy(d.p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
}

template<typename T>
std::vector<T> Down(const void* d, std::size_t n) {
  std::vector<T> v(n);
  HIP_OK(hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

std::vector<std::uint8_t> MakeFp5(std::size_t m, std::size_t k) {
  std::vector<std::uint8_t> w(m * (k / 32) * kBlock);
  for (std::size_t i = 0; i < w.size(); i += kBlock) {
    std::uint8_t* blk = &w[i];
    for (int j = 0; j < 20; j += 4) {
      const auto bits = static_cast<std::uint32_t>(Next());
      std::memcpy(blk + j, &bits, 4);
    }
    blk[20] = static_cast<std::uint8_t>(60 + Next() % 31);
  }
  return w;
}

std::vector<std::uint8_t> MakeFp4(std::size_t m, std::size_t k) {
  std::vector<std::uint8_t> w(m * (k / 32) * 17);
  for (std::size_t i = 0; i < w.size(); i += 17) {
    std::uint8_t* blk = &w[i];
    for (int j = 0; j < 16; j += 4) {
      const auto bits = static_cast<std::uint32_t>(Next());
      std::memcpy(blk + j, &bits, 4);
    }
    blk[16] = static_cast<std::uint8_t>(60 + Next() % 31);
  }
  return w;
}

float Value() {
  const float u = static_cast<float>(Next() % 1000001) / 1000000.0F;
  return -2.0F + 4.0F * u;
}

// Runs body(begin, end) over [0, n) on every core.
template<typename Body>
void Split(std::size_t n, const Body& body) {
  const std::size_t parts =
      std::max<std::size_t>(1, std::thread::hardware_concurrency());
  std::vector<std::thread> workers;
  for (std::size_t i = 0; i < parts; ++i) {
    const std::size_t begin = n * i / parts;
    const std::size_t end = n * (i + 1) / parts;
    workers.emplace_back([&body, begin, end] { body(begin, end); });
  }
  for (auto& worker : workers) {
    worker.join();
  }
}

// One weight row as whole numbers and one scale a block.
void Decode(const std::uint8_t* row, std::size_t k, std::int8_t* codes,
            double* scales) {
  for (std::size_t b = 0; b < k / 32; ++b) {
    const std::uint8_t* blk = row + b * kBlock;
    scales[b] = static_cast<double>(superroc::core::Fp5ScaleOf(blk[20]));
    for (int i = 0; i < 32; ++i) {
      codes[b * 32 + i] =
          static_cast<std::int8_t>(superroc::core::Fp5CodeAt(blk, i));
    }
  }
}

// The 8-bit input that DenseFp5Rows codes, in the same pieces.
void Coded(const float* input, std::size_t rows, std::size_t k,
           std::vector<std::int8_t>* codes, std::vector<float>* scales) {
  codes->resize(rows * k);
  scales->resize(rows * (k / 32));
  for (std::size_t at = 0; at < rows; at += 8) {
    const std::size_t piece = std::min<std::size_t>(8, rows - at);
    const std::int8_t* q = nullptr;
    const float* d = nullptr;
    if (superroc_fp4_quant_m(input + at * k, static_cast<int>(piece),
                             static_cast<int>(k), nullptr, &q,
                             &d) != SUPERROC_FP4_OK) {
      std::printf("FAIL input coding declined\n");
      std::exit(1);
    }
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(
        hipMemcpy(codes->data() + at * k, q, piece * k, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(scales->data() + at * (k / 32), d,
                     piece * (k / 32) * sizeof(float), hipMemcpyDeviceToHost));
  }
}

std::vector<double> ReplyReference(const std::vector<std::uint8_t>& w,
                                   const std::vector<std::int8_t>& xq,
                                   const std::vector<float>& xd,
                                   std::size_t rows, std::size_t m,
                                   std::size_t k) {
  const std::size_t nb = k / 32;
  std::vector<double> ref(rows * m);
  Split(m, [&](std::size_t begin, std::size_t end) {
    std::vector<std::int8_t> codes(k);
    std::vector<double> scales(nb);
    for (std::size_t r = begin; r < end; ++r) {
      Decode(w.data() + r * nb * kBlock, k, codes.data(), scales.data());
      for (std::size_t t = 0; t < rows; ++t) {
        double acc = 0.0;
        const std::int8_t* x = xq.data() + t * k;
        for (std::size_t b = 0; b < nb; ++b) {
          int sum = 0;
          for (std::size_t i = 0; i < 32; ++i) {
            sum += codes[b * 32 + i] * x[b * 32 + i];
          }
          acc += static_cast<double>(sum) * scales[b] *
                 static_cast<double>(xd[t * nb + b]);
        }
        ref[t * m + r] = acc;
      }
    }
  });
  return ref;
}

// Largest difference over the largest magnitude of its row; infinity when a
// row is not finite or is zero.
double ReplyError(const std::vector<float>& got, const std::vector<double>& ref,
                  std::size_t rows, std::size_t m) {
  double worst = 0.0;
  for (std::size_t t = 0; t < rows; ++t) {
    double top = 0.0;
    double diff = 0.0;
    bool any = false;
    for (std::size_t r = 0; r < m; ++r) {
      const double g = static_cast<double>(got[t * m + r]);
      const double want = ref[t * m + r];
      if (!std::isfinite(g) || !std::isfinite(want)) {
        return INFINITY;
      }
      any = any || g != 0.0;
      top = std::max(top, std::fabs(want));
      diff = std::max(diff, superroc::test::OrInf(std::fabs(g - want)));
    }
    if (!any || top == 0.0) {
      return INFINITY;
    }
    worst = std::max(worst, superroc::test::OrInf(diff / top));
  }
  return worst;
}

struct Shape {
  const char* role;
  std::size_t m;
  std::size_t k;
};

constexpr Shape kShapes[] = {
    {"ffn_gate", kIntermediate, kHidden}, {"ffn_up", kIntermediate, kHidden},
    {"ffn_down", kHidden, kIntermediate}, {"attn_q", kQProjection, kHidden},
    {"attn_output", kHidden, kAttention}, {"attn_qkv", kQkv, kHidden},
    {"attn_gate", kAttention, kHidden},   {"ssm_out", kHidden, kAttention},
};

bool Replies(const Shape& s, const std::vector<std::uint8_t>& w, const Dev& dw,
             bool control) {
  constexpr std::size_t kMost = 17;
  std::vector<float> x(kMost * s.k);
  for (float& v : x) {
    v = Value();
  }
  Dev dx(x.size() * sizeof(float));
  Dev dy(kMost * s.m * sizeof(float));
  Up(dx, x);
  std::vector<std::int8_t> xq;
  std::vector<float> xd;
  Coded(dx.As<float>(), kMost, s.k, &xq, &xd);
  const auto ref = ReplyReference(w, xq, xd, kMost, s.m, s.k);
  bool ok = true;
  for (std::size_t rows : {1, 2, 5, 8, 17}) {
    HIP_OK(hipMemset(dy.p, 0xFF, rows * s.m * sizeof(float)));
    superroc::hip::DenseFp5Rows(dw.p, dx.As<float>(), dy.As<float>(), rows, s.m,
                                s.k, nullptr, s.role);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    const auto got = Down<float>(dy.p, rows * s.m);
    const double error = ReplyError(got, ref, rows, s.m);
    const bool pass = error < 2e-5;
    std::printf("%s reply %s m=%zu k=%zu rows=%zu worst=%.3g\n",
                pass ? "PASS" : "FAIL", s.role, s.m, s.k, rows, error);
    ok = ok && pass;
  }
  if (control) {
    // One scale byte flipped in the device copy.
    const std::size_t at = 20;
    const auto flipped = static_cast<std::uint8_t>(w[at] ^ 0xFFU);
    HIP_OK(hipMemcpy(dw.As<std::uint8_t>() + at, &flipped, 1,
                     hipMemcpyHostToDevice));
    superroc::hip::DenseFp5Rows(dw.p, dx.As<float>(), dy.As<float>(), 1, s.m,
                                s.k, nullptr, s.role);
    HIP_OK(hipDeviceSynchronize());
    const double error = ReplyError(Down<float>(dy.p, s.m), ref, 1, s.m);
    HIP_OK(hipMemcpy(dw.As<std::uint8_t>() + at, &w[at], 1,
                     hipMemcpyHostToDevice));
    const bool caught = !(error < 2e-5);
    std::printf("%s control: one flipped weight byte gives %.3g\n",
                caught ? "PASS" : "FAIL", error);
    ok = ok && caught;
  }
  return ok;
}

// Differing floats between two device replies, tracking the largest absolute
// difference through OrInf so a NaN can never hide as a zero.
std::size_t BitDiff(const std::vector<float>& got,
                    const std::vector<float>& want, double* worst) {
  std::size_t diff = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
      ++diff;
    }
    const double step = static_cast<double>(std::fabs(got[i] - want[i]));
    *worst = std::max(*worst, superroc::test::OrInf(step));
  }
  return diff;
}

// block_q8_0 layout ({half d; int8 qs[32];}, 34 bytes) for the Q8_0 member
// weights. (quant_ops.hpp has the same layout but only compiles for the
// device; the test uploads these bytes before any launch.)
struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

// A group of three matrices with different output widths on one input
// against one DenseFp5Rows call a member, bit for bit.
bool GroupCheck() {
  constexpr std::size_t kK = kHidden;
  constexpr std::size_t kM[3] = {kIntermediate, kQProjection, kAttention};
  const char* const kRole[3] = {"group_gate", "group_q", "group_attn"};
  std::vector<std::uint8_t> w[3];
  Dev* dw[3] = {nullptr, nullptr, nullptr};
  for (int i = 0; i < 3; ++i) {
    w[i] = MakeFp5(kM[i], kK);
    dw[i] = new Dev(w[i].size());
    Up(*dw[i], w[i]);
  }
  bool ok = true;
  for (std::size_t rows : {1, 7, 8, 9}) {
    std::vector<float> x(rows * kK);
    for (float& v : x) {
      v = Value();
    }
    Dev dx(x.size() * sizeof(float));
    Up(dx, x);
    Dev dg(rows * kM[0] * sizeof(float));
    Dev dq(rows * kM[1] * sizeof(float));
    Dev da(rows * kM[2] * sizeof(float));
    Dev rg(rows * kM[0] * sizeof(float));
    Dev rq(rows * kM[1] * sizeof(float));
    Dev ra(rows * kM[2] * sizeof(float));
    superroc::hip::DenseFp5Group({{dw[0]->p, dg.As<float>(), kM[0], kRole[0]},
                                  {dw[1]->p, dq.As<float>(), kM[1], kRole[1]},
                                  {dw[2]->p, da.As<float>(), kM[2], kRole[2]}},
                                 dx.As<float>(), rows, kK, nullptr);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    for (int i = 0; i < 3; ++i) {
      Dev* ref = i == 0 ? &rg : (i == 1 ? &rq : &ra);
      superroc::hip::DenseFp5Rows(dw[i]->p, dx.As<float>(), ref->As<float>(),
                                  rows, kM[i], kK, nullptr, kRole[i]);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    double worst = 0.0;
    std::size_t diff = 0;
    diff += BitDiff(Down<float>(dg.p, rows * kM[0]),
                    Down<float>(rg.p, rows * kM[0]), &worst);
    diff += BitDiff(Down<float>(dq.p, rows * kM[1]),
                    Down<float>(rq.p, rows * kM[1]), &worst);
    diff += BitDiff(Down<float>(da.p, rows * kM[2]),
                    Down<float>(ra.p, rows * kM[2]), &worst);
    const bool pass = diff == 0;
    std::printf("%s group 17408+12288+6144x5120 rows=%zu diff=%zu worst=%.3g\n",
                pass ? "PASS" : "FAIL", rows, diff, worst);
    ok = ok && pass;
  }
  for (int i = 0; i < 3; ++i) {
    delete dw[i];
  }
  return ok;
}

std::vector<std::uint8_t> MakeQ8_0(std::size_t m, std::size_t k) {
  std::vector<std::uint8_t> w(m * (k / 32) * sizeof(Q8_0Block));
  auto* blk = reinterpret_cast<Q8_0Block*>(w.data());
  for (std::size_t i = 0; i < m * (k / 32); ++i) {
    blk[i].d = __float2half(Value());
    for (int j = 0; j < 32; ++j) {
      blk[i].qs[j] =
          static_cast<std::int8_t>(static_cast<int>(Next() % 255) - 127);
    }
  }
  return w;
}

// One Q8_0 row alone against the same row in a pass of eight, bit for bit.
bool Q8RowCheck() {
  constexpr std::size_t kM = kHidden;
  constexpr std::size_t kK = kAttention;
  constexpr std::size_t kRows = 8;
  const auto w = MakeQ8_0(kM, kK);
  Dev dw(w.size());
  Up(dw, w);
  std::vector<float> x(kRows * kK);
  for (float& v : x) {
    v = Value();
  }
  Dev dx(x.size() * sizeof(float));
  Up(dx, x);
  Dev tall(kRows * kM * sizeof(float));
  superroc::hip::LaunchBatchedQuantGEMMFp32(
      superroc::core::GgmlType::kQ8_0, dw.p, dx.As<float>(), tall.As<float>(),
      kRows, kM, kK, nullptr);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  const auto batch = Down<float>(tall.p, kRows * kM);
  bool ok = true;
  double worst = 0.0;
  std::size_t diff = 0;
  Dev one(kM * sizeof(float));
  for (std::size_t r = 0; r < kRows; ++r) {
    superroc::hip::LaunchBatchedQuantGEMMFp32(
        superroc::core::GgmlType::kQ8_0, dw.p, dx.As<float>() + r * kK,
        one.As<float>(), 1, kM, kK, nullptr);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    const auto alone = Down<float>(one.p, kM);
    const std::vector<float> in_pass(batch.begin() + r * kM,
                                     batch.begin() + (r + 1) * kM);
    const std::size_t row_diff = BitDiff(alone, in_pass, &worst);
    if (row_diff != 0) {
      std::printf("FAIL q8_0 row %zu differs in %zu floats\n", r, row_diff);
      ok = false;
    }
    diff += row_diff;
  }
  std::printf("%s q8_0 one row = same row in 8 rows=%zu diff=%zu worst=%.3g\n",
              ok ? "PASS" : "FAIL", kRows, diff, worst);
  return ok;
}

// Gate and up through the shared-input pair, against the host reference.
bool PairCheck(const std::vector<std::uint8_t>& gate_w, const Dev& gate,
               const std::vector<std::uint8_t>& up_w, const Dev& up) {
  constexpr std::size_t kRows = 17;
  std::vector<float> x(kRows * kHidden);
  for (float& v : x) {
    v = Value();
  }
  Dev dx(x.size() * sizeof(float));
  Dev dg(kRows * kIntermediate * sizeof(float));
  Dev du(kRows * kIntermediate * sizeof(float));
  Up(dx, x);
  std::vector<std::int8_t> xq;
  std::vector<float> xd;
  Coded(dx.As<float>(), kRows, kHidden, &xq, &xd);
  const auto gate_ref =
      ReplyReference(gate_w, xq, xd, kRows, kIntermediate, kHidden);
  const auto up_ref =
      ReplyReference(up_w, xq, xd, kRows, kIntermediate, kHidden);
  HIP_OK(hipMemset(dg.p, 0xFF, kRows * kIntermediate * sizeof(float)));
  HIP_OK(hipMemset(du.p, 0xFF, kRows * kIntermediate * sizeof(float)));
  superroc::hip::DenseFp5Pair(gate.p, dg.As<float>(), "ffn_gate", up.p,
                              du.As<float>(), "ffn_up", dx.As<float>(), kRows,
                              kIntermediate, kHidden, nullptr);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  const double gate_error = ReplyError(Down<float>(dg.p, kRows * kIntermediate),
                                       gate_ref, kRows, kIntermediate);
  const double up_error = ReplyError(Down<float>(du.p, kRows * kIntermediate),
                                     up_ref, kRows, kIntermediate);
  const bool pass = gate_error < 2e-5 && up_error < 2e-5;
  std::printf("%s pair ffn_gate+ffn_up rows=%zu worst=%.3g,%.3g\n",
              pass ? "PASS" : "FAIL", kRows, gate_error, up_error);
  return pass;
}

bool Prompts(const Shape& s, const std::vector<std::uint8_t>& w,
             const Dev& dw) {
  constexpr std::size_t kMost = 2048;
  std::vector<__half> x(kMost * s.k);
  for (__half& v : x) {
    v = __float2half(Value());
  }
  Dev dx(x.size() * sizeof(__half));
  Dev dy(kMost * s.m * sizeof(float));
  Up(dx, x);
  const std::size_t nb = s.k / 32;
  bool ok = true;
  for (std::size_t rows : {64, 512, 2048}) {
    HIP_OK(hipMemset(dy.p, 0xFF, rows * s.m * sizeof(float)));
    superroc::hip::DenseFp5Prompt(dw.p, dx.As<__half>(), dy.As<float>(), rows,
                                  s.m, s.k, nullptr, s.role);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    const auto got = Down<float>(dy.p, rows * s.m);
    bool pass = true;
    for (std::size_t t = 0; t < rows && pass; ++t) {
      bool any = false;
      for (std::size_t r = 0; r < s.m; ++r) {
        const float v = got[t * s.m + r];
        if (!std::isfinite(v)) {
          pass = false;
          break;
        }
        any = any || v != 0.0F;
      }
      pass = pass && any;
    }
    // Eight input rows spread over the batch, the first and the last among
    // them.
    std::vector<std::size_t> picked;
    for (std::size_t i = 0; i < 8; ++i) {
      picked.push_back(i * (rows - 1) / 7);
    }
    std::vector<double> xs(picked.size() * s.k);
    for (std::size_t i = 0; i < picked.size(); ++i) {
      for (std::size_t c = 0; c < s.k; ++c) {
        xs[i * s.k + c] =
            static_cast<double>(__half2float(x[picked[i] * s.k + c]));
      }
    }
    std::vector<double> ratio(picked.size() * s.m);
    Split(s.m, [&](std::size_t begin, std::size_t end) {
      std::vector<std::int8_t> codes(s.k);
      std::vector<double> scales(nb);
      for (std::size_t r = begin; r < end; ++r) {
        Decode(w.data() + r * nb * kBlock, s.k, codes.data(), scales.data());
        for (std::size_t i = 0; i < picked.size(); ++i) {
          const double* in = xs.data() + i * s.k;
          double acc = 0.0;
          double abs_sum = 0.0;
          for (std::size_t b = 0; b < nb; ++b) {
            double part = 0.0;
            double part_abs = 0.0;
            for (std::size_t c = b * 32; c < b * 32 + 32; ++c) {
              const double term = static_cast<double>(codes[c]) * in[c];
              part += term;
              part_abs += std::fabs(term);
            }
            acc += part * scales[b];
            abs_sum += part_abs * scales[b];
          }
          const double g = static_cast<double>(got[picked[i] * s.m + r]);
          const double lim = 2e-5 * abs_sum + 1e-6;
          ratio[i * s.m + r] = superroc::test::OrInf(std::fabs(g - acc) / lim);
        }
      }
    });
    const double worst = *std::max_element(ratio.begin(), ratio.end());
    pass = pass && worst <= 1.0;
    std::printf("%s prompt %s m=%zu k=%zu rows=%zu worst/limit=%.3g\n",
                pass ? "PASS" : "FAIL", s.role, s.m, s.k, rows, worst);
    ok = ok && pass;
  }
  return ok;
}

template<typename Launch>
double MedianUs(const Launch& launch) {
  hipEvent_t e0 = nullptr;
  hipEvent_t e1 = nullptr;
  HIP_OK(hipEventCreate(&e0));
  HIP_OK(hipEventCreate(&e1));
  for (int i = 0; i < 3; ++i) {
    launch();
  }
  HIP_OK(hipDeviceSynchronize());
  std::vector<double> us;
  for (int i = 0; i < 21; ++i) {
    HIP_OK(hipEventRecord(e0, nullptr));
    launch();
    HIP_OK(hipEventRecord(e1, nullptr));
    HIP_OK(hipEventSynchronize(e1));
    float ms = 0.0F;
    HIP_OK(hipEventElapsedTime(&ms, e0, e1));
    us.push_back(static_cast<double>(ms) * 1000.0);
  }
  HIP_OK(hipEventDestroy(e0));
  HIP_OK(hipEventDestroy(e1));
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

void Fp4(const void* w, const float* x, float* y, std::size_t rows,
         std::size_t m, std::size_t k) {
  const int rc =
      rows == 1
          ? superroc_fp4_gemv_fp4(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w, x, y,
                                  static_cast<int>(k), static_cast<int>(m),
                                  nullptr)
          : superroc_fp4_gemv_verify_m(SUPERROC_FP4_Q4_0_ROCMFP4_FAST, w, x, y,
                                       static_cast<int>(k), static_cast<int>(m),
                                       static_cast<int>(rows), nullptr);
  if (rc != SUPERROC_FP4_OK) {
    std::printf("FAIL 4-bit launch declined rc=%d rows=%zu\n", rc, rows);
    std::exit(1);
  }
}

void Times() {
  const auto gate5 = MakeFp5(kIntermediate, kHidden);
  const auto up5 = MakeFp5(kIntermediate, kHidden);
  const auto down5 = MakeFp5(kHidden, kIntermediate);
  const auto gate4 = MakeFp4(kIntermediate, kHidden);
  const auto up4 = MakeFp4(kIntermediate, kHidden);
  const auto down4 = MakeFp4(kHidden, kIntermediate);
  Dev g5(gate5.size()), u5(up5.size()), d5(down5.size());
  Dev g4(gate4.size()), u4(up4.size()), d4(down4.size());
  Up(g5, gate5);
  Up(u5, up5);
  Up(d5, down5);
  Up(g4, gate4);
  Up(u4, up4);
  Up(d4, down4);
  std::vector<float> x(8 * kHidden);
  for (float& v : x) {
    v = Value();
  }
  std::vector<float> act(8 * kIntermediate);
  for (float& v : act) {
    v = Value();
  }
  Dev dx(x.size() * sizeof(float));
  Dev da(act.size() * sizeof(float));
  Dev dg(8 * kIntermediate * sizeof(float));
  Dev du(8 * kIntermediate * sizeof(float));
  Dev dy(8 * kHidden * sizeof(float));
  Up(dx, x);
  Up(da, act);
  for (std::size_t rows : {1, 5, 8}) {
    const double t4 = MedianUs([&] {
      Fp4(g4.p, dx.As<float>(), dg.As<float>(), rows, kIntermediate, kHidden);
      Fp4(u4.p, dx.As<float>(), du.As<float>(), rows, kIntermediate, kHidden);
      Fp4(d4.p, da.As<float>(), dy.As<float>(), rows, kHidden, kIntermediate);
    });
    const double t5 = MedianUs([&] {
      superroc::hip::DenseFp5Rows(g5.p, dx.As<float>(), dg.As<float>(), rows,
                                  kIntermediate, kHidden, nullptr, "ffn_gate");
      superroc::hip::DenseFp5Rows(u5.p, dx.As<float>(), du.As<float>(), rows,
                                  kIntermediate, kHidden, nullptr, "ffn_up");
      superroc::hip::DenseFp5Rows(d5.p, da.As<float>(), dy.As<float>(), rows,
                                  kHidden, kIntermediate, nullptr, "ffn_down");
    });
    std::printf(
        "time gate+up+down rows=%zu 4.25-bit %.1f us (%s) 5.25-bit "
        "%.1f us\n",
        rows, t4, rows == 1 ? "gemv_fp4" : "gemv_verify_m", t5);
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices <= 0) {
    std::printf("FAIL no GPU\n");
    return 1;
  }
  (void)superroc_fp4_slot_stream_attach_grow(nullptr, "dense_fp5_ops_test", 0);
  if (!superroc::hip::WarmupRocmFp4Slots(kIntermediate, nullptr) ||
      superroc_fp4_slots_warm_moe(0, 0, static_cast<int>(8 * kIntermediate)) !=
          SUPERROC_FP4_OK) {
    std::printf("FAIL warm-up\n");
    return 1;
  }
  bool ok = true;
  try {
    bool control = true;
    std::vector<std::uint8_t> gate_w;
    std::vector<std::uint8_t> up_w;
    Dev* gate_dev = nullptr;
    Dev* up_dev = nullptr;
    for (const Shape& s : kShapes) {
      const auto w = MakeFp5(s.m, s.k);
      Dev dw(w.size());
      Up(dw, w);
      ok = Replies(s, w, dw, control) && ok;
      control = false;
      ok = Prompts(s, w, dw) && ok;
      if (std::strcmp(s.role, "ffn_gate") == 0) {
        gate_w = w;
        gate_dev = new Dev(w.size());
        Up(*gate_dev, w);
      }
      if (std::strcmp(s.role, "ffn_up") == 0) {
        up_w = w;
        up_dev = new Dev(w.size());
        Up(*up_dev, w);
      }
    }
    if (gate_dev != nullptr && up_dev != nullptr) {
      ok = PairCheck(gate_w, *gate_dev, up_w, *up_dev) && ok;
      delete gate_dev;
      delete up_dev;
    } else {
      std::printf("FAIL pair weights missing\n");
      ok = false;
    }
    ok = GroupCheck() && ok;
    ok = Q8RowCheck() && ok;
    Times();
  } catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
  }
  std::printf("%s\n", ok ? "DENSE_FP5-OK" : "DENSE_FP5-FAIL");
  return ok ? 0 : 1;
}
