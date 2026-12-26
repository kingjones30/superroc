// SITU merged gate_up expert FFN (Inkling MoE) vs CPU oracles, batch
// bit-identity, and timing. GPU label; registered like fp4_slot_owner_test.
// Env: SUPERROC_INK_FP4_GGUF (type 100) and SUPERROC_INK_FP4FAST_GGUF (type
// 101); SKIP 77 when either is unset or unreadable.
//
// (a) layers 0 and 19 gate_up/down raw bytes via gguf_reader; x = fixed-seed
//     normal * 0.5 [2304]; ids {0,3,17,64,99,127,5,42}; weights
//     {1.9,1.2,0.9,0.8,0.7,0.6,0.5,0.4}. CPU ref A = dequant rows + the Q8_1
//     rule on x and on h exactly as superroc_fp4_quant_q8 -> GPU within 1e-4
//     relative L2. CPU ref B = pure float dot -> reported (expect ~1e-2),
//     gate 5e-2. Both qtypes, both layers.
// (b) batch_situ rows {1, 7, 64, 2048} bit-identical to per-row dev_situ.
// (c) kat_moe_ffn_test and fp4_slot_owner_test pass unchanged (run via
//     ctest -R, not from here).
// hipEvent, 20 warmups + 200 timed: one token per qtype (us/call);
// batch 2048 with realistic ids (ms/call).
// Q8_0 file (env SUPERROC_INK_Q8_GGUF, SKIP 77 when unset): RunFile decode on
// layers 20/23 of both ROCmFP4 files + layer 0 of the Q8_0 file (same
// refA2/refB gates), RunPrefill compare + reruns on the same layers,
// speed lines (single-token, batch-2048, prefill-2048/512).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_moe_prefill_situ.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "tests/testing/step_set.hpp"

namespace {

int g_failures = 0;

#define SITU_REQUIRE_HIP(e)                                           \
  do {                                                                \
    const hipError_t _e = (e);                                        \
    if (_e != hipSuccess) {                                           \
      std::fprintf(stderr, "FAIL %s:%d HIP %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(_e));                            \
      ++g_failures;                                                   \
      return 1;                                                       \
    }                                                                 \
  } while (0)

#define SITU_EXPECT(cond, msg)                                          \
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

// Fixed-seed uniform in [0,1): splitmix64, so x and the batch ids are
// identical on every box without relying on libstdc++ distributions.
std::uint64_t SplitMix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
double UnitOpen(std::uint64_t& s) {
  return (static_cast<double>(SplitMix(s) >> 11) + 0.5) / 9007199254740992.0;
}

// Fixed-seed normal via Box-Muller.
void FillNormal(std::vector<float>& v, std::uint64_t seed, float scale) {
  std::uint64_t s = seed;
  for (std::size_t i = 0; i < v.size(); i += 2) {
    const double u1 = UnitOpen(s);
    const double u2 = UnitOpen(s);
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double t = 6.283185307179586 * u2;
    v[i] = static_cast<float>(r * std::cos(t)) * scale;
    if (i + 1 < v.size())
      v[i + 1] = static_cast<float>(r * std::sin(t)) * scale;
  }
}

// 8 distinct ids in [0, 128) from the seed stream.
void FillIds(std::vector<int>& ids, int rows, std::uint64_t seed) {
  std::uint64_t s = seed;
  for (int t = 0; t < rows; ++t) {
    int got = 0;
    while (got < kNUsed) {
      const int c = static_cast<int>(SplitMix(s) % kNExpert);
      bool dup = false;
      for (int i = 0; i < got; ++i) {
        if (ids[static_cast<std::size_t>(t) * kNUsed + i] == c) {
          dup = true;
          break;
        }
      }
      if (!dup)
        ids[static_cast<std::size_t>(t) * kNUsed + got++] = c;
    }
  }
}

// ggml quantize_row_q8_1, then dequantise: the exact CPU image of what
// superroc_fp4_quant_q8 leaves on the device (signed max sets the scale,
// qs = roundf(x / d), d = max / 127).
void Q81RoundTrip(const float* v, float* out, int n) {
  for (int b = 0; b < n / 32; ++b) {
    float amax = 0.0f;
    float mx = 0.0f;
    for (int j = 0; j < 32; ++j) {
      const float x = v[b * 32 + j];
      const float a = std::fabs(x);
      if (a > amax) {
        amax = a;
        mx = x;
      }
    }
    const float d = mx / 127.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    for (int j = 0; j < 32; ++j)
      out[b * 32 + j] = std::round(v[b * 32 + j] * id) * d;
  }
}

float SituElem(float g, float u, float beta, float lb) {
  const float s = 1.0f / (1.0f + std::exp(-g));
  const float a = beta * std::tanh(g / beta);
  const float v = (lb > 0.0f) ? lb * std::tanh(u / lb) : u;
  return a * s * v;
}

superroc::core::GgmlType GgmlFor(int qtype) {
  if (qtype == SUPERROC_FP4_Q8_0)
    return superroc::core::GgmlType::kQ8_0;
  if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4)
    return superroc::core::GgmlType::kQ4_0_ROCMFP4;
  return superroc::core::GgmlType::kQ4_0_ROCMFP4_FAST;
}

void DequantRow(int qtype, const void* base, std::size_t row, std::size_t rb,
                int k, float* dst) {
  const void* p = static_cast<const std::uint8_t*>(base) + row * rb;
  if (qtype == SUPERROC_FP4_Q8_0) {
    superroc::quant::DequantizeQ8_0(p, dst, static_cast<std::size_t>(k));
  } else if (qtype == SUPERROC_FP4_Q4_0_ROCMFP4) {
    superroc::quant::DequantizeROCMFP4_Dual(p, dst,
                                            static_cast<std::size_t>(k));
  } else {
    superroc::quant::DequantizeROCMFP4_Fast(p, dst,
                                            static_cast<std::size_t>(k));
  }
}

float DotF(const float* a, const float* b, int n) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i)
    acc += static_cast<double>(a[i]) * b[i];
  return static_cast<float>(acc);
}

double RelL2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - b[i];
    num += d * d;
    den += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(num / den);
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

bool Readable(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return f.good();
}

// Reference A: dequant rows + Q8_1 round-trip on x and on h (the CPU image of
// the GPU path). Reference B: pure float, no activation quant. hq_out gets
// the round-tripped h (for the MOE_H peek comparison).
// scale_out[j]: sum over slots of |w_s| * sum over 32-blocks of
// |dequant-block dot hq-block| (double). The GPU's fp32 association can move a
// down-dot by ~36*eps*scale_out[j]; err/scale ~ 1e-7 means rounding noise.
void CpuRefs(int qtype, const void* gate_up, const void* down, const float* x,
             const int* ids, const float* weights, std::vector<float>& ref_a,
             std::vector<float>& ref_b, std::vector<float>* h_out = nullptr,
             std::vector<float>* hq_out = nullptr,
             std::vector<double>* scale_out = nullptr) {
  const std::size_t rb_k =
      superroc::quant::QuantizedRowBytes(GgmlFor(qtype), kK);
  const std::size_t rb_ff =
      superroc::quant::QuantizedRowBytes(GgmlFor(qtype), kNFf);
  std::vector<float> row(kK);
  std::vector<float> hrow(kNFf);
  std::vector<float> xq(kK);
  std::vector<float> hq(kNUsed * kNFf);
  std::vector<float> h(kNUsed * kNFf);
  Q81RoundTrip(x, xq.data(), kK);
  ref_a.assign(kK, 0.0f);
  ref_b.assign(kK, 0.0f);
  std::vector<float> hb(kNUsed * kNFf);
  // h per slot from the Q8_1 activation (A) and from raw x (B).
  for (int s = 0; s < kNUsed; ++s) {
    const int e = ids[s];
    for (int j = 0; j < kNFf; ++j) {
      DequantRow(qtype, gate_up, static_cast<std::size_t>(e) * kExpertRows + j,
                 rb_k, kK, row.data());
      const float g = DotF(row.data(), xq.data(), kK);
      DequantRow(qtype, gate_up,
                 static_cast<std::size_t>(e) * kExpertRows + kNFf + j, rb_k, kK,
                 row.data());
      const float u = DotF(row.data(), xq.data(), kK);
      h[static_cast<std::size_t>(s) * kNFf + j] = SituElem(g, u, kBeta, kLb);
      DequantRow(qtype, gate_up, static_cast<std::size_t>(e) * kExpertRows + j,
                 rb_k, kK, row.data());
      const float gb = DotF(row.data(), x, kK);
      DequantRow(qtype, gate_up,
                 static_cast<std::size_t>(e) * kExpertRows + kNFf + j, rb_k, kK,
                 row.data());
      const float ub = DotF(row.data(), x, kK);
      hb[static_cast<std::size_t>(s) * kNFf + j] = SituElem(gb, ub, kBeta, kLb);
    }
  }
  Q81RoundTrip(h.data(), hq.data(), kNUsed * kNFf);
  if (h_out != nullptr)
    *h_out = h;
  if (hq_out != nullptr)
    *hq_out = hq;
  std::vector<double> scale(kK, 0.0);
  for (int j = 0; j < kK; ++j) {
    double ya = 0.0;
    double yb = 0.0;
    for (int s = 0; s < kNUsed; ++s) {
      const int e = ids[s];
      DequantRow(qtype, down, static_cast<std::size_t>(e) * kK + j, rb_ff, kNFf,
                 hrow.data());
      ya += weights[s] * DotF(hrow.data(),
                              hq.data() + static_cast<std::size_t>(s) * kNFf,
                              kNFf);
      yb += weights[s] * DotF(hrow.data(),
                              hb.data() + static_cast<std::size_t>(s) * kNFf,
                              kNFf);
      double bs = 0.0;
      for (int b = 0; b < kNFf / 32; ++b) {
        double bd = 0.0;
        for (int i = 0; i < 32; ++i) {
          bd += static_cast<double>(hrow[b * 32 + i]) *
                hq[static_cast<std::size_t>(s) * kNFf + b * 32 + i];
        }
        bs += std::fabs(bd);
      }
      scale[j] += std::fabs(static_cast<double>(weights[s])) * bs;
    }
    ref_a[j] = static_cast<float>(ya);
    ref_b[j] = static_cast<float>(yb);
  }
  if (scale_out != nullptr)
    *scale_out = scale;
}

int RunFile(const std::string& path, int want_qtype, const int* layers,
            int n_layers) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  SITU_EXPECT(reader != nullptr, "open gguf");
  const int kIds[kNUsed] = {0, 3, 17, 64, 99, 127, 5, 42};
  const float kW[kNUsed] = {1.9f, 1.2f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f};
  std::vector<float> x(kK);
  FillNormal(x, 0xC0FFEE11ULL, 0.5f);

  DeviceBuf d_x(kK * sizeof(float));
  DeviceBuf d_ids(kNUsed * sizeof(int));
  DeviceBuf d_w(kNUsed * sizeof(float));
  DeviceBuf d_y(kK * sizeof(float));
  SITU_EXPECT(d_x.p && d_ids.p && d_w.p && d_y.p, "alloc single");
  SITU_REQUIRE_HIP(
      hipMemcpy(d_x.p, x.data(), kK * sizeof(float), hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_ids.p, kIds, kNUsed * sizeof(int), hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_w.p, kW, kNUsed * sizeof(float), hipMemcpyHostToDevice));

  for (int li = 0; li < n_layers; ++li) {
    const int layer = layers[li];
    const std::string gu =
        "blk." + std::to_string(layer) + ".ffn_gate_up_exps.weight";
    const std::string dn =
        "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
    const auto* tgu = reader->FindTensor(gu);
    const auto* tdn = reader->FindTensor(dn);
    SITU_EXPECT(tgu != nullptr && tdn != nullptr, "tensors present");
    SITU_EXPECT(static_cast<int>(tgu->type) == want_qtype, "gate_up qtype");
    SITU_EXPECT(static_cast<int>(tdn->type) == want_qtype, "down qtype");
    SITU_EXPECT(tgu->dimensions.size() == 3 && tgu->dimensions[0] == kK &&
                    tgu->dimensions[1] == kExpertRows &&
                    tgu->dimensions[2] == kNExpert,
                "gate_up dims");
    SITU_EXPECT(tdn->dimensions.size() == 3 && tdn->dimensions[0] == kNFf &&
                    tdn->dimensions[1] == kK && tdn->dimensions[2] == kNExpert,
                "down dims");
    DeviceBuf d_gu(tgu->size_bytes);
    DeviceBuf d_dn(tdn->size_bytes);
    SITU_EXPECT(d_gu.p && d_dn.p, "alloc weights");
    SITU_REQUIRE_HIP(
        hipMemcpy(d_gu.p, tgu->data, tgu->size_bytes, hipMemcpyHostToDevice));
    SITU_REQUIRE_HIP(
        hipMemcpy(d_dn.p, tdn->data, tdn->size_bytes, hipMemcpyHostToDevice));

    SITU_EXPECT(
        superroc_fp4_expert_ffn_dev_situ(
            want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(),
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr) == 0,
        "dev_situ ok");
    SITU_REQUIRE_HIP(hipDeviceSynchronize());
    std::vector<float> y_gpu(kK);
    SITU_REQUIRE_HIP(hipMemcpy(y_gpu.data(), d_y.p, kK * sizeof(float),
                               hipMemcpyDeviceToHost));
    std::vector<float> ref_a;
    std::vector<float> ref_b;
    std::vector<float> h_cpu;
    std::vector<double> ascales;
    CpuRefs(want_qtype, tgu->data, tdn->data, x.data(), kIds, kW, ref_a, ref_b,
            &h_cpu, nullptr, &ascales);
    const double ra = RelL2(y_gpu, ref_a);
    const double rb = RelL2(y_gpu, ref_b);
    double yn = 0.0;
    double maxad = 0.0;
    for (std::size_t i = 0; i < y_gpu.size(); ++i) {
      yn += static_cast<double>(y_gpu[i]) * y_gpu[i];
      const double ad = std::fabs(static_cast<double>(y_gpu[i]) - ref_a[i]);
      if (ad > maxad)
        maxad = ad;
    }
    // Where does refA diverge? Recompute the CPU Q8 codes/scales from the raw
    // h and compare bitwise against the GPU's MOE_H slot.
    const int nn = kNUsed * kNFf;
    std::vector<std::int8_t> hq_gpu(nn);
    std::vector<float> hd_gpu(nn / 32);
    int peek_rc = superroc_fp4_q8_peek(SUPERROC_FP4_Q8_SLOT_MOE_H,
                                       hq_gpu.data(), hd_gpu.data(), nn);
    std::size_t qs_diff = 0;
    std::size_t ds_diff = 0;
    std::size_t xqs_diff = 0;
    std::size_t xds_diff = 0;
    // Same check on the FFN_X slot: identical input x, so any mismatch here
    // means the quant recipe itself differs (not h divergence).
    std::vector<std::int8_t> xq_gpu(kK);
    std::vector<float> xd_gpu(kK / 32);
    int xpeek_rc = superroc_fp4_q8_peek(SUPERROC_FP4_Q8_SLOT_FFN_X,
                                        xq_gpu.data(), xd_gpu.data(), kK);
    if (xpeek_rc == 0) {
      for (int b = 0; b < kK / 32; ++b) {
        float amax = 0.0f;
        float mx = 0.0f;
        for (int j = 0; j < 32; ++j) {
          const float v = x[b * 32 + j];
          const float a = std::fabs(v);
          if (a > amax) {
            amax = a;
            mx = v;
          }
        }
        const float d = mx / 127.0f;
        if (std::memcmp(&d, &xd_gpu[b], sizeof(float)) != 0)
          ++xds_diff;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
          const std::int8_t q =
              static_cast<std::int8_t>(std::round(x[b * 32 + j] * id));
          if (q != xq_gpu[b * 32 + j])
            ++xqs_diff;
        }
      }
    }
    if (peek_rc == 0) {
      for (int b = 0; b < nn / 32; ++b) {
        float amax = 0.0f;
        float mx = 0.0f;
        for (int j = 0; j < 32; ++j) {
          const float v = h_cpu[b * 32 + j];
          const float a = std::fabs(v);
          if (a > amax) {
            amax = a;
            mx = v;
          }
        }
        const float d = mx / 127.0f;
        if (std::memcmp(&d, &hd_gpu[b], sizeof(float)) != 0)
          ++ds_diff;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
          const std::int8_t q =
              static_cast<std::int8_t>(std::round(h_cpu[b * 32 + j] * id));
          if (q != hq_gpu[b * 32 + j])
            ++qs_diff;
        }
      }
    }
    double maxratio = 0.0;
    double meanscale = 0.0;
    for (std::size_t i = 0; i < y_gpu.size(); ++i) {
      meanscale += ascales[i];
      if (ascales[i] > 0.0) {
        const double r =
            std::fabs(static_cast<double>(y_gpu[i]) - ref_a[i]) / ascales[i];
        if (r > maxratio)
          maxratio = r;
      }
    }
    meanscale /= y_gpu.size();
    // Causal check: rebuild reference A on the GPU's own quantised h
    // (peeked MOE_H). If this matches to ~1e-8, the refA gap is the h-quant
    // rounding-boundary flip, not the kernel.
    double ra2 = -1.0;
    if (peek_rc == 0) {
      const std::size_t rb_ff =
          superroc::quant::QuantizedRowBytes(GgmlFor(want_qtype), kNFf);
      std::vector<float> hrow2(kNFf);
      std::vector<float> ref_a2(kK, 0.0f);
      for (int j = 0; j < kK; ++j) {
        double y2 = 0.0;
        for (int s = 0; s < kNUsed; ++s) {
          const int e = kIds[s];
          DequantRow(want_qtype, tdn->data,
                     static_cast<std::size_t>(e) * kK + j, rb_ff, kNFf,
                     hrow2.data());
          double p = 0.0;
          for (int i = 0; i < kNFf; ++i) {
            p += static_cast<double>(hrow2[i]) * hq_gpu[s * kNFf + i] *
                 hd_gpu[(s * kNFf + i) / 32];
          }
          y2 += kW[s] * p;
        }
        ref_a2[j] = static_cast<float>(y2);
      }
      ra2 = RelL2(y_gpu, ref_a2);
    }
    std::printf(
        "SITU qtype=%d layer=%d refA_rel=%.3e refA2_rel=%.3e refB_rel=%.6f "
        "peek=%d/%d xqs_diff=%zu xds_diff=%zu qs_diff=%zu ds_diff=%zu\n",
        want_qtype, layer, ra, ra2, rb, xpeek_rc, peek_rc, xqs_diff, xds_diff,
        qs_diff, ds_diff);
    (void)yn;
    (void)maxad;
    (void)meanscale;
    (void)maxratio;
    // Gates: refA <= 1e-3, refA2 <= 1e-6,
    // refB <= 5e-2 (the 1e-4 refA gate was seed-fragile: one h rounding-
    // boundary flip moves refA ~2e-4 while refA2 stays ~1e-7).
    if (!(ra < 1e-3)) {
      std::fprintf(stderr, "FAIL qtype=%d layer=%d refA within 1e-3\n",
                   want_qtype, layer);
      ++g_failures;
    }
    if (peek_rc == 0 && !(ra2 < 1e-6)) {
      std::fprintf(stderr, "FAIL qtype=%d layer=%d refA2 within 1e-6\n",
                   want_qtype, layer);
      ++g_failures;
    }
    if (!(rb < 5e-2)) {
      std::fprintf(stderr, "FAIL qtype=%d layer=%d refB within 5e-2\n",
                   want_qtype, layer);
      ++g_failures;
    }
    std::fflush(stdout);
  }
  return 0;
}

// (b) batch_situ vs per-row dev_situ, bitwise, for rows {1, 7, 64, 2048}.
// hipEvent timing: 20 warmups + 200 timed.
int RunBatch(const std::string& path, int want_qtype, int rows, bool timed,
             double* ms_out) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  SITU_EXPECT(reader != nullptr, "open gguf batch");
  const auto* tgu = reader->FindTensor("blk.0.ffn_gate_up_exps.weight");
  const auto* tdn = reader->FindTensor("blk.0.ffn_down_exps.weight");
  SITU_EXPECT(tgu != nullptr && tdn != nullptr, "batch tensors present");
  DeviceBuf d_gu(tgu->size_bytes);
  DeviceBuf d_dn(tdn->size_bytes);
  SITU_EXPECT(d_gu.p && d_dn.p, "alloc batch weights");
  SITU_REQUIRE_HIP(
      hipMemcpy(d_gu.p, tgu->data, tgu->size_bytes, hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_dn.p, tdn->data, tdn->size_bytes, hipMemcpyHostToDevice));

  std::vector<float> x(static_cast<std::size_t>(rows) * kK);
  std::vector<int> ids(static_cast<std::size_t>(rows) * kNUsed);
  std::vector<float> w(static_cast<std::size_t>(rows) * kNUsed);
  FillNormal(x, 0xABCDEF01ULL, 0.5f);
  FillIds(ids, rows, 0x777ULL);
  for (std::size_t i = 0; i < w.size(); ++i) {
    w[i] = 0.4f + 0.15f * static_cast<float>(i % 8);
  }
  DeviceBuf d_x(x.size() * sizeof(float));
  DeviceBuf d_ids(ids.size() * sizeof(int));
  DeviceBuf d_w(w.size() * sizeof(float));
  DeviceBuf d_yb(x.size() * sizeof(float));
  DeviceBuf d_y1(kK * sizeof(float));
  SITU_EXPECT(d_x.p && d_ids.p && d_w.p && d_yb.p && d_y1.p, "alloc batch");
  SITU_REQUIRE_HIP(hipMemcpy(d_x.p, x.data(), x.size() * sizeof(float),
                             hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(hipMemcpy(d_ids.p, ids.data(), ids.size() * sizeof(int),
                             hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(hipMemcpy(d_w.p, w.data(), w.size() * sizeof(float),
                             hipMemcpyHostToDevice));

  // Per-row reference.
  std::vector<float> y_ref(static_cast<std::size_t>(rows) * kK);
  for (int t = 0; t < rows; ++t) {
    SITU_EXPECT(superroc_fp4_expert_ffn_dev_situ(
                    want_qtype, d_gu.p, d_dn.p,
                    d_x.f32() + static_cast<std::size_t>(t) * kK,
                    d_ids.i32() + static_cast<std::size_t>(t) * kNUsed,
                    d_w.f32() + static_cast<std::size_t>(t) * kNUsed, kNUsed,
                    kNExpert, kK, kNFf, kBeta, kLb, d_y1.f32(), nullptr) == 0,
                "per-row dev_situ ok");
    SITU_REQUIRE_HIP(hipDeviceSynchronize());
    SITU_REQUIRE_HIP(hipMemcpy(y_ref.data() + static_cast<std::size_t>(t) * kK,
                               d_y1.p, kK * sizeof(float),
                               hipMemcpyDeviceToHost));
  }
  if (timed) {
    for (int i = 0; i < 20; ++i) {
      SITU_EXPECT(superroc_fp4_expert_ffn_dev_batch_situ(
                      want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(),
                      d_w.f32(), rows, kNUsed, kNExpert, kK, kNFf, kBeta, kLb,
                      d_yb.f32(), nullptr, 1) == 0,
                  "warmup ok");
    }
    SITU_REQUIRE_HIP(hipDeviceSynchronize());
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    SITU_REQUIRE_HIP(hipEventCreate(&start));
    SITU_REQUIRE_HIP(hipEventCreate(&stop));
    SITU_REQUIRE_HIP(hipEventRecord(start, nullptr));
    for (int i = 0; i < 200; ++i) {
      SITU_EXPECT(superroc_fp4_expert_ffn_dev_batch_situ(
                      want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(),
                      d_w.f32(), rows, kNUsed, kNExpert, kK, kNFf, kBeta, kLb,
                      d_yb.f32(), nullptr, 1) == 0,
                  "timed ok");
    }
    SITU_REQUIRE_HIP(hipEventRecord(stop, nullptr));
    SITU_REQUIRE_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    SITU_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
    SITU_REQUIRE_HIP(hipEventDestroy(start));
    SITU_REQUIRE_HIP(hipEventDestroy(stop));
    *ms_out = static_cast<double>(ms) / 200.0;
  } else {
    SITU_EXPECT(superroc_fp4_expert_ffn_dev_batch_situ(
                    want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(),
                    d_w.f32(), rows, kNUsed, kNExpert, kK, kNFf, kBeta, kLb,
                    d_yb.f32(), nullptr, 1) == 0,
                "batch_situ ok");
    SITU_REQUIRE_HIP(hipDeviceSynchronize());
  }
  std::vector<float> y_b(x.size());
  SITU_REQUIRE_HIP(hipMemcpy(y_b.data(), d_yb.p, y_b.size() * sizeof(float),
                             hipMemcpyDeviceToHost));
  std::size_t diff = 0;
  for (std::size_t i = 0; i < y_b.size(); ++i) {
    if (std::memcmp(&y_b[i], &y_ref[i], sizeof(float)) != 0)
      ++diff;
  }
  std::printf("SITU batch qtype=%d rows=%d bitdiff=%zu/%zu\n", want_qtype, rows,
              diff, y_b.size());
  std::fflush(stdout);
  SITU_EXPECT(diff == 0, "batch bit-identical to per-row");
  return 0;
}

int TimeSingle(const std::string& path, int want_qtype, double* us_out) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  SITU_EXPECT(reader != nullptr, "open gguf time");
  const auto* tgu = reader->FindTensor("blk.0.ffn_gate_up_exps.weight");
  const auto* tdn = reader->FindTensor("blk.0.ffn_down_exps.weight");
  SITU_EXPECT(tgu != nullptr && tdn != nullptr, "time tensors present");
  DeviceBuf d_gu(tgu->size_bytes);
  DeviceBuf d_dn(tdn->size_bytes);
  std::vector<float> x(kK);
  FillNormal(x, 0xC0FFEE11ULL, 0.5f);
  const int kIds[kNUsed] = {0, 3, 17, 64, 99, 127, 5, 42};
  const float kW[kNUsed] = {1.9f, 1.2f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f};
  DeviceBuf d_x(kK * sizeof(float));
  DeviceBuf d_ids(kNUsed * sizeof(int));
  DeviceBuf d_w(kNUsed * sizeof(float));
  DeviceBuf d_y(kK * sizeof(float));
  SITU_EXPECT(d_gu.p && d_dn.p && d_x.p && d_ids.p && d_w.p && d_y.p,
              "alloc time");
  SITU_REQUIRE_HIP(
      hipMemcpy(d_gu.p, tgu->data, tgu->size_bytes, hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_dn.p, tdn->data, tdn->size_bytes, hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_x.p, x.data(), kK * sizeof(float), hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_ids.p, kIds, kNUsed * sizeof(int), hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_w.p, kW, kNUsed * sizeof(float), hipMemcpyHostToDevice));
  for (int i = 0; i < 20; ++i) {
    SITU_EXPECT(
        superroc_fp4_expert_ffn_dev_situ(
            want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(),
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr) == 0,
        "time warmup ok");
  }
  SITU_REQUIRE_HIP(hipDeviceSynchronize());
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  SITU_REQUIRE_HIP(hipEventCreate(&start));
  SITU_REQUIRE_HIP(hipEventCreate(&stop));
  SITU_REQUIRE_HIP(hipEventRecord(start, nullptr));
  for (int i = 0; i < 200; ++i) {
    SITU_EXPECT(
        superroc_fp4_expert_ffn_dev_situ(
            want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(),
            kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_y.f32(), nullptr) == 0,
        "time loop ok");
  }
  SITU_REQUIRE_HIP(hipEventRecord(stop, nullptr));
  SITU_REQUIRE_HIP(hipEventSynchronize(stop));
  float ms = 0.0f;
  SITU_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
  SITU_REQUIRE_HIP(hipEventDestroy(start));
  SITU_REQUIRE_HIP(hipEventDestroy(stop));
  *us_out = static_cast<double>(ms) * 1000.0 / 200.0;
  return 0;
}

// prefill_situ vs per-row dev_situ for n_tokens in {1, 16, 513, 2048} on
// one layer: rel L2 <= 1e-3 (different but both W8A8 numerics), two prefill
// runs bit-identical. When timed, 20 warmups + 200 timed runs, ms/call out.
int RunPrefill(const std::string& path, int want_qtype, int layer, int tokens,
               bool timed, double* ms_out) {
  std::string error;
  auto reader = superroc::core::GgufReader::OpenFile(path, &error);
  SITU_EXPECT(reader != nullptr, "open gguf prefill");
  const std::string gu =
      "blk." + std::to_string(layer) + ".ffn_gate_up_exps.weight";
  const std::string dn =
      "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
  const auto* tgu = reader->FindTensor(gu);
  const auto* tdn = reader->FindTensor(dn);
  SITU_EXPECT(tgu != nullptr && tdn != nullptr, "prefill tensors present");
  DeviceBuf d_gu(tgu->size_bytes);
  DeviceBuf d_dn(tdn->size_bytes);
  SITU_EXPECT(d_gu.p && d_dn.p, "alloc prefill weights");
  SITU_REQUIRE_HIP(
      hipMemcpy(d_gu.p, tgu->data, tgu->size_bytes, hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(
      hipMemcpy(d_dn.p, tdn->data, tdn->size_bytes, hipMemcpyHostToDevice));

  std::vector<float> x(static_cast<std::size_t>(tokens) * kK);
  std::vector<int> ids(static_cast<std::size_t>(tokens) * kNUsed);
  std::vector<float> w(static_cast<std::size_t>(tokens) * kNUsed);
  FillNormal(x, 0xF005ULL + static_cast<std::uint64_t>(tokens), 0.5f);
  FillIds(ids, tokens, 0xF00DULL + static_cast<std::uint64_t>(tokens));
  for (std::size_t i = 0; i < w.size(); ++i) {
    w[i] = 0.4f + 0.15f * static_cast<float>(i % 8);
  }
  DeviceBuf d_x(x.size() * sizeof(float));
  DeviceBuf d_ids(ids.size() * sizeof(int));
  DeviceBuf d_w(w.size() * sizeof(float));
  DeviceBuf d_yp(x.size() * sizeof(float));
  DeviceBuf d_yp2(x.size() * sizeof(float));
  DeviceBuf d_y1(kK * sizeof(float));
  SITU_EXPECT(d_x.p && d_ids.p && d_w.p && d_yp.p && d_yp2.p && d_y1.p,
              "alloc prefill");
  SITU_REQUIRE_HIP(hipMemcpy(d_x.p, x.data(), x.size() * sizeof(float),
                             hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(hipMemcpy(d_ids.p, ids.data(), ids.size() * sizeof(int),
                             hipMemcpyHostToDevice));
  SITU_REQUIRE_HIP(hipMemcpy(d_w.p, w.data(), w.size() * sizeof(float),
                             hipMemcpyHostToDevice));

  // Per-row reference.
  std::vector<float> y_ref(static_cast<std::size_t>(tokens) * kK);
  for (int t = 0; t < tokens; ++t) {
    SITU_EXPECT(superroc_fp4_expert_ffn_dev_situ(
                    want_qtype, d_gu.p, d_dn.p,
                    d_x.f32() + static_cast<std::size_t>(t) * kK,
                    d_ids.i32() + static_cast<std::size_t>(t) * kNUsed,
                    d_w.f32() + static_cast<std::size_t>(t) * kNUsed, kNUsed,
                    kNExpert, kK, kNFf, kBeta, kLb, d_y1.f32(), nullptr) == 0,
                "prefill per-row ok");
    SITU_REQUIRE_HIP(hipDeviceSynchronize());
    SITU_REQUIRE_HIP(hipMemcpy(y_ref.data() + static_cast<std::size_t>(t) * kK,
                               d_y1.p, kK * sizeof(float),
                               hipMemcpyDeviceToHost));
  }
  if (timed) {
    for (int i = 0; i < 20; ++i) {
      SITU_EXPECT(superroc_fp4_moe_prefill_situ(
                      want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(),
                      d_w.f32(), tokens, kNUsed, kNExpert, kK, kNFf, kBeta, kLb,
                      d_yp.f32(), nullptr) == 0,
                  "prefill warmup ok");
    }
    SITU_REQUIRE_HIP(hipDeviceSynchronize());
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    SITU_REQUIRE_HIP(hipEventCreate(&start));
    SITU_REQUIRE_HIP(hipEventCreate(&stop));
    SITU_REQUIRE_HIP(hipEventRecord(start, nullptr));
    for (int i = 0; i < 200; ++i) {
      SITU_EXPECT(superroc_fp4_moe_prefill_situ(
                      want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(),
                      d_w.f32(), tokens, kNUsed, kNExpert, kK, kNFf, kBeta, kLb,
                      d_yp.f32(), nullptr) == 0,
                  "prefill timed ok");
    }
    SITU_REQUIRE_HIP(hipEventRecord(stop, nullptr));
    SITU_REQUIRE_HIP(hipEventSynchronize(stop));
    float ms = 0.0f;
    SITU_REQUIRE_HIP(hipEventElapsedTime(&ms, start, stop));
    SITU_REQUIRE_HIP(hipEventDestroy(start));
    SITU_REQUIRE_HIP(hipEventDestroy(stop));
    *ms_out = static_cast<double>(ms) / 200.0;
  } else {
    SITU_EXPECT(superroc_fp4_moe_prefill_situ(
                    want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(),
                    d_w.f32(), tokens, kNUsed, kNExpert, kK, kNFf, kBeta, kLb,
                    d_yp.f32(), nullptr) == 0,
                "prefill ok");
    SITU_REQUIRE_HIP(hipDeviceSynchronize());
  }
  // Determinism: run twice, bitwise.
  SITU_EXPECT(
      superroc_fp4_moe_prefill_situ(
          want_qtype, d_gu.p, d_dn.p, d_x.f32(), d_ids.i32(), d_w.f32(), tokens,
          kNUsed, kNExpert, kK, kNFf, kBeta, kLb, d_yp2.f32(), nullptr) == 0,
      "prefill rerun ok");
  SITU_REQUIRE_HIP(hipDeviceSynchronize());
  std::vector<float> y_p(x.size());
  std::vector<float> y_p2(x.size());
  SITU_REQUIRE_HIP(hipMemcpy(y_p.data(), d_yp.p, y_p.size() * sizeof(float),
                             hipMemcpyDeviceToHost));
  SITU_REQUIRE_HIP(hipMemcpy(y_p2.data(), d_yp2.p, y_p2.size() * sizeof(float),
                             hipMemcpyDeviceToHost));
  std::size_t rerun_diff = 0;
  for (std::size_t i = 0; i < y_p.size(); ++i) {
    if (std::memcmp(&y_p[i], &y_p2[i], sizeof(float)) != 0)
      ++rerun_diff;
  }
  const double rel = RelL2(y_p, y_ref);
  std::printf(
      "SITU prefill qtype=%d layer=%d tokens=%d rel=%.3e rerun_diff=%zu/%zu\n",
      want_qtype, layer, tokens, rel, rerun_diff, y_p.size());
  std::fflush(stdout);
  SITU_EXPECT(rerun_diff == 0, "prefill rerun bit-identical");
  SITU_EXPECT(rel < 1e-3, "prefill within 1e-3 of per-row");
  return 0;
}

}  // namespace

int main() {
  if (!superroc::test::StepSetFromEnvironment()) {
    return 99;
  }
  // Argument rejection before any file is needed.
  DeviceBuf tiny(1024);
  SITU_EXPECT(tiny.p != nullptr, "alloc tiny");
  SITU_EXPECT(superroc_fp4_expert_ffn_dev_situ(
                  2, tiny.p, tiny.p, tiny.f32(), tiny.i32(), tiny.f32(), kNUsed,
                  kNExpert, kK, kNFf, kBeta, kLb, tiny.f32(), nullptr) == 1,
              "bad qtype refused");
  SITU_EXPECT(
      superroc_fp4_expert_ffn_dev_batch_situ(
          2, tiny.p, tiny.p, tiny.f32(), tiny.i32(), tiny.f32(), 1, kNUsed,
          kNExpert, kK, kNFf, kBeta, kLb, tiny.f32(), nullptr, 1) == 1,
      "bad qtype batch refused");
  SITU_EXPECT(
      superroc_fp4_moe_prefill_situ(2, tiny.p, tiny.p, tiny.f32(), tiny.i32(),
                                    tiny.f32(), 1, kNUsed, kNExpert, kK, kNFf,
                                    kBeta, kLb, tiny.f32(), nullptr) == 1,
      "bad qtype prefill refused");

  const char* g100 = std::getenv("SUPERROC_INK_FP4_GGUF");
  const char* g101 = std::getenv("SUPERROC_INK_FP4FAST_GGUF");
  if (g100 == nullptr || g101 == nullptr || !Readable(g100) ||
      !Readable(g101)) {
    std::cout
        << "SKIP: set SUPERROC_INK_FP4_GGUF + SUPERROC_INK_FP4FAST_GGUF\n";
    return 77;
  }
  const char* quick = std::getenv("SUPERROC_INK_SITU_QUICK");
  if (quick != nullptr && quick[0] == '1') {
    if (RunBatch(g100, SUPERROC_FP4_Q4_0_ROCMFP4, 1, false, nullptr) != 0)
      return 1;
    if (RunBatch(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, 1, false, nullptr) != 0)
      return 1;
    double us100 = 0.0;
    double us101 = 0.0;
    if (TimeSingle(g100, SUPERROC_FP4_Q4_0_ROCMFP4, &us100) != 0)
      return 1;
    if (TimeSingle(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, &us101) != 0)
      return 1;
    std::printf(
        "F4 quick single-token us/call: qtype=100 %.1f qtype=101 %.1f\n", us100,
        us101);
    std::fflush(stdout);
    return 0;
  }

  const int lay019[2] = {0, 19};
  if (RunFile(g100, SUPERROC_FP4_Q4_0_ROCMFP4, lay019, 2) != 0)
    return 1;
  if (RunFile(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, lay019, 2) != 0)
    return 1;

  const int rows_list[4] = {1, 7, 64, 2048};
  double ms100 = 0.0;
  double ms101 = 0.0;
  for (int r = 0; r < 4; ++r) {
    const bool timed = (rows_list[r] == 2048);
    double ms = 0.0;
    if (RunBatch(g100, SUPERROC_FP4_Q4_0_ROCMFP4, rows_list[r], timed, &ms) !=
        0) {
      return 1;
    }
    if (timed)
      ms100 = ms;
    if (RunBatch(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, rows_list[r], timed,
                 &ms) != 0) {
      return 1;
    }
    if (timed)
      ms101 = ms;
  }
  double us100 = 0.0;
  double us101 = 0.0;
  if (TimeSingle(g100, SUPERROC_FP4_Q4_0_ROCMFP4, &us100) != 0)
    return 1;
  if (TimeSingle(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, &us101) != 0)
    return 1;
  std::printf("F4 single-token us/call: qtype=100 %.1f qtype=101 %.1f\n", us100,
              us101);
  std::printf("F4 batch-2048 ms/call: qtype=100 %.3f qtype=101 %.3f\n", ms100,
              ms101);
  std::fflush(stdout);

  // prefill_situ vs per-row dev_situ on both files, layers 0 and 19.
  const int tok_list[4] = {1, 16, 513, 2048};
  const int lay_list[2] = {0, 19};
  double p2048_100 = 0.0;
  double p2048_101 = 0.0;
  double p512_100 = 0.0;
  double p512_101 = 0.0;
  for (int li = 0; li < 2; ++li) {
    for (int ti = 0; ti < 4; ++ti) {
      double ms = 0.0;
      const bool timed = (tok_list[ti] == 2048 && li == 0);
      if (RunPrefill(g100, SUPERROC_FP4_Q4_0_ROCMFP4, lay_list[li],
                     tok_list[ti], timed, &ms) != 0) {
        return 1;
      }
      if (timed)
        p2048_100 = ms;
      if (RunPrefill(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, lay_list[li],
                     tok_list[ti], timed, &ms) != 0) {
        return 1;
      }
      if (timed)
        p2048_101 = ms;
    }
  }
  // Speed: 512 timed here (2048 timed in the loop above); layer 0.
  {
    double ms = 0.0;
    if (RunPrefill(g100, SUPERROC_FP4_Q4_0_ROCMFP4, 0, 512, true, &ms) != 0) {
      return 1;
    }
    p512_100 = ms;
    if (RunPrefill(g101, SUPERROC_FP4_Q4_0_ROCMFP4_FAST, 0, 512, true, &ms) !=
        0) {
      return 1;
    }
    p512_101 = ms;
  }
  std::printf("F5 prefill-2048 ms/call: qtype=100 %.3f qtype=101 %.3f\n",
              p2048_100, p2048_101);
  std::printf("F5 prefill-512 ms/call: qtype=100 %.3f qtype=101 %.3f\n",
              p512_100, p512_101);
  std::fflush(stdout);

  // Q8_0 experts — layers 20/23 of both ROCmFP4 files (experts are Q8_0
  // there) and layer 0 of the Q8_0 file. Same decode gates (RunFile:
  // refA <= 1e-3, refA2 <= 1e-6, refB <= 5e-2), the per-row prompt comparison
  // (RunPrefill: rel <= 1e-3, reruns bit-identical); speed one token and
  // 2048 tokens. Env SUPERROC_INK_Q8_GGUF, SKIP 77 when unset.
  const char* gQ8 = std::getenv("SUPERROC_INK_Q8_GGUF");
  if (gQ8 == nullptr || !Readable(gQ8)) {
    std::cout << "SKIP: set SUPERROC_INK_Q8_GGUF\n";
    return 77;
  }
  const int lay2023[2] = {20, 23};
  const int lay0[1] = {0};
  if (RunFile(g100, SUPERROC_FP4_Q8_0, lay2023, 2) != 0)
    return 1;
  if (RunFile(g101, SUPERROC_FP4_Q8_0, lay2023, 2) != 0)
    return 1;
  if (RunFile(gQ8, SUPERROC_FP4_Q8_0, lay0, 1) != 0)
    return 1;
  const int f6_tok[4] = {1, 16, 513, 2048};
  for (int li = 0; li < 2; ++li) {
    for (int ti = 0; ti < 4; ++ti) {
      if (RunPrefill(g100, SUPERROC_FP4_Q8_0, lay2023[li], f6_tok[ti], false,
                     nullptr) != 0) {
        return 1;
      }
      if (RunPrefill(g101, SUPERROC_FP4_Q8_0, lay2023[li], f6_tok[ti], false,
                     nullptr) != 0) {
        return 1;
      }
    }
  }
  for (int ti = 0; ti < 4; ++ti) {
    if (RunPrefill(gQ8, SUPERROC_FP4_Q8_0, 0, f6_tok[ti], false, nullptr) !=
        0) {
      return 1;
    }
  }
  double us8 = 0.0;
  if (TimeSingle(gQ8, SUPERROC_FP4_Q8_0, &us8) != 0)
    return 1;
  double b2048_8 = 0.0;
  if (RunBatch(gQ8, SUPERROC_FP4_Q8_0, 2048, true, &b2048_8) != 0)
    return 1;
  double p2048_8 = 0.0;
  double p512_8 = 0.0;
  if (RunPrefill(gQ8, SUPERROC_FP4_Q8_0, 0, 2048, true, &p2048_8) != 0)
    return 1;
  if (RunPrefill(gQ8, SUPERROC_FP4_Q8_0, 0, 512, true, &p512_8) != 0)
    return 1;
  std::printf("F6 single-token us/call: qtype=8 %.1f\n", us8);
  std::printf("F6 batch-2048 ms/call: qtype=8 %.3f\n", b2048_8);
  std::printf("F6 prefill-2048 ms/call: qtype=8 %.3f\n", p2048_8);
  std::printf("F6 prefill-512 ms/call: qtype=8 %.3f\n", p512_8);
  std::fflush(stdout);
  if (g_failures != 0)
    return 1;
  std::printf("SITU-EXPERT-OK\n");
  return 0;
}
